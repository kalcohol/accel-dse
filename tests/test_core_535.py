"""0.535: TP / PP / EP scaling and scale-up bandwidth are real evaluate() sweeps.

Dense models stay at ep = 1. MoE models also explore ep > 1, and only the
(tp, pp, ep) triples enumerate_layouts accepts with tp * pp * ep = n_chips.
Every reported latency matches a direct evaluate(). Infeasible points are
recorded. Bad API bodies are HTTP 400.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

from accel_dse import __version__, serve
from accel_dse.core.catalog import entries
from accel_dse.core.evaluate import evaluate
from accel_dse.core.hardware import Link
from accel_dse.core.parallel import Layout, enumerate_layouts
from accel_dse.core.parallel_insight import (DEFAULT_BW_SCALES, DEFAULT_CHIP_COUNTS, DEFAULT_N_CHIPS,
                                            insight_parallel)
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
GB = 1e9
SHORT = Serving(phase="decode", batch=1, ctx=128, prompt=128)


def _scn(mid: str = "qwen3-0.6b", cap: float = 0.0, link: float | None = None, attn: str | None = None) -> Scenario:
    kw = {}
    if cap:
        kw["mem_cap_GB"] = cap
    if link is not None:
        kw["link"] = Link(GBps=link)
    if attn is not None:
        kw["attn_mode"] = attn
    return Scenario(model=mid, serving=SHORT, **kw)


def _triples(n: int, layers: int, moe: bool) -> list[tuple[int, int, int]]:
    """Every tp * pp * ep = n with pp <= layers. Dense keeps ep = 1."""
    out = []
    for pp in range(1, n + 1):
        if n % pp or pp > layers:
            continue
        rest = n // pp
        for tp in range(1, rest + 1):
            if rest % tp:
                continue
            ep = rest // tp
            if not moe and ep != 1:
                continue
            out.append((tp, pp, ep))
    return sorted(out, key=lambda t: (t[1], t[0], t[2]))


def _expected(n: int, layers: int, moe: bool) -> list[Layout]:
    lays = [lay for lay in enumerate_layouts(n, layers, moe)
            if lay.sp == 1 and lay.cp == 1 and lay.tp * lay.pp * lay.ep == n and lay.cards == n
            and (moe or lay.ep == 1)]
    lays.sort(key=lambda lay: (lay.pp, lay.tp, lay.ep, lay.dp, lay.etp))
    return lays


def _direct(scn: Scenario, row: dict, scale: float = 1.0):
    base = scn.colocated()
    lay = Layout(row["pp"], row["tp"], row["dp"], row["ep"], row["etp"])

    def one(phase: str):
        s = replace(base, layout=lay, serving=replace(base.serving, phase=phase))
        if scale != 1.0:
            s = replace(s, link=replace(base.link, GBps=base.link.GBps * scale))
        try:
            r = evaluate(s)
        except ValueError as exc:
            return None, str(exc)
        if not r.stages:
            return None, "evaluate returned no stages"
        return r, None

    return one("decode"), one("prefill")


def _share(r) -> float:
    t = r.stages[r.heaviest_stage].time
    if t.total <= 0.0:
        return 0.0
    return t.t_link / t.total


def _mem(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem


def _cap_reason(r) -> str | None:
    if r is None or r.fits:
        return None
    for w in r.warnings:
        if w.startswith("容量不足"):
            return w
    return "capacity"


def _check(scn: Scenario, row: dict, scale: float = 1.0) -> None:
    (dec, dec_err), (pre, pre_err) = _direct(scn, row, scale)
    mem_r = dec if dec is not None else pre
    oom = (dec is not None and not dec.fits) or (pre is not None and not pre.fits)
    error = dec_err is not None or pre_err is not None
    feasible = dec is not None and pre is not None and dec.fits and pre.fits and not error
    if dec_err:
        reason = dec_err
    elif pre_err:
        reason = pre_err
    elif oom:
        reason = _cap_reason(dec) or _cap_reason(pre)
    else:
        reason = None
    assert row["feasible"] is feasible
    assert row["oom"] is oom
    assert row["error"] is error
    assert row["reason"] == reason
    assert row["tpot_ms"] == (None if dec is None else dec.tpot * 1e3)
    assert row["throughput_tok_s"] == (None if dec is None else dec.throughput)
    assert row["tok_s_per_chip"] == (None if dec is None else dec.per_card)
    assert row["bottleneck"] == (None if dec is None else dec.bound)
    assert row["comm_share"] == (None if dec is None else _share(dec))
    assert row["ttft_ms"] == (None if pre is None else pre.ttft * 1e3)
    assert row["comm_share_prefill"] == (None if pre is None else _share(pre))
    if mem_r is None:
        assert row["hbm_used_GB"] is None and row["hbm_headroom_GB"] is None
    else:
        mem = _mem(mem_r)
        assert row["hbm_used_GB"] == mem.dram_need / GB
        assert row["hbm_headroom_GB"] == (mem.dram_cap - mem.dram_need) / GB
    assert row["tp"] * row["pp"] * row["ep"] == row["n_chips"]


def _dominated(a: dict, b: dict) -> bool:
    le_t = b["tpot_ms"] <= a["tpot_ms"]
    ge_thr = b["throughput_tok_s"] >= a["throughput_tok_s"]
    strict = b["tpot_ms"] < a["tpot_ms"] or b["throughput_tok_s"] > a["throughput_tok_s"]
    return le_t and ge_thr and strict


def _non_degrading(points: list[dict]) -> None:
    pts = sorted(points, key=lambda p: p["scale"])
    for a, b in zip(pts, pts[1:]):
        assert b["tpot_ms"] <= a["tpot_ms"] * (1 + 1e-9) + 1e-9
        assert b["ttft_ms"] <= a["ttft_ms"] * (1 + 1e-9) + 1e-9
        assert b["throughput_tok_s"] + 1e-9 >= a["throughput_tok_s"] * (1 - 1e-9)
        assert b["speedup_vs_1x"] + 1e-9 >= a["speedup_vs_1x"] * (1 - 1e-9)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.550.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 34
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8
    assert DEFAULT_N_CHIPS == 8
    assert DEFAULT_CHIP_COUNTS == (1, 2, 4, 8, 16)
    assert DEFAULT_BW_SCALES == (0.25, 0.5, 1.0, 2.0, 4.0)
    assert "/api/insight_parallel" in serve.POST_ROUTES
    assert "/api/insight_parallel" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")


def test_dense_parity_oom_and_scaling():
    scn = _scn(cap=2.0)
    out = insight_parallel(scn, n_chips=4, max_chips=4)
    assert out["model_id"] == "qwen3-0.6b" and out["moe"] is False and out["n_chips"] == 4
    assert out["chip_counts"] == [1, 2, 4]
    assert out["bw_scales"] == [0.25, 0.5, 1.0, 2.0, 4.0]
    assert out["link_field"] == "link.GBps" and out["link_GBps"] == scn.link.GBps
    exp = _expected(4, out["n_layers"], False)
    got = [(r["tp"], r["pp"], r["ep"], r["dp"], r["etp"]) for r in out["topologies"]]
    assert [(r["tp"], r["pp"], r["ep"]) for r in out["topologies"]] == _triples(4, out["n_layers"], False)
    assert got == [(lay.tp, lay.pp, lay.ep, lay.dp, lay.etp) for lay in exp]
    assert got and all(ep == 1 and dp == 1 and etp == 1 for _tp, _pp, ep, dp, etp in got)
    for row in out["topologies"]:
        _check(scn, row)
    feas = [r for r in out["topologies"] if r["feasible"]]
    assert feas and out["best_tpot"]["tpot_ms"] == min(r["tpot_ms"] for r in feas)
    assert out["best_throughput"]["throughput_tok_s"] == max(r["throughput_tok_s"] for r in feas)
    assert out["best_ttft"]["ttft_ms"] == min(r["ttft_ms"] for r in feas)
    front = out["pareto_front"]
    assert front and all(r["feasible"] for r in front)
    for r in feas:
        on = any(r["tp"] == p["tp"] and r["pp"] == p["pp"] and r["ep"] == p["ep"] for p in front)
        dominated = any(_dominated(r, o) for o in feas if o is not r)
        assert on is (not dominated)
    assert any(p["tp"] == out["best_throughput"]["tp"] and p["pp"] == out["best_throughput"]["pp"]
               and p["ep"] == out["best_throughput"]["ep"] for p in front)
    assert any(p["tp"] == out["best_tpot"]["tp"] and p["pp"] == out["best_tpot"]["pp"]
               and p["ep"] == out["best_tpot"]["ep"] for p in front)
    sweep = {r["n_chips"]: r for r in out["chip_sweep"]}
    assert sweep[1]["oom_only"] is True and sweep[1]["best_throughput"] is None
    assert sweep[1]["scaling_efficiency"] is None and sweep[1]["n_feasible"] == 0
    for phase in ("decode", "prefill"):
        r = evaluate(replace(scn, layout=Layout(), serving=replace(SHORT, phase=phase)))
        assert r.fits is False
    assert out["summary"]["min_chips_no_oom"] == 2
    assert sweep[2]["scaling_efficiency"] == 1.0 and sweep[2]["n_feasible"] >= 1
    base = sweep[2]["tok_s_per_chip"]
    assert base > 0
    for row in feas:
        assert row["scaling_efficiency"] == row["tok_s_per_chip"] / base
    assert sweep[4]["oom_only"] is False
    assert sweep[4]["scaling_efficiency"] == sweep[4]["best_throughput"]["tok_s_per_chip"] / base
    _check(scn, sweep[2]["best_throughput"])
    _check(scn, sweep[2]["best_tpot"])
    _check(scn, sweep[4]["best_throughput"])
    for point in out["bw_sweep"]:
        assert point["link_GBps"] == scn.link.GBps * point["scale"]
        _check(scn, point, point["scale"])
        ref = next(p for p in out["bw_sweep"] if p["scale"] == 1.0)
        assert point["speedup_vs_1x"] == point["throughput_tok_s"] / ref["throughput_tok_s"]
        assert point["comm_bound"] is (point["bottleneck"] == "LINK")
    _non_degrading(out["bw_sweep"])
    summary = out["summary"]
    assert summary["best_topology_at_n"]["tp"] == out["best_throughput"]["tp"]
    assert "PP" in summary["headline"] and summary["recommendation"]
    assert isinstance(summary["is_comm_bound"], bool)
    json.dumps(out)
    assert out["evals"] > 0


def test_mixed_oom_topology_matches_evaluate():
    scn = _scn(cap=1.5)
    out = insight_parallel(scn, n_chips=4, max_chips=4, chip_counts=[4], bw_scales=[1.0])
    flags = {r["feasible"] for r in out["topologies"]}
    assert flags == {True, False}
    assert any(r["oom"] and not r["feasible"] for r in out["topologies"])
    assert all(r["ep"] == 1 for r in out["topologies"])
    for row in out["topologies"]:
        _check(scn, row)
    assert out["summary"]["min_chips_no_oom"] == 4
    assert out["chip_sweep"][0]["scaling_efficiency"] == 1.0
    assert all(r["scaling_efficiency"] is None for r in out["topologies"])


def test_moe_explores_expert_parallel():
    scn = _scn("ling-3.0-tiny")
    out = insight_parallel(scn, n_chips=4, max_chips=4, chip_counts=[1, 4], bw_scales=[1.0])
    assert out["moe"] is True
    exp = _expected(4, out["n_layers"], True)
    got = [(r["tp"], r["pp"], r["ep"], r["dp"], r["etp"]) for r in out["topologies"]]
    assert [(r["tp"], r["pp"], r["ep"]) for r in out["topologies"]] == _triples(4, out["n_layers"], True)
    assert got == [(lay.tp, lay.pp, lay.ep, lay.dp, lay.etp) for lay in exp]
    assert any(ep > 1 for _tp, _pp, ep, _dp, _etp in got)
    assert any(ep == 1 for _tp, _pp, ep, _dp, _etp in got)
    assert all(dp == ep and etp == tp for tp, _pp, ep, dp, etp in got)
    one = next(r for r in out["chip_sweep"] if r["n_chips"] == 1)
    assert one["best_throughput"]["ep"] == 1 and one["n_topologies"] == 1
    for row in out["topologies"]:
        _check(scn, row)
    _check(scn, one["best_throughput"])
    _check(scn, one["best_tpot"])


def test_bw_sweep_does_not_degrade():
    scn = _scn(link=0.1)
    out = insight_parallel(scn, n_chips=4, max_chips=4, chip_counts=[4], bw_scales=[0.5, 1, 2, 4],
                           topology={"tp": 4, "pp": 1, "ep": 1})
    pts = sorted(out["bw_sweep"], key=lambda p: p["scale"])
    assert [p["scale"] for p in pts] == [0.5, 1.0, 2.0, 4.0]
    assert out["summary"]["bw_topology"] == {"tp": 4, "pp": 1, "ep": 1}
    for p in pts:
        assert p["tp"] == 4 and p["pp"] == 1 and p["ep"] == 1
        assert p["link_GBps"] == 0.1 * p["scale"]
        _check(scn, p, p["scale"])
    _non_degrading(pts)
    assert pts[-1]["tpot_ms"] < pts[0]["tpot_ms"]
    assert pts[-1]["ttft_ms"] < pts[0]["ttft_ms"]
    assert pts[-1]["speedup_vs_1x"] > pts[0]["speedup_vs_1x"]
    assert abs(next(p["speedup_vs_1x"] for p in pts if p["scale"] == 1.0) - 1.0) <= 1e-12
    assert pts[0]["comm_bound"] is True
    assert out["summary"]["is_comm_bound"] is True


def test_defaults_and_rejected_inputs():
    short = _scn()
    wide = insight_parallel(short, chip_counts=[8], bw_scales=[1.0])
    assert wide["n_chips"] == 8 and wide["max_chips"] == 16
    parallel = insight_parallel(replace(short, layout=Layout(1, 2, 1, 1, 1)), max_chips=4,
                                chip_counts=[2], bw_scales=[1.0])
    assert parallel["n_chips"] == 2
    plus = insight_parallel(short, n_chips=6, max_chips=8, bw_scales=[1.0])
    assert plus["chip_counts"] == [1, 2, 4, 6, 8]
    assert plus["bw_scales"] == [1.0]
    caught = insight_parallel(_scn(attn="bidir"), n_chips=1, max_chips=1, chip_counts=[1], bw_scales=[1.0])
    row = caught["topologies"][0]
    assert row["feasible"] is False and row["error"] is True and row["oom"] is False
    assert row["tpot_ms"] is None and row["ttft_ms"] is not None and "bidir" in row["reason"]
    _check(_scn(attn="bidir"), row)
    bad = (
        {"n_chips": 0}, {"n_chips": True}, {"n_chips": 1.5}, {"n_chips": 32, "max_chips": 8},
        {"max_chips": 0}, {"chip_counts": "4"}, {"chip_counts": [0]}, {"chip_counts": [True]},
        {"bw_scales": []}, {"bw_scales": [0]}, {"bw_scales": [-1]}, {"bw_scales": [float("nan")]},
        {"topology": {"tp": 1}}, {"n_chips": 4, "max_chips": 4, "chip_counts": [4], "bw_scales": [1.0],
                                  "topology": {"tp": 3, "pp": 1, "ep": 1}},
    )
    for kw in bad:
        try:
            insight_parallel(short, **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        insight_parallel(_scn("wan2.1-1.3b"))
    except ValueError as exc:
        assert "autoregressive" in str(exc)
    else:
        raise AssertionError("a non-LLM must be rejected")
    try:
        insight_parallel(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-0.6b", "serving": {"batch": 1, "ctx": 128, "prompt": 128}},
            "n_chips": 4, "max_chips": 4, "chip_counts": [1, 4], "bw_scales": [0.5, 1, 2]}
    status, raw = serve.respond("POST", "/api/insight_parallel", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-0.6b" and payload["hash"]
    assert payload["n_chips"] == 4 and payload["moe"] is False
    assert all(r["ep"] == 1 for r in payload["topologies"])
    ref = evaluate(Scenario(model="qwen3-0.6b", serving=SHORT, layout=Layout(1, 4, 1, 1, 1)))
    hit = next(r for r in payload["topologies"] if r["tp"] == 4 and r["pp"] == 1 and r["ep"] == 1)
    assert hit["tpot_ms"] == ref.tpot * 1e3
    assert hit["throughput_tok_s"] == ref.throughput
    assert hit["feasible"] is True
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"n_chips": 0}',
        b'{"n_chips": true}',
        b'{"n_chips": 1.5}',
        b'{"n_chips": -3}',
        b'{"max_chips": 0}',
        b'{"chip_counts": "1,2"}',
        b'{"chip_counts": [true]}',
        b'{"chip_counts": [0]}',
        b'{"chip_counts": [1.5]}',
        b'{"bw_scales": []}',
        b'{"bw_scales": [0]}',
        b'{"bw_scales": [-1]}',
        b'{"bw_scales": [NaN]}',
        b'{"topology": {"tp": 1}}',
        b'{"topology": [1, 2]}',
        b'{"topology": {"tp": "2", "pp": 1, "ep": 1}}',
        b'{"n_chips": 4, "topology": {"tp": 3, "pp": 1, "ep": 1}}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"phase": "prefill", "batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "qwen3-0.6b", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_parallel", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-parallel", "--model", "qwen3-0.6b",
         "--ctx", "128", "--prompt", "128", "--batch", "1", "--n-chips", "4", "--max-chips", "4",
         "--chip-counts", "4", "--bw-scales", "1,2", "--topology", "4,1,1", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-0.6b"
    assert got["summary"]["bw_topology"] == {"tp": 4, "pp": 1, "ep": 1}
    assert [p["scale"] for p in got["bw_sweep"]] == [1.0, 2.0]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-parallel", "--model", "qwen3-0.6b",
         "--ctx", "128", "--prompt", "128", "--batch", "1", "--n-chips", "2", "--max-chips", "2",
         "--chip-counts", "2", "--bw-scales", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-0.6b" in human.stdout and "建议" in human.stdout and "tok/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-parallel", "--model", "not-a-model",
         "--n-chips", "1", "--max-chips", "1", "--chip-counts", "1", "--bw-scales", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_parallel", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["model_id"] == "qwen3-0.6b" and live["topologies"][0]["tpot_ms"] == payload["topologies"][0]["tpot_ms"]
    assert live["summary"]["min_chips_no_oom"] == payload["summary"]["min_chips_no_oom"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
