"""0.575: cross-accelerator fleet benchmark and Pareto frontier is real evaluate().

Every reported TTFT, TPOT, token rate, HBM byte count and fits flag matches a
direct evaluate() after replacing chip / mem_id / link / mapping / layout.tp.
Auto TP is the minimum HBM-fitting power of two. Pareto fronts have no
dominated points. Unknown models, unknown chips and non-positive parameters
are HTTP 400.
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
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.chip_insight import (DEFAULT_FLEET, DEFAULT_MODEL, FLEET_CHIPS,
                                         TP_DEGREES, compute_chip_insight)
from accel_dse.core.evaluate import evaluate
from accel_dse.core.parallel import Layout
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
FLEET = ("H100-SXM", "A100-SXM-40GB", "100T")
PROMPT = 128
GEN = 8
BATCH = 1


def _scn(mid: str = "qwen3-32b") -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="decode", batch=BATCH, ctx=PROMPT,
                                               prompt=PROMPT, out_len=GEN))


def _layout(tp: int, mid: str) -> Layout:
    if get_model(mid).is_moe:
        return Layout(pp=1, tp=tp, dp=1, ep=tp, etp=1)
    return Layout(pp=1, tp=tp, dp=1)


def _eval(scn: Scenario, chip: str, phase: str, tp: int):
    entry = FLEET_CHIPS[chip]
    kw = {"chip": entry.chip, "layout": _layout(tp, scn.model)}
    if entry.mem_id is not None:
        kw["mem_id"] = entry.mem_id
    if entry.link is not None:
        kw["link"] = entry.link
    if entry.mapping is not None:
        kw["mapping"] = entry.mapping
    sv = replace(scn.serving, phase=phase, batch=BATCH, ctx=PROMPT, prompt=PROMPT, out_len=GEN)
    return evaluate(replace(scn.colocated(), serving=sv, **kw))


def _insight(scn: Scenario | None = None, **kw):
    args = {"chips": list(FLEET), "prompt_len": PROMPT, "gen_len": GEN, "batch": BATCH}
    args.update(kw)
    return compute_chip_insight(_scn() if scn is None else scn, **args)


def _dominated_thr(front: list[str], rows: list[dict]) -> list[str]:
    by = {r["chip"]: r for r in rows}
    bad = []
    for cid in front:
        a = by[cid]
        for b in rows:
            if b["chip"] == cid or not b.get("fits_hbm"):
                continue
            if (b["tpot_ms"] <= a["tpot_ms"] + 1e-15
                    and b["tok_per_s_per_chip"] >= a["tok_per_s_per_chip"] - 1e-15
                    and (b["tpot_ms"] < a["tpot_ms"] - 1e-15
                         or b["tok_per_s_per_chip"] > a["tok_per_s_per_chip"] + 1e-15)):
                bad.append(cid)
                break
    return bad


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.579.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert DEFAULT_MODEL == "qwen3-32b"
    assert "H100-SXM" in DEFAULT_FLEET and "MI300X" in DEFAULT_FLEET
    assert "B200" in DEFAULT_FLEET and "Rubin" in DEFAULT_FLEET
    assert TP_DEGREES == (1, 2, 4, 8, 16, 32, 64)
    assert "/api/insight_chip" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_chip" in slow
    assert "/api/insight_gen" in slow and "/api/insight_omni" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_auto_tp_pareto_and_sla():
    scn = _scn()
    out = _insight(scn)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == "qwen3-32b"
    assert out["batch"] == BATCH and out["prompt_len"] == PROMPT and out["gen_len"] == GEN
    assert [r["chip"] for r in out["results"]] == list(FLEET)
    for row in out["results"]:
        tp = row["tp_used"]
        rd = _eval(scn, row["chip"], "decode", tp)
        rp = _eval(scn, row["chip"], "prefill", tp)
        assert row["tpot_ms"] == rd.tpot * 1e3
        assert row["ttft_s"] == rp.ttft
        assert row["tok_per_s_total"] == rd.throughput
        assert row["tok_per_s_per_chip"] == rd.per_card
        assert row["fits_hbm"] is (rd.fits and rp.fits)
        mem_d = min(rd.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem
        mem_p = min(rp.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem
        tight = mem_p if (mem_p.dram_cap - mem_p.dram_need) < (mem_d.dram_cap - mem_d.dram_need) else mem_d
        assert row["hbm_used_gib"] == tight.dram_need / (1024.0 ** 3)
        assert row["hbm_cap_gib"] == tight.dram_cap / (1024.0 ** 3)
        if row["fits_hbm"]:
            assert row["dominant_bottleneck"] in ("compute", "HBM-BW", "comm")
        else:
            assert row["dominant_bottleneck"] == "OOM"
        if row["tdp_w"] is None:
            assert row["cost_per_m_tok_usd"] is None
        if out["tp"] == "auto" and row["fits_hbm"]:
            assert tp in TP_DEGREES
            for smaller in TP_DEGREES:
                if smaller >= tp:
                    break
                rd_s = _eval(scn, row["chip"], "decode", smaller)
                rp_s = _eval(scn, row["chip"], "prefill", smaller)
                assert not (rd_s.fits and rp_s.fits), (row["chip"], smaller, tp)
    a100 = next(r for r in out["results"] if r["chip"] == "A100-SXM-40GB")
    assert a100["tp_used"] == 2 and a100["fits_hbm"] is True
    h100 = next(r for r in out["results"] if r["chip"] == "H100-SXM")
    assert h100["tp_used"] == 1 and h100["fits_hbm"] is True
    front = out["pareto_latency_vs_throughput"]
    assert front
    assert _dominated_thr(front, out["results"]) == []
    cost_front = out["pareto_latency_vs_cost"]
    assert cost_front
    assert out["fastest_tpot_chip"] in {r["chip"] for r in out["results"] if r["fits_hbm"]}
    assert out["highest_throughput_per_chip"]
    assert out["most_energy_efficient_chip"]
    assert out["reference_chip"]["chip"]
    assert out["reference_chip"]["comparisons"]
    sla_ms = (h100["tpot_ms"] + a100["tpot_ms"]) / 2.0
    sla = _insight(scn, tpot_sla_ms=sla_ms, ttft_sla_s=1.0)
    by = {r["chip"]: r for r in sla["results"]}
    assert by["H100-SXM"]["meets_sla"] is True
    assert by["A100-SXM-40GB"]["meets_sla"] is False
    assert sla["best_sla_chip"] == "H100-SXM"
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert out["summary_zh"] == s["summary_zh"]
    assert out["recommendations"]
    assert "芯片" in s["summary_zh"] or "HBM" in s["summary_zh"] or "TPOT" in s["summary_zh"]


def test_aliases_and_rejection():
    scn = _scn()
    alias = compute_chip_insight(scn, chips=list(FLEET), batch_size=1, output_len=GEN,
                                 prompt_len=PROMPT, max_tpot_ms=1000.0, max_ttft_ms=1000.0)
    assert alias["batch"] == 1 and alias["gen_len"] == GEN
    assert alias["tpot_sla_ms"] == 1000.0
    bad = (
        {"chips": []}, {"chips": ["not-a-chip"]}, {"chips": [1]},
        {"fleet": "nope"}, {"chips": list(FLEET), "fleet": "all"},
        {"tp": 0}, {"tp": -1}, {"tp": "wide"},
        {"batch": 0}, {"batch_size": -1}, {"prompt_len": 0}, {"gen_len": 0},
        {"output_len": -1}, {"ttft_sla_s": 0}, {"tpot_sla_ms": -1},
        {"max_ttft_ms": 0}, {"dtype": "fp4"}, {"reference_chip": "not-a-chip"},
        {"batch": 1, "batch_size": 2},
    )
    for kw in bad:
        try:
            compute_chip_insight(scn, **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        compute_chip_insight(_scn("wan2.1-1.3b"), chips=["H100-SXM"])
    except ValueError as exc:
        assert "autoregressive" in str(exc) or "LLM" in str(exc)
    else:
        raise AssertionError("a gen model must be rejected")
    try:
        compute_chip_insight(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        compute_chip_insight(_scn("not-a-model"), chips=["H100-SXM"])
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-32b",
                         "serving": {"batch": 1, "ctx": 128, "prompt": 128, "out_len": 8}},
            "chips": list(FLEET), "prompt_len": 128, "gen_len": 8, "batch": 1}
    status, raw = serve.respond("POST", "/api/insight_chip", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-32b" and payload["hash"]
    ref = compute_chip_insight(_scn(), chips=list(FLEET), prompt_len=128, gen_len=8, batch=1)
    assert payload["results"][0]["tpot_ms"] == ref["results"][0]["tpot_ms"]
    omitted = serve.respond("POST", "/api/insight_chip",
                            json.dumps({"chips": ["H100-SXM"], "prompt_len": 64,
                                        "gen_len": 4, "batch": 1}).encode())
    assert omitted[0] == 200, omitted[1]
    omitted_payload = json.loads(omitted[1])
    assert omitted_payload["model_id"] == DEFAULT_MODEL
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}, "chips": ["H100-SXM"]}',
        b'{"nope": 1}',
        b'{"chips": []}',
        b'{"chips": ["not-a-chip"]}',
        b'{"prompt_len": 0, "chips": ["H100-SXM"]}',
        b'{"gen_len": -1, "chips": ["H100-SXM"]}',
        b'{"batch": 0, "chips": ["H100-SXM"]}',
        b'{"tp": 0, "chips": ["H100-SXM"]}',
        b'{"ttft_sla_s": 0, "chips": ["H100-SXM"]}',
        b'{"tpot_sla_ms": -1, "chips": ["H100-SXM"]}',
        b'{"scenario": {"model": "wan2.1-1.3b"}, "chips": ["H100-SXM"]}',
        b'{"scenario": {"model": "qwen3-32b", "serving": {"batch": -1}}, "chips": ["H100-SXM"]}',
        b'{"scenario": NaN}',
        b'{"chips": [true]}',
        b'{"chip_preset": "not-a-chip"}',
        b'{"fleet": "nope"}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_chip", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-chip", "--model", "qwen3-32b",
         "--batch", "1", "--prompt-len", "128", "--gen-len", "8",
         "--chips", "H100-SXM,A100-SXM-40GB,100T", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-32b"
    assert got["results"][0]["tpot_ms"] == payload["results"][0]["tpot_ms"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-chip", "--model", "qwen3-32b",
         "--batch", "1", "--prompt-len", "128", "--gen-len", "8",
         "--chips", "H100-SXM,100T"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-32b" in human.stdout and "建议" in human.stdout and "tok/s/chip" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-chip", "--model", "not-a-model",
         "--chips", "H100-SXM"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    gen = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-chip", "--model", "wan2.1-1.3b",
         "--chips", "H100-SXM"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert gen.returncode == 2 and "error:" in gen.stderr
    unknown = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-chip", "--model", "qwen3-32b",
         "--chips", "not-a-chip"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert unknown.returncode == 2 and "error:" in unknown.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-chip", "--model", "qwen3-32b",
         "--chips", "H100-SXM", "--prompt-len", "0"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_chip", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_chip",
            data=b'{"chips": ["not-a-chip"]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_req, timeout=30)
            raise AssertionError("bad live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        gen_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_chip",
            data=b'{"scenario": {"model": "wan2.1-1.3b"}, "chips": ["H100-SXM"]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(gen_req, timeout=30)
            raise AssertionError("gen live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        default_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_chip",
            data=json.dumps({"chips": ["H100-SXM"], "prompt_len": 64,
                             "gen_len": 4, "batch": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(default_req, timeout=180) as resp:
            live_default = json.loads(resp.read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["model_id"] == "qwen3-32b"
    assert live["results"][0]["tpot_ms"] == payload["results"][0]["tpot_ms"]
    assert live_default["model_id"] == DEFAULT_MODEL


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

