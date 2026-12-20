"""0.567: MoE EP / All-to-All insight is real evaluate() of replaced layouts.

Every reported TTFT, TPOT, token rate, All-to-All time, TP comm time, HBM
byte count and fits flag matches a direct evaluate() after replacing layout,
serving.batch, link.GBps or serving.moe_skew. Higher link bandwidth never
raises comm time. Expert HBM per chip drops as EP grows. Batch sweep raises
tokens per expert. Dense models and bad API bodies are HTTP 400.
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
from accel_dse.core.moe_insight import (DEFAULT_BATCHES, DEFAULT_BW_SCALES, DEFAULT_MODEL,
                                        DEFAULT_N_CHIPS, DEFAULT_SKEWS, compute_moe_insight)
from accel_dse.core.parallel import Layout
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
TP_EP = ((8, 1), (4, 2), (2, 4), (1, 8))
BATCH_GRID = (1, 4, 16)
BW_GRID = (0.5, 1.0, 2.0)
SKEW_GRID = (1.0, 2.0, 4.0)


def _scn(mid: str = DEFAULT_MODEL, batch: int = 8, ctx: int = 128, prompt: int = 128,
         out_len: int = 32) -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="decode", batch=batch, ctx=ctx,
                                               prompt=prompt, out_len=out_len))


def _layout(tp: int, ep: int) -> Layout:
    return Layout(pp=1, tp=tp, dp=ep, ep=ep, etp=tp)


def _eval_pair(scn: Scenario, tp: int, ep: int, batch: int | None = None,
               link_GBps: float | None = None, skew: float | None = None):
    sv = scn.serving
    b = sv.batch if batch is None else batch
    sk = sv.moe_skew if skew is None else skew
    lay = _layout(tp, ep)
    base = replace(scn, layout=lay, serving=replace(sv, batch=b, moe_skew=sk))
    if link_GBps is not None:
        base = replace(base, link=replace(base.link, GBps=link_GBps))
    dec = evaluate(replace(base, serving=replace(base.serving, phase="decode")))
    pre = evaluate(replace(base, serving=replace(base.serving, phase="prefill")))
    return dec, pre


def _insight(scn: Scenario | None = None, **kw):
    args = {"n_chips": 8, "batches": list(BATCH_GRID), "bw_scales": list(BW_GRID),
            "skews": list(SKEW_GRID)}
    args.update(kw)
    return compute_moe_insight(_scn() if scn is None else scn, **args)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.574.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert DEFAULT_MODEL == "qwen3-30b-a3b"
    assert DEFAULT_N_CHIPS == 8
    assert DEFAULT_BATCHES == (1, 4, 16, 32, 64, 128, 256)
    assert DEFAULT_BW_SCALES == (0.25, 0.5, 1.0, 2.0, 4.0)
    assert DEFAULT_SKEWS == (1.0, 1.25, 1.5, 2.0, 4.0)
    assert "/api/insight_moe" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_moe" in slow
    assert "/api/insight_context" in slow and "/api/insight_power_tco" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_monotonicity_and_sweeps():
    scn = _scn()
    out = _insight(scn)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == DEFAULT_MODEL
    assert out["batch"] == 8 and out["prompt"] == 128 and out["output_len"] == 32
    assert out["n_chips"] == 8 and out["moe"] is True
    assert [(p["tp"], p["ep"]) for p in out["tp_ep_grid"]] == list(TP_EP)
    sweep = out["ep_tp_sweep"]
    assert [(r["tp"], r["ep"]) for r in sweep] == list(TP_EP)
    for row in sweep:
        dec, pre = _eval_pair(scn, row["tp"], row["ep"])
        assert row["tpot_ms"] == dec.tpot * 1e3
        assert row["ttft_ms"] == pre.ttft * 1e3
        assert row["decode_tok_s"] == dec.throughput
        assert row["prefill_tok_s"] == pre.throughput
        assert row["tok_s_per_chip"] == dec.per_card
        assert row["fits_hbm"] is (dec.fits and pre.fits)
        assert row["decode_bound"] == dec.bound
        assert row["prefill_bound"] == pre.bound
        assert row["weight_bytes"] == min(dec.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem.stored_w
        assert row["kv_bytes"] == min(dec.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem.kv_total
        assert row["moe_skew"] == dec.moe_skew
        if row["ep"] == 1:
            assert row["a2a_ms"] == 0.0
        else:
            assert row["a2a_ms"] > 0.0
        assert abs((row["a2a_ms"] + row["tp_comm_ms"] + row["other_comm_ms"]) - row["comm_ms"]) < 1e-9
    best = out["best_throughput"]
    assert best is not None
    assert best["decode_tok_s"] == max(r["decode_tok_s"] for r in sweep if r["feasible"])
    tok = []
    local = []
    ai = []
    pin_tp, pin_ep = best["tp"], best["ep"]
    for row in out["batch_sweep"]:
        dec, pre = _eval_pair(scn, pin_tp, pin_ep, batch=row["batch"])
        assert row["tpot_ms"] == dec.tpot * 1e3
        assert row["ttft_ms"] == pre.ttft * 1e3
        assert row["decode_tok_s"] == dec.throughput
        tok.append(row["tokens_per_expert"])
        local.append(row["local_tokens_per_expert"])
        ai.append(row["arithmetic_intensity"])
    assert all(tok[i] < tok[i + 1] for i in range(len(tok) - 1)), tok
    assert all(local[i] < local[i + 1] for i in range(len(local) - 1)), local
    assert all(ai[i] < ai[i + 1] for i in range(len(ai) - 1)), ai
    comm = []
    a2a = []
    bw_tp = out["bw_sensitivity"][0]["tp"]
    bw_ep = out["bw_sensitivity"][0]["ep"]
    assert bw_ep > 1
    for row in out["bw_sensitivity"]:
        dec, pre = _eval_pair(scn, bw_tp, bw_ep, link_GBps=scn.link.GBps * row["scale"])
        assert row["tpot_ms"] == dec.tpot * 1e3
        assert row["ttft_ms"] == pre.ttft * 1e3
        comm.append(row["comm_ms"])
        a2a.append(row["a2a_ms"])
    assert all(comm[i] >= comm[i + 1] for i in range(len(comm) - 1)), comm
    assert all(a2a[i] >= a2a[i + 1] for i in range(len(a2a) - 1)), a2a
    imb_a2a = []
    imb_local = []
    imb_tp = out["imbalance_sensitivity"][0]["tp"]
    imb_ep = out["imbalance_sensitivity"][0]["ep"]
    assert imb_ep > 1
    for row in out["imbalance_sensitivity"]:
        dec, _pre = _eval_pair(scn, imb_tp, imb_ep, skew=row["skew"])
        assert row["tpot_ms"] == dec.tpot * 1e3
        assert row["moe_skew"] == dec.moe_skew
        imb_a2a.append(row["a2a_ms"])
        imb_local.append(row["local_tokens_per_expert"])
    assert all(imb_a2a[i] <= imb_a2a[i + 1] for i in range(len(imb_a2a) - 1)), imb_a2a
    assert all(imb_local[i] <= imb_local[i + 1] for i in range(len(imb_local) - 1)), imb_local
    expert = [r["expert_weight_gib"] for r in out["ep_hbm_sweep"]]
    assert all(expert[i] > expert[i + 1] for i in range(len(expert) - 1)), expert
    assert out["min_hbm_fitting_ep"] == 1
    assert out["pure_tp"]["ep"] == 1
    assert out["ep_vs_tp_crossover"]["speedup_vs_pure_tp"] is not None
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert out["summary_zh"] == s["summary_zh"]
    assert out["recommendations"]
    assert "EP" in s["summary_zh"] or "专家" in s["summary_zh"]


def test_aliases_and_rejection():
    scn = _scn()
    alias = compute_moe_insight(scn, n_chips=8, batch_sizes=[1, 4], batch_size=8,
                                prompt_len=128, gen_len=32, output_len=32,
                                bw_scales=[1.0], skews=[1.0])
    assert alias["batch"] == 8
    assert 1 in alias["batches"] and 4 in alias["batches"] and 8 in alias["batches"]
    grid = compute_moe_insight(scn, n_chips=8, tp_ep_grid=[[8, 1], [4, 2]],
                               batches=[8], bw_scales=[1.0], skews=[1.0])
    assert [(p["tp"], p["ep"]) for p in grid["tp_ep_grid"]] == [(8, 1), (4, 2)]
    bad = (
        {"n_chips": 0}, {"n_chips": -1}, {"max_chips": 0},
        {"batches": []}, {"batches": [0]}, {"batches": [-1]},
        {"batch_sizes": [0]}, {"bw_scales": []}, {"bw_scales": [0]},
        {"bw_scales": [-1]}, {"skews": []}, {"skews": [0.5]}, {"skews": [0]},
        {"batch_size": 0}, {"prompt_len": 0}, {"gen_len": 0}, {"output_len": -1},
        {"batches": [1], "batch_sizes": [4]}, {"gen_len": 32, "output_len": 16},
        {"tp_ep_grid": []}, {"tp_ep_grid": [[8, 2]]}, {"tp_ep_grid": [[0, 8]]},
        {"tp_ep_grid": [[8]]}, {"n_chips": 8, "max_chips": 4},
        {"batches": [True]},
    )
    for kw in bad:
        try:
            compute_moe_insight(scn, **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        compute_moe_insight(_scn("qwen3-8b"), n_chips=8, batches=[8], bw_scales=[1.0], skews=[1.0])
    except ValueError as exc:
        assert "MoE" in str(exc)
    else:
        raise AssertionError("a dense model must be rejected")
    try:
        compute_moe_insight(_scn("wan2.1-1.3b"), n_chips=8, batches=[8], bw_scales=[1.0], skews=[1.0])
    except ValueError as exc:
        assert "autoregressive" in str(exc)
    else:
        raise AssertionError("a non-LLM must be rejected")
    try:
        compute_moe_insight(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        compute_moe_insight(_scn("not-a-model"), n_chips=8, batches=[8], bw_scales=[1.0], skews=[1.0])
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-30b-a3b",
                         "serving": {"batch": 8, "ctx": 128, "prompt": 128, "out_len": 32}},
            "n_chips": 8, "batches": [1, 4, 16], "bw_scales": [0.5, 1.0, 2.0],
            "skews": [1.0, 2.0]}
    status, raw = serve.respond("POST", "/api/insight_moe", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-30b-a3b" and payload["hash"]
    ref = compute_moe_insight(_scn(), n_chips=8, batches=[1, 4, 16],
                              bw_scales=[0.5, 1.0, 2.0], skews=[1.0, 2.0])
    assert payload["baseline"]["tpot_ms"] == ref["baseline"]["tpot_ms"]
    assert payload["best_throughput"]["decode_tok_s"] == ref["best_throughput"]["decode_tok_s"]
    omitted = serve.respond("POST", "/api/insight_moe",
                            json.dumps({"n_chips": 8, "batches": [8], "bw_scales": [1.0],
                                        "skews": [1.0], "batch_size": 8, "prompt_len": 128,
                                        "gen_len": 32}).encode())
    assert omitted[0] == 200, omitted[1]
    assert json.loads(omitted[1])["model_id"] == DEFAULT_MODEL
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"n_chips": 0}',
        b'{"batches": []}',
        b'{"batches": [0]}',
        b'{"bw_scales": [0]}',
        b'{"skews": [0.5]}',
        b'{"batch_size": 0}',
        b'{"prompt_len": 0}',
        b'{"gen_len": 0}',
        b'{"tp_ep_grid": []}',
        b'{"tp_ep_grid": [[8, 2]]}',
        b'{"scenario": {"model": "qwen3-8b", "serving": {"batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"phase": "prefill", "batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "qwen3-30b-a3b", "serving": {"batch": -1}}}',
        b'{"scenario": {"model": "qwen3-30b-a3b", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
        b'{"batches": [true]}',
        b'{"chip_preset": "not-a-chip"}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_moe", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-moe", "--model", "qwen3-30b-a3b",
         "--ctx", "128", "--prompt", "128", "--out-len", "32", "--batch", "8",
         "--n-chips", "8", "--batches", "1,4,16", "--bw-scales", "0.5,1,2",
         "--skews", "1,2", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-30b-a3b"
    assert got["baseline"]["tpot_ms"] == payload["baseline"]["tpot_ms"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-moe", "--model", "qwen3-30b-a3b",
         "--ctx", "128", "--prompt", "128", "--out-len", "32", "--batch", "8",
         "--n-chips", "8", "--batches", "1,4", "--bw-scales", "1,2", "--skews", "1,2"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-30b-a3b" in human.stdout and "建议" in human.stdout and "tok/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-moe", "--model", "not-a-model",
         "--n-chips", "8"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    dense = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-moe", "--model", "qwen3-8b",
         "--n-chips", "8"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert dense.returncode == 2 and "error:" in dense.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-moe", "--model", "qwen3-30b-a3b",
         "--batches", "0"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_moe", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_moe", data=b'{"batches": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_req, timeout=30)
            raise AssertionError("bad live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        dense_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_moe",
            data=b'{"scenario": {"model": "qwen3-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(dense_req, timeout=30)
            raise AssertionError("dense live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["model_id"] == "qwen3-30b-a3b"
    assert live["baseline"]["tpot_ms"] == payload["baseline"]["tpot_ms"]
    assert live["min_hbm_fitting_ep"] == payload["min_hbm_fitting_ep"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
