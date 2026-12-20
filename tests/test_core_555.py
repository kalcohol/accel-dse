"""0.555: SRAM capacity / port insight is real evaluate() of mutated chips.

Every reported TTFT, TPOT, token rate, HBM byte count, residency and bound
matches a direct evaluate() after replacing chip.sram_mib or
chip.sram_port_Bpc. Larger SRAM does not raise decode HBM traffic. Bad API
bodies are HTTP 400.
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
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core.sram_insight import (DEFAULT_BATCHES, DEFAULT_BW_SCALES, DEFAULT_MODEL,
                                         DEFAULT_SEQ_LENS, DEFAULT_SRAM_SCALES,
                                         compute_sram_insight)
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
SRAM_GRID = (16.0, 64.0, 256.0, 16384.0)
BW_GRID = (0.1, 1.0)
BATCH_GRID = (1, 8)
SEQ_GRID = (128, 2048)


def _scn(mid: str = DEFAULT_MODEL, batch: int = 1, ctx: int = 128, prompt: int = 128,
         out_len: int = 32) -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="decode", batch=batch, ctx=ctx,
                                               prompt=prompt, out_len=out_len))


def _eval_pair(scn: Scenario, sram_mib: float, port_scale: float = 1.0,
               batch: int | None = None, seq: int | None = None):
    chip = scn.chip
    bpc = chip.port_Bpc * float(port_scale)
    chip = replace(chip, sram_mib=float(sram_mib), sram_port_Bpc=bpc,
                   sram_port_Bpc_per_engine=None)
    sv = scn.serving
    b = sv.batch if batch is None else batch
    ctx = sv.ctx if seq is None else seq
    prompt = sv.prompt if seq is None else seq
    base = replace(scn, chip=chip, serving=replace(sv, batch=b, ctx=ctx, prompt=prompt))
    dec = evaluate(replace(base, serving=replace(base.serving, phase="decode")))
    pre = evaluate(replace(base, serving=replace(base.serving, phase="prefill")))
    return dec, pre


def _insight(scn: Scenario | None = None, **kw):
    args = {"sram_mib_list": list(SRAM_GRID), "bw_scales": list(BW_GRID),
            "batches": list(BATCH_GRID), "seq_lens": list(SEQ_GRID)}
    args.update(kw)
    return compute_sram_insight(_scn() if scn is None else scn, **args)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.564.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 37
    assert DEFAULT_MODEL == "qwen3-8b"
    assert DEFAULT_SRAM_SCALES == (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    assert DEFAULT_BW_SCALES == (0.25, 0.5, 1.0, 2.0, 4.0)
    assert DEFAULT_BATCHES == (1, 4, 8, 16, 32)
    assert DEFAULT_SEQ_LENS == (512, 2048, 8192)
    assert "/api/insight_sram" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_sram" in slow
    assert "/api/insight_pd" in slow and "/api/insight_spec" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_monotonicity_knee_bw_and_crossover():
    scn = _scn()
    out = _insight(scn)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == DEFAULT_MODEL
    assert out["batch"] == 1 and out["prompt"] == 128 and out["output_len"] == 32
    base_dec, base_pre = _eval_pair(scn, scn.chip.sram_mib, 1.0)
    base_st = base_dec.stages[base_dec.heaviest_stage]
    assert out["baseline"]["tpot_ms"] == base_dec.tpot * 1e3
    assert out["baseline"]["ttft_ms"] == base_pre.ttft * 1e3
    assert out["baseline"]["decode_tok_s"] == base_dec.throughput
    assert out["baseline"]["prefill_tok_s"] == base_pre.throughput
    assert out["baseline"]["hbm_bytes"] == base_st.time.dram_bytes
    assert out["baseline"]["residency"] == base_st.mem.residency
    assert out["baseline"]["decode_bound"] == base_dec.bound
    assert out["baseline"]["prefill_bound"] == base_pre.bound
    sweep = out["sram_sweep"]
    assert [r["sram_mib"] for r in sweep] == sorted(r["sram_mib"] for r in sweep)
    hbm = []
    tpot = []
    tok = []
    for row in sweep:
        dec, pre = _eval_pair(scn, row["sram_mib"], 1.0)
        st = dec.stages[dec.heaviest_stage]
        pst = pre.stages[pre.heaviest_stage]
        assert row["tpot_ms"] == dec.tpot * 1e3
        assert row["ttft_ms"] == pre.ttft * 1e3
        assert row["decode_tok_s"] == dec.throughput
        assert row["prefill_tok_s"] == pre.throughput
        assert row["hbm_bytes"] == st.time.dram_bytes
        assert row["prefill_hbm_bytes"] == pst.time.dram_bytes
        assert row["residency"] == st.mem.residency
        assert row["decode_bound"] == dec.bound
        assert row["prefill_bound"] == pre.bound
        assert row["t_dram_ms"] == st.time.t_dram * 1e3
        assert row["t_feed_ms"] == st.time.t_feed * 1e3
        assert row["t_mac_ms"] == st.time.t_mac * 1e3
        assert row["sram_port_bytes"] == st.sram_bytes
        hbm.append(row["hbm_bytes"])
        tpot.append(row["tpot_ms"])
        tok.append(row["decode_tok_s"])
    assert all(hbm[i] >= hbm[i + 1] - 1e-6 for i in range(len(hbm) - 1)), hbm
    assert all(tpot[i] >= tpot[i + 1] - 1e-9 for i in range(len(tpot) - 1)), tpot
    assert all(tok[i] <= tok[i + 1] + 1e-9 for i in range(len(tok) - 1)), tok
    assert sweep[-1]["hbm_bytes"] < sweep[0]["hbm_bytes"]
    assert sweep[-1]["speedup"] > 1.0
    assert out["knee"]["saturated"] is True
    assert out["knee"]["knee_sram_mib"] == 16384.0
    assert out["summary"]["max_speedup"] == sweep[-1]["speedup"]
    assert out["summary"]["max_hbm_reduction_pct"] == sweep[-1]["hbm_reduction_pct"]
    assert out["baseline"]["decode_limiter"] == "hbm_bandwidth"
    hi_bw = [r for r in out["bw_sweep"] if r["sram_mib"] == 16384.0]
    lo_port = next(r for r in hi_bw if r["port_scale"] == 0.1)
    hi_port = next(r for r in hi_bw if r["port_scale"] == 1.0)
    for row in out["bw_sweep"]:
        dec, pre = _eval_pair(scn, row["sram_mib"], row["port_scale"])
        st = dec.stages[dec.heaviest_stage]
        assert row["tpot_ms"] == dec.tpot * 1e3
        assert row["ttft_ms"] == pre.ttft * 1e3
        assert row["decode_tok_s"] == dec.throughput
        assert row["hbm_bytes"] == st.time.dram_bytes
        assert row["decode_bound"] == dec.bound
        assert row["t_feed_ms"] == st.time.t_feed * 1e3
        assert row["sram_port_Bpc"] == dec.scenario.chip.port_Bpc
    assert lo_port["tpot_ms"] > hi_port["tpot_ms"]
    assert lo_port["decode_bound"] == "FEED"
    assert hi_port["decode_bound"] == "MAC"
    assert out["summary"]["active_limiter"] == "sram_capacity_then_compute"
    curve = out["workload_crossover"]["curve"]
    assert {(r["batch"], r["seq_len"]) for r in curve} == {
        (b, s) for b in BATCH_GRID for s in SEQ_GRID}
    for row in curve:
        lo, _ = _eval_pair(scn, scn.chip.sram_mib, 1.0, row["batch"], row["seq_len"])
        hi, _ = _eval_pair(scn, 16384.0, 1.0, row["batch"], row["seq_len"])
        assert row["baseline_tok_s"] == lo.throughput
        assert row["scaled_tok_s"] == hi.throughput
        assert row["baseline_tpot_ms"] == lo.tpot * 1e3
        assert row["scaled_tpot_ms"] == hi.tpot * 1e3
        assert row["baseline_hbm_bytes"] == lo.stages[lo.heaviest_stage].time.dram_bytes
        assert row["scaled_hbm_bytes"] == hi.stages[hi.heaviest_stage].time.dram_bytes
        assert row["speedup"] == hi.throughput / lo.throughput
        assert row["sram_helps"] is True
    long_kv = _insight(scn, batches=[32], seq_lens=[8192],
                       sram_mib_list=[64.0, 16384.0], bw_scales=[1.0])
    stay = next(r for r in long_kv["workload_crossover"]["curve"]
                if r["batch"] == 32 and r["seq_len"] == 8192)
    hi, _ = _eval_pair(scn, 16384.0, 1.0, 32, 8192)
    assert stay["scaled_bound"] == hi.bound
    assert stay["scaled_tok_s"] == hi.throughput
    assert stay["stays_hbm_bound"] is True
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert s["knee_sram_mib"] == 16384.0
    assert out["recommendations"]
    assert "SRAM" in s["summary_zh"]


def test_aliases_and_rejection():
    scn = _scn()
    alias = compute_sram_insight(scn, sram_mb_list=[64, 256], sram_bw_scales=[1.0],
                                 batch_sizes=[1], prompt_lens=[128],
                                 batch_size=1, prompt_len=128, seq_len=128,
                                 gen_len=32, output_len=32)
    assert alias["baseline_sram_mib"] == 64.0
    assert 64.0 in alias["sram_mib_list"] and 256.0 in alias["sram_mib_list"]
    scales = compute_sram_insight(scn, sram_scales=[1.0, 2.0], bw_scales=[1.0],
                                  batches=[1], seq_lens=[128])
    assert scales["sram_mib_list"] == [64.0, 128.0]
    bad = (
        {"sram_mib_list": []}, {"sram_mib_list": [0]}, {"sram_mib_list": [-1]},
        {"sram_mb_list": [0]}, {"sram_scales": []}, {"sram_scales": [0]},
        {"sram_scales": [-0.5]}, {"bw_scales": []}, {"bw_scales": [0]},
        {"bw_scales": [-1]}, {"sram_bw_scales": [0]},
        {"batches": []}, {"batches": [0]}, {"batches": [-1]},
        {"batch_sizes": [0]}, {"seq_lens": []}, {"seq_lens": [0]},
        {"prompt_lens": [0]}, {"ctx_points": [-1]},
        {"batch_size": 0}, {"batch_size": -1}, {"prompt_len": 0},
        {"seq_len": 0}, {"gen_len": 0}, {"output_len": -1},
        {"sram_mib_list": [64], "sram_scales": [1.0]},
        {"sram_mib_list": [64], "sram_mb_list": [128]},
        {"bw_scales": [1.0], "sram_bw_scales": [2.0]},
        {"batches": [1], "batch_sizes": [2]},
        {"seq_lens": [128], "prompt_lens": [256]},
        {"seq_len": 128, "prompt_len": 128, "gen_len": 32, "output_len": 16},
        {"sram_mib_list": [True]}, {"bw_scales": [True]},
        {"batches": [True]},
    )
    base_kw = {"sram_mib_list": [64.0], "bw_scales": [1.0], "batches": [1], "seq_lens": [128]}
    for kw in bad:
        merged = {**base_kw, **kw}
        try:
            compute_sram_insight(scn, **merged)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        compute_sram_insight(_scn("wan2.1-1.3b"), sram_mib_list=[64.0], bw_scales=[1.0],
                             batches=[1], seq_lens=[128])
    except ValueError as exc:
        assert "autoregressive" in str(exc)
    else:
        raise AssertionError("a non-LLM must be rejected")
    try:
        compute_sram_insight(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        compute_sram_insight(_scn("not-a-model"), sram_mib_list=[64.0], bw_scales=[1.0],
                             batches=[1], seq_lens=[128])
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-8b",
                         "serving": {"batch": 1, "ctx": 128, "prompt": 128, "out_len": 32}},
            "sram_mib_list": [16, 64, 256, 16384], "bw_scales": [0.1, 1.0],
            "batches": [1, 8], "seq_lens": [128, 2048]}
    status, raw = serve.respond("POST", "/api/insight_sram", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-8b" and payload["hash"]
    ref = _insight(_scn())
    assert payload["baseline"]["tpot_ms"] == ref["baseline"]["tpot_ms"]
    assert payload["baseline"]["hbm_bytes"] == ref["baseline"]["hbm_bytes"]
    assert payload["knee"]["knee_sram_mib"] == ref["knee"]["knee_sram_mib"]
    omitted = serve.respond("POST", "/api/insight_sram",
                            json.dumps({"sram_mib_list": [64], "bw_scales": [1.0],
                                        "batches": [1], "seq_lens": [128],
                                        "batch_size": 1, "prompt_len": 128,
                                        "seq_len": 128, "gen_len": 32}).encode())
    assert omitted[0] == 200, omitted[1]
    assert json.loads(omitted[1])["model_id"] == DEFAULT_MODEL
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"sram_mib_list": []}',
        b'{"sram_mib_list": [0]}',
        b'{"sram_mib_list": [-8]}',
        b'{"sram_scales": []}',
        b'{"sram_scales": [0]}',
        b'{"bw_scales": []}',
        b'{"bw_scales": [0]}',
        b'{"batches": []}',
        b'{"batches": [0]}',
        b'{"seq_lens": []}',
        b'{"seq_lens": [0]}',
        b'{"batch_size": 0}',
        b'{"prompt_len": 0}',
        b'{"seq_len": -1}',
        b'{"gen_len": 0}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"phase": "prefill", "batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "qwen3-8b", "serving": {"batch": -1}}}',
        b'{"scenario": {"model": "qwen3-8b", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
        b'{"sram_mib_list": [true]}',
        b'{"bw_scales": [true]}',
        b'{"batches": [true]}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_sram", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-sram", "--model", "qwen3-8b",
         "--ctx", "128", "--prompt", "128", "--out-len", "32", "--batch", "1",
         "--sram-mib-list", "16,64,256,16384", "--bw-scales", "0.1,1",
         "--batches", "1,8", "--seq-lens", "128,2048", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-8b"
    assert got["baseline"]["tpot_ms"] == payload["baseline"]["tpot_ms"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-sram", "--model", "qwen3-8b",
         "--ctx", "128", "--prompt", "128", "--out-len", "32", "--batch", "1",
         "--sram-mib-list", "64,16384", "--bw-scales", "1",
         "--batches", "1", "--seq-lens", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-8b" in human.stdout and "建议" in human.stdout and "tok/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-sram", "--model", "not-a-model",
         "--sram-mib-list", "64", "--bw-scales", "1", "--batches", "1", "--seq-lens", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-sram", "--model", "qwen3-8b",
         "--sram-mib-list", "0", "--bw-scales", "1", "--batches", "1", "--seq-lens", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_sram", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_sram", data=b'{"sram_mib_list": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_req, timeout=30)
            raise AssertionError("bad live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["model_id"] == "qwen3-8b"
    assert live["baseline"]["tpot_ms"] == payload["baseline"]["tpot_ms"]
    assert live["summary"]["knee_sram_mib"] == payload["summary"]["knee_sram_mib"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

