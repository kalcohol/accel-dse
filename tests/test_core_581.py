"""0.581: batching, concurrency and continuous-batching goodput is real evaluate().

Every reported TTFT, TPOT, token rate, HBM byte count and fits flag matches a
direct evaluate() after replacing serving.batch. HBM used is non-decreasing
with batch, and system decode throughput scales up with batch while the point
fits. Smaller prefill chunks reduce worst-case ITL versus larger chunks.
Bad API bodies are HTTP 400.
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
from accel_dse.core.batch_insight import (DEFAULT_BATCH_SIZES, DEFAULT_CHUNK_SIZES,
                                         DEFAULT_DECODE_LEN, DEFAULT_MAX_TPOT_MS,
                                         DEFAULT_MAX_TTFT_MS, DEFAULT_MODEL,
                                         DEFAULT_PROMPT_LEN, analyze_batch_scaling)
from accel_dse.core.catalog import entries
from accel_dse.core.evaluate import evaluate
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
BATCHES = (1, 2, 4, 8)
CHUNKS = (128, 256, 512)
PROMPT = 512
DECODE = 8
TTFT_SLA = 5000.0
TPOT_SLA = 200.0


def _scn(mid: str = "qwen3-8b") -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="decode", batch=1, ctx=PROMPT,
                                               prompt=PROMPT, out_len=DECODE))


def _phase(scn: Scenario, phase: str, batch: int, prompt: int, ctx: int, out_len: int) -> Scenario:
    return replace(scn.colocated(), serving=replace(scn.serving, phase=phase, batch=batch,
                                                    ctx=ctx, prompt=prompt, out_len=out_len))


def _eval_pair(scn: Scenario, batch: int, prompt: int, decode_len: int):
    rp = evaluate(_phase(scn, "prefill", batch, prompt, prompt, decode_len))
    rd = evaluate(_phase(scn, "decode", batch, prompt, prompt + decode_len, decode_len))
    return rp, rd


def _tight(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem


def _insight(scn: Scenario | None = None, **kw):
    args = {"prompt_len": PROMPT, "decode_len": DECODE, "batch_sizes": list(BATCHES),
            "chunk_sizes": list(CHUNKS), "max_ttft_ms": TTFT_SLA, "max_tpot_ms": TPOT_SLA}
    args.update(kw)
    return analyze_batch_scaling(_scn() if scn is None else scn, **args)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.582.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert DEFAULT_MODEL == "qwen3-32b"
    assert DEFAULT_BATCH_SIZES == (1, 2, 4, 8, 16, 32, 64, 128, 256)
    assert DEFAULT_CHUNK_SIZES == (512, 1024, 2048, 4096)
    assert DEFAULT_PROMPT_LEN == 2048 and DEFAULT_DECODE_LEN == 512
    assert DEFAULT_MAX_TTFT_MS == 2000.0 and DEFAULT_MAX_TPOT_MS == 50.0
    assert "/api/insight_batch" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_batch" in slow
    assert "/api/insight_roofline" in slow and "/api/insight_bio" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_monotonicity_operating_points_and_chunks():
    scn = _scn()
    out = _insight(scn)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == "qwen3-8b"
    assert out["prompt_len"] == PROMPT and out["decode_len"] == DECODE
    assert [row["batch"] for row in out["curve"]] == list(BATCHES)
    hbms = []
    thrs = []
    for row in out["curve"]:
        rp, rd = _eval_pair(scn, row["batch"], PROMPT, DECODE)
        tight_p, tight_d = _tight(rp), _tight(rd)
        tight = tight_p if (tight_p.dram_cap - tight_p.dram_need) < (
            tight_d.dram_cap - tight_d.dram_need) else tight_d
        kv = max(sum(s.mem.kv_total for s in rp.stages), sum(s.mem.kv_total for s in rd.stages))
        weights = max(tight_p.stored_w, tight_d.stored_w)
        assert row["ttft_ms"] == rp.ttft * 1e3
        assert row["tpot_ms"] == rd.tpot * 1e3
        assert row["system_decode_tok_s"] == rd.throughput
        assert row["prefill_tok_s"] == rp.throughput
        assert row["fits_hbm"] is (rp.fits and rd.fits)
        assert row["decode_bound"] == rd.bound
        assert row["hbm_used_gb"] == tight.dram_need / (1024.0 ** 3)
        assert row["hbm_capacity_gb"] == tight.dram_cap / (1024.0 ** 3)
        assert row["kv_cache_gb"] == kv / (1024.0 ** 3)
        assert row["weights_gb"] == weights / (1024.0 ** 3)
        assert row["per_user_decode_tok_s"] == 1.0 / rd.tpot
        if row["fits_hbm"] and row["meets_sla"]:
            assert row["goodput_tok_s"] == rd.throughput
        else:
            assert row["goodput_tok_s"] == 0.0
        hbms.append(row["hbm_used_gb"])
        if row["fits_hbm"]:
            thrs.append(row["system_decode_tok_s"])
    assert all(hbms[i] <= hbms[i + 1] + 1e-12 for i in range(len(hbms) - 1)), hbms
    assert all(thrs[i] < thrs[i + 1] for i in range(len(thrs) - 1)), thrs
    ops = out["operating_points"]
    feasible = [row for row in out["curve"] if row["fits_hbm"]]
    assert ops["b_max_feasible"]["batch"] == max(row["batch"] for row in feasible)
    assert ops["b_oom_ceiling"] is not None and ops["b_oom_ceiling"] >= ops["b_max_feasible"]["batch"]
    ok = _eval_pair(scn, ops["b_oom_ceiling"], PROMPT, DECODE)
    assert ok[0].fits and ok[1].fits
    nxt = ops["b_oom_ceiling"] + 1
    bad = _eval_pair(scn, nxt, PROMPT, DECODE)
    assert (not bad[0].fits) or (not bad[1].fits)
    assert ops["oom_driver"] in ("weights", "kv_cache")
    assert ops["b_knee"] is not None and ops["knee_reason"]
    sla_rows = [row for row in out["curve"] if row["fits_hbm"] and row["meets_sla"]]
    if sla_rows:
        best = max(sla_rows, key=lambda r: (r["goodput_tok_s"], -r["batch"]))
        assert ops["b_best_goodput"]["batch"] == best["batch"]
        assert ops["b_best_goodput"]["goodput_tok_s"] == best["goodput_tok_s"]
    peak = max(feasible, key=lambda r: (r["system_decode_tok_s"], -r["batch"]))
    assert ops["b_peak_throughput"]["batch"] == peak["batch"]
    b1 = next(row for row in out["curve"] if row["batch"] == 1)
    assert ops["batch_efficiency_gain"] == peak["system_decode_tok_s"] / b1["system_decode_tok_s"]
    ch = out["chunked_prefill"]
    assert ch["points"]
    itls = [p["worst_case_itl_ms"] for p in sorted(ch["points"], key=lambda r: r["chunk_size"])]
    assert all(itls[i] < itls[i + 1] for i in range(len(itls) - 1)), itls
    op_b = ch["batch"]
    rd = evaluate(_phase(scn, "decode", op_b, PROMPT, PROMPT + DECODE, DECODE))
    for row in ch["points"]:
        rp = evaluate(_phase(scn, "prefill", op_b, row["chunk_size"], row["chunk_size"], DECODE))
        assert row["chunk_prefill_ms"] == rp.ttft * 1e3
        assert row["decode_tpot_ms"] == rd.tpot * 1e3
        assert row["worst_case_itl_ms"] == row["chunk_prefill_ms"] + row["decode_tpot_ms"]
        assert row["chunks_per_prompt"] == -(-PROMPT // row["chunk_size"])
    assert ch["recommended_chunk_size"] in [p["chunk_size"] for p in ch["points"]]
    chip_out = analyze_batch_scaling(_scn(), chip="h100-sxm", prompt_len=256, decode_len=4,
                                     batch_sizes=[1, 2], chunk_sizes=[128, 256],
                                     max_ttft_ms=TTFT_SLA, max_tpot_ms=TPOT_SLA)
    assert chip_out["chip"].startswith("H100-SXM")
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert out["summary_zh"] == s["summary_zh"]
    assert out["recommendations"]
    assert "B_max" in s["summary_zh"] or "batch" in s["summary_zh"]
    assert "chunk" in s["summary_zh"].lower() or "Chunked" in s["summary_zh"]


def test_aliases_and_rejection():
    scn = _scn()
    alias = analyze_batch_scaling(scn, gen_len=DECODE, prompt_len=PROMPT, batches=list(BATCHES),
                                  chunk_sizes=list(CHUNKS), max_ttft_ms=TTFT_SLA,
                                  max_tpot_ms=TPOT_SLA)
    assert alias["decode_len"] == DECODE and alias["batch_sizes"] == list(BATCHES)
    bad = (
        {"batch_sizes": []}, {"batch_sizes": [0]}, {"batch_sizes": [-1]},
        {"batches": [0]}, {"chunk_sizes": []}, {"chunk_sizes": [0]},
        {"prompt_len": 0}, {"decode_len": 0}, {"gen_len": -1}, {"output_len": 0},
        {"tp": 0}, {"max_ttft_ms": 0}, {"max_tpot_ms": -1},
        {"dtype": "fp4"}, {"kv_dtype": "nvfp4"}, {"chip": "not-a-chip"},
        {"model": "not-a-model"},
        {"batch_sizes": [1], "batches": [2]},
        {"decode_len": 8, "gen_len": 16},
        {"batch_sizes": [True]},
    )
    for kw in bad:
        try:
            analyze_batch_scaling(scn, **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        analyze_batch_scaling(_scn("boltz-1"), batch_sizes=[1], chunk_sizes=[128],
                              prompt_len=128, decode_len=8)
    except ValueError as exc:
        assert "autoregressive" in str(exc) or "LLM" in str(exc)
    else:
        raise AssertionError("a protein model must be rejected")
    try:
        analyze_batch_scaling(_scn("wan2.1-14b"), batch_sizes=[1], chunk_sizes=[128],
                              prompt_len=128, decode_len=8)
    except ValueError as exc:
        assert "autoregressive" in str(exc) or "LLM" in str(exc)
    else:
        raise AssertionError("a gen model must be rejected")
    try:
        analyze_batch_scaling(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        analyze_batch_scaling(_scn("not-a-model"), batch_sizes=[1], chunk_sizes=[128])
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-8b",
                         "serving": {"batch": 1, "ctx": PROMPT, "prompt": PROMPT, "out_len": DECODE}},
            "prompt_len": PROMPT, "decode_len": DECODE, "batch_sizes": list(BATCHES),
            "chunk_sizes": list(CHUNKS), "max_ttft_ms": TTFT_SLA, "max_tpot_ms": TPOT_SLA}
    status, raw = serve.respond("POST", "/api/insight_batch", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-8b" and payload["hash"]
    ref = _insight(_scn())
    assert payload["curve"][0]["ttft_ms"] == ref["curve"][0]["ttft_ms"]
    assert payload["curve"][0]["tpot_ms"] == ref["curve"][0]["tpot_ms"]
    omitted = serve.respond("POST", "/api/insight_batch",
                            json.dumps({"prompt_len": 128, "decode_len": 4, "batch_sizes": [1],
                                        "chunk_sizes": [128], "max_ttft_ms": TTFT_SLA,
                                        "max_tpot_ms": 500.0}).encode())
    assert omitted[0] == 200, omitted[1]
    omitted_payload = json.loads(omitted[1])
    assert omitted_payload["model_id"] == DEFAULT_MODEL
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"batch_sizes": []}',
        b'{"batch_sizes": [0]}',
        b'{"batch_sizes": [-1]}',
        b'{"chunk_sizes": []}',
        b'{"chunk_sizes": [0]}',
        b'{"prompt_len": 0}',
        b'{"decode_len": 0}',
        b'{"tp": 0}',
        b'{"max_ttft_ms": 0}',
        b'{"max_tpot_ms": -1}',
        b'{"chip": "not-a-chip"}',
        b'{"scenario": {"model": "boltz-1"}}',
        b'{"scenario": {"model": "wan2.1-14b"}}',
        b'{"scenario": {"model": "qwen3-8b", "serving": {"batch": -1}}}',
        b'{"scenario": NaN}',
        b'{"batch_sizes": [true]}',
        b'{"chip_preset": "not-a-chip"}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_batch", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-batch", "--model", "qwen3-8b",
         "--prompt-len", str(PROMPT), "--decode-len", str(DECODE),
         "--batch-sizes", "1,2,4,8", "--chunk-sizes", "128,256,512",
         "--max-ttft-ms", str(TTFT_SLA), "--max-tpot-ms", str(TPOT_SLA), "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-8b"
    assert got["curve"][0]["ttft_ms"] == payload["curve"][0]["ttft_ms"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-batch", "--model", "qwen3-8b",
         "--prompt-len", str(PROMPT), "--decode-len", str(DECODE),
         "--batch-sizes", "1,2,4", "--chunk-sizes", "128,256",
         "--max-ttft-ms", str(TTFT_SLA), "--max-tpot-ms", str(TPOT_SLA)],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-8b" in human.stdout and "建议" in human.stdout and "TPOT" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-batch", "--model", "not-a-model",
         "--batch-sizes", "1", "--chunk-sizes", "128", "--prompt-len", "128", "--decode-len", "4"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    text = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-batch", "--model", "boltz-1",
         "--batch-sizes", "1", "--chunk-sizes", "128", "--prompt-len", "128", "--decode-len", "4"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert text.returncode == 2 and "error:" in text.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-batch", "--model", "qwen3-8b",
         "--batch-sizes=-1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_batch", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_batch", data=b'{"batch_sizes": [-1]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_req, timeout=30)
            raise AssertionError("bad live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        sla_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_batch", data=b'{"max_tpot_ms": -1}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(sla_req, timeout=30)
            raise AssertionError("bad SLA live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        protein_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_batch",
            data=b'{"scenario": {"model": "boltz-1"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(protein_req, timeout=30)
            raise AssertionError("protein live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        default_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_batch",
            data=json.dumps({"prompt_len": 128, "decode_len": 4, "batch_sizes": [1],
                             "chunk_sizes": [128], "max_ttft_ms": TTFT_SLA,
                             "max_tpot_ms": 500.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(default_req, timeout=180) as resp:
            live_default = json.loads(resp.read().decode("utf-8"))
        chip_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_batch",
            data=json.dumps({"scenario": {"model": "qwen3-8b"}, "chip": "b200",
                             "prompt_len": 256, "decode_len": 4, "batch_sizes": [1],
                             "chunk_sizes": [128], "max_ttft_ms": TTFT_SLA,
                             "max_tpot_ms": TPOT_SLA}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(chip_req, timeout=180) as resp:
            live_chip = json.loads(resp.read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["model_id"] == "qwen3-8b"
    assert live["curve"][0]["ttft_ms"] == payload["curve"][0]["ttft_ms"]
    assert live_default["model_id"] == DEFAULT_MODEL
    assert live_chip["chip"].startswith("B200")


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

