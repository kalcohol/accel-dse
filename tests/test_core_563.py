"""0.563: long-context / attention insight is real evaluate() of replaced prompts.

Every reported TTFT, TPOT, token rate, attention time, GEMM time, KV byte
count, traffic share and fits flag matches a direct evaluate() after
replacing serving.prompt and serving.ctx. TTFT, KV GiB and attention share
grow with context length. Crossovers and the HBM ceiling are bisections of
those engine predicates. Bad API bodies are HTTP 400.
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
from accel_dse.core.context_insight import (DEFAULT_COMPARE_MODELS, DEFAULT_MODEL,
                                            DEFAULT_PROMPT_LENS, compute_context_insight)
from accel_dse.core.evaluate import evaluate
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
CTX_GRID = (2048, 8192, 32768, 65536, 131072, 262144)
COMPARE = ("qwen3-8b", "deepseek-v3", "lfm2.5-1.2b")


def _scn(mid: str = DEFAULT_MODEL, batch: int = 1, ctx: int = 2048, prompt: int = 2048,
         out_len: int = 32) -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="decode", batch=batch, ctx=ctx,
                                               prompt=prompt, out_len=out_len))


def _eval_pair(scn: Scenario, prompt: int, batch: int | None = None, mid: str | None = None):
    sv = scn.serving
    b = sv.batch if batch is None else batch
    base = scn if mid is None else replace(scn, model=mid)
    base = replace(base, serving=replace(sv, batch=b, ctx=prompt, prompt=prompt))
    dec = evaluate(replace(base, serving=replace(base.serving, phase="decode")))
    pre = evaluate(replace(base, serving=replace(base.serving, phase="prefill")))
    return dec, pre


def _attn_gemm(pre):
    st = pre.stages[pre.heaviest_stage]
    attn = st.time.t_arr_attn + st.time.t_vec_attn
    gemm = max(0.0, st.time.t_array - st.time.t_arr_attn)
    return attn, gemm, st.time.total


def _kv_bytes(dec) -> float:
    return sum(stage.mem.kv_total for stage in dec.stages)


def _traffic(dec) -> tuple[float, float]:
    kv = wt = 0.0
    for stage in dec.stages:
        kv += stage.dram.get("kv_read", 0.0) + stage.dram.get("kv_write", 0.0)
        wt += stage.dram.get("weights", 0.0)
    return kv, wt


def _insight(scn: Scenario | None = None, **kw):
    args = {"prompt_lens": list(CTX_GRID)}
    args.update(kw)
    return compute_context_insight(_scn() if scn is None else scn, **args)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.576.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert DEFAULT_MODEL == "qwen3-8b"
    assert DEFAULT_PROMPT_LENS == (2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
    assert DEFAULT_COMPARE_MODELS == ("qwen3-8b", "deepseek-v3", "qwen3-next-80b-a3b")
    assert "/api/insight_context" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_context" in slow
    assert "/api/insight_power_tco" in slow and "/api/insight_sram" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_monotonicity_crossover_hbm_and_compare():
    scn = _scn()
    out = _insight(scn)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == DEFAULT_MODEL
    assert out["batch"] == 1 and out["prompt"] == 2048 and out["output_len"] == 32
    assert out["arch"] == "gqa"
    base_dec, base_pre = _eval_pair(scn, 2048)
    assert out["baseline"]["ttft_ms"] == base_pre.ttft * 1e3
    assert out["baseline"]["tpot_ms"] == base_dec.tpot * 1e3
    assert out["baseline"]["prefill_tok_s"] == base_pre.throughput
    assert out["baseline"]["decode_tok_s"] == base_dec.throughput
    attn, gemm, tot = _attn_gemm(base_pre)
    assert out["baseline"]["prefill_attn_ms"] == attn * 1e3
    assert out["baseline"]["prefill_gemm_ms"] == gemm * 1e3
    assert out["baseline"]["prefill_attn_share_pct"] == 100.0 * attn / tot
    assert out["baseline"]["prefill_ffn_share_pct"] == 100.0 * gemm / tot
    assert out["baseline"]["kv_bytes"] == _kv_bytes(base_dec)
    kv_t, wt_t = _traffic(base_dec)
    assert out["baseline"]["kv_traffic_bytes"] == kv_t
    assert out["baseline"]["weight_traffic_bytes"] == wt_t
    sweep = out["context_sweep"]
    assert [r["prompt_len"] for r in sweep] == list(CTX_GRID)
    ttft = []
    kv = []
    share = []
    for row in sweep:
        dec, pre = _eval_pair(scn, row["prompt_len"])
        attn, gemm, tot = _attn_gemm(pre)
        kv_t, wt_t = _traffic(dec)
        assert row["ttft_ms"] == pre.ttft * 1e3
        assert row["tpot_ms"] == dec.tpot * 1e3
        assert row["prefill_tok_s"] == pre.throughput
        assert row["decode_tok_s"] == dec.throughput
        assert row["prefill_attn_ms"] == attn * 1e3
        assert row["prefill_gemm_ms"] == gemm * 1e3
        assert row["prefill_attn_share_pct"] == 100.0 * attn / tot
        assert row["prefill_ffn_share_pct"] == 100.0 * gemm / tot
        assert row["attn_dominant"] is (attn > gemm)
        assert row["kv_bytes"] == _kv_bytes(dec)
        assert row["kv_gib"] == _kv_bytes(dec) / (1024.0 ** 3)
        assert row["kv_traffic_bytes"] == kv_t
        assert row["weight_traffic_bytes"] == wt_t
        assert row["kv_share_of_decode_traffic_pct"] == 100.0 * kv_t / (kv_t + wt_t)
        assert row["kv_dominant"] is (kv_t >= wt_t)
        assert row["fits_hbm"] is (dec.fits and pre.fits)
        assert row["prefill_bound"] == pre.bound
        assert row["decode_bound"] == dec.bound
        nxt_dec, _ = _eval_pair(scn, row["prompt_len"] + 1)
        per = _kv_bytes(nxt_dec) - _kv_bytes(dec)
        assert row["kv_bytes_per_tok"] == per
        ttft.append(row["ttft_ms"])
        kv.append(row["kv_gib"])
        share.append(row["prefill_attn_share_pct"])
    assert all(ttft[i] < ttft[i + 1] for i in range(len(ttft) - 1)), ttft
    assert all(kv[i] < kv[i + 1] for i in range(len(kv) - 1)), kv
    assert all(share[i] < share[i + 1] for i in range(len(share) - 1)), share
    xo = out["crossovers"]
    attn_x = xo["attn_crossover_tokens"]
    kv_x = xo["kv_crossover_tokens"]
    fit_x = xo["max_fit_context_tokens"]
    assert attn_x is not None and kv_x is not None and fit_x is not None
    pre_lo = evaluate(replace(scn, serving=replace(scn.serving, phase="prefill",
                                                   ctx=attn_x - 1, prompt=attn_x - 1)))
    pre_hi = evaluate(replace(scn, serving=replace(scn.serving, phase="prefill",
                                                   ctx=attn_x, prompt=attn_x)))
    a0, g0, _ = _attn_gemm(pre_lo)
    a1, g1, _ = _attn_gemm(pre_hi)
    assert not (a0 > g0) and (a1 > g1)
    dec_lo = evaluate(replace(scn, serving=replace(scn.serving, phase="decode",
                                                   ctx=kv_x - 1, prompt=kv_x - 1)))
    dec_hi = evaluate(replace(scn, serving=replace(scn.serving, phase="decode",
                                                   ctx=kv_x, prompt=kv_x)))
    kv0, wt0 = _traffic(dec_lo)
    kv1, wt1 = _traffic(dec_hi)
    assert kv0 < wt0 and kv1 >= wt1
    fit_dec, fit_pre = _eval_pair(scn, fit_x)
    nxt_dec, nxt_pre = _eval_pair(scn, fit_x + 1)
    assert fit_dec.fits and fit_pre.fits
    assert not (nxt_dec.fits and nxt_pre.fits)
    assert fit_x < 262144
    assert sweep[-1]["fits_hbm"] is False
    assert out["attn_crossover_tokens"] == attn_x
    assert out["kv_crossover_tokens"] == kv_x
    assert out["max_fit_context_tokens"] == fit_x
    sla = _insight(scn, max_ttft_ms=2000.0, max_tpot_ms=90.0)
    sla_x = sla["max_sla_context_tokens"]
    assert sla_x is not None
    d_ok, p_ok = _eval_pair(scn, sla_x)
    d_bad, p_bad = _eval_pair(scn, sla_x + 1)
    assert d_ok.fits and p_ok.fits and p_ok.ttft * 1e3 <= 2000.0 and d_ok.tpot * 1e3 <= 90.0
    assert (not (d_bad.fits and p_bad.fits)) or p_bad.ttft * 1e3 > 2000.0 or d_bad.tpot * 1e3 > 90.0
    cmp = _insight(scn, compare_models=list(COMPARE))
    arches = {row["model_id"]: row["arch"] for row in cmp["arch_comparison"]}
    assert arches["qwen3-8b"] == "gqa"
    assert arches["deepseek-v3"] == "mla"
    assert arches["lfm2.5-1.2b"] == "hybrid"
    gqa = next(r for r in cmp["arch_comparison"] if r["model_id"] == "qwen3-8b")
    hyb = next(r for r in cmp["arch_comparison"] if r["model_id"] == "lfm2.5-1.2b")
    gqa_long = next(r for r in gqa["context_sweep"] if r["prompt_len"] == 131072)
    hyb_long = next(r for r in hyb["context_sweep"] if r["prompt_len"] == 131072)
    assert hyb_long["prefill_attn_share_pct"] < gqa_long["prefill_attn_share_pct"]
    for row in gqa["context_sweep"]:
        dec, pre = _eval_pair(scn, row["prompt_len"], mid="qwen3-8b")
        assert row["ttft_ms"] == pre.ttft * 1e3
        assert row["tpot_ms"] == dec.tpot * 1e3
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert out["summary_zh"] == s["summary_zh"]
    assert out["recommendations"]
    assert s["attn_crossover_tokens"] == attn_x
    assert "注意力" in s["summary_zh"] or "KV" in s["summary_zh"]


def test_aliases_and_rejection():
    scn = _scn()
    alias = compute_context_insight(scn, ctx_points=[2048, 8192], batch_size=1,
                                    prompt_len=2048, gen_len=32, output_len=32)
    assert alias["batch"] == 1
    assert 2048 in alias["prompt_lens"] and 8192 in alias["prompt_lens"]
    ctxlens = compute_context_insight(scn, context_lens=[2048, 4096])
    assert ctxlens["prompt_lens"] == [2048, 4096]
    bad = (
        {"prompt_lens": []}, {"prompt_lens": [0]}, {"prompt_lens": [-1]},
        {"ctx_points": [0]}, {"context_lens": [-8]},
        {"batch_size": 0}, {"batch_size": -1}, {"prompt_len": 0},
        {"gen_len": 0}, {"output_len": -1},
        {"max_tpot_ms": 0}, {"max_ttft_ms": -1},
        {"prompt_lens": [2048], "ctx_points": [4096]},
        {"gen_len": 32, "output_len": 16},
        {"prompt_lens": [True]}, {"compare_models": []},
        {"compare_models": ["not-a-model"]},
        {"compare_models": [1]},
    )
    for kw in bad:
        try:
            compute_context_insight(scn, **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        compute_context_insight(_scn("wan2.1-1.3b"), prompt_lens=[2048])
    except ValueError as exc:
        assert "autoregressive" in str(exc)
    else:
        raise AssertionError("a non-LLM must be rejected")
    try:
        compute_context_insight(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        compute_context_insight(_scn("not-a-model"), prompt_lens=[2048])
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-8b",
                         "serving": {"batch": 1, "ctx": 2048, "prompt": 2048, "out_len": 32}},
            "prompt_lens": [2048, 8192, 32768, 65536]}
    status, raw = serve.respond("POST", "/api/insight_context", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-8b" and payload["hash"]
    ref = compute_context_insight(_scn(), prompt_lens=[2048, 8192, 32768, 65536])
    assert payload["baseline"]["ttft_ms"] == ref["baseline"]["ttft_ms"]
    assert payload["baseline"]["kv_gib"] == ref["baseline"]["kv_gib"]
    assert payload["attn_crossover_tokens"] == ref["attn_crossover_tokens"]
    omitted = serve.respond("POST", "/api/insight_context",
                            json.dumps({"prompt_lens": [2048, 8192],
                                        "batch_size": 1, "prompt_len": 2048,
                                        "gen_len": 32}).encode())
    assert omitted[0] == 200, omitted[1]
    assert json.loads(omitted[1])["model_id"] == DEFAULT_MODEL
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"prompt_lens": []}',
        b'{"prompt_lens": [0]}',
        b'{"prompt_lens": [-8]}',
        b'{"ctx_points": [0]}',
        b'{"batch_size": 0}',
        b'{"prompt_len": 0}',
        b'{"gen_len": 0}',
        b'{"max_tpot_ms": 0}',
        b'{"max_ttft_ms": -1}',
        b'{"compare_models": []}',
        b'{"compare_models": ["not-a-model"]}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"phase": "prefill", "batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "qwen3-8b", "serving": {"batch": -1}}}',
        b'{"scenario": {"model": "qwen3-8b", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
        b'{"prompt_lens": [true]}',
        b'{"chip_preset": "not-a-chip"}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_context", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-context", "--model", "qwen3-8b",
         "--ctx", "2048", "--prompt", "2048", "--out-len", "32", "--batch", "1",
         "--prompt-lens", "2048,8192,32768,65536", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-8b"
    assert got["baseline"]["ttft_ms"] == payload["baseline"]["ttft_ms"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-context", "--model", "qwen3-8b",
         "--ctx", "2048", "--prompt", "2048", "--out-len", "32", "--batch", "1",
         "--prompt-lens", "2048,8192"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-8b" in human.stdout and "建议" in human.stdout and "tok/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-context", "--model", "not-a-model",
         "--prompt-lens", "2048"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-context", "--model", "qwen3-8b",
         "--prompt-lens", "0"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_context", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_context", data=b'{"prompt_lens": [0]}',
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
    assert live["baseline"]["ttft_ms"] == payload["baseline"]["ttft_ms"]
    assert live["max_fit_context_tokens"] == payload["max_fit_context_tokens"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
