"""0.583: prefix caching, KV-cache hit-rate and multi-turn session reuse is real evaluate().

h = 0.0 matches a direct evaluate() cold TTFT identically. A higher hit rate
reduces ttft_hbm_hit_ms and increases prefill_compute_saved_pct. kv_pool_tiers
orders HBM / Host DRAM / NVMe bandwidth and reports reload-vs-recompute
verdicts. Four canonical workloads are evaluated. Bad API bodies are HTTP 400.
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
from accel_dse.core.prefix_insight import (DEFAULT_DECODE_LEN, DEFAULT_HIT_RATES,
                                          DEFAULT_HOST_BW_GB_S, DEFAULT_HOST_DRAM_GB,
                                          DEFAULT_MODEL, DEFAULT_NVME_BW_GB_S,
                                          DEFAULT_PROMPT_LEN, analyze_prefix_caching)
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
PROMPT = 512
DECODE = 8
RATES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95)


def _scn(mid: str = "qwen3-8b") -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="decode", batch=1, ctx=PROMPT,
                                               prompt=PROMPT, out_len=DECODE))


def _phase(scn: Scenario, phase: str, batch: int, prompt: int, ctx: int, out_len: int) -> Scenario:
    return replace(scn.colocated(), serving=replace(scn.serving, phase=phase, batch=batch,
                                                    ctx=ctx, prompt=prompt, out_len=out_len,
                                                    prefix_cached=0))


def _insight(scn: Scenario | None = None, **kw):
    args = {"prompt_len": PROMPT, "decode_len": DECODE, "hit_rates": list(RATES), "batch": 1}
    args.update(kw)
    return analyze_prefix_caching(_scn() if scn is None else scn, **args)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.583.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert DEFAULT_MODEL == "qwen3-32b"
    assert DEFAULT_HIT_RATES == (0.0, 0.25, 0.5, 0.75, 0.9, 0.95)
    assert DEFAULT_PROMPT_LEN == 4096 and DEFAULT_DECODE_LEN == 256
    assert DEFAULT_HOST_DRAM_GB == 512.0
    assert DEFAULT_HOST_BW_GB_S == 64.0 and DEFAULT_NVME_BW_GB_S == 14.0
    assert "/api/insight_prefix" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_prefix" in slow
    assert "/api/insight_batch" in slow and "/api/insight_roofline" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_hit_rate_curve_tiers_and_workloads():
    scn = _scn()
    out = _insight(scn)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == "qwen3-8b"
    assert out["prompt_len"] == PROMPT and out["decode_len"] == DECODE
    rp = evaluate(_phase(scn, "prefill", 1, PROMPT, PROMPT, DECODE))
    rd = evaluate(_phase(scn, "decode", 1, PROMPT, PROMPT + DECODE, DECODE))
    cold = rp.ttft * 1e3
    assert out["baseline"]["cold_ttft_ms"] == cold
    assert out["baseline"]["tpot_ms"] == rd.tpot * 1e3
    assert out["baseline"]["cold_e2e_ms"] == cold + DECODE * (rd.tpot * 1e3)
    assert out["baseline"]["fits_hbm"] is (rp.fits and rd.fits)
    kv = sum(s.mem.kv_total for s in rd.stages)
    assert out["baseline"]["kv_cache_gb"] == kv / (1024.0 ** 3)
    assert out["baseline"]["kv_bytes_per_token"] == kv / (1 * (PROMPT + DECODE))
    assert out["baseline"]["prefix_kv_mb"] == (PROMPT * kv / (PROMPT + DECODE)) / (1024.0 ** 2)
    curve = out["hit_rate_curve"]
    assert [row["hit_rate"] for row in curve] == list(RATES)
    zero = curve[0]
    assert zero["hit_rate"] == 0.0
    assert zero["cached_tokens"] == 0 and zero["uncached_tokens"] == PROMPT
    assert zero["uncached_prefill_ms"] == cold
    assert zero["ttft_hbm_hit_ms"] == cold
    assert zero["hbm_kv_read_ms"] == 0.0
    ttfts = [row["ttft_hbm_hit_ms"] for row in curve]
    saved = [row["prefill_compute_saved_pct"] for row in curve]
    assert all(ttfts[i] <= cold + 1e-12 for i in range(len(ttfts)))
    assert all(ttfts[i] > ttfts[i + 1] for i in range(len(ttfts) - 1)), ttfts
    assert saved[0] == 0.0
    assert all(saved[i] < saved[i + 1] for i in range(len(saved) - 1)), saved
    for row in curve:
        uncached = row["uncached_tokens"]
        r_u = evaluate(_phase(scn, "prefill", 1, uncached, uncached, DECODE))
        assert row["uncached_prefill_ms"] == r_u.ttft * 1e3
        cached_bytes = row["cached_tokens"] * out["baseline"]["kv_bytes_per_token"]
        hbm_bw = out["baseline"]["hbm_bw_gb_s"]
        hbm_ms = 0.0 if row["cached_tokens"] == 0 else cached_bytes / (hbm_bw * 1e9) * 1e3
        dram_ms = 0.0 if row["cached_tokens"] == 0 else cached_bytes / (64.0 * 1e9) * 1e3
        nvme_ms = 0.0 if row["cached_tokens"] == 0 else cached_bytes / (14.0 * 1e9) * 1e3
        assert row["hbm_kv_read_ms"] == hbm_ms
        assert row["dram_reload_ms"] == dram_ms
        assert row["nvme_reload_ms"] == nvme_ms
        assert row["ttft_hbm_hit_ms"] == row["uncached_prefill_ms"] + row["hbm_kv_read_ms"]
        assert row["ttft_dram_hit_ms"] == row["uncached_prefill_ms"] + row["dram_reload_ms"]
        assert row["ttft_nvme_hit_ms"] == row["uncached_prefill_ms"] + row["nvme_reload_ms"]
        assert row["ttft_speedup_hbm"] == cold / row["ttft_hbm_hit_ms"]
        recompute = cold - row["uncached_prefill_ms"]
        assert row["recompute_faster_than_dram"] is (row["dram_reload_ms"] > recompute)
        assert row["recompute_faster_than_nvme"] is (row["nvme_reload_ms"] > recompute)
    tiers = out["kv_pool_tiers"]
    assert set(tiers) == {"hbm", "host_dram", "nvme"}
    assert tiers["hbm"]["bandwidth_gb_s"] > tiers["host_dram"]["bandwidth_gb_s"]
    assert tiers["host_dram"]["bandwidth_gb_s"] > tiers["nvme"]["bandwidth_gb_s"]
    assert tiers["hbm"]["reload_ms_at_75pct_hit"] < tiers["host_dram"]["reload_ms_at_75pct_hit"]
    assert tiers["host_dram"]["reload_ms_at_75pct_hit"] < tiers["nvme"]["reload_ms_at_75pct_hit"]
    assert tiers["hbm"]["beats_recompute"] is True
    assert isinstance(tiers["host_dram"]["beats_recompute"], bool)
    assert isinstance(tiers["nvme"]["beats_recompute"], bool)
    assert out["recompute_vs_dram_verdict"] in (
        "reload_beats_recompute", "recompute_beats_reload", "tie")
    assert out["recompute_vs_nvme_verdict"] in (
        "reload_beats_recompute", "recompute_beats_reload", "tie")
    p75 = next(row for row in curve if row["hit_rate"] == 0.75)
    assert tiers["hbm"]["reload_ms_at_75pct_hit"] == p75["hbm_kv_read_ms"]
    assert tiers["host_dram"]["reload_ms_at_75pct_hit"] == p75["dram_reload_ms"]
    assert tiers["nvme"]["reload_ms_at_75pct_hit"] == p75["nvme_reload_ms"]
    assert tiers["hbm"]["prefix_slots"] == tiers["hbm"]["capacity_tokens"] // PROMPT
    assert tiers["host_dram"]["capacity_gb"] == 512.0
    workloads = out["workloads"]
    assert [w["id"] for w in workloads] == [
        "system_prompt_chat", "rag_shared_docs", "coding_agent_multi_turn", "few_shot_eval"]
    assert [w["hit_rate"] for w in workloads] == [0.30, 0.75, 0.90, 0.85]
    for w in workloads:
        assert w["label_zh"]
        assert w["cold_ttft_ms"] == cold
        cached = round(PROMPT * w["hit_rate"])
        uncached = max(1, PROMPT - cached)
        r_u = evaluate(_phase(scn, "prefill", 1, uncached, uncached, DECODE))
        hbm_ms = cached * out["baseline"]["kv_bytes_per_token"] / (
            out["baseline"]["hbm_bw_gb_s"] * 1e9) * 1e3
        assert w["cached_ttft_hbm_ms"] == r_u.ttft * 1e3 + hbm_ms
        assert w["ttft_speedup"] == cold / w["cached_ttft_hbm_ms"]
        assert w["effective_prefill_capacity_multiplier"] == w["ttft_speedup"]
    chip_out = analyze_prefix_caching(_scn(), chip="h100-sxm", prompt_len=256, decode_len=4,
                                      hit_rates=[0.0, 0.75], batch=1)
    assert chip_out["chip"].startswith("H100-SXM")
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert out["summary_zh"] == s["summary_zh"]
    assert out["recommendations"]
    assert "TTFT" in s["summary_zh"]
    assert "HBM" in s["summary_zh"]
    kinds = {r["kind"] for r in out["recommendations"]}
    assert "fp8_kv" in kinds and "sticky_routing" in kinds


def test_aliases_and_rejection():
    scn = _scn()
    alias = analyze_prefix_caching(scn, gen_len=DECODE, prompt_len=PROMPT, batch_size=1,
                                   hit_rates=list(RATES))
    assert alias["decode_len"] == DECODE and alias["batch"] == 1
    bad = (
        {"hit_rates": []}, {"hit_rates": [-0.1]}, {"hit_rates": [1.0]},
        {"hit_rates": [0.995]}, {"prompt_len": 0}, {"decode_len": 0},
        {"gen_len": -1}, {"output_len": 0}, {"tp": 0}, {"batch": 0},
        {"host_dram_gb": 0}, {"host_bw_gb_s": 0}, {"nvme_bw_gb_s": -1},
        {"dtype": "fp4"}, {"kv_dtype": "nvfp4"}, {"chip": "not-a-chip"},
        {"model": "not-a-model"},
        {"decode_len": 8, "gen_len": 16},
        {"batch": 1, "batch_size": 2},
        {"hit_rates": [True]},
    )
    for kw in bad:
        try:
            analyze_prefix_caching(scn, **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        analyze_prefix_caching(_scn("boltz-1"), prompt_len=128, decode_len=8, hit_rates=[0.0])
    except ValueError as exc:
        assert "autoregressive" in str(exc) or "LLM" in str(exc) or "KV" in str(exc)
    else:
        raise AssertionError("a protein model must be rejected")
    try:
        analyze_prefix_caching(_scn("wan2.1-14b"), prompt_len=128, decode_len=8, hit_rates=[0.0])
    except ValueError as exc:
        assert "autoregressive" in str(exc) or "LLM" in str(exc) or "KV" in str(exc)
    else:
        raise AssertionError("a gen model must be rejected")
    try:
        analyze_prefix_caching(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        analyze_prefix_caching(_scn("not-a-model"), prompt_len=128, decode_len=8)
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-8b",
                         "serving": {"batch": 1, "ctx": PROMPT, "prompt": PROMPT, "out_len": DECODE}},
            "prompt_len": PROMPT, "decode_len": DECODE, "hit_rates": list(RATES), "batch": 1}
    status, raw = serve.respond("POST", "/api/insight_prefix", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-8b" and payload["hash"]
    ref = _insight(_scn())
    assert payload["baseline"]["cold_ttft_ms"] == ref["baseline"]["cold_ttft_ms"]
    assert payload["hit_rate_curve"][0]["ttft_hbm_hit_ms"] == ref["hit_rate_curve"][0]["ttft_hbm_hit_ms"]
    omitted = serve.respond("POST", "/api/insight_prefix",
                            json.dumps({"prompt_len": 128, "decode_len": 4,
                                        "hit_rates": [0.0, 0.5]}).encode())
    assert omitted[0] == 200, omitted[1]
    omitted_payload = json.loads(omitted[1])
    assert omitted_payload["model_id"] == DEFAULT_MODEL
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"hit_rates": []}',
        b'{"hit_rates": [-0.1]}',
        b'{"hit_rates": [1.0]}',
        b'{"prompt_len": 0}',
        b'{"decode_len": 0}',
        b'{"tp": 0}',
        b'{"batch": 0}',
        b'{"host_bw_gb_s": 0}',
        b'{"nvme_bw_gb_s": -1}',
        b'{"host_dram_gb": 0}',
        b'{"chip": "not-a-chip"}',
        b'{"scenario": {"model": "boltz-1"}}',
        b'{"scenario": {"model": "wan2.1-14b"}}',
        b'{"scenario": {"model": "qwen3-8b", "serving": {"batch": -1}}}',
        b'{"scenario": NaN}',
        b'{"hit_rates": [true]}',
        b'{"chip_preset": "not-a-chip"}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_prefix", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-prefix", "--model", "qwen3-8b",
         "--prompt-len", str(PROMPT), "--decode-len", str(DECODE),
         "--hit-rates", "0,0.25,0.5,0.75,0.9,0.95", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-8b"
    assert got["baseline"]["cold_ttft_ms"] == payload["baseline"]["cold_ttft_ms"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-prefix", "--model", "qwen3-8b",
         "--prompt-len", str(PROMPT), "--decode-len", str(DECODE),
         "--hit-rates", "0,0.5,0.9"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-8b" in human.stdout and "建议" in human.stdout and "TPOT" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-prefix", "--model", "not-a-model",
         "--hit-rates", "0", "--prompt-len", "128", "--decode-len", "4"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    text = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-prefix", "--model", "boltz-1",
         "--hit-rates", "0", "--prompt-len", "128", "--decode-len", "4"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert text.returncode == 2 and "error:" in text.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-prefix", "--model", "qwen3-8b",
         "--nvme-bw-gb-s=-1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_prefix", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_prefix", data=b'{"hit_rates": [1.0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_req, timeout=30)
            raise AssertionError("bad live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        bw_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_prefix", data=b'{"host_bw_gb_s": 0}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bw_req, timeout=30)
            raise AssertionError("bad bandwidth live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        protein_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_prefix",
            data=b'{"scenario": {"model": "boltz-1"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(protein_req, timeout=30)
            raise AssertionError("protein live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        default_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_prefix",
            data=json.dumps({"prompt_len": 128, "decode_len": 4,
                             "hit_rates": [0.0, 0.5]}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(default_req, timeout=180) as resp:
            live_default = json.loads(resp.read().decode("utf-8"))
        chip_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_prefix",
            data=json.dumps({"scenario": {"model": "qwen3-8b"}, "chip": "b200",
                             "prompt_len": 256, "decode_len": 4,
                             "hit_rates": [0.0, 0.75]}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(chip_req, timeout=180) as resp:
            live_chip = json.loads(resp.read().decode("utf-8"))
        chip_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_prefix",
            data=b'{"chip": "not-a-chip", "prompt_len": 128, "decode_len": 4, "hit_rates": [0.0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(chip_bad, timeout=30)
            raise AssertionError("unknown chip live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        model_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_prefix",
            data=b'{"scenario": {"model": "not-a-model"}, "prompt_len": 128, "decode_len": 4}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(model_bad, timeout=30)
            raise AssertionError("unknown model live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["model_id"] == "qwen3-8b"
    assert live["baseline"]["cold_ttft_ms"] == payload["baseline"]["cold_ttft_ms"]
    assert live_default["model_id"] == DEFAULT_MODEL
    assert live_chip["chip"].startswith("B200")


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

