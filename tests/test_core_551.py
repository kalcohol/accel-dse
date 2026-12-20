"""0.551: PD split insight is real disagg_report() / evaluate() / goodput().

Every reported TTFT, TPOT, request rate and token rate matches a direct
engine call. The optimal split is the max-goodput feasible ratio. KV
transfer time is monotone in bandwidth. Bad API bodies are HTTP 400.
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
from accel_dse.core.disagg import disagg_report
from accel_dse.core.evaluate import evaluate
from accel_dse.core.pd_insight import (DEFAULT_KV_BW_GBPS, DEFAULT_MODEL, DEFAULT_PROMPT_LENS,
                                       DEFAULT_TOTAL_CHIPS, compute_pd_insight)
from accel_dse.core.scenario import PDConfig, Scenario, Serving
from accel_dse.core.serving import goodput
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]


def _scn(mid: str = DEFAULT_MODEL, batch: int = 4, ctx: int = 160, prompt: int = 128,
         out_len: int = 32) -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="decode", batch=batch, ctx=ctx,
                                               prompt=prompt, out_len=out_len))


def _pd(scn: Scenario, n_p: int, n_d: int, kv: float | None = None) -> dict:
    pd = PDConfig(enabled=True, simulate=False, prefill_cards=n_p, decode_cards=n_d,
                  kv_GBps=kv)
    return disagg_report(replace(scn.colocated(), pd=pd), queue=False)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.580.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert DEFAULT_MODEL == "qwen3-8b"
    assert DEFAULT_TOTAL_CHIPS == 8
    assert DEFAULT_KV_BW_GBPS == (25.0, 50.0, 100.0, 200.0, 400.0)
    assert DEFAULT_PROMPT_LENS == (512, 2048, 8192, 32768)
    assert "/api/insight_pd" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_pd" in slow
    assert "/api/insight_spec" in slow and "/api/insight_quant" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_ratio_kv_and_crossover():
    scn = _scn()
    out = compute_pd_insight(scn, total_chips=4, kv_bw_gbps_list=[25, 100, 400],
                             prompt_lens=[128, 512, 2048])
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == DEFAULT_MODEL and out["total_chips"] == 4
    assert out["batch"] == 4 and out["prompt"] == 128 and out["output_len"] == 32
    dec = evaluate(scn)
    g = goodput(dec)
    assert out["baseline"]["ttft_ms"] == g.ttft_ms
    assert out["baseline"]["tpot_ms"] == dec.tpot * 1e3
    assert out["baseline"]["throughput_tok_s"] == 4 * g.goodput_tok_s
    assert out["baseline"]["decode_share"] == g.decode_share
    kv = out["kv_bw_gbps"]
    for row in out["ratio_sweep"]:
        rep = _pd(scn, row["n_prefill_instances"], row["n_decode_instances"], kv)
        assert row["throughput_tok_s"] == rep["goodput_tok_s"]
        assert row["ttft_ms"] == rep["ttft_ms"]
        assert row["tpot_ms"] == rep["tpot_ms"]
        assert row["req_s"] == rep["req_s"]
        assert row["prefill_cap_req_s"] == rep["cap_req_s"]["prefill"]
        assert row["decode_cap_req_s"] == rep["cap_req_s"]["decode"]
        engine_b = "kv_transfer" if rep["bottleneck"] == "kv" else rep["bottleneck"]
        assert row["bottleneck"] == engine_b
        assert row["speedup_vs_colocated"] == rep["goodput_tok_s"] / out["baseline"]["throughput_tok_s"]
    best = out["optimal"]
    feas = [r for r in out["ratio_sweep"] if r["feasible"]]
    assert best["throughput_tok_s"] == max(r["throughput_tok_s"] for r in feas)
    gaps = [abs(r["prefill_cap_req_s"] - r["decode_cap_req_s"]) for r in feas]
    best_gap = abs(best["prefill_cap_req_s"] - best["decode_cap_req_s"])
    assert best_gap <= max(gaps)
    kv_ms = [r["kv_transfer_ms"] for r in out["kv_sweep"]]
    kv_ttft = [r["ttft_ms"] for r in out["kv_sweep"]]
    kv_bw = [r["kv_bw_gbps"] for r in out["kv_sweep"]]
    assert kv_bw == sorted(kv_bw)
    assert all(kv_ms[i] >= kv_ms[i + 1] - 1e-12 for i in range(len(kv_ms) - 1)), kv_ms
    assert all(kv_ttft[i] >= kv_ttft[i + 1] - 1e-9 for i in range(len(kv_ttft) - 1)), kv_ttft
    for row in out["kv_sweep"]:
        rep = _pd(scn, best["n_prefill_instances"], best["n_decode_instances"], row["kv_bw_gbps"])
        assert row["kv_transfer_ms"] == rep["kv"]["t_ms"]
        assert row["ttft_ms"] == rep["ttft_ms"]
        assert row["throughput_tok_s"] == rep["goodput_tok_s"]
    assert out["kv_bw_floor_gbps"] is None or out["kv_bw_floor_gbps"] in kv_bw
    curve = out["workload_crossover"]["curve"]
    assert [r["prompt_len"] for r in curve] == [128, 512, 2048]
    short = curve[0]
    assert short["pd_wins"] is True
    assert short["beats_colocated_ttft"] is True or short["beats_colocated_tpot"] is True
    assert out["workload_crossover"]["pd_wins_any"] is True
    assert out["workload_crossover"]["isolation_crossover_prompt_len"] == 128
    long = curve[-1]
    assert long["colocated_tok_s"] != short["colocated_tok_s"]
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert s["best_n_prefill_instances"] == best["n_prefill_instances"]
    assert s["best_n_decode_instances"] == best["n_decode_instances"]
    assert "最优 PD 切分" in s["summary_zh"]


def test_shares_ratios_aliases_and_rejection():
    scn = _scn()
    shares = compute_pd_insight(scn, total_instances=4, prefill_shares=[0.25, 0.5],
                                kv_bw_gbps_list=[100], prompt_lens=[128])
    assert {(r["n_prefill_instances"], r["n_decode_instances"]) for r in shares["ratio_sweep"]} == {
        (1, 3), (2, 2)}
    ratios = compute_pd_insight(scn, total_chips=4, pd_ratios=[[1, 3], [3, 1]],
                                kv_bw_gbps_list=[50], prompt_lens=[128],
                                prompt_len=128, output_len=32, batch_size=4)
    assert [ (r["n_prefill_instances"], r["n_decode_instances"]) for r in ratios["ratio_sweep"] ] == [
        (1, 3), (3, 1)]
    alias = compute_pd_insight(scn, total_chips=4, S_in=128, S_out=32,
                               kv_bw_gbps_list=[50], prompt_lens=[128])
    assert alias["prompt"] == 128 and alias["output_len"] == 32
    bad = (
        {"total_chips": 1}, {"total_chips": 0}, {"total_chips": -2}, {"total_chips": True},
        {"total_instances": 1}, {"total_instances": 0},
        {"pd_ratios": []}, {"pd_ratios": [[1, 1]]}, {"pd_ratios": [[0, 4]]},
        {"pd_ratios": "1:3"}, {"prefill_shares": []}, {"prefill_shares": [0]},
        {"prefill_shares": [1]}, {"prefill_shares": [1.5]},
        {"kv_bw_gbps_list": []}, {"kv_bw_gbps_list": [0]}, {"kv_bw_gbps_list": [-1]},
        {"kv_bw_gbps_list": [True]}, {"kv_bw_gbps": 0}, {"kv_bw_gbps": -5},
        {"prompt_lens": []}, {"prompt_lens": [0]}, {"prompt_lens": [-1]},
        {"prompt_len": 0}, {"prompt_len": -8}, {"output_len": 0}, {"S_in": 0},
        {"batch_size": 0}, {"batch_size": -1},
        {"pd_ratios": [[1, 3]], "prefill_shares": [0.25]},
        {"prompt_lens": [128], "io_ratios": [4]},
        {"prompt_len": 128, "S_in": 64},
    )
    base_kw = {"total_chips": 4, "kv_bw_gbps_list": [50], "prompt_lens": [128]}
    for kw in bad:
        merged = {**base_kw, **kw}
        if "total_instances" in kw:
            merged.pop("total_chips", None)
        try:
            compute_pd_insight(scn, **merged)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        compute_pd_insight(_scn("wan2.1-1.3b"), total_chips=4, kv_bw_gbps_list=[50],
                           prompt_lens=[128])
    except ValueError as exc:
        assert "autoregressive" in str(exc)
    else:
        raise AssertionError("a non-LLM must be rejected")
    try:
        compute_pd_insight(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        compute_pd_insight(_scn("not-a-model"), total_chips=4, kv_bw_gbps_list=[50],
                           prompt_lens=[128])
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-8b",
                         "serving": {"batch": 4, "ctx": 160, "prompt": 128, "out_len": 32}},
            "total_chips": 4, "kv_bw_gbps_list": [25, 100], "prompt_lens": [128, 512]}
    status, raw = serve.respond("POST", "/api/insight_pd", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-8b" and payload["hash"]
    ref = compute_pd_insight(_scn(), total_chips=4, kv_bw_gbps_list=[25, 100],
                             prompt_lens=[128, 512])
    assert payload["baseline"]["throughput_tok_s"] == ref["baseline"]["throughput_tok_s"]
    assert payload["optimal"]["throughput_tok_s"] == ref["optimal"]["throughput_tok_s"]
    omitted = serve.respond("POST", "/api/insight_pd",
                            json.dumps({"total_chips": 4, "kv_bw_gbps_list": [50],
                                        "prompt_lens": [128], "prompt_len": 128,
                                        "output_len": 32, "batch_size": 4}).encode())
    assert omitted[0] == 200, omitted[1]
    assert json.loads(omitted[1])["model_id"] == DEFAULT_MODEL
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"total_chips": 1}',
        b'{"total_chips": 0}',
        b'{"total_instances": 1}',
        b'{"pd_ratios": []}',
        b'{"pd_ratios": [[1, 1]]}',
        b'{"prefill_shares": [0]}',
        b'{"kv_bw_gbps_list": []}',
        b'{"kv_bw_gbps_list": [0]}',
        b'{"kv_bw_gbps_list": [-10]}',
        b'{"kv_bw_gbps": 0}',
        b'{"prompt_lens": []}',
        b'{"prompt_lens": [0]}',
        b'{"prompt_len": 0}',
        b'{"output_len": -1}',
        b'{"batch_size": 0}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"phase": "prefill", "batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "qwen3-8b", "serving": {"batch": -1}}}',
        b'{"scenario": {"model": "qwen3-8b", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
        b'{"total_chips": true}',
        b'{"kv_bw_gbps_list": [true]}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_pd", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-pd", "--model", "qwen3-8b",
         "--ctx", "160", "--prompt", "128", "--out-len", "32", "--batch", "4",
         "--total-chips", "4", "--kv-bw-gbps-list", "25,100", "--prompt-lens", "128,512",
         "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-8b"
    assert got["baseline"]["throughput_tok_s"] == payload["baseline"]["throughput_tok_s"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-pd", "--model", "qwen3-8b",
         "--ctx", "160", "--prompt", "128", "--out-len", "32", "--batch", "4",
         "--total-chips", "4", "--kv-bw-gbps-list", "50", "--prompt-lens", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-8b" in human.stdout and "建议" in human.stdout and "tok/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-pd", "--model", "not-a-model",
         "--total-chips", "4", "--kv-bw-gbps-list", "50", "--prompt-lens", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-pd", "--model", "qwen3-8b",
         "--total-chips", "1", "--kv-bw-gbps-list", "50", "--prompt-lens", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_pd", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_pd", data=b'{"total_chips": 1}',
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
    assert live["baseline"]["throughput_tok_s"] == payload["baseline"]["throughput_tok_s"]
    assert live["summary"]["best_n_prefill_instances"] == payload["summary"]["best_n_prefill_instances"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

