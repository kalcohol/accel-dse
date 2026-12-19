"""0.539: serving SLA goodput and batch size are real evaluate() bisections.

max_batch_no_oom is the largest batch that fits. max_batch_under_sla is the
largest batch that also meets the TPOT cap and, when set, the TTFT cap.
Every reported latency and token rate matches a direct evaluate(). Bad API
bodies are HTTP 400.
"""
from __future__ import annotations

import json
import math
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
from accel_dse.core.scenario import SERVING_MAX, Scenario, Serving
from accel_dse.core.sla_insight import (DEFAULT_BATCHES, DEFAULT_PROMPT_REGIMES, DEFAULT_TPOT_TARGETS_MS,
                                       insight_sla)
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
GB = 1e9
_J_KEYS = ("energy_j_per_tok", "j_per_tok", "J_per_tok", "J_per_unit", "j_per_unit")


def _scn(mid: str = "qwen3-0.6b", cap: float = 0.0, batch: int = 1, ctx: int = 128,
         prompt: int = 128) -> Scenario:
    scn = Scenario(model=mid, serving=Serving(phase="decode", batch=batch, ctx=ctx, prompt=prompt))
    if cap:
        scn = replace(scn, mem_cap_GB=cap)
    return scn


def _pair(scn: Scenario, batch: int, prompt: int):
    base = scn.colocated()

    def one(phase: str):
        sv = replace(base.serving, phase=phase, batch=batch, prompt=prompt)
        return evaluate(replace(base, serving=sv))

    return one("decode"), one("prefill")


def _tight(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem


def _hbm(dec, pre):
    mems = [_tight(r) for r in (dec, pre) if r is not None and r.stages]
    mem = min(mems, key=lambda m: (m.dram_cap - m.dram_need))
    return mem.dram_need / GB, (mem.dram_cap - mem.dram_need) / GB


def _joules(r):
    if r is None:
        return None
    for name in _J_KEYS:
        v = getattr(r, name, None)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if math.isfinite(float(v)):
            return float(v)
    box = getattr(r, "energy", None)
    if isinstance(box, dict):
        for name in _J_KEYS:
            v = box.get(name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if math.isfinite(float(v)):
                return float(v)
    return None


def _meets(dec, pre, tpot: float, ttft: float | None) -> bool:
    if not (dec.fits and pre.fits):
        return False
    if dec.tpot * 1e3 > tpot:
        return False
    if ttft is not None and pre.ttft * 1e3 > ttft:
        return False
    return True


def _check_row(scn: Scenario, row: dict, prompt: int, tpot: float, ttft: float | None) -> None:
    dec, pre = _pair(scn, row["batch"], prompt)
    used, head = _hbm(dec, pre)
    assert row["tpot_ms"] == dec.tpot * 1e3
    assert row["ttft_ms"] == pre.ttft * 1e3
    assert row["throughput_tok_s"] == dec.throughput
    assert row["tok_s_per_chip"] == dec.per_card
    assert row["bottleneck"] == dec.bound
    assert row["feasible"] is (dec.fits and pre.fits)
    assert row["oom"] is (not dec.fits or not pre.fits)
    assert row["hbm_used_GB"] == used
    assert row["hbm_headroom_GB"] == head
    assert row["meets_sla"] is _meets(dec, pre, tpot, ttft)
    assert row["energy_j_per_tok"] == _joules(dec)


def _brute(scn: Scenario, cap: int, tpot: float, ttft: float | None, prompt: int):
    no = under = None
    for b in range(1, cap + 1):
        dec, pre = _pair(scn, b, prompt)
        if dec.fits and pre.fits:
            no = b
        else:
            break
        if _meets(dec, pre, tpot, ttft):
            under = b
    return no, under


def _exact(scn: Scenario, cap: int, tpot: float, ttft: float | None, prompt: int,
           no: int | None, under: int | None) -> None:
    """Batch b passes and batch b + 1 fails, for both the memory limit and the SLA limit."""
    assert _brute(scn, cap, tpot, ttft, prompt) == (no, under)
    if no is None:
        dec, pre = _pair(scn, 1, prompt)
        assert not (dec.fits and pre.fits)
        assert under is None
        return
    dec, pre = _pair(scn, no, prompt)
    assert dec.fits and pre.fits
    if no < cap:
        d2, p2 = _pair(scn, no + 1, prompt)
        assert not (d2.fits and p2.fits)
    if under is None:
        d1, p1 = _pair(scn, 1, prompt)
        assert _meets(d1, p1, tpot, ttft) is False
        return
    du, pu = _pair(scn, under, prompt)
    assert _meets(du, pu, tpot, ttft) is True
    if under < cap:
        d2, p2 = _pair(scn, under + 1, prompt)
        assert _meets(d2, p2, tpot, ttft) is False


def _mono(scn: Scenario, rows: list[dict], prompt: int) -> None:
    prev_b = -1
    prev_g = None
    for row in rows:
        b = -1 if row["opt_batch"] is None else row["opt_batch"]
        assert b >= prev_b
        prev_b = b
        g = row["goodput_tok_s"]
        if g is not None and prev_g is not None:
            assert g + 1e-9 >= prev_g
        if g is not None:
            prev_g = g
        if not row["feasible"]:
            assert row["opt_batch"] is None and row["goodput_tok_s"] is None
            assert row["limiting_factor"] == "infeasible"
            continue
        dec, pre = _pair(scn, row["opt_batch"], prompt)
        assert row["goodput_tok_s"] == dec.throughput
        assert row["goodput_per_chip"] == dec.per_card
        assert row["tpot_ms"] == dec.tpot * 1e3
        assert row["ttft_ms"] == pre.ttft * 1e3
        assert row["bottleneck"] == dec.bound
        assert row["tpot_ms"] <= row["tpot_target_ms"]


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.558.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 34
    assert DEFAULT_BATCHES == (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
    assert DEFAULT_TPOT_TARGETS_MS == (5.0, 10.0, 20.0, 35.0, 50.0, 100.0)
    assert DEFAULT_PROMPT_REGIMES == (1024, 8192, 32768)
    assert "/api/insight_sla" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_sla" in slow
    assert "/api/insight_vec" in slow and "/api/insight_kv" in slow and "/api/insight_parallel" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_dense_parity_bisection_and_frontier():
    scn = _scn(batch=1)
    out = insight_sla(scn, max_tpot_ms=6.5, max_batch=32, batches=[1, 4, 8],
                      tpot_targets_ms=[6.0, 6.5, 8.0], prompt_regimes=[128, 512])
    json.dumps(out, allow_nan=False)
    s = out["summary"]
    assert out["model_id"] == "qwen3-0.6b" and out["moe"] is False and out["n_chips"] == 1
    assert out["chip"] == scn.chip.name and out["ctx"] == 128 and out["prompt"] == 128
    assert out["max_tpot_ms"] == 6.5 and out["max_ttft_ms"] is None and out["max_batch"] == 32
    assert s["limiting_factor"] == "sla_tpot" and s["sla_failed"] is None
    assert s["headline"] and s["recommendation"]
    _exact(scn, 32, 6.5, None, 128, s["max_batch_no_oom"], s["max_batch_under_sla"])
    under = s["max_batch_under_sla"]
    dec, pre = _pair(scn, under, 128)
    assert s["goodput_tok_s"] == dec.throughput
    assert s["goodput_per_chip"] == dec.per_card
    assert s["tpot_at_sla_ms"] == dec.tpot * 1e3
    assert s["ttft_at_sla_ms"] == pre.ttft * 1e3
    assert s["bottleneck"] == dec.bound
    assert s["energy_j_per_tok"] == _joules(dec)
    used, head = _hbm(dec, pre)
    assert s["hbm_used_GB"] == used and s["hbm_headroom_GB"] == head
    assert out["batches"] == sorted(set(out["batches"]))
    assert set(out["batches"]) >= {1, 4, 8, under}
    assert under not in (1, 4, 8)
    for row in out["batch_sweep"]:
        _check_row(scn, row, 128, 6.5, None)
    _mono(scn, out["sla_sweep"], 128)
    assert [r["tpot_target_ms"] for r in out["sla_sweep"]] == [6.0, 6.5, 8.0]
    assert out["sla_sweep"][1]["opt_batch"] == under
    assert out["prompt_regimes"] == [128, 512]
    for row in out["regime_sweep"]:
        no, got = _brute(scn, 32, 6.5, None, row["prompt"])
        assert (row["max_batch_no_oom"], row["max_batch_under_sla"]) == (no, got)
        assert row["limiting_factor"] in ("sla_tpot", "hbm_oom", "sla_ttft", "max_batch", "infeasible")
        if got is not None:
            d, p = _pair(scn, got, row["prompt"])
            assert row["goodput_tok_s"] == d.throughput
            assert row["goodput_per_chip"] == d.per_card
            assert row["tpot_ms"] == d.tpot * 1e3
            assert row["ttft_ms"] == p.ttft * 1e3
            assert row["sla_failed"] is None
    home = next(r for r in out["regime_sweep"] if r["prompt"] == 128)
    assert home["max_batch_under_sla"] == under
    assert home["goodput_tok_s"] == s["goodput_tok_s"]
    assert home["limiting_factor"] == s["limiting_factor"]


def test_sla_constraints_oom_and_rejection():
    scn = _scn()
    mem = insight_sla(replace(scn, mem_cap_GB=2.4), max_tpot_ms=1000.0, max_batch=32,
                      batches=[1], tpot_targets_ms=[1000.0], prompt_regimes=[128])
    sm = mem["summary"]
    assert sm["limiting_factor"] == "hbm_oom" and sm["sla_failed"] is None
    assert sm["max_batch_under_sla"] == sm["max_batch_no_oom"] < 32
    _exact(replace(scn, mem_cap_GB=2.4), 32, 1000.0, None, 128, sm["max_batch_no_oom"], sm["max_batch_under_sla"])
    _check_row(replace(scn, mem_cap_GB=2.4), mem["batch_sweep"][0], 128, 1000.0, None)

    oom = insight_sla(replace(scn, mem_cap_GB=0.05), max_tpot_ms=1000.0, max_batch=4,
                      batches=[1], tpot_targets_ms=[1000.0], prompt_regimes=[128])
    assert oom["summary"]["max_batch_no_oom"] is None
    assert oom["summary"]["max_batch_under_sla"] is None
    assert oom["summary"]["sla_failed"] == "oom"
    assert oom["summary"]["limiting_factor"] == "infeasible"
    assert oom["summary"]["goodput_tok_s"] is None
    assert oom["sla_sweep"][0]["feasible"] is False
    _check_row(replace(scn, mem_cap_GB=0.05), oom["batch_sweep"][0], 128, 1000.0, None)
    assert oom["batch_sweep"][0]["oom"] is True and oom["batch_sweep"][0]["meets_sla"] is False

    tight = insight_sla(scn, max_tpot_ms=1e-3, max_batch=4, batches=[1, 2],
                        tpot_targets_ms=[1e-3], prompt_regimes=[128])
    assert tight["summary"]["sla_failed"] == "tpot_exceeded"
    assert tight["summary"]["max_batch_no_oom"] == 4
    assert tight["summary"]["max_batch_under_sla"] is None
    assert tight["batch_sweep"][0]["meets_sla"] is False and tight["batch_sweep"][0]["feasible"] is True

    ttft = insight_sla(scn, max_tpot_ms=1000.0, max_ttft_ms=1e-3, max_batch=4, batches=[1],
                       tpot_targets_ms=[1000.0], prompt_regimes=[128])
    assert ttft["summary"]["sla_failed"] == "ttft_exceeded"
    assert ttft["summary"]["limiting_factor"] == "infeasible"
    assert ttft["summary"]["max_batch_no_oom"] == 4

    both = insight_sla(scn, max_tpot_ms=6.5, max_ttft_ms=6.2, max_batch=16, batches=[1, 4],
                       tpot_targets_ms=[6.0, 6.5, 100.0], prompt_regimes=[128])
    sb = both["summary"]
    assert sb["limiting_factor"] == "sla_ttft" and sb["sla_failed"] is None
    _exact(scn, 16, 6.5, 6.2, 128, sb["max_batch_no_oom"], sb["max_batch_under_sla"])
    nxt_d, nxt_p = _pair(scn, sb["max_batch_under_sla"] + 1, 128)
    assert nxt_d.fits and nxt_p.fits
    assert nxt_d.tpot * 1e3 <= 6.5
    assert nxt_p.ttft * 1e3 > 6.2
    _mono(scn, both["sla_sweep"], 128)
    assert both["sla_sweep"][-1]["limiting_factor"] == "sla_ttft"
    assert both["sla_sweep"][-1]["opt_batch"] == sb["max_batch_under_sla"]

    cap = insight_sla(scn, max_tpot_ms=1e6, max_batch=4, batches=[1], tpot_targets_ms=[1e6],
                      prompt_regimes=[128])
    assert cap["summary"]["limiting_factor"] == "max_batch"
    assert cap["summary"]["max_batch_under_sla"] == 4
    assert cap["summary"]["max_batch_no_oom"] == 4

    wide = insight_sla(scn, max_batch=16)
    json.dumps(wide, allow_nan=False)
    assert wide["tpot_targets_ms"] == [5.0, 10.0, 20.0, 35.0, 50.0, 100.0]
    assert wide["prompt_regimes"] == [128, 1024, 8192, 32768]
    assert wide["batches"] == [1, 2, 4, 8, 16]
    assert wide["summary"]["max_batch_under_sla"] in wide["batches"]
    _mono(scn, wide["sla_sweep"], 128)
    short = next(r for r in wide["regime_sweep"] if r["prompt"] == 128)
    long = next(r for r in wide["regime_sweep"] if r["prompt"] == 32768)
    assert long["max_batch_no_oom"] < short["max_batch_no_oom"]
    _exact(scn, 16, 35.0, None, 32768, long["max_batch_no_oom"], long["max_batch_under_sla"])
    assert wide["sla_sweep"][0]["tpot_target_ms"] == 5.0
    assert wide["sla_sweep"][0]["feasible"] is False

    bad = (
        {"max_tpot_ms": 0}, {"max_tpot_ms": -1}, {"max_tpot_ms": float("nan")},
        {"max_tpot_ms": float("inf")}, {"max_tpot_ms": True}, {"max_tpot_ms": "35"},
        {"max_ttft_ms": 0}, {"max_ttft_ms": -2}, {"max_ttft_ms": float("nan")},
        {"max_ttft_ms": True}, {"max_batch": 0}, {"max_batch": -1}, {"max_batch": True},
        {"max_batch": 1.5}, {"max_batch": SERVING_MAX + 1}, {"batches": []}, {"batches": [0]},
        {"batches": [True]}, {"batches": "1,2"}, {"batches": [1, 100], "max_batch": 8},
        {"tpot_targets_ms": []}, {"tpot_targets_ms": [0]}, {"tpot_targets_ms": [-1]},
        {"tpot_targets_ms": [float("nan")]}, {"tpot_targets_ms": [float("inf")]},
        {"prompt_regimes": []}, {"prompt_regimes": [0]}, {"prompt_regimes": [-1]},
        {"prompt_regimes": [True]}, {"prompt_regimes": [1.5]},
    )
    base = {"max_batch": 4, "batches": [1], "tpot_targets_ms": [35.0], "prompt_regimes": [128],
            "max_tpot_ms": 35.0}
    for kw in bad:
        try:
            insight_sla(scn, **{**base, **kw})
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        insight_sla(_scn("wan2.1-1.3b"), max_batch=1, batches=[1], tpot_targets_ms=[35.0], prompt_regimes=[8])
    except ValueError as exc:
        assert "autoregressive" in str(exc)
    else:
        raise AssertionError("a non-LLM must be rejected")
    try:
        insight_sla(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")


def test_moe_matches_evaluate():
    scn = _scn("ling-3.0-tiny", batch=1, ctx=64, prompt=64)
    out = insight_sla(scn, max_tpot_ms=50.0, max_batch=4, batches=[1, 2, 4],
                      tpot_targets_ms=[10.0, 50.0, 200.0], prompt_regimes=[64, 256])
    json.dumps(out, allow_nan=False)
    assert out["moe"] is True
    s = out["summary"]
    _exact(scn, 4, 50.0, None, 64, s["max_batch_no_oom"], s["max_batch_under_sla"])
    for row in out["batch_sweep"]:
        _check_row(scn, row, 64, 50.0, None)
    _mono(scn, out["sla_sweep"], 64)
    assert out["sla_sweep"][0]["feasible"] is False
    assert out["sla_sweep"][0]["limiting_factor"] == "infeasible"
    assert out["sla_sweep"][1]["feasible"] is True
    assert out["sla_sweep"][1]["goodput_tok_s"] <= out["sla_sweep"][2]["goodput_tok_s"]
    for row in out["regime_sweep"]:
        no, got = _brute(scn, 4, 50.0, None, row["prompt"])
        assert (row["max_batch_no_oom"], row["max_batch_under_sla"]) == (no, got)


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-0.6b", "serving": {"batch": 1, "ctx": 128, "prompt": 128}},
            "max_tpot_ms": 6.5, "max_batch": 16, "batches": [1, 4, 8],
            "tpot_targets_ms": [6.0, 6.5, 20.0], "prompt_regimes": [128]}
    status, raw = serve.respond("POST", "/api/insight_sla", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-0.6b" and payload["hash"]
    assert payload["summary"]["limiting_factor"] == "sla_tpot"
    ref_d, ref_p = _pair(_scn(), payload["summary"]["max_batch_under_sla"], 128)
    assert payload["summary"]["goodput_tok_s"] == ref_d.throughput
    assert payload["summary"]["tpot_at_sla_ms"] == ref_d.tpot * 1e3
    assert payload["summary"]["ttft_at_sla_ms"] == ref_p.ttft * 1e3
    hit = next(r for r in payload["batch_sweep"] if r["batch"] == 1)
    one_d, one_p = _pair(_scn(), 1, 128)
    assert hit["tpot_ms"] == one_d.tpot * 1e3
    assert hit["ttft_ms"] == one_p.ttft * 1e3
    assert hit["throughput_tok_s"] == one_d.throughput
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"max_tpot_ms": 0}',
        b'{"max_tpot_ms": -1}',
        b'{"max_tpot_ms": true}',
        b'{"max_tpot_ms": "35"}',
        b'{"max_tpot_ms": NaN}',
        b'{"max_tpot_ms": Infinity}',
        b'{"max_tpot_ms": 1e999}',
        b'{"max_ttft_ms": 0}',
        b'{"max_ttft_ms": -5}',
        b'{"max_ttft_ms": true}',
        b'{"max_ttft_ms": "1"}',
        b'{"max_ttft_ms": NaN}',
        b'{"max_batch": 0}',
        b'{"max_batch": -3}',
        b'{"max_batch": 1.5}',
        b'{"max_batch": true}',
        b'{"max_batch": "8"}',
        b'{"batches": []}',
        b'{"batches": [0]}',
        b'{"batches": [-1]}',
        b'{"batches": [true]}',
        b'{"batches": [1.5]}',
        b'{"batches": "1,2"}',
        b'{"batches": [1, 99999]}',
        b'{"max_batch": 8, "batches": [16]}',
        b'{"tpot_targets_ms": []}',
        b'{"tpot_targets_ms": [0]}',
        b'{"tpot_targets_ms": [-1]}',
        b'{"tpot_targets_ms": [NaN]}',
        b'{"tpot_targets_ms": [Infinity]}',
        b'{"tpot_targets_ms": ["5"]}',
        b'{"prompt_regimes": []}',
        b'{"prompt_regimes": [0]}',
        b'{"prompt_regimes": [-1]}',
        b'{"prompt_regimes": [true]}',
        b'{"prompt_regimes": [1.5]}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"phase": "prefill", "batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "qwen3-0.6b", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
        b'{"max_batch": 16777217}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_sla", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-sla", "--model", "qwen3-0.6b",
         "--ctx", "128", "--prompt", "128", "--batch", "1", "--max-tpot-ms", "6.5",
         "--max-batch", "16", "--batches", "1,8", "--tpot-targets", "6.5,20",
         "--prompt-regimes", "128", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-0.6b"
    assert got["summary"]["limiting_factor"] == "sla_tpot"
    assert got["summary"]["goodput_tok_s"] == payload["summary"]["goodput_tok_s"]
    assert [p["tpot_target_ms"] for p in got["sla_sweep"]] == [6.5, 20.0]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-sla", "--model", "qwen3-0.6b",
         "--ctx", "128", "--prompt", "128", "--batch", "1", "--max-tpot-ms", "35",
         "--max-batch", "4", "--batches", "1,4", "--tpot-targets", "35", "--prompt-regimes", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-0.6b" in human.stdout and "建议" in human.stdout and "tok/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-sla", "--model", "not-a-model",
         "--max-batch", "1", "--batches", "1", "--tpot-targets", "35", "--prompt-regimes", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-sla", "--model", "qwen3-0.6b",
         "--max-tpot-ms", "0", "--max-batch", "1", "--batches", "1", "--tpot-targets", "1",
         "--prompt-regimes", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_sla", data=json.dumps(body).encode("utf-8"),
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
    assert live["model_id"] == "qwen3-0.6b"
    assert live["summary"]["goodput_tok_s"] == payload["summary"]["goodput_tok_s"]
    assert live["summary"]["max_batch_under_sla"] == payload["summary"]["max_batch_under_sla"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
