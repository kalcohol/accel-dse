"""0.543: quantization and precision tradeoff is real evaluate() sweeps.

Every reported latency, token rate and HBM figure matches a direct
evaluate() of the same formats_override or scaled chip rates. Bad API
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
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.evaluate import evaluate
from accel_dse.core.quant_insight import (DEFAULT_COMPUTE_PRESET, DEFAULT_COMPUTE_RATIOS, DEFAULT_CTX_POINTS,
                                         DEFAULT_KV_DTYPES, PRESETS, insight_quant)
from accel_dse.core.scenario import SERVING_MAX, Scenario, Serving
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
GB = 1e9
_J_KEYS = ("energy_j_per_tok", "j_per_tok", "J_per_tok", "J_per_unit", "j_per_unit")
_WEIGHT_ROLES = ("attn", "mlp", "expert", "shared_expert", "router", "embed", "lm_head",
                 "mtp", "ngram", "other", "kv_a", "vision")
_WIDE = ("bf16", "fp16", "fp32")


def _scn(mid: str = "qwen3-0.6b", cap: float = 0.0, batch: int = 1, ctx: int = 128,
         prompt: int = 128) -> Scenario:
    scn = Scenario(model=mid, serving=Serving(phase="decode", batch=batch, ctx=ctx, prompt=prompt))
    if cap:
        scn = replace(scn, mem_cap_GB=cap)
    return scn


def _roles(model):
    roles = []
    for key, _rf in model.formats:
        if key in ("act", "kv", "state") or key.startswith("act_"):
            continue
        roles.append(key)
    for role in _WEIGHT_ROLES:
        if role not in roles:
            roles.append(role)
    acts = [key for key, _rf in model.formats if key.startswith("act_")]
    return roles, acts


def _preset_scn(scn: Scenario, weight: str, act: str, kv: str) -> Scenario:
    model = get_model(scn.model)
    fo = dict(scn.formats_override)
    roles, acts = _roles(model)
    for role in roles:
        fo[role] = weight
    fo["act"] = act
    fo["kv"] = kv
    for role in acts:
        fo[role] = act
    return replace(scn, formats_override=tuple(sorted(fo.items())))


def _kv_scn(scn: Scenario, kv: str, ctx: int) -> Scenario:
    sv = scn.serving
    out = scn if sv.phase == "decode" and sv.ctx == ctx else replace(
        scn, serving=replace(sv, phase="decode", ctx=ctx))
    fo = dict(out.formats_override)
    fo["kv"] = kv
    return replace(out, formats_override=tuple(sorted(fo.items())))


def _scaled(chip, weight: str, act: str, ratio: float):
    names = [n for n, _r in chip.formats.rates if n in (weight, act)]
    if not names:
        names = [n for n, _r in chip.formats.rates if n not in _WIDE]
    if ratio == 1.0 or not names:
        return chip
    want = set(names)
    rates = tuple((n, (r * ratio if n in want else r)) for n, r in chip.formats.rates)
    mixed = tuple((w, a, (r * ratio if (w in want or a in want) else r))
                  for w, a, r in chip.formats.mixed)
    return replace(chip, formats=replace(chip.formats, rates=rates, mixed=mixed))


def _pair(scn: Scenario):
    base = scn.colocated()

    def one(phase: str):
        sv = replace(base.serving, phase=phase)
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
        if math_finite(v):
            return float(v)
    box = getattr(r, "energy", None)
    if isinstance(box, dict):
        for name in _J_KEYS:
            v = box.get(name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if math_finite(v):
                return float(v)
    return None


def math_finite(v) -> bool:
    x = float(v)
    return x == x and x not in (float("inf"), float("-inf"))


def _check_metrics(row: dict, dec, pre) -> None:
    used, head = _hbm(dec, pre)
    kv = sum(s.mem.kv_total for s in dec.stages) / GB
    assert row["tpot_ms"] == dec.tpot * 1e3
    assert row["ttft_ms"] == pre.ttft * 1e3
    assert row["decode_tok_s"] == dec.throughput
    assert row["prefill_tok_s"] == pre.throughput
    assert row["hbm_used_GB"] == used
    assert row["hbm_headroom_GB"] == head
    assert row["bottleneck"] == dec.bound
    assert row["feasible"] is (dec.fits and pre.fits)
    assert row["oom"] is (not dec.fits or not pre.fits)
    assert row["energy_j_per_tok"] == _joules(dec)
    if "weights_GB" in row:
        assert row["weights_GB"] == _tight(dec).stored_w / GB
        assert row["kv_GB"] == kv
    if "tok_s_per_chip" in row:
        assert row["tok_s_per_chip"] == dec.per_card


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.559.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 34
    assert DEFAULT_COMPUTE_RATIOS == (1.0, 1.5, 2.0, 3.0, 4.0)
    assert DEFAULT_KV_DTYPES == ("bf16", "fp8", "int8")
    assert DEFAULT_CTX_POINTS == (4096, 16384, 32768, 65536, 131072)
    assert DEFAULT_COMPUTE_PRESET == "W8A8-FP8"
    assert [p[0] for p in PRESETS] == ["BF16", "W8A8-FP8", "W8A8-INT8", "W8A16", "W4A16", "W4A8-FP8", "W4A4-FP4"]
    assert PRESETS[-1][1:] == ("nvfp4", "nvfp4", "nvfp4")
    assert "/api/insight_quant" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_quant" in slow
    assert "/api/insight_sla" in slow and "/api/insight_kv" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_dense_parity_precision_compute_and_kv():
    scn = _scn()
    presets = ["BF16", "W8A8-FP8", "W4A16"]
    out = insight_quant(scn, presets=presets, compute_ratios=[1.0, 2.0],
                        kv_dtypes=["bf16", "fp8"], ctx_points=[128, 512], speedup_pct=10.0)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == "qwen3-0.6b" and out["moe"] is False and out["n_chips"] == 1
    assert out["chip"] == scn.chip.name and out["ctx"] == 128 and out["prompt"] == 128
    assert out["presets"] == presets and out["compute_preset"] == "W8A8-FP8"
    base_d, base_p = _pair(scn)
    _check_metrics(out["baseline"], base_d, base_p)
    assert out["baseline"]["weight_dtype"] == "bf16"
    assert out["baseline"]["act_dtype"] == "bf16"
    assert out["baseline"]["kv_dtype"] == "bf16"
    assert out["baseline"]["limiting_factor"] == base_d.bound
    names = {p[0]: p for p in PRESETS}
    for row in out["precision_sweep"]:
        _n, w, a, kv = names[row["name"]]
        dec, pre = _pair(_preset_scn(scn, w, a, kv))
        _check_metrics(row, dec, pre)
        assert row["weight_dtype"] == w and row["act_dtype"] == a and row["kv_dtype"] == kv
        assert row["speedup_vs_baseline"] == dec.throughput / base_d.throughput
        used, _head = _hbm(dec, pre)
        base_used, _bh = _hbm(base_d, base_p)
        assert row["hbm_reduction_GB"] == base_used - used
    w8 = next(r for r in out["precision_sweep"] if r["name"] == "W8A8-FP8")
    target = _preset_scn(scn, "fp8", "fp8", "fp8")
    one_d = one_p = None
    for row in out["compute_ratio_sweep"]:
        chip = _scaled(scn.chip, "fp8", "fp8", row["ratio"])
        dec, pre = _pair(replace(target, chip=chip))
        _check_metrics(row, dec, pre)
        assert row["prefill_bottleneck"] == pre.bound
        if row["ratio"] == 1.0:
            one_d, one_p = dec, pre
            assert row["tpot_ms"] == w8["tpot_ms"]
            assert row["decode_tok_s"] == w8["decode_tok_s"]
    assert one_d is not None
    for row in out["compute_ratio_sweep"]:
        chip = _scaled(scn.chip, "fp8", "fp8", row["ratio"])
        dec, pre = _pair(replace(target, chip=chip))
        assert row["tpot_speedup_vs_1x"] == one_d.tpot / dec.tpot
        assert row["ttft_speedup_vs_1x"] == one_p.ttft / pre.ttft
        assert row["decode_speedup_vs_1x"] == dec.throughput / one_d.throughput
    bf16_at = {}
    for row in out["kv_precision_sweep"]:
        dec, pre = _pair(_kv_scn(scn, row["kv_dtype"], row["ctx"]))
        _check_metrics(row, dec, pre)
        if row["kv_dtype"] == "bf16":
            bf16_at[row["ctx"]] = (dec, pre, row)
    for row in out["kv_precision_sweep"]:
        dec, pre = _pair(_kv_scn(scn, row["kv_dtype"], row["ctx"]))
        bd, bp, brow = bf16_at[row["ctx"]]
        assert row["speedup_vs_bf16"] == dec.throughput / bd.throughput
        used, _h = _hbm(dec, pre)
        bused, _bh = _hbm(bd, bp)
        assert row["hbm_reduction_GB"] == bused - used
        assert row["capacity_unlock"] is (row["feasible"] and not brow["feasible"])
    s = out["summary"]
    assert s["headline"] and s["recommendation"]
    feas = [r for r in out["precision_sweep"] if r["feasible"]]
    best = max(feas, key=lambda r: r["decode_tok_s"])
    lean = min(feas, key=lambda r: r["hbm_used_GB"])
    assert s["best_precision"] == best["name"]
    assert s["best_decode_tok_s"] == best["decode_tok_s"]
    assert s["lowest_hbm_precision"] == lean["name"]
    assert s["lowest_hbm_GB"] == lean["hbm_used_GB"]
    assert s["decode_scaling"] in ("compute_bound", "memory_bound")
    assert s["prefill_scaling"] in ("compute_bound", "memory_bound")
    assert s["baseline_decode_tok_s"] == base_d.throughput


def test_oom_fp4_alias_and_rejection():
    scn = _scn()
    oom = insight_quant(replace(scn, mem_cap_GB=0.05), presets=["BF16", "W4A16"],
                        compute_ratios=[1.0], kv_dtypes=["bf16"], ctx_points=[128])
    json.dumps(oom, allow_nan=False)
    assert oom["baseline"]["oom"] is True and oom["baseline"]["feasible"] is False
    dec, pre = _pair(replace(scn, mem_cap_GB=0.05))
    _check_metrics(oom["baseline"], dec, pre)
    assert oom["summary"]["best_precision"] in (None, "W4A16", "BF16")

    alias = insight_quant(scn, presets=[{"name": "fp4-alias", "weight_dtype": "fp4",
                                         "act_dtype": "fp4", "kv_dtype": "fp4"}],
                          compute_ratios=[1.0], compute_preset="fp4-alias",
                          kv_dtypes=["bf16"], ctx_points=[128])
    row = alias["precision_sweep"][0]
    assert row["weight_dtype"] == "nvfp4" and row["act_dtype"] == "nvfp4" and row["kv_dtype"] == "nvfp4"
    dec, pre = _pair(_preset_scn(scn, "nvfp4", "nvfp4", "nvfp4"))
    _check_metrics(row, dec, pre)

    long_p = insight_quant(_scn(prompt=2048), presets=["W8A8-FP8"], compute_ratios=[1.0, 2.0],
                           kv_dtypes=["bf16"], ctx_points=[128])
    one = next(r for r in long_p["compute_ratio_sweep"] if r["ratio"] == 1.0)
    two = next(r for r in long_p["compute_ratio_sweep"] if r["ratio"] == 2.0)
    target = _preset_scn(_scn(prompt=2048), "fp8", "fp8", "fp8")
    d1, p1 = _pair(target)
    d2, p2 = _pair(replace(target, chip=_scaled(target.chip, "fp8", "fp8", 2.0)))
    assert one["ttft_ms"] == p1.ttft * 1e3 and two["ttft_ms"] == p2.ttft * 1e3
    assert one["tpot_ms"] == d1.tpot * 1e3 and two["tpot_ms"] == d2.tpot * 1e3
    if p1.bound == "MAC":
        assert two["ttft_ms"] < one["ttft_ms"]
        assert long_p["summary"]["prefill_scaling"] == "compute_bound"

    bad = (
        {"presets": []}, {"presets": ["nope"]}, {"presets": "BF16"},
        {"presets": [{"name": "x"}]},
        {"presets": [{"name": "x", "weight_dtype": "fp8", "act_dtype": "fp8", "kv_dtype": "fp8", "nope": 1}]},
        {"compute_ratios": []}, {"compute_ratios": [0]}, {"compute_ratios": [-1]},
        {"compute_ratios": [float("nan")]}, {"compute_ratios": [float("inf")]},
        {"compute_ratios": [True]}, {"compute_ratios": "1,2"},
        {"compute_preset": ""}, {"compute_preset": 1},
        {"kv_dtypes": []}, {"kv_dtypes": ["nope"]}, {"kv_dtypes": [1]},
        {"ctx_points": []}, {"ctx_points": [0]}, {"ctx_points": [-1]},
        {"ctx_points": [True]}, {"ctx_points": [1.5]}, {"ctx_points": [SERVING_MAX + 1]},
        {"speedup_pct": -1}, {"speedup_pct": float("nan")}, {"speedup_pct": True},
    )
    base = {"presets": ["BF16"], "compute_ratios": [1.0], "kv_dtypes": ["bf16"], "ctx_points": [128]}
    for kw in bad:
        try:
            insight_quant(scn, **{**base, **kw})
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        insight_quant(_scn("wan2.1-1.3b"), presets=["BF16"], compute_ratios=[1.0],
                      kv_dtypes=["bf16"], ctx_points=[8])
    except ValueError as exc:
        assert "autoregressive" in str(exc)
    else:
        raise AssertionError("a non-LLM must be rejected")
    try:
        insight_quant(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")


def test_moe_matches_evaluate():
    scn = _scn("ling-3.0-tiny", batch=1, ctx=64, prompt=64)
    out = insight_quant(scn, presets=["BF16", "W8A8-FP8", "W4A8-FP8"], compute_ratios=[1.0, 2.0],
                        kv_dtypes=["bf16", "int8"], ctx_points=[64, 256])
    json.dumps(out, allow_nan=False)
    assert out["moe"] is True
    base_d, base_p = _pair(scn)
    _check_metrics(out["baseline"], base_d, base_p)
    names = {p[0]: p for p in PRESETS}
    for row in out["precision_sweep"]:
        _n, w, a, kv = names[row["name"]]
        dec, pre = _pair(_preset_scn(scn, w, a, kv))
        _check_metrics(row, dec, pre)
        assert row["speedup_vs_baseline"] == dec.throughput / base_d.throughput
    target = _preset_scn(scn, "fp8", "fp8", "fp8")
    for row in out["compute_ratio_sweep"]:
        dec, pre = _pair(replace(target, chip=_scaled(scn.chip, "fp8", "fp8", row["ratio"])))
        _check_metrics(row, dec, pre)
    for row in out["kv_precision_sweep"]:
        dec, pre = _pair(_kv_scn(scn, row["kv_dtype"], row["ctx"]))
        _check_metrics(row, dec, pre)


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-0.6b", "serving": {"batch": 1, "ctx": 128, "prompt": 128}},
            "presets": ["BF16", "W8A8-FP8"], "compute_ratios": [1.0, 2.0],
            "kv_dtypes": ["bf16", "fp8"], "ctx_points": [128], "speedup_pct": 10.0}
    status, raw = serve.respond("POST", "/api/insight_quant", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-0.6b" and payload["hash"]
    ref_d, ref_p = _pair(_scn())
    assert payload["baseline"]["tpot_ms"] == ref_d.tpot * 1e3
    assert payload["baseline"]["ttft_ms"] == ref_p.ttft * 1e3
    assert payload["baseline"]["decode_tok_s"] == ref_d.throughput
    hit = next(r for r in payload["precision_sweep"] if r["name"] == "W8A8-FP8")
    q_d, q_p = _pair(_preset_scn(_scn(), "fp8", "fp8", "fp8"))
    assert hit["tpot_ms"] == q_d.tpot * 1e3
    assert hit["decode_tok_s"] == q_d.throughput
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"presets": []}',
        b'{"presets": ["nope"]}',
        b'{"presets": "BF16"}',
        b'{"presets": [1]}',
        b'{"compute_ratios": []}',
        b'{"compute_ratios": [0]}',
        b'{"compute_ratios": [-1]}',
        b'{"compute_ratios": [true]}',
        b'{"compute_ratios": ["1"]}',
        b'{"compute_ratios": [NaN]}',
        b'{"compute_ratios": [Infinity]}',
        b'{"compute_preset": 1}',
        b'{"compute_preset": ""}',
        b'{"kv_dtypes": []}',
        b'{"kv_dtypes": ["nope"]}',
        b'{"kv_dtypes": [1]}',
        b'{"ctx_points": []}',
        b'{"ctx_points": [0]}',
        b'{"ctx_points": [-1]}',
        b'{"ctx_points": [true]}',
        b'{"ctx_points": [1.5]}',
        b'{"speedup_pct": -1}',
        b'{"speedup_pct": true}',
        b'{"speedup_pct": "10"}',
        b'{"speedup_pct": NaN}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"phase": "prefill", "batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "qwen3-0.6b", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_quant", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-quant", "--model", "qwen3-0.6b",
         "--ctx", "128", "--prompt", "128", "--batch", "1", "--presets", "BF16,W8A8-FP8",
         "--compute-ratios", "1,2", "--kv-dtypes", "bf16,fp8", "--ctx-points", "128", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-0.6b"
    assert got["baseline"]["decode_tok_s"] == payload["baseline"]["decode_tok_s"]
    assert [p["name"] for p in got["precision_sweep"]] == ["BF16", "W8A8-FP8"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-quant", "--model", "qwen3-0.6b",
         "--ctx", "128", "--prompt", "128", "--batch", "1", "--presets", "BF16,W4A16",
         "--compute-ratios", "1", "--kv-dtypes", "bf16", "--ctx-points", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-0.6b" in human.stdout and "建议" in human.stdout and "tok/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-quant", "--model", "not-a-model",
         "--presets", "BF16", "--compute-ratios", "1", "--kv-dtypes", "bf16", "--ctx-points", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-quant", "--model", "qwen3-0.6b",
         "--compute-ratios", "0", "--presets", "BF16", "--kv-dtypes", "bf16", "--ctx-points", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_quant", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_quant", data=b'{"compute_ratios": [0]}',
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
    assert live["model_id"] == "qwen3-0.6b"
    assert live["baseline"]["decode_tok_s"] == payload["baseline"]["decode_tok_s"]
    assert live["summary"]["best_precision"] == payload["summary"]["best_precision"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

