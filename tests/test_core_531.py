"""0.531: KV-cache and context-length scaling is a real evaluate() bisection.

Capacity limits are the largest context or batch that still fits. The KV
crossover is the shortest context whose decode KV traffic catches weight
traffic. KV dtype rows use formats_override. No fitted curve.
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
from accel_dse.core.kv_insight import DEFAULT_CTX_POINTS, KV_DTYPES, kv_insight
from accel_dse.core.scenario import SERVING_MAX, Scenario, Serving
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
GIB = 1024.0 * 1024.0 * 1024.0
CTX = (512, 1024, 2048, 8192, 65536)
DTYPES = ("bf16", "fp8", "int4")


def _scn(mid: str, ctx: int = 1024, batch: int = 1, cap: float = 0.0, phase: str = "decode") -> Scenario:
    scn = Scenario(model=mid, serving=Serving(phase=phase, batch=batch, ctx=ctx, prompt=min(ctx, 512) or 128))
    if cap:
        scn = replace(scn, mem_cap_GB=cap)
    return scn


def _at(scn: Scenario, ctx: int, batch: int | None = None, kv: str | None = None) -> Scenario:
    sv = scn.serving
    b = sv.batch if batch is None else batch
    out = scn if sv.phase == "decode" and sv.ctx == ctx and sv.batch == b else replace(
        scn, serving=replace(sv, phase="decode", ctx=ctx, batch=b))
    if kv and kv != dict(scn.formats_override).get("kv", get_model(scn.model).kv_fmt):
        fo = dict(out.formats_override)
        fo["kv"] = kv
        out = replace(out, formats_override=tuple(sorted(fo.items())))
    return out


def _kv(r) -> float:
    return sum(s.mem.kv_total for s in r.stages)


def _traffic(r) -> tuple[float, float]:
    kv = sum(s.dram["kv_read"] + s.dram["kv_write"] for s in r.stages)
    wt = sum(s.dram["weights"] for s in r.stages)
    return kv, wt


def _ctx_bound(scn: Scenario, n: int, kv: str | None = None) -> None:
    hi = get_model(scn.model).max_ctx
    assert n is not None and hi
    assert evaluate(_at(scn, n, kv=kv)).fits is True
    if n < hi:
        assert evaluate(_at(scn, n + 1, kv=kv)).fits is False
    else:
        assert n == hi


def _batch_bound(scn: Scenario, n: int, kv: str | None = None) -> None:
    assert n is not None and n < SERVING_MAX
    assert evaluate(_at(scn, scn.serving.ctx, n, kv)).fits is True
    assert evaluate(_at(scn, scn.serving.ctx, n + 1, kv)).fits is False


def _cross_bound(scn: Scenario, n, kv: str | None = None) -> None:
    hi = get_model(scn.model).max_ctx
    top = _traffic(evaluate(_at(scn, hi, kv=kv)))
    if top[0] < top[1]:
        assert n is None
        return
    assert n is not None
    lo = _traffic(evaluate(_at(scn, n, kv=kv)))
    assert lo[0] >= lo[1]
    if n > 0:
        prev = _traffic(evaluate(_at(scn, n - 1, kv=kv)))
        assert prev[0] < prev[1]


def test_version_catalog_rules():
    assert __version__ == "0.567.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8
    assert DEFAULT_CTX_POINTS == (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
    assert KV_DTYPES == ("bf16", "fp16", "fp8", "int8", "int4")


def test_three_architectures():
    cases = (
        ("qwen3-32b", 0.0, 0.0),
        ("deepseek-v3", 680.0, 0.0),
        ("qwen3-next-80b-a3b", 165.0, 1.0),
    )
    for mid, cap, state_min in cases:
        scn = _scn(mid, cap=cap)
        fresh = evaluate(scn)
        out = kv_insight(scn, ctx_points=CTX, kv_dtypes=DTYPES)
        mem, dec = out["memory"], out["decode"]
        assert out["model"] == mid and out["phase"] == "decode" and out["kv_dtype"] == "bf16"
        assert mem["fits"] is True and fresh.fits is True
        assert mem["kv_gb"] == _kv(fresh) / GIB
        assert mem["total_gb"] == fresh.stages[0].mem.dram_need / GIB
        assert mem["mem_cap_gb"] == fresh.stages[0].mem.dram_cap / GIB
        assert mem["headroom_gb"] == (fresh.stages[0].mem.dram_cap - fresh.stages[0].mem.dram_need) / GIB
        assert mem["weights_gb"] == fresh.stages[0].mem.stored_w / GIB
        assert abs(mem["weights_gb"] + mem["kv_gb"] + mem["state_gb"] + mem["act_gb"] + mem["reserve_gb"]
                   - mem["total_gb"]) <= 1e-9
        assert dec["step_ms"] == fresh.step * 1e3
        assert dec["tok_per_s"] == fresh.throughput
        assert dec["bound"] == fresh.bound
        kv_b, wt_b = _traffic(fresh)
        assert dec["kv_traffic_gb"] == kv_b / GIB and dec["weight_traffic_gb"] == wt_b / GIB
        hi = evaluate(_at(scn, scn.serving.ctx + 1))
        assert abs(mem["kv_bytes_per_tok"] - (_kv(hi) - _kv(fresh))) <= 1e-6
        assert mem["kv_bytes_per_tok"] > 0
        assert mem["state_bytes_per_seq"] == fresh.stages[0].mem.state_total
        if state_min:
            assert mem["state_bytes_per_seq"] >= state_min
        else:
            assert mem["state_bytes_per_seq"] == 0.0
        wide = evaluate(_at(scn, scn.serving.ctx + 1024))
        assert abs(_kv(wide) - _kv(fresh) - mem["kv_bytes_per_tok"] * 1024) <= 1.0
        assert wide.stages[0].mem.state_total == fresh.stages[0].mem.state_total
        kvs = [p["kv_gb"] for p in out["ctx_sweep"]]
        assert [p["ctx"] for p in out["ctx_sweep"]] == list(CTX)
        for a, b in zip(kvs, kvs[1:]):
            assert b >= a - 1e-12
        assert kvs[-1] > kvs[0]
        for p in out["ctx_sweep"]:
            assert p["exceeds_model_max_ctx"] is (p["ctx"] > get_model(mid).max_ctx)
            got = evaluate(_at(scn, p["ctx"]))
            assert p["fits"] is got.fits
            assert p["kv_gb"] == _kv(got) / GIB
            assert p["step_ms"] == got.step * 1e3
        _ctx_bound(scn, out["max_ctx_at_batch"])
        _batch_bound(scn, out["max_batch_at_ctx"])
        _cross_bound(scn, out["kv_crossover_ctx"])
        rows = {r["kv_dtype"]: r for r in out["kv_dtype_sweep"]}
        assert set(rows) == set(DTYPES)
        bf, fp8, i4 = rows["bf16"], rows["fp8"], rows["int4"]
        assert i4["kv_gb"] < fp8["kv_gb"] < bf["kv_gb"]
        assert i4["step_ms"] <= fp8["step_ms"] <= bf["step_ms"]
        assert i4["max_ctx_at_batch"] >= fp8["max_ctx_at_batch"] >= bf["max_ctx_at_batch"]
        assert i4["max_batch_at_ctx"] >= fp8["max_batch_at_ctx"] >= bf["max_batch_at_ctx"]
        assert i4["speedup_vs_baseline"] >= fp8["speedup_vs_baseline"] >= 1.0 - 1e-12
        assert bf["max_ctx_at_batch"] == out["max_ctx_at_batch"]
        assert bf["max_batch_at_ctx"] == out["max_batch_at_ctx"]
        assert bf["kv_crossover_ctx"] == out["kv_crossover_ctx"]
        assert abs(bf["speedup_vs_baseline"] - 1.0) <= 1e-12
        for kv, row in rows.items():
            _ctx_bound(scn, row["max_ctx_at_batch"], kv)
            _batch_bound(scn, row["max_batch_at_ctx"], kv)
            _cross_bound(scn, row["kv_crossover_ctx"], kv)
    try:
        kv_insight(_scn("wan2.1-1.3b", ctx=16, phase="prefill"))
    except ValueError as exc:
        assert "autoregressive" in str(exc)
    else:
        raise AssertionError("a non-LLM must be rejected")


def test_crossover_on_small_gqa():
    scn = _scn("qwen3-0.6b", ctx=4096)
    out = kv_insight(scn)
    assert out["kv_crossover_ctx"] is not None
    assert out["max_ctx_bounded_by"] == "model_max_ctx"
    assert out["max_ctx_at_batch"] == get_model("qwen3-0.6b").max_ctx
    _cross_bound(scn, out["kv_crossover_ctx"])
    assert [p["ctx"] for p in out["ctx_sweep"]] == list(DEFAULT_CTX_POINTS)
    assert [r["kv_dtype"] for r in out["kv_dtype_sweep"]] == list(KV_DTYPES)
    rows = {r["kv_dtype"]: r for r in out["kv_dtype_sweep"]}
    assert rows["fp16"]["kv_gb"] == rows["bf16"]["kv_gb"]
    assert rows["fp16"]["step_ms"] == rows["bf16"]["step_ms"]
    assert rows["int4"]["kv_gb"] < rows["fp8"]["kv_gb"] <= rows["bf16"]["kv_gb"]
    assert rows["int4"]["step_ms"] <= rows["fp8"]["step_ms"] <= rows["bf16"]["step_ms"]
    for p in out["ctx_sweep"]:
        assert p["exceeds_model_max_ctx"] is (p["ctx"] > 40960)


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-0.6b", "serving": {
        "phase": "prefill", "batch": 1, "ctx": 512, "prompt": 128}},
            "ctx_points": [512, 2048], "kv_dtypes": ["bf16", "int4"]}
    status, raw = serve.respond("POST", "/api/insight_kv", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["phase"] == "decode" and payload["requested_phase"] == "prefill"
    assert payload["ctx"] == 512 and payload["hash"]
    ref = evaluate(_scn("qwen3-0.6b", ctx=512))
    assert payload["decode"]["step_ms"] == ref.step * 1e3
    assert payload["kv_dtype_sweep"][1]["kv_dtype"] == "int4"
    assert payload["kv_dtype_sweep"][1]["kv_gb"] < payload["kv_dtype_sweep"][0]["kv_gb"]
    bad = (
        b"[]",
        b"{",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"ctx_points": "512"}',
        b'{"ctx_points": [true]}',
        b'{"ctx_points": [1.5]}',
        b'{"kv_dtypes": []}',
        b'{"kv_dtypes": ["nope"]}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"phase": "prefill", "batch": 1, "prompt": 8}}}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_kv", raw_body)
        assert status == 400, (raw_body, status, raw)
    assert "/api/insight_kv" in serve.POST_ROUTES
    assert "/api/insight_kv" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-kv", "--model", "qwen3-0.6b",
         "--phase", "decode", "--ctx", "512", "--prompt", "128", "--batch", "1",
         "--ctx-points", "512,2048", "--kv-dtypes", "bf16,fp8", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model"] == "qwen3-0.6b" and got["decode"]["step_ms"] == payload["decode"]["step_ms"]
    assert [r["kv_dtype"] for r in got["kv_dtype_sweep"]] == ["bf16", "fp8"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-kv", "--model", "qwen3-0.6b",
         "--phase", "decode", "--ctx", "512", "--prompt", "128", "--batch", "1",
         "--ctx-points", "512", "--kv-dtypes", "bf16"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-0.6b" in human.stdout and "显存" in human.stdout and "max_ctx" in human.stdout
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_kv", data=json.dumps(body).encode("utf-8"),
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
    assert live["model"] == "qwen3-0.6b" and live["decode"]["step_ms"] == payload["decode"]["step_ms"]
    assert live["max_ctx_at_batch"] == payload["max_ctx_at_batch"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
