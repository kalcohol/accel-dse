"""0.527: Vector ALU and SFU sizing is a real evaluate() sweep.

Knees are the smallest throughput whose step stays within +5% / +10% of
that axis's infinite-throughput limit. Op families come from the same
engine pass. No fitted curve.
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from accel_dse import __version__
from accel_dse.core.catalog import entries
from accel_dse.core.evaluate import evaluate
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core import vector_rules as vr
from accel_dse.core.vec_insight import _with_lanes, _with_sfu, vec_breakdown, vec_insight
from accel_dse import serve
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]


def _scn(phase: str = "prefill") -> Scenario:
    sv = Serving(phase=phase, batch=1, ctx=128, prompt=128)
    scn = Scenario(model="qwen3-0.6b", serving=sv)
    return scn.replace("chip", replace(scn.chip, vector_lanes=32, sfu_per_cycle=4.0))


def _fresh(scn: Scenario, axis: str, per) -> float:
    ch = _with_lanes(scn.chip, per) if axis == "vec" else _with_sfu(scn.chip, per)
    return evaluate(scn.replace("chip", ch)).step * 1e3


def _families_ok(bd: dict) -> None:
    assert abs(bd["rows_vec_s"] - bd["stage_vec_s"]) <= 1e-6 * max(bd["stage_vec_s"], 1e-12)
    for name in ("mlp_mul", "norm", "act"):
        row = bd["families"][name]
        assert row["count"] > 0, name
        assert row["cycles"] > 0, name
    assert set(bd["families"]) == {"norm", "mlp_mul", "act", "softmax", "rope", "quant_cast", "other"}


def test_version_catalog_rules():
    assert __version__ == "0.565.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 37
    assert "lfm2.5-24b-a2b" in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert "glm-4.7" in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert "hy-memory-30b-a3b" in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert "hy-memory-30b-a3b-fp8" in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert "hy3" in vr.UNBOUND_MULTI_PRODUCT_RULES


def test_families_dense_and_phase_c():
    _families_ok(vec_breakdown(_scn("prefill")))
    short = Serving(phase="decode", batch=1, ctx=32, prompt=32)
    _families_ok(vec_breakdown(Scenario(model="lfm2.5-24b-a2b", serving=short)))
    _families_ok(vec_breakdown(Scenario(model="glm-4.7", serving=Serving(phase="decode", batch=1, ctx=16, prompt=16))))


def test_monotonic_and_knees():
    scn = _scn("prefill")
    base = evaluate(scn)
    out = vec_insight(scn, phases=True)
    sz = out["sizing"]
    assert out["phase"] == "prefill"
    assert out["vec_floor_phase"] == "prefill"
    assert out["sfu_floor_phase"] == "prefill"
    assert set(out["phases"]) == {"prefill", "decode"}
    for rows in (sz["vec_sweep"], sz["sfu_sweep"]):
        fresh = []
        axis = "vec" if rows is sz["vec_sweep"] else "sfu"
        for row in rows:
            step = _fresh(scn, axis, row["per_cycle"])
            assert abs(step - row["step_ms"]) <= 1e-6 * max(row["step_ms"], 1e-9)
            fresh.append(step)
        for a, b in zip(fresh, fresh[1:]):
            assert b <= a + 1e-6
        assert fresh[0] > fresh[-1] * 1.2
        one = next(x for x in rows if x["scale"] == 1.0)
        assert abs(one["step_ms"] - base.step * 1e3) <= 1e-6 * base.step * 1e3
    assert sz["vec_5pct"]["per_cycle"] >= sz["vec_10pct"]["per_cycle"]
    assert sz["sfu_5pct"]["gops"] >= sz["sfu_10pct"]["gops"]
    for key, axis, tol in (("vec_10pct", "vec", 0.002), ("vec_5pct", "vec", 0.002),
                           ("sfu_10pct", "sfu", 1e-4), ("sfu_5pct", "sfu", 1e-4)):
        row = sz[key]
        assert row is not None
        step = _fresh(scn, axis, row["per_cycle"])
        assert step <= row["target_ms"] * (1.0 + 1e-6)
        assert abs(step - row["target_ms"]) / row["target_ms"] < tol
        if axis == "vec":
            below = _fresh(scn, axis, row["per_cycle"] - 1)
            assert below > row["target_ms"]
    vec_breakdown(scn, r0=base)
    try:
        vec_breakdown(scn, r0=evaluate(Scenario(model="qwen3-0.6b")))
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched r0 must be rejected")


def test_api_and_cli():
    body = {"chip_preset": "100T", "phases": False, "scenario": {
        "model": "qwen3-0.6b", "serving": {"phase": "decode", "batch": 1, "ctx": 32, "prompt": 32}}}
    status, raw = serve.respond("POST", "/api/insight_vec", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model"] == "qwen3-0.6b"
    assert payload["phase"] == "decode"
    assert payload["breakdown"]["families"]["mlp_mul"]["count"] > 0
    assert "phases" not in payload
    assert "hash" in payload
    bad = (
        b"[]",
        b"{",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"chip_preset": "nope"}',
        b'{"phases": "yes"}',
        b'{"phases": 1}',
        b'{"nope": 1}',
        b'{"scenario": {"model": "qwen3-0.6b"}, "phases": "true"}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_vec", raw_body)
        assert status == 400, (raw_body, status, raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-vec", "--model", "qwen3-0.6b",
         "--phase", "decode", "--ctx", "32", "--prompt", "32", "--batch", "1", "--json", "--no-phases"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model"] == "qwen3-0.6b" and got["phase"] == "decode"
    assert got["sizing"]["vec_sweep"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-vec", "--model", "qwen3-0.6b",
         "--phase", "decode", "--ctx", "32", "--prompt", "32", "--batch", "1", "--no-phases"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-0.6b" in human.stdout and "vector +10%" in human.stdout


def test_z_fingerprints():
    import accel_dse.core.evaluate as ev
    assert not getattr(ev._sum_ops, "_vec_hook", False)
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
