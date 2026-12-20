"""0.547: speculative decoding and MTP insight is real evaluate() sweeps.

Every reported TPOT, token rate, bound and arithmetic intensity matches a
direct evaluate() of the same spec_k / spec_accept. Higher acceptance
raises speedup. Bad API bodies are HTTP 400.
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
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core.spec_insight import (DEFAULT_ACCEPTANCE_RATES, DEFAULT_BATCH_SIZES,
                                         DEFAULT_DRAFT_LENGTHS, DEFAULT_MODEL,
                                         compute_spec_insight)
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]


def _scn(mid: str = DEFAULT_MODEL, batch: int = 1, ctx: int = 128, prompt: int = 128,
         draft: str = "") -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="decode", batch=batch, ctx=ctx,
                                               prompt=prompt, draft_model=draft))


def _eval(scn: Scenario, batch: int, spec_k: int, accept: float, topk: int = 1,
          draft_tokens: int = 0, draft: str = "", accept_model: str = "chain"):
    sv = replace(scn.serving, phase="decode", batch=batch, spec_k=spec_k,
                 spec_accept=accept, spec_topk=topk if spec_k else 1,
                 spec_draft_tokens=draft_tokens if spec_k else 0,
                 draft_model=draft if spec_k else "",
                 spec_tree_accept_model=accept_model)
    return evaluate(replace(scn, serving=sv))


def _ai(r) -> float | None:
    st = r.stages[r.heaviest_stage].time
    if st.dram_bytes <= 0:
        return None
    return st.flops / st.dram_bytes


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.583.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert DEFAULT_MODEL == "qwen3.8-27b"
    assert DEFAULT_DRAFT_LENGTHS == (1, 2, 3, 4, 6, 8)
    assert DEFAULT_ACCEPTANCE_RATES == (0.4, 0.55, 0.7, 0.85)
    assert DEFAULT_BATCH_SIZES == (1, 2, 4, 8, 16, 32, 64, 128)
    assert get_model(DEFAULT_MODEL).mtp_layers
    assert "/api/insight_spec" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_spec" in slow
    assert "/api/insight_quant" in slow and "/api/insight_sla" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_monotonicity_crossover_and_breakeven():
    scn = _scn()
    out = compute_spec_insight(scn, draft_lengths=[1, 2, 4],
                               acceptance_rates=[0.4, 0.7, 0.85],
                               batch_sizes=[1, 2, 4, 8, 16],
                               reference_accept=0.7)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == DEFAULT_MODEL and out["mtp_layers"] == 1
    assert out["batch"] == 1 and out["ctx"] == 128
    base = _eval(scn, 1, 0, 0.7)
    assert out["baseline"]["tpot_ms"] == base.tpot * 1e3
    assert out["baseline"]["decode_tok_s"] == base.throughput
    assert out["baseline"]["bottleneck"] == base.bound
    assert out["baseline"]["arithmetic_intensity"] == _ai(base)
    assert out["baseline"]["expected_tokens_per_step"] == 1.0
    for row in out["sweep"]:
        r = _eval(scn, 1, row["draft_length"], row["acceptance_rate"])
        assert row["tpot_ms"] == r.tpot * 1e3
        assert row["decode_tok_s"] == r.throughput
        assert row["expected_tokens_per_step"] == r.tokens_per_step
        assert row["verify_bound"] == r.bound
        assert row["verify_arithmetic_intensity"] == _ai(r)
        assert row["speedup"] == r.throughput / base.throughput
        assert row["step_ms"] == r.step * 1e3
    for k in (1, 2, 4):
        rows = [r for r in out["sweep"] if r["draft_length"] == k]
        rows.sort(key=lambda r: r["acceptance_rate"])
        spds = [r["speedup"] for r in rows]
        assert all(spds[i] < spds[i + 1] for i in range(len(spds) - 1)), (k, spds)
        lo = next(r for r in rows if r["acceptance_rate"] == 0.4)
        hi = next(r for r in rows if r["acceptance_rate"] == 0.85)
        assert hi["speedup"] > lo["speedup"]
        assert hi["tpot_ms"] < lo["tpot_ms"]
    curve = out["batch_crossover"]["curve"]
    assert [r["batch"] for r in curve][:4] == [1, 2, 4, 8]
    spds = [r["speedup"] for r in curve if r["feasible"]]
    assert spds[0] > 1.0
    assert all(spds[i] >= spds[i + 1] - 1e-12 for i in range(len(spds) - 1))
    assert out["batch_crossover"]["crossover_batch"] == 16
    assert out["batch_crossover"]["remains_faster"] is False
    hit = next(r for r in curve if r["batch"] == 16)
    assert hit["baseline_feasible"] is True and hit["spec_feasible"] is False
    k4 = next(r for r in out["breakeven"] if r["draft_length"] == 4)
    alpha = k4["alpha_breakeven"]
    assert alpha is not None and 0.0 < alpha < 0.7
    below = _eval(scn, 1, 4, max(alpha - 1e-3, 1e-6))
    above = _eval(scn, 1, 4, min(alpha + 1e-3, 1.0))
    assert below.throughput / base.throughput < 1.0
    assert above.throughput / base.throughput >= 1.0
    opt = out["optimal"]
    assert opt["acceptance_rate"] == 0.7
    assert opt["speedup"] == max(r["speedup"] for r in out["sweep"]
                                 if r["acceptance_rate"] == 0.7 and r["feasible"])
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert s["best_draft_length"] == opt["draft_length"]
    assert s["best_speedup"] == opt["speedup"]
    assert "加速" in s["summary_zh"]


def test_low_accept_draft_model_tree_and_rejection():
    scn = _scn()
    out = compute_spec_insight(scn, draft_lengths=[4], acceptance_rates=[0.1, 0.95],
                               batch_sizes=[1], reference_accept=0.7)
    lo = next(r for r in out["sweep"] if r["acceptance_rate"] == 0.1)
    hi = next(r for r in out["sweep"] if r["acceptance_rate"] == 0.95)
    assert lo["speedup"] < 1.0 < hi["speedup"]

    drafted = compute_spec_insight(_scn("qwen3-8b", draft="qwen3-0.6b"),
                                   draft_lengths=[2], acceptance_rates=[0.4, 0.85],
                                   batch_sizes=[1, 4], reference_accept=0.7)
    json.dumps(drafted, allow_nan=False)
    assert drafted["draft_model"] == "qwen3-0.6b"
    d_base = _eval(_scn("qwen3-8b", draft="qwen3-0.6b"), 1, 0, 0.7)
    assert drafted["baseline"]["decode_tok_s"] == d_base.throughput
    d_lo = next(r for r in drafted["sweep"] if r["acceptance_rate"] == 0.4)
    d_hi = next(r for r in drafted["sweep"] if r["acceptance_rate"] == 0.85)
    d_ref = _eval(_scn("qwen3-8b", draft="qwen3-0.6b"), 1, 2, 0.4, draft="qwen3-0.6b")
    assert d_lo["decode_tok_s"] == d_ref.throughput
    assert d_hi["speedup"] > d_lo["speedup"]

    tree = compute_spec_insight(scn, draft_lengths=[2], acceptance_rates=[0.7],
                                accept_model="indep", spec_topk=2, batch_sizes=[1],
                                reference_accept=0.7)
    trow = tree["sweep"][0]
    tr = _eval(scn, 1, 2, 0.7, topk=2, accept_model="indep")
    assert trow["decode_tok_s"] == tr.throughput
    assert trow["expected_tokens_per_step"] == tr.tokens_per_step
    assert tree["accept_model"] == "indep"

    bad = (
        {"draft_lengths": []}, {"draft_lengths": [0]}, {"draft_lengths": [-1]},
        {"draft_lengths": [17]}, {"draft_lengths": [True]}, {"draft_lengths": [1.5]},
        {"draft_lengths": "1,2"},
        {"acceptance_rates": []}, {"acceptance_rates": [0]}, {"acceptance_rates": [-0.1]},
        {"acceptance_rates": [1.1]}, {"acceptance_rates": [float("nan")]},
        {"acceptance_rates": [True]}, {"acceptance_rates": "0.7"},
        {"accept_model": ""}, {"accept_model": "nope"}, {"accept_model": "tree"},
        {"draft_cost_ratio": 0.2}, {"draft_cost_ratio": 1.0},
        {"batch_sizes": []}, {"batch_sizes": [0]}, {"batch_sizes": [-1]},
        {"batch_sizes": [True]}, {"reference_accept": 0}, {"reference_accept": 1.5},
        {"seq_len": -1}, {"spec_topk": 0}, {"spec_draft_tokens": 1},
        {"batch_size": 0},
    )
    base_kw = {"draft_lengths": [1], "acceptance_rates": [0.7], "batch_sizes": [1]}
    for kw in bad:
        try:
            compute_spec_insight(scn, **{**base_kw, **kw})
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        compute_spec_insight(_scn("qwen3-8b"), draft_lengths=[1],
                             acceptance_rates=[0.7], batch_sizes=[1])
    except ValueError as exc:
        assert "MTP" in str(exc) or "draft" in str(exc)
    else:
        raise AssertionError("a model without MTP or a draft must be rejected")
    try:
        compute_spec_insight(_scn("wan2.1-1.3b"), draft_lengths=[1],
                             acceptance_rates=[0.7], batch_sizes=[1])
    except ValueError as exc:
        assert "autoregressive" in str(exc)
    else:
        raise AssertionError("a non-LLM must be rejected")
    try:
        compute_spec_insight(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3.8-27b", "serving": {"batch": 1, "ctx": 128, "prompt": 128}},
            "draft_lengths": [1, 2], "acceptance_rates": [0.4, 0.7],
            "batch_sizes": [1, 2], "reference_accept": 0.7}
    status, raw = serve.respond("POST", "/api/insight_spec", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3.8-27b" and payload["hash"]
    ref = _eval(_scn(), 1, 0, 0.7)
    assert payload["baseline"]["tpot_ms"] == ref.tpot * 1e3
    assert payload["baseline"]["decode_tok_s"] == ref.throughput
    hit = next(r for r in payload["sweep"] if r["draft_length"] == 2 and r["acceptance_rate"] == 0.7)
    spec = _eval(_scn(), 1, 2, 0.7)
    assert hit["tpot_ms"] == spec.tpot * 1e3
    assert hit["decode_tok_s"] == spec.throughput
    omitted = serve.respond("POST", "/api/insight_spec",
                            json.dumps({"draft_lengths": [1], "acceptance_rates": [0.7],
                                        "batch_sizes": [1], "seq_len": 128}).encode())
    assert omitted[0] == 200, omitted[1]
    assert json.loads(omitted[1])["model_id"] == DEFAULT_MODEL
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"draft_lengths": []}',
        b'{"draft_lengths": [0]}',
        b'{"draft_lengths": [-1]}',
        b'{"draft_lengths": [true]}',
        b'{"draft_lengths": [1.5]}',
        b'{"acceptance_rates": []}',
        b'{"acceptance_rates": [0]}',
        b'{"acceptance_rates": [1.2]}',
        b'{"acceptance_rates": [true]}',
        b'{"acceptance_rates": [NaN]}',
        b'{"accept_model": 1}',
        b'{"accept_model": "nope"}',
        b'{"draft_cost_ratio": 0.3}',
        b'{"batch_sizes": []}',
        b'{"batch_sizes": [0]}',
        b'{"batch_sizes": [-4]}',
        b'{"reference_accept": 0}',
        b'{"seq_len": -1}',
        b'{"scenario": {"model": "qwen3-8b", "serving": {"batch": 1, "ctx": 128, "prompt": 128}}}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"phase": "prefill", "batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "qwen3.8-27b", "serving": {"batch": -1}}}',
        b'{"scenario": {"model": "qwen3.8-27b", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_spec", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-spec", "--model", "qwen3.8-27b",
         "--ctx", "128", "--prompt", "128", "--batch", "1", "--draft-lengths", "1,2",
         "--acceptance-rates", "0.4,0.7", "--batch-sizes", "1,2", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3.8-27b"
    assert got["baseline"]["decode_tok_s"] == payload["baseline"]["decode_tok_s"]
    assert [p["draft_length"] for p in got["sweep"] if p["acceptance_rate"] == 0.7] == [1, 2]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-spec", "--model", "qwen3.8-27b",
         "--ctx", "128", "--prompt", "128", "--batch", "1", "--draft-lengths", "1",
         "--acceptance-rates", "0.7", "--batch-sizes", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3.8-27b" in human.stdout and "建议" in human.stdout and "tok/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-spec", "--model", "not-a-model",
         "--draft-lengths", "1", "--acceptance-rates", "0.7", "--batch-sizes", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-spec", "--model", "qwen3.8-27b",
         "--acceptance-rates", "0", "--draft-lengths", "1", "--batch-sizes", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_spec", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_spec", data=b'{"acceptance_rates": [0]}',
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
    assert live["model_id"] == "qwen3.8-27b"
    assert live["baseline"]["decode_tok_s"] == payload["baseline"]["decode_tok_s"]
    assert live["summary"]["best_draft_length"] == payload["summary"]["best_draft_length"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

