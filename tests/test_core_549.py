"""0.549: speculative decoding and MTP acceleration panel on the Insight tab.

The panel calls POST /api/insight_spec (0.547) and renders that payload.
Catalog, product rules, and the four fingerprints stay put.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

from accel_dse import __version__
from accel_dse import serve
from accel_dse.core.catalog import entries
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
FUNCS = (
    "sxIntText", "sxList", "sxJoin", "sxBound", "sxRegime", "sxSpeedup",
    "sxSvg", "sxCross", "sxNeedDraft", "sxErrText", "sxDraftId", "sxCanSpeculate",
    "fillSpecDrafts", "sxShowNeedDraft", "syncSpecHint",
    "sxSweepClass", "sxSweepMarks", "sxSweepTable", "sxHeatColor", "sxHeatmap",
    "sxBatchClass", "sxBatchMarks", "sxBatchTable", "sxBatchChart",
    "sxBeClass", "sxBeMarks", "sxBeTable",
    "sxReadInts", "sxReadRates", "sxReadAccept", "syncSpecInputs", "runInsightSpec",
)
IDS = (
    "ins-spec-accept", "ins-spec-lengths", "ins-spec-rates", "ins-spec-batches",
    "ins-spec-draft", "ins-spec-accept-model", "ins-spec-run", "ins-spec-status",
    "ins-spec-hint", "ins-spec-kpis", "ins-spec-summary", "ins-spec-chart",
    "ins-spec-tbl", "ins-spec-batch-chart", "ins-spec-batch", "ins-spec-be",
)
R_FIELDS = {
    "model_id", "chip", "n_chips", "batch", "ctx", "prompt", "moe", "requested_phase",
    "mtp_layers", "draft", "draft_model", "accept_model", "spec_topk", "spec_draft_tokens",
    "draft_lengths", "acceptance_rates", "batch_sizes", "reference_accept", "layout",
    "baseline", "sweep", "batch_crossover", "breakeven", "optimal", "summary", "evals",
}
SUM_FIELDS = {
    "headline", "recommendation", "summary_zh", "best_draft_length", "best_acceptance_rate",
    "best_expected_tokens_per_step", "best_speedup", "best_tpot_ms", "best_decode_tok_s",
    "baseline_tpot_ms", "baseline_decode_tok_s", "baseline_bottleneck", "baseline_regime",
    "baseline_arithmetic_intensity", "verify_regime", "verify_arithmetic_intensity",
    "regime_shift", "crossover_batch", "remains_faster", "alpha_breakeven",
    "chip_balance_flop_per_byte", "reference_accept",
}
BASE_FIELDS = {
    "tpot_ms", "decode_tok_s", "tok_s_per_chip", "step_ms", "bottleneck", "regime",
    "limiting_factor", "arithmetic_intensity", "compute_util", "memory_util", "array_util",
    "hbm_used_GB", "hbm_headroom_GB", "feasible", "oom", "expected_tokens_per_step",
    "chip_balance_flop_per_byte",
}
ROW_FIELDS = {
    "draft_length", "engine_k", "acceptance_rate", "accept_model", "expected_tokens_per_step",
    "feasible", "oom", "tpot_ms", "decode_tok_s", "tok_s_per_chip", "step_ms",
    "verify_bound", "verify_regime", "verify_arithmetic_intensity",
    "compute_util", "memory_util", "array_util", "hbm_used_GB", "hbm_headroom_GB",
    "speedup", "tpot_speedup", "regime_shift", "beats_baseline",
}
CV_FIELDS = {
    "batch", "baseline_feasible", "spec_feasible", "baseline_oom", "spec_oom",
    "baseline_tpot_ms", "spec_tpot_ms", "baseline_tok_s", "spec_tok_s",
    "baseline_bound", "spec_bound", "baseline_regime", "spec_regime",
    "baseline_arithmetic_intensity", "spec_arithmetic_intensity",
    "compute_util", "memory_util", "expected_tokens_per_step", "feasible",
    "speedup", "tpot_speedup", "regime_shift", "beats_baseline",
}
BE_FIELDS = {
    "draft_length", "alpha_breakeven", "speedup_at_one", "feasible_at_one",
    "tpot_ms_at_one", "expected_tokens_at_one",
}
XO_FIELDS = {
    "draft_length", "acceptance_rate", "curve", "crossover_batch", "remains_faster",
}
OPT_FIELDS = {
    "draft_length", "acceptance_rate", "expected_tokens_per_step", "speedup",
    "tpot_ms", "decode_tok_s", "verify_bound", "verify_regime", "regime_shift",
}
LAY_FIELDS = {"tp", "pp", "ep", "dp"}


def test_version_catalog_rules():
    assert __version__ == "0.564.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 37
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_spec_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_spec"] == "投机解码与 MTP"
    assert keys[keys.index("insight_quant") + 1] == "insight_spec"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_spec"]
    assert [c["fn"] for c in calls] == ["runInsightSpec"]
    assert calls[0]["chan"] == "insight_spec"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "draft_lengths") in calls[0]["body"]
    assert ("id", "acceptance_rates") in calls[0]["body"]
    assert ("id", "accept_model") in calls[0]["body"]
    assert ("id", "draft_model") in calls[0]["body"]
    assert ("id", "batch_sizes") in calls[0]["body"]
    assert ("id", "reference_accept") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "cv") == CV_FIELDS
    assert W.props(blob, "be") == BE_FIELDS
    assert W.props(blob, "xo") == XO_FIELDS
    assert W.props(blob, "opt") == OPT_FIELDS
    assert W.props(blob, "lay") == LAY_FIELDS
    assert "最优草稿" in W.strings(js)
    assert "快于基线" in W.strings(js)
    assert "转到算力受限" in W.strings(js)
    assert "交叉 batch" in W.strings(js)
    assert "加速仍在" in W.strings(js)
    assert "场景基线" in W.strings(js)
    assert "场景 batch" in W.strings(js)
    assert W.any_string_contains(js, "没有 MTP / DSpark")
    assert W.any_string_contains(js, "qwen3.8-27b")
    assert W.any_string_contains(js, "deepseek-v3")
    assert "选择草稿模型" in W.strings(js)
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-quant-kv") < ids.index("ins-spec-accept") < ids.index("ins-spec-be")
    accept = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-spec-accept"]
    lengths = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-spec-lengths"]
    rates = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-spec-rates"]
    batches = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-spec-batches"]
    draft = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-spec-draft"]
    model = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-spec-accept-model"]
    hint = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-spec-hint"]
    assert len(accept) == 1 and accept[0].get("type") == "number" and accept[0].get("value") == "0.7"
    assert accept[0].get("min") == "0.01" and accept[0].get("max") == "1"
    assert len(lengths) == 1 and lengths[0].get("type") == "text"
    assert lengths[0].get("value") == "1, 2, 3, 4, 6, 8"
    assert len(rates) == 1 and rates[0].get("type") == "text"
    assert rates[0].get("value") == "0.4, 0.55, 0.7, 0.85"
    assert len(batches) == 1 and batches[0].get("type") == "text"
    assert "128" in (batches[0].get("value") or "")
    assert len(draft) == 1
    assert W.select_options(html, "ins-spec-draft") == [""]
    assert len(model) == 1
    assert W.select_options(html, "ins-spec-accept-model") == ["chain", "iid", "rank", "indep"]
    assert len(hint) == 1
    assert "运行投机 / MTP 选型" in W.html_text(html)
    assert "投机解码与 MTP 加速选型" in W.html_text(html)
    assert "Speculative Decoding & MTP Acceleration" in " ".join(W.html_strings(html))
    assert "草稿长度 × 接受率" in W.html_text(html)
    assert "Batch 交叉" in W.html_text(html)
    assert "盈亏平衡接受率" in W.html_text(html)
    assert "0.7" in W.label_text(html, "ins-spec-accept")
    assert "MTP" in W.label_text(html, "ins-spec-draft")
    assert "chain" in W.label_text(html, "ins-spec-accept-model")
    assert "ins-spec-status" in W.stale_tracked(js)
    assert "/api/insight_spec" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
        ("/api/insight_quant", "runInsightQuant"),
        ("/api/insight_sla", "runInsightSla"),
        ("/api/insight_parallel", "runInsightParallel"),
        ("/api/insight_kv", "runInsightKv"),
        ("/api/insight_vec", "runInsightVec"),
        ("/api/insight_dispatch", "runInsightDispatch"),
        ("/api/insight_noc", "runInsightNoc"),
    ):
        assert fn in [c["fn"] for c in W.req_calls(js) if c["path"] == path]
    for control in ("ins-quant-run", "ins-sla-run", "ins-par-run", "ins-kv-run", "ins-vec-run",
                    "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightSpec"]
    assert "ins-spec-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-spec-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "sxErrText" in W.idents(fn)
    assert "sxShowNeedDraft" in W.idents(fn)


def test_app_js_syntax():
    node = shutil.which("node")
    if not node:
        return
    for rel in ("accel_dse/web/app.js", "web-static/pyodide-shim.js"):
        proc = subprocess.run(
            [node, "--check", str(ROOT / rel)],
            capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def _post(base, body):
    req = urllib.request.Request(
        base + "/api/insight_spec", data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            assert resp.status == 200
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
    return json.loads(raw.decode("utf-8"))


def _check_rows(rows, fields):
    assert rows
    for row in rows:
        assert set(row) == fields


def _check_payload(payload, model, moe):
    assert payload["model_id"] == model
    assert payload["moe"] is moe
    assert set(payload) == R_FIELDS | {"hash"}
    summary = payload["summary"]
    assert set(summary) == SUM_FIELDS
    assert isinstance(summary["headline"], str) and summary["headline"]
    assert isinstance(summary["recommendation"], str) and summary["recommendation"]
    assert isinstance(summary["summary_zh"], str) and summary["summary_zh"]
    assert set(payload["baseline"]) == BASE_FIELDS
    assert summary["baseline_decode_tok_s"] == payload["baseline"]["decode_tok_s"]
    assert summary["baseline_tpot_ms"] == payload["baseline"]["tpot_ms"]
    assert summary["baseline_bottleneck"] == payload["baseline"]["bottleneck"]
    assert summary["baseline_regime"] == payload["baseline"]["regime"]
    assert summary["reference_accept"] == payload["reference_accept"]
    assert set(payload["layout"]) == LAY_FIELDS
    _check_rows(payload["sweep"], ROW_FIELDS)
    xo = payload["batch_crossover"]
    assert set(xo) == XO_FIELDS
    _check_rows(xo["curve"], CV_FIELDS)
    _check_rows(payload["breakeven"], BE_FIELDS)
    if payload["optimal"] is None:
        assert summary["best_draft_length"] is None
        assert summary["best_speedup"] is None
    else:
        assert set(payload["optimal"]) == OPT_FIELDS
        assert payload["optimal"]["draft_length"] == summary["best_draft_length"]
        assert payload["optimal"]["speedup"] == summary["best_speedup"]
        assert payload["optimal"]["tpot_ms"] == summary["best_tpot_ms"]
        assert payload["optimal"]["expected_tokens_per_step"] == summary["best_expected_tokens_per_step"]
    lengths = payload["draft_lengths"]
    rates = payload["acceptance_rates"]
    assert lengths == sorted(set(lengths))
    assert rates == sorted(set(rates))
    assert payload["reference_accept"] in rates
    got = [(row["draft_length"], row["acceptance_rate"]) for row in payload["sweep"]]
    assert got == [(k, a) for k in lengths for a in rates]
    for row in payload["sweep"]:
        assert isinstance(row["feasible"], bool) and isinstance(row["oom"], bool)
        assert isinstance(row["regime_shift"], bool) and isinstance(row["beats_baseline"], bool)
        if row["oom"]:
            assert row["feasible"] is False
        if row["feasible"] and payload["baseline"]["decode_tok_s"]:
            assert row["speedup"] is not None
    batches = [row["batch"] for row in xo["curve"]]
    assert batches == payload["batch_sizes"] == sorted(set(batches))
    assert payload["batch"] in batches
    if xo["crossover_batch"] is not None:
        assert xo["crossover_batch"] in batches
        assert xo["remains_faster"] is False
        assert summary["crossover_batch"] == xo["crossover_batch"]
    else:
        assert summary["crossover_batch"] is None
    assert summary["remains_faster"] is xo["remains_faster"]
    be_ks = [row["draft_length"] for row in payload["breakeven"]]
    assert be_ks == lengths
    for row in payload["breakeven"]:
        if row["alpha_breakeven"] is not None:
            assert 0.0 < row["alpha_breakeven"] <= 1.0
    if summary["best_draft_length"] is not None:
        hit = next(row for row in payload["breakeven"] if row["draft_length"] == summary["best_draft_length"])
        assert hit["alpha_breakeven"] == summary["alpha_breakeven"]
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert payload["mtp_layers"] >= 1 or payload["draft"] or payload["draft_model"]
    assert payload["accept_model"]
    assert "加速" in summary["summary_zh"] or "草稿" in summary["summary_zh"] or "投机" in summary["summary_zh"]


def test_live_http_insight_spec():
    dense = {"chip_preset": "100T", "draft_lengths": [1, 2], "acceptance_rates": [0.4, 0.7],
             "batch_sizes": [1, 2], "reference_accept": 0.7, "accept_model": "chain",
             "scenario": {
                 "model": "qwen3.8-27b",
                 "serving": {"phase": "decode", "batch": 1, "ctx": 128, "prompt": 128}}}
    moe = {"chip_preset": "100T", "draft_lengths": [1, 2], "acceptance_rates": [0.4, 0.7],
           "batch_sizes": [1, 2], "reference_accept": 0.7, "accept_model": "chain",
           "scenario": {
               "model": "deepseek-v3",
               "serving": {"phase": "decode", "batch": 1, "ctx": 64, "prompt": 64}}}
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        home = urllib.request.urlopen(base + "/", timeout=30)
        assert home.status == 200
        page = home.read()
        app = urllib.request.urlopen(base + "/app.js", timeout=30)
        assert app.status == 200
        script = app.read()
        style = urllib.request.urlopen(base + "/style.css", timeout=30)
        assert style.status == 200
        css = style.read()
        assert b'id="ins-spec-run"' in page and "运行投机 / MTP 选型".encode() in page
        assert b'id="ins-spec-accept"' in page and b'id="ins-spec-lengths"' in page
        assert b'id="ins-spec-rates"' in page and b'id="ins-spec-batches"' in page
        assert b'id="ins-spec-draft"' in page and b'id="ins-spec-accept-model"' in page
        assert b'id="ins-spec-hint"' in page and b'id="ins-spec-be"' in page
        assert "投机解码与 MTP 加速选型".encode() in page
        assert b'id="ins-quant-run"' in page and b'id="ins-sla-run"' in page and b'id="ins-kv-run"' in page
        assert b"/api/insight_spec" in script
        assert "insight_spec: '投机解码与 MTP'".encode() in script
        assert b"runInsightSpec" in script
        assert b"#ins-spec-kpis" in css and b"#ins-spec-tbl" in css
        assert b"#ins-spec-batch" in css and b"#ins-spec-be" in css
        dense_payload = _post(base, dense)
        moe_payload = _post(base, moe)
        bad = urllib.request.Request(
            base + "/api/insight_spec", data=b'{"acceptance_rates": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("zero acceptance rate must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        nodraft = urllib.request.Request(
            base + "/api/insight_spec",
            data=json.dumps({"scenario": {"model": "qwen3-8b",
                                          "serving": {"batch": 1, "ctx": 128, "prompt": 128}},
                             "draft_lengths": [1], "acceptance_rates": [0.7],
                             "batch_sizes": [1]}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(nodraft, timeout=30)
            raise AssertionError("a model without MTP or a draft must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            err = json.loads(exc.read().decode("utf-8"))
            assert "MTP" in err.get("error", "") or "draft" in err.get("error", "")
    finally:
        srv.shutdown()
        srv.server_close()
    assert dense_payload["accept_model"] == "chain"
    assert dense_payload["draft_lengths"] == [1, 2]
    _check_payload(dense_payload, "qwen3.8-27b", False)
    assert moe_payload["ctx"] == 64
    _check_payload(moe_payload, "deepseek-v3", True)


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
