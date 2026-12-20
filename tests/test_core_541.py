"""0.541: serving SLA goodput frontier and batch panel on the Insight tab.

The panel calls POST /api/insight_sla (0.539) and renders that payload.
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
    "slaIntText", "slaList", "slaJoin", "slaLimitLabel", "slaFailLabel", "slaBound",
    "slaBatchClass", "slaBatchMarks", "slaSvg", "slaCross", "slaPeakGoodput",
    "slaBatchTable", "slaBatchChart", "slaFrontTable", "slaFrontChart",
    "slaRegimeTable", "slaRegimeChart", "slaReadMs", "slaReadInt", "slaReadList",
    "syncSlaInputs", "runInsightSla",
)
IDS = (
    "ins-sla-tpot", "ins-sla-ttft", "ins-sla-max", "ins-sla-targets", "ins-sla-regimes",
    "ins-sla-run", "ins-sla-status", "ins-sla-kpis", "ins-sla-summary",
    "ins-sla-chart", "ins-sla-tbl", "ins-sla-sla-chart", "ins-sla-sla",
    "ins-sla-reg-chart", "ins-sla-reg",
)
R_FIELDS = {
    "model_id", "max_tpot_ms", "max_ttft_ms", "n_chips", "max_batch", "batch", "ctx", "prompt",
    "chip", "moe", "requested_phase", "batches", "tpot_targets_ms", "prompt_regimes", "summary",
    "batch_sweep", "sla_sweep", "regime_sweep", "evals",
}
SUM_FIELDS = {
    "headline", "recommendation", "max_batch_no_oom", "max_batch_under_sla", "goodput_tok_s",
    "goodput_per_chip", "limiting_factor", "tpot_at_sla_ms", "ttft_at_sla_ms", "hbm_used_GB",
    "hbm_headroom_GB", "bottleneck", "energy_j_per_tok", "sla_failed",
}
ROW_FIELDS = {
    "batch", "feasible", "oom", "meets_sla", "tpot_ms", "ttft_ms", "throughput_tok_s",
    "tok_s_per_chip", "hbm_used_GB", "hbm_headroom_GB", "bottleneck", "energy_j_per_tok",
}
FR_FIELDS = {
    "tpot_target_ms", "feasible", "opt_batch", "tpot_ms", "ttft_ms", "goodput_tok_s",
    "goodput_per_chip", "bottleneck", "limiting_factor",
}
REG_FIELDS = {
    "prompt", "max_batch_no_oom", "max_batch_under_sla", "goodput_tok_s", "goodput_per_chip",
    "tpot_ms", "ttft_ms", "limiting_factor", "sla_failed",
}


def test_version_catalog_rules():
    assert __version__ == "0.581.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_sla_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_sla"] == "服务 SLA 良吞吐"
    assert keys[keys.index("insight_parallel") + 1] == "insight_sla"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_sla"]
    assert [c["fn"] for c in calls] == ["runInsightSla"]
    assert calls[0]["chan"] == "insight_sla"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "max_tpot_ms") in calls[0]["body"]
    assert ("id", "max_ttft_ms") in calls[0]["body"]
    assert ("id", "max_batch") in calls[0]["body"]
    assert ("id", "tpot_targets_ms") in calls[0]["body"]
    assert ("id", "prompt_regimes") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "fr") == FR_FIELDS
    assert W.props(blob, "reg") == REG_FIELDS
    assert "SLA batch" in W.strings(js)
    assert "无 OOM 上限" in W.strings(js)
    assert "达标" in W.strings(js)
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-par-bw") < ids.index("ins-sla-tpot") < ids.index("ins-sla-reg")
    tpot = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-sla-tpot"]
    ttft = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-sla-ttft"]
    cap = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-sla-max"]
    assert len(tpot) == 1 and tpot[0].get("type") == "number" and tpot[0].get("value") == "35"
    assert len(ttft) == 1 and ttft[0].get("type") == "number"
    assert len(cap) == 1 and cap[0].get("type") == "number"
    assert cap[0].get("min") == "1" and cap[0].get("max") == "16777216" and cap[0].get("value") == "1024"
    assert "运行 SLA / Batch 选型" in W.html_text(html)
    assert "服务 SLA 良吞吐前沿与 Batch 选型" in W.html_text(html)
    assert "Serving SLA Goodput Frontier" in " ".join(W.html_strings(html))
    assert "Batch 扫描" in W.html_text(html)
    assert "SLA 前沿" in W.html_text(html)
    assert "Prompt 长度" in W.html_text(html)
    assert "35" in W.label_text(html, "ins-sla-tpot")
    assert "1024" in W.label_text(html, "ins-sla-max")
    assert "ins-sla-status" in W.stale_tracked(js)
    assert "/api/insight_sla" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
        ("/api/insight_parallel", "runInsightParallel"),
        ("/api/insight_kv", "runInsightKv"),
        ("/api/insight_vec", "runInsightVec"),
        ("/api/insight_dispatch", "runInsightDispatch"),
        ("/api/insight_noc", "runInsightNoc"),
    ):
        assert fn in [c["fn"] for c in W.req_calls(js) if c["path"] == path]
    for control in ("ins-par-run", "ins-kv-run", "ins-vec-run", "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightSla"]
    assert "ins-sla-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-sla-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))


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
        base + "/api/insight_sla", data=json.dumps(body).encode("utf-8"),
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
    assert summary["max_batch_no_oom"] is None or isinstance(summary["max_batch_no_oom"], int)
    assert summary["max_batch_under_sla"] is None or isinstance(summary["max_batch_under_sla"], int)
    if summary["max_batch_under_sla"] is not None:
        assert summary["max_batch_no_oom"] is not None
        assert summary["max_batch_under_sla"] <= summary["max_batch_no_oom"]
        assert summary["goodput_tok_s"] is not None and summary["goodput_tok_s"] > 0
        assert summary["sla_failed"] is None
    else:
        assert summary["goodput_tok_s"] is None
        assert summary["sla_failed"] in ("oom", "tpot_exceeded", "ttft_exceeded")
    assert summary["limiting_factor"] in ("sla_tpot", "hbm_oom", "sla_ttft", "max_batch", "infeasible")
    _check_rows(payload["batch_sweep"], ROW_FIELDS)
    _check_rows(payload["sla_sweep"], FR_FIELDS)
    _check_rows(payload["regime_sweep"], REG_FIELDS)
    batches = [row["batch"] for row in payload["batch_sweep"]]
    assert batches == payload["batches"] == sorted(set(batches))
    if summary["max_batch_under_sla"] is not None:
        assert summary["max_batch_under_sla"] in batches
        hit = next(row for row in payload["batch_sweep"] if row["batch"] == summary["max_batch_under_sla"])
        assert hit["meets_sla"] is True
        assert hit["throughput_tok_s"] == summary["goodput_tok_s"]
    for row in payload["batch_sweep"]:
        assert isinstance(row["feasible"], bool) and isinstance(row["oom"], bool)
        assert isinstance(row["meets_sla"], bool)
        if row["oom"]:
            assert row["feasible"] is False and row["meets_sla"] is False
        if row["meets_sla"]:
            assert row["feasible"] is True
            assert row["tpot_ms"] is not None and row["tpot_ms"] <= payload["max_tpot_ms"]
            if payload["max_ttft_ms"] is not None:
                assert row["ttft_ms"] is not None and row["ttft_ms"] <= payload["max_ttft_ms"]
    targets = [row["tpot_target_ms"] for row in payload["sla_sweep"]]
    assert targets == payload["tpot_targets_ms"] == sorted(set(targets))
    prev_b = -1
    prev_g = None
    for row in payload["sla_sweep"]:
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
    home = next(row for row in payload["sla_sweep"] if row["tpot_target_ms"] == payload["max_tpot_ms"])
    assert home["opt_batch"] == summary["max_batch_under_sla"]
    prompts = [row["prompt"] for row in payload["regime_sweep"]]
    assert prompts == payload["prompt_regimes"] == sorted(set(prompts))
    assert payload["prompt"] in prompts
    scene = next(row for row in payload["regime_sweep"] if row["prompt"] == payload["prompt"])
    assert scene["max_batch_under_sla"] == summary["max_batch_under_sla"]
    assert scene["max_batch_no_oom"] == summary["max_batch_no_oom"]
    assert scene["goodput_tok_s"] == summary["goodput_tok_s"]
    assert scene["limiting_factor"] == summary["limiting_factor"]
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1


def test_live_http_insight_sla():
    dense = {"chip_preset": "100T", "max_tpot_ms": 6.5, "max_batch": 16, "batches": [1, 4, 8],
             "tpot_targets_ms": [6.0, 6.5, 20.0], "prompt_regimes": [128], "scenario": {
                 "model": "qwen3-0.6b",
                 "serving": {"phase": "prefill", "batch": 1, "ctx": 128, "prompt": 128}}}
    moe = {"chip_preset": "100T", "max_tpot_ms": 50.0, "max_ttft_ms": 200.0, "max_batch": 4,
           "batches": [1, 2, 4], "tpot_targets_ms": [10.0, 50.0, 200.0],
           "prompt_regimes": [64, 256], "scenario": {
               "model": "ling-3.0-tiny",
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
        assert b'id="ins-sla-run"' in page and "运行 SLA / Batch 选型".encode() in page
        assert b'id="ins-sla-tpot"' in page and b'id="ins-sla-ttft"' in page
        assert b'id="ins-sla-max"' in page and b'id="ins-sla-targets"' in page
        assert b'id="ins-sla-regimes"' in page
        assert "服务 SLA 良吞吐前沿与 Batch 选型".encode() in page
        assert b'id="ins-par-run"' in page and b'id="ins-kv-run"' in page and b'id="ins-vec-run"' in page
        assert b"/api/insight_sla" in script
        assert "insight_sla: '服务 SLA 良吞吐'".encode() in script
        assert b"runInsightSla" in script
        assert b"#ins-sla-kpis" in css and b"#ins-sla-tbl" in css
        assert b"#ins-sla-sla" in css and b"#ins-sla-reg" in css
        dense_payload = _post(base, dense)
        moe_payload = _post(base, moe)
        bad = urllib.request.Request(
            base + "/api/insight_sla", data=b'{"max_tpot_ms": 0}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("zero TPOT must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
    assert dense_payload["max_tpot_ms"] == 6.5 and dense_payload["max_batch"] == 16
    assert dense_payload["max_ttft_ms"] is None
    assert dense_payload["summary"]["limiting_factor"] == "sla_tpot"
    _check_payload(dense_payload, "qwen3-0.6b", False)
    assert moe_payload["max_ttft_ms"] == 200.0 and moe_payload["max_batch"] == 4
    _check_payload(moe_payload, "ling-3.0-tiny", True)


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

