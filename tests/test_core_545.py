"""0.545: quantization and precision tradeoff panel on the Insight tab.

The panel calls POST /api/insight_quant (0.543) and renders that payload.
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
    "qtIntText", "qtList", "qtJoin", "qtBound", "qtScaleLabel", "qtDtypeText", "qtSpeedup",
    "qtSvg", "qtCross", "qtPrecClass", "qtPrecMarks", "qtPrecTable", "qtPrecChart",
    "qtRatioClass", "qtRatioMarks", "qtRatioTable", "qtRatioChart",
    "qtKvClass", "qtKvMarks", "qtKvTable", "qtKvChart",
    "qtReadNames", "qtReadRatios", "qtReadCtx", "qtReadPct", "syncQuantInputs", "runInsightQuant",
)
IDS = (
    "ins-quant-presets", "ins-quant-target", "ins-quant-ratios", "ins-quant-dtypes",
    "ins-quant-ctx", "ins-quant-speed", "ins-quant-run", "ins-quant-status",
    "ins-quant-kpis", "ins-quant-summary", "ins-quant-chart", "ins-quant-tbl",
    "ins-quant-ratio-chart", "ins-quant-ratio", "ins-quant-kv-chart", "ins-quant-kv",
)
R_FIELDS = {
    "model_id", "chip", "n_chips", "batch", "ctx", "prompt", "moe", "requested_phase",
    "presets", "compute_preset", "compute_ratios", "scaled_formats", "kv_dtypes",
    "ctx_points", "speedup_pct", "baseline", "precision_sweep", "compute_ratio_sweep",
    "kv_precision_sweep", "summary", "evals",
}
SUM_FIELDS = {
    "headline", "recommendation", "best_precision", "best_decode_tok_s",
    "lowest_hbm_precision", "lowest_hbm_GB", "decode_scaling", "prefill_scaling",
    "compute_knee_ratio", "kv_unlock_ctx", "kv_speedup_ctx", "kv_speedup_dtype",
    "speedup_pct", "baseline_decode_tok_s", "baseline_hbm_GB", "baseline_bottleneck",
}
BASE_FIELDS = {
    "weight_dtype", "act_dtype", "kv_dtype", "feasible", "oom", "tpot_ms", "ttft_ms",
    "decode_tok_s", "prefill_tok_s", "tok_s_per_chip", "weights_GB", "kv_GB",
    "hbm_used_GB", "hbm_headroom_GB", "bottleneck", "limiting_factor", "energy_j_per_tok",
}
ROW_FIELDS = {
    "name", "weight_dtype", "act_dtype", "kv_dtype", "feasible", "oom", "tpot_ms", "ttft_ms",
    "decode_tok_s", "prefill_tok_s", "tok_s_per_chip", "weights_GB", "kv_GB",
    "hbm_used_GB", "hbm_headroom_GB", "bottleneck", "energy_j_per_tok",
    "speedup_vs_baseline", "hbm_reduction_GB", "hbm_reduction_pct",
}
CR_FIELDS = {
    "ratio", "feasible", "oom", "tpot_ms", "ttft_ms", "decode_tok_s", "prefill_tok_s",
    "hbm_used_GB", "hbm_headroom_GB", "bottleneck", "prefill_bottleneck",
    "tpot_speedup_vs_1x", "ttft_speedup_vs_1x", "decode_speedup_vs_1x", "energy_j_per_tok",
}
KV_FIELDS = {
    "ctx", "kv_dtype", "feasible", "oom", "tpot_ms", "ttft_ms", "decode_tok_s",
    "prefill_tok_s", "weights_GB", "kv_GB", "hbm_used_GB", "hbm_headroom_GB",
    "bottleneck", "speedup_vs_bf16", "hbm_reduction_GB", "hbm_reduction_pct",
    "capacity_unlock", "baseline_fits", "energy_j_per_tok",
}


def test_version_catalog_rules():
    assert __version__ == "0.552.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 34
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_quant_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_quant"] == "量化精度与低比特算力"
    assert keys[keys.index("insight_sla") + 1] == "insight_quant"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_quant"]
    assert [c["fn"] for c in calls] == ["runInsightQuant"]
    assert calls[0]["chan"] == "insight_quant"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "presets") in calls[0]["body"]
    assert ("id", "compute_ratios") in calls[0]["body"]
    assert ("id", "compute_preset") in calls[0]["body"]
    assert ("id", "kv_dtypes") in calls[0]["body"]
    assert ("id", "ctx_points") in calls[0]["body"]
    assert ("id", "speedup_pct") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "cr") == CR_FIELDS
    assert W.props(blob, "kv") == KV_FIELDS
    assert "最快可行" in W.strings(js)
    assert "最低 HBM" in W.strings(js)
    assert "容量解锁" in W.strings(js)
    assert "收益拐点" in W.strings(js)
    assert "场景基线" in W.strings(js)
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-sla-reg") < ids.index("ins-quant-presets") < ids.index("ins-quant-kv")
    presets = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-quant-presets"]
    target = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-quant-target"]
    ratios = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-quant-ratios"]
    kv = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-quant-dtypes"]
    ctx = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-quant-ctx"]
    speed = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-quant-speed"]
    assert len(presets) == 1 and presets[0].get("type") == "text"
    assert "W8A8-FP8" in (presets[0].get("value") or "")
    assert "W4A4-FP4" in (presets[0].get("value") or "")
    assert len(target) == 1
    assert W.select_options(html, "ins-quant-target") == [
        "BF16", "W8A8-FP8", "W8A8-INT8", "W8A16", "W4A16", "W4A8-FP8", "W4A4-FP4"]
    assert len(ratios) == 1 and ratios[0].get("type") == "text"
    assert ratios[0].get("value") == "1, 1.5, 2, 3, 4"
    assert len(kv) == 1 and kv[0].get("type") == "text"
    assert kv[0].get("value") == "bf16, fp8, int8"
    assert len(ctx) == 1 and ctx[0].get("type") == "text"
    assert "4096" in (ctx[0].get("value") or "") and "131072" in (ctx[0].get("value") or "")
    assert len(speed) == 1 and speed[0].get("type") == "number" and speed[0].get("value") == "10"
    assert speed[0].get("min") == "0"
    assert "运行量化 / 精度选型" in W.html_text(html)
    assert "量化精度与低比特算力配比选型" in W.html_text(html)
    assert "Quantization & Precision Tradeoff" in " ".join(W.html_strings(html))
    assert "精度预设对比" in W.html_text(html)
    assert "低精度算力倍率" in W.html_text(html)
    assert "KV 精度与上下文" in W.html_text(html)
    assert "W8A8-FP8" in W.label_text(html, "ins-quant-target")
    assert "10" in W.label_text(html, "ins-quant-speed")
    assert "场景 ctx" in W.label_text(html, "ins-quant-ctx")
    assert "ins-quant-status" in W.stale_tracked(js)
    assert "/api/insight_quant" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
        ("/api/insight_sla", "runInsightSla"),
        ("/api/insight_parallel", "runInsightParallel"),
        ("/api/insight_kv", "runInsightKv"),
        ("/api/insight_vec", "runInsightVec"),
        ("/api/insight_dispatch", "runInsightDispatch"),
        ("/api/insight_noc", "runInsightNoc"),
    ):
        assert fn in [c["fn"] for c in W.req_calls(js) if c["path"] == path]
    for control in ("ins-sla-run", "ins-par-run", "ins-kv-run", "ins-vec-run", "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightQuant"]
    assert "ins-quant-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-quant-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))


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
        base + "/api/insight_quant", data=json.dumps(body).encode("utf-8"),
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
    assert set(payload["baseline"]) == BASE_FIELDS
    assert summary["baseline_decode_tok_s"] == payload["baseline"]["decode_tok_s"]
    assert summary["baseline_hbm_GB"] == payload["baseline"]["hbm_used_GB"]
    assert summary["baseline_bottleneck"] == payload["baseline"]["bottleneck"]
    assert summary["decode_scaling"] in ("compute_bound", "memory_bound", "unknown")
    assert summary["prefill_scaling"] in ("compute_bound", "memory_bound", "unknown")
    _check_rows(payload["precision_sweep"], ROW_FIELDS)
    _check_rows(payload["compute_ratio_sweep"], CR_FIELDS)
    _check_rows(payload["kv_precision_sweep"], KV_FIELDS)
    names = [row["name"] for row in payload["precision_sweep"]]
    assert names == payload["presets"]
    if summary["best_precision"] is not None:
        hit = next(row for row in payload["precision_sweep"] if row["name"] == summary["best_precision"])
        assert hit["feasible"] is True
        assert hit["decode_tok_s"] == summary["best_decode_tok_s"]
    else:
        assert summary["best_decode_tok_s"] is None
        assert all(row["feasible"] is False for row in payload["precision_sweep"])
    if summary["lowest_hbm_precision"] is not None:
        lean = next(row for row in payload["precision_sweep"] if row["name"] == summary["lowest_hbm_precision"])
        assert lean["feasible"] is True
        assert lean["hbm_used_GB"] == summary["lowest_hbm_GB"]
    ratios = [row["ratio"] for row in payload["compute_ratio_sweep"]]
    assert ratios == payload["compute_ratios"] == sorted(set(ratios))
    assert 1.0 in ratios
    if summary["compute_knee_ratio"] is not None:
        assert summary["compute_knee_ratio"] in ratios
    ctxs = sorted({row["ctx"] for row in payload["kv_precision_sweep"]})
    assert ctxs == payload["ctx_points"]
    assert payload["ctx"] in ctxs
    dtypes = []
    for row in payload["kv_precision_sweep"]:
        if row["kv_dtype"] not in dtypes:
            dtypes.append(row["kv_dtype"])
        assert isinstance(row["feasible"], bool) and isinstance(row["oom"], bool)
        assert isinstance(row["capacity_unlock"], bool)
        if row["oom"]:
            assert row["feasible"] is False
        if row["capacity_unlock"]:
            assert row["feasible"] is True
            assert row["kv_dtype"] != "bf16"
    assert dtypes == payload["kv_dtypes"]
    for row in payload["precision_sweep"]:
        assert isinstance(row["feasible"], bool) and isinstance(row["oom"], bool)
        if row["oom"]:
            assert row["feasible"] is False
        if row["feasible"] and payload["baseline"]["decode_tok_s"]:
            assert row["speedup_vs_baseline"] is not None
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert payload["compute_preset"]
    assert payload["scaled_formats"]


def test_live_http_insight_quant():
    dense = {"chip_preset": "100T", "presets": ["BF16", "W8A8-FP8", "W4A16"],
             "compute_ratios": [1.0, 2.0], "compute_preset": "W8A8-FP8",
             "kv_dtypes": ["bf16", "fp8"], "ctx_points": [128, 512], "speedup_pct": 10.0,
             "scenario": {
                 "model": "qwen3-0.6b",
                 "serving": {"phase": "prefill", "batch": 1, "ctx": 128, "prompt": 128}}}
    moe = {"chip_preset": "100T", "presets": ["BF16", "W8A8-FP8", "W4A8-FP8"],
           "compute_ratios": [1.0, 2.0], "compute_preset": "W8A8-FP8",
           "kv_dtypes": ["bf16", "int8"], "ctx_points": [64, 256], "speedup_pct": 10.0,
           "scenario": {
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
        assert b'id="ins-quant-run"' in page and "运行量化 / 精度选型".encode() in page
        assert b'id="ins-quant-presets"' in page and b'id="ins-quant-target"' in page
        assert b'id="ins-quant-ratios"' in page and b'id="ins-quant-dtypes"' in page
        assert b'id="ins-quant-kv"' in page
        assert b'id="ins-quant-ctx"' in page and b'id="ins-quant-speed"' in page
        assert "量化精度与低比特算力配比选型".encode() in page
        assert b'id="ins-sla-run"' in page and b'id="ins-kv-run"' in page and b'id="ins-vec-run"' in page
        assert b"/api/insight_quant" in script
        assert "insight_quant: '量化精度与低比特算力'".encode() in script
        assert b"runInsightQuant" in script
        assert b"#ins-quant-kpis" in css and b"#ins-quant-tbl" in css
        assert b"#ins-quant-ratio" in css and b"#ins-quant-kv" in css
        dense_payload = _post(base, dense)
        moe_payload = _post(base, moe)
        bad = urllib.request.Request(
            base + "/api/insight_quant", data=b'{"compute_ratios": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("zero compute ratio must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
    assert dense_payload["compute_preset"] == "W8A8-FP8"
    assert dense_payload["presets"] == ["BF16", "W8A8-FP8", "W4A16"]
    _check_payload(dense_payload, "qwen3-0.6b", False)
    assert moe_payload["ctx"] == 64
    _check_payload(moe_payload, "ling-3.0-tiny", True)


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

