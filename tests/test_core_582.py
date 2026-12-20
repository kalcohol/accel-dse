"""0.582: batching, concurrency scaling and continuous-batching goodput panel on the Insight tab.

The panel calls POST /api/insight_batch (0.581) and renders that payload.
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
from accel_dse.core.batch_insight import (DEFAULT_BATCH_SIZES, DEFAULT_CHUNK_SIZES,
                                         DEFAULT_DECODE_LEN, DEFAULT_MAX_TPOT_MS,
                                         DEFAULT_MAX_TTFT_MS, DEFAULT_MODEL,
                                         DEFAULT_PROMPT_LEN)
from accel_dse.core.catalog import entries
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
FUNCS = (
    "btIntText", "btList", "btJoin", "btPct", "btNum", "btBottleneck", "btDriver", "btSla",
    "btIsLlm", "btErrText", "btReadInts", "btReadOptFloat", "btNoticeText", "syncBatchInputs",
    "btSwitchDefault", "btSnapMarks", "btCurveClass", "btCurveMarks", "btCurveTable",
    "btChunkClass", "btChunkMarks", "btChunkTable", "btRecs", "runInsightBatch",
)
IDS = (
    "ins-bt-notice", "ins-bt-batches", "ins-bt-ttft", "ins-bt-tpot", "ins-bt-chunks",
    "ins-bt-run", "ins-bt-switch", "ins-bt-status", "ins-bt-kpis", "ins-bt-summary",
    "ins-bt-recs", "ins-bt-curve", "ins-bt-chunk",
)
R_FIELDS = {
    "basis", "batch_insight", "batch_sizes", "chip", "chips", "chunk_sizes",
    "chunked_prefill", "ctx_decode", "ctx_prefill", "curve", "decode_len", "dtype",
    "evals", "gen_len", "kv_dtype", "layout", "mapping", "max_tpot_ms", "max_ttft_ms",
    "model_id", "n_chips", "operating_points", "output_len", "prompt_len",
    "recommendations", "summary", "summary_zh", "tp",
}
SUM_FIELDS = {"headline", "recommendation", "recommendations", "summary_zh"}
OPS_FIELDS = {
    "b_best_goodput", "b_knee", "b_max_feasible", "b_oom_ceiling", "b_peak_throughput",
    "batch_efficiency_gain", "knee_reason", "oom_driver",
}
SNAP_FIELDS = {
    "batch", "decode_bottleneck", "fits_hbm", "goodput_tok_s", "hbm_used_gb",
    "meets_sla", "system_decode_tok_s", "tpot_ms", "ttft_ms",
}
LAY_FIELDS = {"dp", "ep", "pp", "tp"}
CH_FIELDS = {
    "batch", "decode_tpot_ms", "error", "full_prompt_itl_ms", "full_prompt_prefill_ms",
    "full_prompt_stall_ratio", "itl_budget_ms", "points", "prompt_len",
    "recommended_chunk_size", "recommended_reason",
}
ROW_FIELDS = {
    "batch", "compute_util_pct", "decode_bottleneck", "decode_bound", "error",
    "fits_hbm", "goodput_tok_s", "hbm_bw_util_pct", "hbm_capacity_gb", "hbm_used_gb",
    "hbm_util_pct", "kv_cache_gb", "meets_sla", "meets_tpot_sla", "meets_ttft_sla",
    "per_user_decode_tok_s", "prefill_bound", "prefill_tok_s", "system_decode_tok_s",
    "tpot_ms", "ttft_ms", "weights_gb",
}
PT_FIELDS = {
    "chunk_prefill_ms", "chunk_size", "chunks_per_prompt", "decode_tpot_ms", "error",
    "fits_hbm", "itl_stall_ratio", "meets_itl_budget", "worst_case_itl_ms",
}
REC_KEYS = {"batch", "chunk_size", "kind", "text"}
M_FIELDS = {"domain", "id", "kv_cache", "label"}
API_FIELDS = R_FIELDS
API_SUM_FIELDS = SUM_FIELDS
API_OPS_FIELDS = OPS_FIELDS
API_SNAP_FIELDS = SNAP_FIELDS
API_LAY_FIELDS = LAY_FIELDS
API_CH_FIELDS = CH_FIELDS
API_ROW_FIELDS = ROW_FIELDS
API_PT_FIELDS = PT_FIELDS
API_REC_KEYS = REC_KEYS
SMALL = {"batch_sizes": [1, 2], "chunk_sizes": [64, 128], "prompt_len": 128,
         "decode_len": 4, "max_ttft_ms": 5000.0, "max_tpot_ms": 500.0}
CUSTOM = {"batch_sizes": [1, 2, 4], "chunk_sizes": [64, 128], "prompt_len": 128,
          "decode_len": 4, "max_ttft_ms": 4000.0, "max_tpot_ms": 200.0}


def test_version_catalog_rules():
    assert __version__ == "0.583.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8
    assert DEFAULT_MODEL == "qwen3-32b"
    assert DEFAULT_BATCH_SIZES == (1, 2, 4, 8, 16, 32, 64, 128, 256)
    assert DEFAULT_CHUNK_SIZES == (512, 1024, 2048, 4096)
    assert DEFAULT_PROMPT_LEN == 2048 and DEFAULT_DECODE_LEN == 512
    assert DEFAULT_MAX_TTFT_MS == 2000.0 and DEFAULT_MAX_TPOT_MS == 50.0


def test_insight_batch_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_batch"] == "批处理并发扩展与 Continuous Batching Goodput"
    assert keys[keys.index("insight_roofline") + 1] == "insight_batch"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_batch"]
    assert [c["fn"] for c in calls] == ["runInsightBatch"]
    assert calls[0]["chan"] == "insight_batch"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "batch_sizes") in calls[0]["body"]
    assert ("id", "chunk_sizes") in calls[0]["body"]
    assert ("id", "max_ttft_ms") in calls[0]["body"]
    assert ("id", "max_tpot_ms") in calls[0]["body"]
    assert ("id", "chip") in calls[0]["body"]
    assert ("id", "dtype") in calls[0]["body"]
    assert ("id", "kv_dtype") in calls[0]["body"]
    assert ("id", "tp") in calls[0]["body"]
    assert ("id", "prompt_len") in calls[0]["body"]
    assert ("id", "decode_len") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "ops") == OPS_FIELDS
    assert W.props(blob, "lay") == LAY_FIELDS
    assert W.props(blob, "ch") == CH_FIELDS
    assert W.props(blob, "op") == SNAP_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "pt") == PT_FIELDS
    assert W.props(blob, "rec") == REC_KEYS
    assert W.props(blob, "m") == M_FIELDS
    assert "fits_hbm" in W.strings(js)
    assert "operating_points" in W.props(blob, "r")
    assert "curve" in W.props(blob, "r")
    assert "chunked_prefill" in W.props(blob, "r")
    assert "summary_zh" in W.props(blob, "r")
    assert "recommendations" in W.props(blob, "r")
    assert W.any_string_contains(js, "不是自回归")
    assert W.any_string_contains(js, "自回归 LLM")
    assert W.any_string_contains(js, "OOM")
    assert W.any_string_contains(js, "qwen3-32b")
    assert W.any_string_contains(js, "goodput")
    assert W.any_string_contains(js, "B_knee")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-rf-dec-op") < ids.index("ins-bt-batches") < ids.index("ins-bt-chunk")
    batches = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-bt-batches"]
    ttft = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-bt-ttft"]
    tpot = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-bt-tpot"]
    chunks = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-bt-chunks"]
    assert len(batches) == 1 and batches[0].get("type") == "text"
    assert batches[0].get("value") == "1, 2, 4, 8, 16, 32, 64, 128, 256"
    assert len(ttft) == 1 and ttft[0].get("type") == "number"
    assert ttft[0].get("value") == "2000"
    assert len(tpot) == 1 and tpot[0].get("type") == "number"
    assert tpot[0].get("value") == "50"
    assert len(chunks) == 1 and chunks[0].get("type") == "text"
    assert chunks[0].get("value") == "512, 1024, 2048, 4096"
    assert "运行批处理并发扩展" in W.html_text(html)
    assert "批处理并发扩展与 Continuous Batching Goodput" in W.html_text(html)
    assert "Batching, Concurrency Scaling" in " ".join(W.html_strings(html))
    assert "Batch-Size 缩放曲线" in W.html_text(html)
    assert "Chunked Prefill 权衡" in W.html_text(html)
    assert "切换到 qwen3-32b" in W.html_text(html)
    assert "256" in W.label_text(html, "ins-bt-batches")
    assert "2000" in W.label_text(html, "ins-bt-ttft")
    assert "50" in W.label_text(html, "ins-bt-tpot")
    assert "4096" in W.label_text(html, "ins-bt-chunks")
    assert "ins-bt-status" in W.stale_tracked(js)
    assert "/api/insight_batch" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
        ("/api/insight_roofline", "runInsightRoofline"),
        ("/api/insight_bio", "runInsightBio"),
        ("/api/insight_chip", "runInsightChip"),
        ("/api/insight_gen", "runInsightGen"),
        ("/api/insight_omni", "runInsightOmni"),
        ("/api/insight_moe", "runInsightMoe"),
        ("/api/insight_context", "runInsightContext"),
        ("/api/insight_power_tco", "runInsightPowerTco"),
        ("/api/insight_sram", "runInsightSram"),
        ("/api/insight_pd", "runInsightPd"),
        ("/api/insight_spec", "runInsightSpec"),
        ("/api/insight_quant", "runInsightQuant"),
        ("/api/insight_sla", "runInsightSla"),
        ("/api/insight_parallel", "runInsightParallel"),
        ("/api/insight_kv", "runInsightKv"),
        ("/api/insight_vec", "runInsightVec"),
        ("/api/insight_dispatch", "runInsightDispatch"),
        ("/api/insight_noc", "runInsightNoc"),
    ):
        assert fn in [c["fn"] for c in W.req_calls(js) if c["path"] == path]
    for control in ("ins-rf-run", "ins-bio-run", "ins-chip-run", "ins-gen-run", "ins-omni-run",
                    "ins-moe-run", "ins-ctx-run", "ins-pt-run", "ins-sram-run", "ins-pd-run",
                    "ins-spec-run", "ins-quant-run", "ins-sla-run", "ins-par-run", "ins-kv-run",
                    "ins-vec-run", "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightBatch"]
    assert "ins-bt-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-bt-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "btErrText" in W.idents(fn)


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
        base + "/api/insight_batch", data=json.dumps(body).encode("utf-8"),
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


def _check_snap(snap):
    if snap is None:
        return
    assert set(snap) == API_SNAP_FIELDS


def _check_payload(payload, model, batches):
    assert payload["model_id"] == model
    assert payload["batch_insight"] is True
    assert set(payload) == API_FIELDS | {"hash"}
    summary = payload["summary"]
    assert set(summary) == API_SUM_FIELDS
    assert isinstance(summary["headline"], str) and summary["headline"]
    assert isinstance(summary["recommendation"], str) and summary["recommendation"]
    assert isinstance(summary["summary_zh"], str) and summary["summary_zh"]
    assert payload["summary_zh"] == summary["summary_zh"]
    recs = payload["recommendations"]
    assert recs
    for rec in recs:
        assert "kind" in rec and "text" in rec
        assert set(rec) <= API_REC_KEYS
        assert rec["text"]
    ops = payload["operating_points"]
    assert set(ops) == API_OPS_FIELDS
    _check_snap(ops["b_max_feasible"])
    _check_snap(ops["b_knee"])
    _check_snap(ops["b_best_goodput"])
    _check_snap(ops["b_peak_throughput"])
    assert ops["oom_driver"] in ("weights", "kv_cache")
    assert ops["knee_reason"]
    assert set(payload["layout"]) == API_LAY_FIELDS
    assert payload["batch_sizes"] == sorted(set(int(x) for x in batches))
    _check_rows(payload["curve"], API_ROW_FIELDS)
    assert [row["batch"] for row in payload["curve"]] == payload["batch_sizes"]
    ch = payload["chunked_prefill"]
    assert set(ch) == API_CH_FIELDS
    _check_rows(ch["points"], API_PT_FIELDS)
    if ch["recommended_chunk_size"] is not None:
        assert ch["recommended_chunk_size"] in [p["chunk_size"] for p in ch["points"]]
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert ("B_max" in summary["summary_zh"] or "batch" in summary["summary_zh"]
            or "chunk" in summary["summary_zh"].lower())
    assert summary["recommendations"] == payload["recommendations"]
    assert payload["chips"]
    assert payload["prompt_len"] >= 1
    assert payload["decode_len"] >= 1


def test_live_http_insight_batch():
    default = dict(SMALL)
    custom = dict(CUSTOM)
    custom["scenario"] = {"model": "qwen3-8b",
                          "serving": {"batch": 1, "ctx": 128, "prompt": 128, "out_len": 4}}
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
        assert b'id="ins-bt-run"' in page and "运行批处理并发扩展".encode() in page
        assert b'id="ins-bt-batches"' in page and b'id="ins-bt-curve"' in page
        assert b'id="ins-bt-chunk"' in page and b'id="ins-bt-ttft"' in page
        assert b'id="ins-bt-tpot"' in page and b'id="ins-bt-chunks"' in page
        assert b'id="ins-bt-switch"' in page
        assert "批处理并发扩展与 Continuous Batching Goodput".encode() in page
        assert b'id="ins-rf-run"' in page and b'id="ins-bio-run"' in page
        assert b"/api/insight_batch" in script
        assert "insight_batch: '批处理并发扩展与 Continuous Batching Goodput'".encode() in script
        assert b"runInsightBatch" in script
        assert b"operating_points" in script and b"chunked_prefill" in script
        assert b"curve" in script
        assert b"summary_zh" in script and b"recommendations" in script
        assert b"b_max_feasible" in script and b"b_best_goodput" in script
        assert b"#ins-bt-kpis" in css and b"#ins-bt-curve" in css
        assert b"#ins-bt-chunk" in css
        default_payload = _post(base, default)
        custom_payload = _post(base, custom)
        bad = urllib.request.Request(
            base + "/api/insight_batch", data=b'{"batch_sizes": [-1]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("negative batch_sizes must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        empty = urllib.request.Request(
            base + "/api/insight_batch", data=b'{"batch_sizes": []}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(empty, timeout=30)
            raise AssertionError("empty batch_sizes must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        sla = urllib.request.Request(
            base + "/api/insight_batch", data=b'{"max_tpot_ms": -1}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(sla, timeout=30)
            raise AssertionError("negative SLA must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        ttft = urllib.request.Request(
            base + "/api/insight_batch", data=b'{"max_ttft_ms": 0}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(ttft, timeout=30)
            raise AssertionError("non-positive TTFT SLA must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        chip = urllib.request.Request(
            base + "/api/insight_batch",
            data=b'{"chip": "not-a-chip"}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(chip, timeout=30)
            raise AssertionError("an unknown chip must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        unknown = urllib.request.Request(
            base + "/api/insight_batch",
            data=b'{"scenario": {"model": "not-a-model"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(unknown, timeout=30)
            raise AssertionError("an unknown model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        protein = urllib.request.Request(
            base + "/api/insight_batch",
            data=b'{"scenario": {"model": "boltz-1"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(protein, timeout=30)
            raise AssertionError("a protein model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            err = json.loads(exc.read().decode("utf-8"))
            assert "autoregressive" in err.get("error", "") or "LLM" in err.get("error", "")
        gen = urllib.request.Request(
            base + "/api/insight_batch",
            data=b'{"scenario": {"model": "wan2.1-14b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(gen, timeout=30)
            raise AssertionError("a gen model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
    _check_payload(default_payload, DEFAULT_MODEL, SMALL["batch_sizes"])
    _check_payload(custom_payload, "qwen3-8b", CUSTOM["batch_sizes"])
    assert custom_payload["prompt_len"] == 128
    assert custom_payload["decode_len"] == 4
    assert custom_payload["max_ttft_ms"] == 4000.0
    assert custom_payload["max_tpot_ms"] == 200.0
    assert custom_payload["chunk_sizes"] == [64, 128]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

