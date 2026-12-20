"""0.574: diffusion / DiT image and video generation panel on the Insight tab.

The panel calls POST /api/insight_gen (0.573) and renders that payload.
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
    "gnIntText", "gnList", "gnJoin", "gnPct", "gnWall", "gnKind", "gnSvg", "gnCross",
    "gnIsGen", "gnErrText", "gnReadInts", "gnReadOptFloat", "gnReadModels", "gnReadRes", "gnResText",
    "gnNoticeText", "syncGenInputs", "gnSwitchDefault",
    "gnPointMarks", "gnSweepClass", "gnSweepMarks", "gnThru", "gnStepsTable", "gnStepsChart",
    "gnScaleTable", "gnResTable", "gnCmpClass", "gnCmpMarks", "gnCmpTable", "gnRecs",
    "runInsightGen",
)
IDS = (
    "ins-gen-notice", "ins-gen-steps", "ins-gen-tp", "ins-gen-cfg", "ins-gen-batches",
    "ins-gen-res", "ins-gen-sla", "ins-gen-compare", "ins-gen-models",
    "ins-gen-run", "ins-gen-switch", "ins-gen-status", "ins-gen-kpis",
    "ins-gen-summary", "ins-gen-recs", "ins-gen-chart", "ins-gen-tbl",
    "ins-gen-tp-tbl", "ins-gen-cfg-tbl", "ins-gen-batch-tbl", "ins-gen-res-tbl", "ins-gen-cmp",
)
R_FIELDS = {
    "baseline", "basis", "batch", "batch_sweep", "batches", "best_tp", "cfg", "cfg_grid",
    "cfg_sweep", "chip", "chips", "compare_models", "dtype", "evals", "frames", "gen",
    "height", "image", "layout", "mapping", "max_sla_steps", "mode", "model",
    "model_comparison", "model_id", "n_chips", "num_steps", "recommendations",
    "resolution_sweep", "resolutions", "scaling_sweep", "steps", "steps_grid", "steps_sweep",
    "summary", "summary_zh", "target_latency_s", "tp", "tp_grid", "tp_sweep", "width",
}
SUM_FIELDS = {
    "baseline_per_step_ms", "baseline_total_s", "best_tp", "first_wall", "headline",
    "max_sla_steps", "recommendation", "recommendations", "summary_zh",
}
BASE_FIELDS = {
    "arithmetic_intensity", "array_util", "bound", "bound_kind", "cfg", "comm_ms",
    "comm_share_pct", "compute_ms", "compute_share_pct", "denoise_s", "feasible", "fits_hbm",
    "forward_ms", "hbm_cap_gib", "hbm_need_gib", "hbm_util_pct", "latent", "latent_tokens",
    "memory_ms", "memory_share_pct", "oom", "per_step_ms", "realtime_x", "seq_tokens",
    "sla_ok", "steps", "text_tokens", "throughput", "total_ms", "total_s",
}
META_FIELDS = {
    "act_fmt", "hidden", "image", "mode", "moe", "n_layers", "native_cfg", "native_frames",
    "native_height", "native_steps", "native_width", "params", "params_B", "w_fmt",
}
LAY_FIELDS = {"dp", "ep", "pp", "sp", "tp"}
SCALE_FIELDS = {"batch", "cfg", "resolution", "tp"}
REC_KEYS = {"kind", "steps", "text", "tp", "wall"}
ROW_FIELDS = {
    "batch", "cfg", "comm_share_pct", "feasible", "fits_hbm", "frames_per_s", "hbm_util_pct",
    "height", "image", "images_per_s", "latent_tokens", "oom", "per_step_ms",
    "scaling_efficiency_pct", "sla_ok", "speedup_vs_baseline", "steps", "throughput",
    "total_s", "tp", "width",
}
CMP_FIELDS = {
    "bound", "cfg", "fits_hbm", "frames", "frames_per_s", "height", "image", "images_per_s",
    "latent_tokens", "mode", "model_id", "per_step_ms", "point", "realtime_x", "seq_tokens",
    "steps", "throughput", "total_s", "width",
}
PT_FIELDS = {
    "arithmetic_intensity", "array_util", "batch", "bound", "bound_kind", "cfg", "comm_ms",
    "comm_share_pct", "compute_ms", "compute_share_pct", "denoise_s", "error", "feasible",
    "fits_hbm", "forward_ms", "frames", "frames_per_s", "hbm_cap_gib", "hbm_need_gib",
    "hbm_util_pct", "height", "image", "images_per_s", "latent", "latent_tokens", "memory_ms",
    "memory_share_pct", "mode", "oom", "per_step_ms", "realtime_x", "scaling_efficiency_pct",
    "seq_tokens", "sla_ok", "speedup_vs_baseline", "steps", "text_tokens", "throughput",
    "total_ms", "total_s", "tp", "warnings", "width",
}
ITEM_FIELDS = {"h", "length", "w"}
M_FIELDS = {"domain", "id", "label", "workload"}
WL_FIELDS = {"image"}
API_FIELDS = {
    "model_id", "chip", "n_chips", "mapping", "gen", "image", "mode", "model",
    "batch", "steps", "num_steps", "cfg", "frames", "height", "width", "tp", "dtype",
    "layout", "steps_grid", "tp_grid", "cfg_grid", "batches", "resolutions",
    "target_latency_s", "compare_models", "baseline", "steps_sweep", "tp_sweep",
    "cfg_sweep", "batch_sweep", "resolution_sweep", "scaling_sweep", "max_sla_steps",
    "best_tp", "model_comparison", "summary", "summary_zh", "recommendations", "evals",
    "basis", "chips",
}
POINT_FIELDS = {
    "steps", "cfg", "batch", "tp", "frames", "height", "width", "feasible", "fits_hbm",
    "oom", "error", "total_s", "total_ms", "denoise_s", "per_step_ms", "forward_ms",
    "compute_ms", "memory_ms", "comm_ms", "compute_share_pct", "memory_share_pct",
    "comm_share_pct", "arithmetic_intensity", "array_util", "hbm_need_gib", "hbm_cap_gib",
    "hbm_util_pct", "throughput", "images_per_s", "frames_per_s", "realtime_x",
    "latent_tokens", "seq_tokens", "text_tokens", "latent", "image", "mode", "bound",
    "bound_kind", "speedup_vs_baseline", "scaling_efficiency_pct", "sla_ok", "warnings",
}
API_SUM_FIELDS = {
    "headline", "recommendation", "summary_zh", "first_wall", "max_sla_steps", "best_tp",
    "baseline_total_s", "baseline_per_step_ms", "recommendations",
}
API_META_FIELDS = {
    "image", "mode", "params", "params_B", "n_layers", "hidden", "moe", "act_fmt", "w_fmt",
    "native_steps", "native_cfg", "native_frames", "native_height", "native_width",
}
API_CMP_FIELDS = {
    "model_id", "image", "mode", "steps", "cfg", "frames", "height", "width", "total_s",
    "per_step_ms", "throughput", "images_per_s", "frames_per_s", "realtime_x",
    "latent_tokens", "seq_tokens", "fits_hbm", "bound", "point",
}
API_REC_KEYS = {"kind", "text", "wall", "steps", "tp"}
COMPARE = ("wan2.1-14b", "wan2.1-1.3b", "hunyuanvideo",
           "lingbot-video-moe-dmd", "flux.2-klein-4b", "qwen-image")
GEN_MODEL = "wan2.1-14b"
IMAGE_MODEL = "flux.2-klein-4b"
SMALL = {"steps_grid": [4, 8], "tp_grid": [1], "cfg_grid": [2],
         "batches": [1], "resolutions": [[1280, 720]]}


def test_version_catalog_rules():
    assert __version__ == "0.580.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_gen_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_gen"] == "扩散 / DiT 图像与视频生成"
    assert keys[keys.index("insight_omni") + 1] == "insight_gen"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_gen"]
    assert [c["fn"] for c in calls] == ["runInsightGen"]
    assert calls[0]["chan"] == "insight_gen"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "steps_grid") in calls[0]["body"]
    assert ("id", "tp_grid") in calls[0]["body"]
    assert ("id", "cfg_grid") in calls[0]["body"]
    assert ("id", "batches") in calls[0]["body"]
    assert ("id", "resolutions") in calls[0]["body"]
    assert ("id", "target_latency_s") in calls[0]["body"]
    assert ("id", "compare_models") in calls[0]["body"]
    assert ("id", "compare") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "meta") == META_FIELDS
    assert W.props(blob, "lay") == LAY_FIELDS
    assert W.props(blob, "scale") == SCALE_FIELDS
    assert W.props(blob, "rec") == REC_KEYS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "cmp") == CMP_FIELDS
    assert W.props(blob, "pt") == PT_FIELDS
    assert W.props(blob, "item") == ITEM_FIELDS
    assert W.props(blob, "m") == M_FIELDS
    assert W.props(blob, "wl") == WL_FIELDS
    assert "fits_hbm" in W.strings(js)
    assert "场景基线" in W.strings(js)
    assert "steps_sweep" in W.props(blob, "r")
    assert "tp_sweep" in W.props(blob, "r")
    assert "cfg_sweep" in W.props(blob, "r")
    assert "batch_sweep" in W.props(blob, "r")
    assert "resolution_sweep" in W.props(blob, "r")
    assert "model_comparison" in W.props(blob, "r")
    assert "summary_zh" in W.props(blob, "r")
    assert "recommendations" in W.props(blob, "r")
    assert "baseline" in W.props(blob, "r")
    assert W.any_string_contains(js, "不是扩散")
    assert W.any_string_contains(js, "LLM / VLM / ASR / TTS")
    assert W.any_string_contains(js, "OOM")
    assert W.any_string_contains(js, "wan2.1-14b")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-omni-cmp") < ids.index("ins-gen-steps") < ids.index("ins-gen-cmp")
    steps = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-gen-steps"]
    tp = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-gen-tp"]
    cfg = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-gen-cfg"]
    batches = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-gen-batches"]
    res = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-gen-res"]
    sla = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-gen-sla"]
    compare = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-gen-compare"]
    models = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-gen-models"]
    assert len(steps) == 1 and steps[0].get("type") == "text"
    assert steps[0].get("value") == "4, 8, 12, 20, 30, 50"
    assert len(tp) == 1 and tp[0].get("type") == "text"
    assert tp[0].get("value") == "1, 2, 4, 8"
    assert len(cfg) == 1 and cfg[0].get("type") == "text"
    assert cfg[0].get("value") == "1, 2"
    assert len(batches) == 1 and batches[0].get("type") == "text"
    assert batches[0].get("value") == "1, 2, 4, 8"
    assert len(res) == 1 and res[0].get("type") == "text"
    assert res[0].get("value") == "832x480, 1280x720"
    assert len(sla) == 1 and sla[0].get("type") == "number"
    assert (sla[0].get("value") or "") == ""
    assert len(compare) == 1
    assert W.select_options(html, "ins-gen-compare") == ["", "default", "custom"]
    assert len(models) == 1 and models[0].get("type") == "text"
    assert (models[0].get("value") or "") == ""
    assert "运行扩散 / DiT 生成" in W.html_text(html)
    assert "扩散 / DiT 图像与视频生成" in W.html_text(html)
    assert "Diffusion / DiT Image" in " ".join(W.html_strings(html))
    assert "去噪步数扫描" in W.html_text(html)
    assert "TP 扫描" in W.html_text(html)
    assert "CFG 扫描" in W.html_text(html)
    assert "batch 扫描" in W.html_text(html)
    assert "分辨率扫描" in W.html_text(html)
    assert "图像 / 视频 DiT 对比" in W.html_text(html)
    assert "切换到 wan2.1-14b" in W.html_text(html)
    assert "50" in W.label_text(html, "ins-gen-steps")
    assert "8" in W.label_text(html, "ins-gen-tp")
    assert "2" in W.label_text(html, "ins-gen-cfg")
    assert "8" in W.label_text(html, "ins-gen-batches")
    assert "1280x720" in W.label_text(html, "ins-gen-res")
    assert "wan2.1-14b" in W.label_text(html, "ins-gen-compare")
    assert "ins-gen-status" in W.stale_tracked(js)
    assert "/api/insight_gen" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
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
    for control in ("ins-omni-run", "ins-moe-run", "ins-ctx-run", "ins-pt-run", "ins-sram-run",
                    "ins-pd-run", "ins-spec-run", "ins-quant-run", "ins-sla-run", "ins-par-run",
                    "ins-kv-run", "ins-vec-run", "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightGen"]
    assert "ins-gen-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-gen-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "gnErrText" in W.idents(fn)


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
        base + "/api/insight_gen", data=json.dumps(body).encode("utf-8"),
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


def _check_payload(payload, model, image, compared):
    assert payload["model_id"] == model
    assert payload["gen"] is True
    assert payload["image"] is image
    assert payload["mode"] == ("image" if image else "video")
    assert set(payload) == API_FIELDS | {"hash"}
    summary = payload["summary"]
    assert set(summary) == API_SUM_FIELDS
    assert isinstance(summary["headline"], str) and summary["headline"]
    assert isinstance(summary["recommendation"], str) and summary["recommendation"]
    assert isinstance(summary["summary_zh"], str) and summary["summary_zh"]
    assert payload["summary_zh"] == summary["summary_zh"]
    assert set(payload["baseline"]) == POINT_FIELDS
    assert set(payload["model"]) == API_META_FIELDS
    assert set(payload["layout"]) == {"tp", "pp", "ep", "dp", "sp"}
    assert set(payload["scaling_sweep"]) == {"tp", "cfg", "batch", "resolution"}
    recs = payload["recommendations"]
    assert recs
    for rec in recs:
        assert "kind" in rec and "text" in rec
        assert set(rec) <= API_REC_KEYS
        assert rec["text"]
    _check_rows(payload["steps_sweep"], POINT_FIELDS)
    _check_rows(payload["tp_sweep"], POINT_FIELDS)
    _check_rows(payload["cfg_sweep"], POINT_FIELDS)
    _check_rows(payload["batch_sweep"], POINT_FIELDS)
    _check_rows(payload["resolution_sweep"], POINT_FIELDS)
    steps = [row["steps"] for row in payload["steps_sweep"]]
    assert steps == sorted(steps) == payload["steps_grid"]
    lats = [row["total_s"] for row in payload["steps_sweep"]]
    assert all(lats[i] <= lats[i + 1] for i in range(len(lats) - 1)), lats
    for row in (payload["steps_sweep"] + payload["tp_sweep"] + payload["cfg_sweep"]
                + payload["batch_sweep"] + payload["resolution_sweep"]):
        assert isinstance(row["feasible"], bool)
        assert isinstance(row["fits_hbm"], bool)
        if row["oom"]:
            assert row["fits_hbm"] is False
    if compared:
        assert payload["compare_models"]
        assert payload["model_comparison"]
        for cmp in payload["model_comparison"]:
            assert set(cmp) == API_CMP_FIELDS
            assert set(cmp["point"]) == POINT_FIELDS
            assert isinstance(cmp["fits_hbm"], bool)
    else:
        assert payload["compare_models"] is None
        assert payload["model_comparison"] == []
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert "DiT" in summary["summary_zh"] or "计算" in summary["summary_zh"] or "HBM" in summary["summary_zh"]
    assert summary["recommendations"] == payload["recommendations"]
    assert payload["chips"]
    assert payload["baseline"]["total_s"] is not None
    assert payload["baseline"]["per_step_ms"] is not None
    assert "fits_hbm" in payload["baseline"]


def test_live_http_insight_gen():
    default = dict(SMALL)
    image = {"steps_grid": [4], "tp_grid": [1], "cfg_grid": [1],
             "batches": [1], "resolutions": [1024],
             "scenario": {"model": IMAGE_MODEL}}
    compared = {"steps_grid": [8], "tp_grid": [1], "cfg_grid": [2],
                "batches": [1], "resolutions": [[832, 480]], "compare": True,
                "scenario": {"model": "wan2.1-1.3b",
                             "serving": {"batch": 1, "ctx": 128, "prompt": 128, "out_len": 8}}}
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
        assert b'id="ins-gen-run"' in page and "运行扩散 / DiT 生成".encode() in page
        assert b'id="ins-gen-steps"' in page and b'id="ins-gen-cfg"' in page
        assert b'id="ins-gen-sla"' in page and b'id="ins-gen-compare"' in page
        assert b'id="ins-gen-models"' in page and b'id="ins-gen-cmp"' in page
        assert b'id="ins-gen-switch"' in page and b'id="ins-gen-res-tbl"' in page
        assert "扩散 / DiT 图像与视频生成".encode() in page
        assert b'id="ins-omni-run"' in page and b'id="ins-moe-run"' in page
        assert b"/api/insight_gen" in script
        assert "insight_gen: '扩散 / DiT 图像与视频生成'".encode() in script
        assert b"runInsightGen" in script
        assert b"steps_sweep" in script and b"tp_sweep" in script
        assert b"cfg_sweep" in script and b"batch_sweep" in script
        assert b"resolution_sweep" in script and b"model_comparison" in script
        assert b"summary_zh" in script and b"recommendations" in script
        assert b"#ins-gen-kpis" in css and b"#ins-gen-tbl" in css
        assert b"#ins-gen-tp-tbl" in css and b"#ins-gen-chart" in css
        assert b"#ins-gen-cfg-tbl" in css and b"#ins-gen-cmp" in css
        default_payload = _post(base, default)
        image_payload = _post(base, image)
        cmp_payload = _post(base, compared)
        bad = urllib.request.Request(
            base + "/api/insight_gen", data=b'{"steps_grid": [-1]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("negative steps must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        text = urllib.request.Request(
            base + "/api/insight_gen",
            data=b'{"scenario": {"model": "qwen3-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(text, timeout=30)
            raise AssertionError("a pure-text model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            err = json.loads(exc.read().decode("utf-8"))
            assert "diffusion" in err.get("error", "") or "DiT" in err.get("error", "")
        vlm = urllib.request.Request(
            base + "/api/insight_gen",
            data=b'{"scenario": {"model": "qwen3-vl-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(vlm, timeout=30)
            raise AssertionError("a VLM must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        asr = urllib.request.Request(
            base + "/api/insight_gen",
            data=b'{"scenario": {"model": "omniasr-ctc-1b-v2"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(asr, timeout=30)
            raise AssertionError("an ASR model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        tts = urllib.request.Request(
            base + "/api/insight_gen",
            data=b'{"scenario": {"model": "qwen3-tts-0.6b-base"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(tts, timeout=30)
            raise AssertionError("a TTS model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        unknown = urllib.request.Request(
            base + "/api/insight_gen",
            data=b'{"scenario": {"model": "not-a-model"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(unknown, timeout=30)
            raise AssertionError("an unknown model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
    _check_payload(default_payload, GEN_MODEL, False, False)
    _check_payload(image_payload, IMAGE_MODEL, True, False)
    _check_payload(cmp_payload, "wan2.1-1.3b", False, True)
    assert [row["model_id"] for row in cmp_payload["model_comparison"]] == list(COMPARE)


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

