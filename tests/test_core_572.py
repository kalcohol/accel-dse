"""0.572: multimodal vision / audio tower and Omni pipeline panel on the Insight tab.

The panel calls POST /api/insight_omni (0.571) and renders that payload.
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
    "omIntText", "omList", "omJoin", "omPct", "omWall", "omKind", "omSvg", "omCross",
    "omHasVision", "omHasAudio", "omIsMultimodal", "omErrText",
    "omReadInts", "omReadFloats", "omReadOptFloat", "omReadModels", "omReadRes", "omResText",
    "omNoticeText", "syncOmniInputs", "omSwitchDefault",
    "omPointMarks", "omSweepClass", "omSweepMarks", "omVisionTable", "omVisionChart",
    "omResTable", "omAudioTable", "omCmpClass", "omCmpMarks", "omCmpTable", "omRecs",
    "runInsightOmni",
)
IDS = (
    "ins-omni-notice", "ins-omni-images", "ins-omni-res", "ins-omni-audio",
    "ins-omni-tpot", "ins-omni-ttft", "ins-omni-compare", "ins-omni-models",
    "ins-omni-run", "ins-omni-switch", "ins-omni-status", "ins-omni-kpis",
    "ins-omni-summary", "ins-omni-recs", "ins-omni-chart", "ins-omni-tbl",
    "ins-omni-res-tbl", "ins-omni-audio-tbl", "ins-omni-cmp",
)
R_FIELDS = {
    "audio_s", "audio_seconds", "audio_sweep", "baseline", "basis", "batch", "chip", "chips",
    "compare_models", "crossovers", "ctx", "evals", "gen_len", "has_audio", "has_vision",
    "image_counts", "image_h", "image_w", "images", "layout", "mapping", "max_fit_images",
    "max_sla_images", "max_tpot_ms", "max_ttft_ms", "model_comparison", "model_id",
    "multimodal", "n_chips", "out_len", "output_len", "prompt", "prompt_len",
    "recommendations", "resolution_sweep", "resolutions", "summary", "summary_zh", "tower",
    "video_frames", "videos", "vision_sweep", "vision_tower_crossover_images",
    "vision_vs_llm_crossover_images", "visual_token_crossover_images",
}
SUM_FIELDS = {
    "baseline_kv_gib", "baseline_llm_prefill_share_pct", "baseline_vision_share_pct",
    "first_wall", "headline", "max_fit_images", "max_sla_images", "recommendation",
    "recommendations", "summary_zh", "vision_tower_crossover_images",
    "vision_vs_llm_crossover_images", "vision_vs_llm_crossover_kind",
    "visual_token_crossover_images",
}
BASE_FIELDS = {
    "audio_encoder_ms", "audio_s", "audio_share_pct", "audio_tokens", "decode_bound",
    "decode_tok_s", "expanded_prompt", "feasible", "fits_hbm", "hbm_cap_gib", "hbm_need_gib",
    "hbm_util_pct", "image_h", "image_tokens", "image_w", "images", "kv_bytes", "kv_gib",
    "llm_prefill_ms", "llm_prefill_share_pct", "oom", "prefill_bound", "prefill_tok_s",
    "sla_ok", "text_prompt", "tokens_per_image", "tower_ms", "tower_share_pct", "tpot_ms",
    "ttft_ms", "vision_share_pct", "vision_tower_ms", "visual_tokens",
}
TOWER_FIELDS = {
    "audio_dtype", "audio_kind", "audio_params", "audio_params_M", "audio_rate",
    "has_audio", "has_vision", "vision_depth", "vision_dtype", "vision_family",
    "vision_hidden", "vision_label", "vision_params", "vision_params_B", "vision_w_Bpp",
}
LAY_FIELDS = {"dp", "ep", "pp", "tp"}
XO_FIELDS = {
    "max_fit_images", "max_sla_images", "search_hi_images", "vision_tower_crossover_images",
    "vision_vs_llm_crossover_images", "vision_vs_llm_crossover_kind",
    "visual_token_crossover_images",
}
REC_KEYS = {"images", "kind", "text", "wall"}
ROW_FIELDS = {
    "feasible", "fits_hbm", "hbm_util_pct", "image_h", "image_tokens", "image_w", "images",
    "kv_gib", "llm_prefill_ms", "oom", "sla_ok", "tower_share_pct", "tpot_ms", "ttft_ms",
    "vision_share_pct", "vision_tower_ms", "visual_tokens",
}
AUD_FIELDS = {
    "audio_encoder_ms", "audio_s", "audio_share_pct", "audio_tokens", "fits_hbm",
    "hbm_util_pct", "llm_prefill_ms", "rtf", "tower_share_pct", "ttft_ms",
}
CMP_FIELDS = {
    "audio_encoder_ms", "audio_kind", "audio_tokens", "fits_hbm", "has_audio", "has_vision",
    "image_tokens", "kv_gib", "llm_prefill_ms", "model_id", "point", "tower_share_pct",
    "tpot_ms", "ttft_ms", "vision_label", "vision_tower_ms",
}
PT_FIELDS = {
    "asr_encoder_s", "asr_first_token_s", "audio_encoder_ms", "audio_s", "audio_share_pct",
    "audio_tokens", "batch", "decode_bound", "decode_tok_s", "error", "expanded_prompt",
    "feasible", "fits_hbm", "gen_len", "hbm_cap_gib", "hbm_need_gib", "hbm_util_pct",
    "image_h", "image_tokens", "image_w", "images", "kv_bytes", "kv_gib", "llm_prefill_ms",
    "llm_prefill_share_pct", "oom", "out_len", "prefill_bound", "prefill_tok_s", "prompt_len",
    "rtf", "rtf_ttft", "sla_ok", "text_prompt", "tokens_per_image", "tower_ms",
    "tower_share_pct", "tpot_ms", "ttft_ms", "video_frames", "videos", "vision_share_pct",
    "vision_tower_ms", "visual_tokens", "warnings",
}
ITEM_FIELDS = {"h", "length", "w"}
M_FIELDS = {"domain", "id", "label", "vision"}
API_FIELDS = {
    "model_id", "chip", "n_chips", "mapping", "multimodal", "has_vision", "has_audio",
    "tower", "batch", "ctx", "prompt", "prompt_len", "output_len", "gen_len", "out_len",
    "images", "image_w", "image_h", "videos", "video_frames", "audio_s", "layout",
    "image_counts", "resolutions", "audio_seconds", "max_tpot_ms", "max_ttft_ms",
    "compare_models", "baseline", "vision_sweep", "resolution_sweep", "audio_sweep",
    "crossovers", "vision_tower_crossover_images", "visual_token_crossover_images",
    "vision_vs_llm_crossover_images", "max_fit_images", "max_sla_images",
    "model_comparison", "summary", "summary_zh", "recommendations", "evals", "basis",
    "chips",
}
POINT_FIELDS = {
    "images", "image_w", "image_h", "videos", "video_frames", "audio_s", "batch",
    "prompt_len", "text_prompt", "expanded_prompt", "out_len", "gen_len", "feasible",
    "fits_hbm", "oom", "error", "ttft_ms", "tpot_ms", "prefill_tok_s", "decode_tok_s",
    "vision_tower_ms", "audio_encoder_ms", "tower_ms", "llm_prefill_ms", "vision_share_pct",
    "audio_share_pct", "tower_share_pct", "llm_prefill_share_pct", "image_tokens",
    "audio_tokens", "tokens_per_image", "visual_tokens", "kv_bytes", "kv_gib",
    "hbm_need_gib", "hbm_cap_gib", "hbm_util_pct", "rtf", "rtf_ttft", "asr_encoder_s",
    "asr_first_token_s", "prefill_bound", "decode_bound", "sla_ok", "warnings",
}
API_SUM_FIELDS = {
    "headline", "recommendation", "summary_zh", "first_wall",
    "vision_tower_crossover_images", "visual_token_crossover_images",
    "vision_vs_llm_crossover_images", "vision_vs_llm_crossover_kind",
    "max_fit_images", "max_sla_images", "baseline_vision_share_pct",
    "baseline_llm_prefill_share_pct", "baseline_kv_gib", "recommendations",
}
API_TOWER_FIELDS = {
    "has_vision", "has_audio", "vision_family", "vision_label", "vision_depth",
    "vision_hidden", "vision_params", "vision_params_B", "vision_w_Bpp", "vision_dtype",
    "audio_kind", "audio_params", "audio_params_M", "audio_dtype", "audio_rate",
}
API_XO_FIELDS = {
    "vision_tower_crossover_images", "visual_token_crossover_images",
    "vision_vs_llm_crossover_images", "vision_vs_llm_crossover_kind",
    "max_fit_images", "max_sla_images", "search_hi_images",
}
API_CMP_FIELDS = {
    "model_id", "has_vision", "has_audio", "vision_label", "audio_kind",
    "vision_tower_ms", "audio_encoder_ms", "tower_ms", "llm_prefill_ms",
    "ttft_ms", "tpot_ms", "image_tokens", "audio_tokens", "kv_gib", "fits_hbm",
    "tower_share_pct", "point",
}
API_REC_KEYS = {"kind", "text", "wall", "images"}
COMPARE = ("qwen3-vl-8b", "qwen2.5-omni-7b", "qwen3-omni-30b-a3b")
OMNI_MODEL = "qwen2.5-omni-7b"


def test_version_catalog_rules():
    assert __version__ == "0.574.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_omni_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_omni"] == "多模态视觉/音频塔与 Omni 流水线"
    assert keys[keys.index("insight_moe") + 1] == "insight_omni"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_omni"]
    assert [c["fn"] for c in calls] == ["runInsightOmni"]
    assert calls[0]["chan"] == "insight_omni"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "image_counts") in calls[0]["body"]
    assert ("id", "resolutions") in calls[0]["body"]
    assert ("id", "audio_seconds") in calls[0]["body"]
    assert ("id", "max_tpot_ms") in calls[0]["body"]
    assert ("id", "max_ttft_ms") in calls[0]["body"]
    assert ("id", "compare_models") in calls[0]["body"]
    assert ("id", "compare") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "tower") == TOWER_FIELDS
    assert W.props(blob, "lay") == LAY_FIELDS
    assert W.props(blob, "xo") == XO_FIELDS
    assert W.props(blob, "rec") == REC_KEYS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "aud") == AUD_FIELDS
    assert W.props(blob, "cmp") == CMP_FIELDS
    assert W.props(blob, "pt") == PT_FIELDS
    assert W.props(blob, "item") == ITEM_FIELDS
    assert W.props(blob, "m") == M_FIELDS
    assert "fits_hbm" in W.strings(js)
    assert "场景基线" in W.strings(js)
    assert "vision_sweep" in W.idents(blob) or "vision_sweep" in W.props(blob, "r")
    assert "resolution_sweep" in W.props(blob, "r")
    assert "audio_sweep" in W.props(blob, "r")
    assert "model_comparison" in W.props(blob, "r")
    assert "summary_zh" in W.props(blob, "r")
    assert "recommendations" in W.props(blob, "r")
    assert "baseline" in W.props(blob, "r")
    assert W.any_string_contains(js, "纯文本")
    assert W.any_string_contains(js, "自回归 LLM")
    assert W.any_string_contains(js, "OOM")
    assert W.any_string_contains(js, "qwen3-vl-8b")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-moe-hbm-tbl") < ids.index("ins-omni-images") < ids.index("ins-omni-cmp")
    images = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-omni-images"]
    res = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-omni-res"]
    audio = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-omni-audio"]
    tpot = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-omni-tpot"]
    ttft = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-omni-ttft"]
    compare = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-omni-compare"]
    models = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-omni-models"]
    assert len(images) == 1 and images[0].get("type") == "text"
    assert images[0].get("value") == "0, 1, 2, 4, 8, 16, 32"
    assert len(res) == 1 and res[0].get("type") == "text"
    assert res[0].get("value") == "448, 768, 1024, 1280"
    assert len(audio) == 1 and audio[0].get("type") == "text"
    assert audio[0].get("value") == "0, 1, 5, 10, 30"
    assert len(tpot) == 1 and tpot[0].get("type") == "number"
    assert (tpot[0].get("value") or "") == ""
    assert len(ttft) == 1 and ttft[0].get("type") == "number"
    assert (ttft[0].get("value") or "") == ""
    assert len(compare) == 1
    assert W.select_options(html, "ins-omni-compare") == ["", "default", "custom"]
    assert len(models) == 1 and models[0].get("type") == "text"
    assert (models[0].get("value") or "") == ""
    assert "运行多模态 / Omni 流水线" in W.html_text(html)
    assert "多模态视觉/音频塔与 Omni 流水线" in W.html_text(html)
    assert "Multimodal Vision / Audio Tower" in " ".join(W.html_strings(html))
    assert "图像数扫描" in W.html_text(html)
    assert "分辨率扫描" in W.html_text(html)
    assert "音频秒扫描" in W.html_text(html)
    assert "VLM / Omni 对比" in W.html_text(html)
    assert "切换到 qwen3-vl-8b" in W.html_text(html)
    assert "32" in W.label_text(html, "ins-omni-images")
    assert "1280" in W.label_text(html, "ins-omni-res")
    assert "30" in W.label_text(html, "ins-omni-audio")
    assert "qwen3-vl-8b" in W.label_text(html, "ins-omni-compare")
    assert "ins-omni-status" in W.stale_tracked(js)
    assert "/api/insight_omni" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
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
    for control in ("ins-moe-run", "ins-ctx-run", "ins-pt-run", "ins-sram-run", "ins-pd-run",
                    "ins-spec-run", "ins-quant-run", "ins-sla-run", "ins-par-run", "ins-kv-run",
                    "ins-vec-run", "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightOmni"]
    assert "ins-omni-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-omni-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "omErrText" in W.idents(fn)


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
        base + "/api/insight_omni", data=json.dumps(body).encode("utf-8"),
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


def _check_payload(payload, model, has_vision, has_audio, compared):
    assert payload["model_id"] == model
    assert payload["multimodal"] is True
    assert payload["has_vision"] is has_vision
    assert payload["has_audio"] is has_audio
    assert set(payload) == API_FIELDS | {"hash"}
    summary = payload["summary"]
    assert set(summary) == API_SUM_FIELDS
    assert isinstance(summary["headline"], str) and summary["headline"]
    assert isinstance(summary["recommendation"], str) and summary["recommendation"]
    assert isinstance(summary["summary_zh"], str) and summary["summary_zh"]
    assert payload["summary_zh"] == summary["summary_zh"]
    assert set(payload["baseline"]) == POINT_FIELDS
    assert set(payload["tower"]) == API_TOWER_FIELDS
    assert set(payload["crossovers"]) == API_XO_FIELDS
    assert set(payload["layout"]) == {"tp", "pp", "ep", "dp"}
    recs = payload["recommendations"]
    assert recs
    for rec in recs:
        assert "kind" in rec and "text" in rec
        assert set(rec) <= API_REC_KEYS
        assert rec["text"]
    if has_vision:
        _check_rows(payload["vision_sweep"], POINT_FIELDS)
        _check_rows(payload["resolution_sweep"], POINT_FIELDS)
        images = [row["images"] for row in payload["vision_sweep"]]
        assert images == sorted(images) == payload["image_counts"]
        vis_t = [row["vision_tower_ms"] for row in payload["vision_sweep"]]
        ttft = [row["ttft_ms"] for row in payload["vision_sweep"]]
        kv = [row["kv_bytes"] for row in payload["vision_sweep"]]
        assert all(vis_t[i] <= vis_t[i + 1] for i in range(len(vis_t) - 1)), vis_t
        assert all(ttft[i] <= ttft[i + 1] for i in range(len(ttft) - 1)), ttft
        assert all(kv[i] <= kv[i + 1] for i in range(len(kv) - 1)), kv
    else:
        assert payload["vision_sweep"] is None
        assert payload["resolution_sweep"] is None
    if has_audio:
        assert payload["audio_sweep"] is not None
        _check_rows(payload["audio_sweep"], POINT_FIELDS)
        secs = [row["audio_s"] for row in payload["audio_sweep"]]
        assert secs == sorted(secs) == payload["audio_seconds"]
    else:
        assert payload["audio_sweep"] is None
    for row in (payload["vision_sweep"] or []) + (payload["resolution_sweep"] or []) + (
            payload["audio_sweep"] or []):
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
    assert "视觉" in summary["summary_zh"] or "LLM" in summary["summary_zh"]
    assert summary["recommendations"] == payload["recommendations"]
    assert payload["chips"]
    assert payload["baseline"]["ttft_ms"] is not None
    assert payload["baseline"]["tpot_ms"] is not None
    assert "fits_hbm" in payload["baseline"]


def test_live_http_insight_omni():
    vlm = {"chip_preset": "100T", "image_counts": [0, 1, 2], "resolutions": [1024],
           "scenario": {
               "model": "qwen3-vl-8b",
               "serving": {"phase": "decode", "batch": 1, "ctx": 128, "prompt": 128,
                           "out_len": 32, "images": 1}}}
    omni = {"chip_preset": "100T", "image_counts": [1], "resolutions": [1024],
            "audio_seconds": [0.0, 5.0],
            "scenario": {
                "model": OMNI_MODEL,
                "serving": {"phase": "decode", "batch": 1, "ctx": 128, "prompt": 128,
                            "out_len": 32, "images": 1, "audio_s": 5.0}}}
    compared = {"chip_preset": "100T", "image_counts": [1], "resolutions": [1024],
                "compare": True,
                "scenario": {
                    "model": "qwen3-vl-8b",
                    "serving": {"phase": "decode", "batch": 1, "ctx": 128, "prompt": 128,
                                "out_len": 32, "images": 1}}}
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
        assert b'id="ins-omni-run"' in page and "运行多模态 / Omni 流水线".encode() in page
        assert b'id="ins-omni-images"' in page and b'id="ins-omni-res"' in page
        assert b'id="ins-omni-audio"' in page and b'id="ins-omni-compare"' in page
        assert b'id="ins-omni-models"' in page and b'id="ins-omni-cmp"' in page
        assert b'id="ins-omni-switch"' in page and b'id="ins-omni-audio-tbl"' in page
        assert "多模态视觉/音频塔与 Omni 流水线".encode() in page
        assert b'id="ins-moe-run"' in page and b'id="ins-ctx-run"' in page
        assert b"/api/insight_omni" in script
        assert "insight_omni: '多模态视觉/音频塔与 Omni 流水线'".encode() in script
        assert b"runInsightOmni" in script
        assert b"vision_sweep" in script and b"resolution_sweep" in script
        assert b"audio_sweep" in script and b"model_comparison" in script
        assert b"summary_zh" in script and b"recommendations" in script
        assert b"#ins-omni-kpis" in css and b"#ins-omni-tbl" in css
        assert b"#ins-omni-res-tbl" in css and b"#ins-omni-chart" in css
        assert b"#ins-omni-audio-tbl" in css and b"#ins-omni-cmp" in css
        vlm_payload = _post(base, vlm)
        omni_payload = _post(base, omni)
        cmp_payload = _post(base, compared)
        bad = urllib.request.Request(
            base + "/api/insight_omni", data=b'{"image_counts": [-1]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("negative image count must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        text = urllib.request.Request(
            base + "/api/insight_omni",
            data=b'{"scenario": {"model": "qwen3-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(text, timeout=30)
            raise AssertionError("a pure-text model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            err = json.loads(exc.read().decode("utf-8"))
            assert "vision or audio tower" in err.get("error", "")
        llama = urllib.request.Request(
            base + "/api/insight_omni",
            data=b'{"scenario": {"model": "llama-3.1-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(llama, timeout=30)
            raise AssertionError("a pure-text llama model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        unknown = urllib.request.Request(
            base + "/api/insight_omni",
            data=b'{"scenario": {"model": "not-a-model"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(unknown, timeout=30)
            raise AssertionError("an unknown model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        video = urllib.request.Request(
            base + "/api/insight_omni",
            data=json.dumps({"scenario": {"model": "wan2.1-1.3b",
                                          "serving": {"phase": "prefill", "batch": 1, "prompt": 8}},
                             "image_counts": [1]}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(video, timeout=30)
            raise AssertionError("a non-LLM must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            err = json.loads(exc.read().decode("utf-8"))
            assert "autoregressive" in err.get("error", "") or "LLM" in err.get("error", "")
    finally:
        srv.shutdown()
        srv.server_close()
    _check_payload(vlm_payload, "qwen3-vl-8b", True, False, False)
    _check_payload(omni_payload, OMNI_MODEL, True, True, False)
    _check_payload(cmp_payload, "qwen3-vl-8b", True, False, True)
    assert [row["model_id"] for row in cmp_payload["model_comparison"]] == list(COMPARE)


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

