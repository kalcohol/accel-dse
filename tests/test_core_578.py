"""0.578: Bio-AI protein folding and genomics sequence-length scaling panel on the Insight tab.

The panel calls POST /api/insight_bio (0.577) and renders that payload.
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
from accel_dse.core.bio_insight import DEFAULT_COMPARE_MODELS, DEFAULT_MODEL
from accel_dse.core.catalog import entries
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
FUNCS = (
    "bioIntText", "bioList", "bioJoin", "bioPct", "bioWall", "bioKind", "bioRegime", "bioExpText",
    "bioSvg", "bioCross", "bioIsBio", "bioErrText", "bioReadInts", "bioReadOptFloat", "bioReadModels",
    "bioNoticeText", "syncBioInputs", "bioSwitchDefault",
    "bioPointMarks", "bioSweepClass", "bioSweepMarks", "bioThru", "bioLenTable", "bioLenChart",
    "bioScaleTable", "bioCmpClass", "bioCmpMarks", "bioCmpTable", "bioRecs",
    "runInsightBio",
)
IDS = (
    "ins-bio-notice", "ins-bio-lengths", "ins-bio-tp", "ins-bio-sp", "ins-bio-batches",
    "ins-bio-sla", "ins-bio-compare", "ins-bio-models",
    "ins-bio-run", "ins-bio-switch", "ins-bio-status", "ins-bio-kpis",
    "ins-bio-summary", "ins-bio-recs", "ins-bio-chart", "ins-bio-tbl",
    "ins-bio-tp-tbl", "ins-bio-sp-tbl", "ins-bio-batch-tbl", "ins-bio-cmp",
)
R_FIELDS = {
    "baseline", "basis", "batch", "batch_sweep", "batches", "best_sp", "best_tp", "bio",
    "chip", "chips", "compare_models", "diff_steps", "domain", "dtype",
    "empirical_scaling_exponent", "evals", "layout", "length", "length_sweep", "lengths",
    "mapping", "max_fit_seq_len", "max_sla_seq_len", "model", "model_comparison", "model_id",
    "msa", "n_chips", "recommendations", "recycles", "regime", "samples", "scaling_sweep",
    "seq_len", "seq_lens", "sp", "sp_grid", "sp_sweep", "structure", "summary", "summary_zh",
    "target_latency_s", "tp", "tp_grid", "tp_sweep",
}
SUM_FIELDS = {
    "baseline_total_s", "best_sp", "best_tp", "empirical_scaling_exponent", "first_wall",
    "headline", "max_fit_seq_len", "max_sla_seq_len", "recommendation", "recommendations",
    "summary_zh",
}
BASE_FIELDS = {
    "arithmetic_intensity", "array_util", "atoms", "batch", "batch_ms", "bound", "bound_kind",
    "bp_per_s", "bp_per_window", "comm_ms", "comm_share_pct", "compute_ms", "compute_share_pct",
    "diff_steps", "error", "feasible", "fits_hbm", "forward_ms", "hbm_cap_gib", "hbm_need_gib",
    "hbm_util_pct", "kmer", "length", "memory_ms", "memory_share_pct", "msa",
    "new_bp_per_window", "oom", "per_card", "recycles", "residues_per_s", "samples", "seq_len",
    "seq_per_s", "sla_ok", "sp", "tflop_per_request", "throughput", "tokens", "tokens_per_s",
    "total_ms", "total_s", "tp", "unit", "windows_per_s",
}
META_FIELDS = {
    "act_fmt", "domain", "hidden", "max_seq", "n_layers", "native_diff_steps", "native_msa",
    "native_recycles", "native_samples", "native_seq_len", "params", "params_B", "regime",
    "structure", "w_fmt",
}
LAY_FIELDS = {"dp", "ep", "pp", "sp", "tp"}
SCALE_FIELDS = {"batch", "length", "sp", "tp"}
REC_KEYS = {"exponent", "kind", "seq_len", "sp", "text", "tp", "wall"}
ROW_FIELDS = {
    "batch", "bp_per_s", "comm_share_pct", "feasible", "fits_hbm", "hbm_need_gib",
    "hbm_util_pct", "length", "oom", "residues_per_s", "scaling_efficiency_pct",
    "scaling_exponent", "scaling_regime", "seq_len", "seq_per_s", "sla_ok", "sp",
    "speedup_vs_baseline", "throughput", "total_s", "tp",
}
CMP_FIELDS = {
    "batch", "bound", "bp_per_s", "domain", "fits_hbm", "hbm_need_gib", "model_id", "point",
    "regime", "residues_per_s", "seq_len", "seq_per_s", "sp", "structure", "throughput",
    "total_s", "tp",
}
PT_FIELDS = {
    "arithmetic_intensity", "array_util", "atoms", "batch", "batch_ms", "bound", "bound_kind",
    "bp_per_s", "bp_per_window", "comm_ms", "comm_share_pct", "compute_ms", "compute_share_pct",
    "diff_steps", "error", "feasible", "fits_hbm", "forward_ms", "hbm_cap_gib", "hbm_need_gib",
    "hbm_util_pct", "kmer", "length", "memory_ms", "memory_share_pct", "msa",
    "new_bp_per_window", "oom", "per_card", "recycles", "residues_per_s", "samples",
    "scaling_efficiency_pct", "scaling_exponent", "scaling_regime", "seq_len", "seq_per_s",
    "sla_ok", "sp", "speedup_vs_baseline", "tflop_per_request", "throughput", "tokens",
    "tokens_per_s", "total_ms", "total_s", "tp", "unit", "warnings", "windows_per_s",
}
M_FIELDS = {"domain", "id", "is_pair", "label", "workload"}
WL_FIELDS = {"seq_len"}
API_FIELDS = {
    "model_id", "chip", "n_chips", "mapping", "bio", "domain", "regime", "structure", "model",
    "batch", "seq_len", "length", "tp", "sp", "dtype", "recycles", "diff_steps", "msa",
    "samples", "layout", "lengths", "seq_lens", "tp_grid", "sp_grid", "batches",
    "target_latency_s", "compare_models", "baseline", "length_sweep", "tp_sweep", "sp_sweep",
    "batch_sweep", "scaling_sweep", "max_fit_seq_len", "max_sla_seq_len",
    "empirical_scaling_exponent", "best_tp", "best_sp", "model_comparison", "summary",
    "summary_zh", "recommendations", "evals", "basis", "chips",
}
POINT_FIELDS = {
    "seq_len", "length", "batch", "tp", "sp", "recycles", "diff_steps", "msa", "samples",
    "feasible", "fits_hbm", "oom", "error", "total_s", "total_ms", "batch_ms", "forward_ms",
    "compute_ms", "memory_ms", "comm_ms", "compute_share_pct", "memory_share_pct",
    "comm_share_pct", "arithmetic_intensity", "array_util", "hbm_need_gib", "hbm_cap_gib",
    "hbm_util_pct", "throughput", "per_card", "seq_per_s", "residues_per_s", "windows_per_s",
    "bp_per_s", "tokens_per_s", "tflop_per_request", "tokens", "atoms", "kmer",
    "bp_per_window", "new_bp_per_window", "unit", "bound", "bound_kind",
    "speedup_vs_baseline", "scaling_efficiency_pct", "sla_ok", "warnings",
}
LEN_FIELDS = POINT_FIELDS | {"scaling_exponent", "scaling_regime"}
API_SUM_FIELDS = {
    "headline", "recommendation", "summary_zh", "first_wall", "empirical_scaling_exponent",
    "max_fit_seq_len", "max_sla_seq_len", "best_tp", "best_sp", "baseline_total_s",
    "recommendations",
}
API_META_FIELDS = {
    "domain", "regime", "structure", "params", "params_B", "n_layers", "hidden", "act_fmt",
    "w_fmt", "native_seq_len", "native_recycles", "native_diff_steps", "native_msa",
    "native_samples", "max_seq",
}
API_CMP_FIELDS = {
    "model_id", "domain", "regime", "structure", "seq_len", "batch", "tp", "sp", "total_s",
    "throughput", "seq_per_s", "residues_per_s", "bp_per_s", "fits_hbm", "bound",
    "hbm_need_gib", "point",
}
API_REC_KEYS = {"kind", "text", "wall", "exponent", "seq_len", "tp", "sp"}
COMPARE = DEFAULT_COMPARE_MODELS
GENOMICS = "carbon-a-1.2b"
SMALL = {"lengths": [128, 256], "tp_grid": [1], "sp_grid": [1], "batches": [1]}
GEN_SMALL = {"lengths": [4096, 8192], "tp_grid": [1], "sp_grid": [1], "batches": [1]}


def test_version_catalog_rules():
    assert __version__ == "0.579.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_bio_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_bio"] == "生物科学（蛋白质折叠与基因组）序列长度缩放"
    assert keys[keys.index("insight_chip") + 1] == "insight_bio"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_bio"]
    assert [c["fn"] for c in calls] == ["runInsightBio"]
    assert calls[0]["chan"] == "insight_bio"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "lengths") in calls[0]["body"]
    assert ("id", "tp_grid") in calls[0]["body"]
    assert ("id", "sp_grid") in calls[0]["body"]
    assert ("id", "batches") in calls[0]["body"]
    assert ("id", "target_latency_s") in calls[0]["body"]
    assert ("id", "compare_models") in calls[0]["body"]
    assert ("id", "compare") in calls[0]["body"]
    assert ("id", "batch_size") in calls[0]["body"]
    assert ("id", "tp") in calls[0]["body"]
    assert ("id", "sp") in calls[0]["body"]
    assert ("id", "dtype") in calls[0]["body"]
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
    assert W.props(blob, "m") == M_FIELDS
    assert W.props(blob, "wl") == WL_FIELDS
    assert "fits_hbm" in W.strings(js)
    assert "场景基线" in W.strings(js)
    assert "length_sweep" in W.props(blob, "r")
    assert "tp_sweep" in W.props(blob, "r")
    assert "sp_sweep" in W.props(blob, "r")
    assert "batch_sweep" in W.props(blob, "r")
    assert "model_comparison" in W.props(blob, "r")
    assert "summary_zh" in W.props(blob, "r")
    assert "recommendations" in W.props(blob, "r")
    assert "baseline" in W.props(blob, "r")
    assert W.any_string_contains(js, "不是蛋白质")
    assert W.any_string_contains(js, "LLM / VLM / Gen")
    assert W.any_string_contains(js, "OOM")
    assert W.any_string_contains(js, "boltz-1")
    assert W.any_string_contains(js, "O(L^2)")
    assert W.any_string_contains(js, "O(L^3)")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-chip-ref") < ids.index("ins-bio-lengths") < ids.index("ins-bio-cmp")
    lengths = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-bio-lengths"]
    tp = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-bio-tp"]
    sp = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-bio-sp"]
    batches = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-bio-batches"]
    sla = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-bio-sla"]
    compare = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-bio-compare"]
    models = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-bio-models"]
    assert len(lengths) == 1 and lengths[0].get("type") == "text"
    assert lengths[0].get("value") == "128, 256, 384, 512, 768, 1024"
    assert len(tp) == 1 and tp[0].get("type") == "text"
    assert tp[0].get("value") == "1, 2, 4, 8"
    assert len(sp) == 1 and sp[0].get("type") == "text"
    assert sp[0].get("value") == "1, 2, 4, 8"
    assert len(batches) == 1 and batches[0].get("type") == "text"
    assert batches[0].get("value") == "1, 2, 4, 8"
    assert len(sla) == 1 and sla[0].get("type") == "number"
    assert (sla[0].get("value") or "") == ""
    assert len(compare) == 1
    assert W.select_options(html, "ins-bio-compare") == ["", "default", "custom"]
    assert len(models) == 1 and models[0].get("type") == "text"
    assert (models[0].get("value") or "") == ""
    assert "运行生物科学序列长度缩放" in W.html_text(html)
    assert "生物科学（蛋白质折叠与基因组）序列长度缩放" in W.html_text(html)
    assert "Bio-AI Protein Folding" in " ".join(W.html_strings(html))
    assert "序列长度扫描" in W.html_text(html)
    assert "TP 扫描" in W.html_text(html)
    assert "DAP / SP 扫描" in W.html_text(html)
    assert "batch 扫描" in W.html_text(html)
    assert "蛋白质 / 基因组对比" in W.html_text(html)
    assert "切换到 boltz-1" in W.html_text(html)
    assert "1024" in W.label_text(html, "ins-bio-lengths")
    assert "8" in W.label_text(html, "ins-bio-tp")
    assert "8" in W.label_text(html, "ins-bio-sp")
    assert "8" in W.label_text(html, "ins-bio-batches")
    assert "boltz-1" in W.label_text(html, "ins-bio-compare")
    assert "ins-bio-status" in W.stale_tracked(js)
    assert "/api/insight_bio" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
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
    for control in ("ins-chip-run", "ins-gen-run", "ins-omni-run", "ins-moe-run", "ins-ctx-run",
                    "ins-pt-run", "ins-sram-run", "ins-pd-run", "ins-spec-run", "ins-quant-run",
                    "ins-sla-run", "ins-par-run", "ins-kv-run", "ins-vec-run", "ins-dp-run",
                    "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightBio"]
    assert "ins-bio-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-bio-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "bioErrText" in W.idents(fn)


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
        base + "/api/insight_bio", data=json.dumps(body).encode("utf-8"),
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


def _check_payload(payload, model, domain, compared):
    assert payload["model_id"] == model
    assert payload["bio"] is True
    assert payload["domain"] == domain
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
    assert set(payload["scaling_sweep"]) == {"length", "tp", "sp", "batch"}
    recs = payload["recommendations"]
    assert recs
    for rec in recs:
        assert "kind" in rec and "text" in rec
        assert set(rec) <= API_REC_KEYS
        assert rec["text"]
    _check_rows(payload["length_sweep"], LEN_FIELDS)
    _check_rows(payload["tp_sweep"], POINT_FIELDS)
    _check_rows(payload["sp_sweep"], POINT_FIELDS)
    _check_rows(payload["batch_sweep"], POINT_FIELDS)
    lens = [row["seq_len"] for row in payload["length_sweep"]]
    assert lens == sorted(lens) == payload["lengths"]
    lats = [row["total_s"] for row in payload["length_sweep"]]
    assert all(lats[i] <= lats[i + 1] for i in range(len(lats) - 1)), lats
    assert payload["length_sweep"][0]["scaling_exponent"] is None
    if len(payload["length_sweep"]) > 1:
        assert payload["length_sweep"][1]["scaling_exponent"] is not None
    for row in (payload["length_sweep"] + payload["tp_sweep"] + payload["sp_sweep"]
                + payload["batch_sweep"]):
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
    assert ("HBM" in summary["summary_zh"] or "序列" in summary["summary_zh"]
            or "DAP" in summary["summary_zh"])
    assert summary["recommendations"] == payload["recommendations"]
    assert payload["chips"]
    assert payload["baseline"]["total_s"] is not None
    assert "fits_hbm" in payload["baseline"]
    assert payload["max_fit_seq_len"] is None or payload["max_fit_seq_len"] >= 1


def test_live_http_insight_bio():
    default = dict(SMALL)
    genomics = dict(GEN_SMALL)
    genomics["scenario"] = {"model": GENOMICS}
    compared = dict(SMALL)
    compared["compare"] = True
    compared["scenario"] = {"model": DEFAULT_MODEL,
                            "serving": {"batch": 1, "ctx": 128, "prompt": 128, "out_len": 8}}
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
        assert b'id="ins-bio-run"' in page and "运行生物科学序列长度缩放".encode() in page
        assert b'id="ins-bio-lengths"' in page and b'id="ins-bio-tp"' in page
        assert b'id="ins-bio-sla"' in page and b'id="ins-bio-compare"' in page
        assert b'id="ins-bio-models"' in page and b'id="ins-bio-cmp"' in page
        assert b'id="ins-bio-switch"' in page and b'id="ins-bio-batch-tbl"' in page
        assert "生物科学（蛋白质折叠与基因组）序列长度缩放".encode() in page
        assert b'id="ins-chip-run"' in page and b'id="ins-gen-run"' in page
        assert b"/api/insight_bio" in script
        assert "insight_bio: '生物科学（蛋白质折叠与基因组）序列长度缩放'".encode() in script
        assert b"runInsightBio" in script
        assert b"length_sweep" in script and b"tp_sweep" in script
        assert b"sp_sweep" in script and b"batch_sweep" in script
        assert b"model_comparison" in script
        assert b"summary_zh" in script and b"recommendations" in script
        assert b"#ins-bio-kpis" in css and b"#ins-bio-tbl" in css
        assert b"#ins-bio-tp-tbl" in css and b"#ins-bio-chart" in css
        assert b"#ins-bio-sp-tbl" in css and b"#ins-bio-cmp" in css
        default_payload = _post(base, default)
        gen_payload = _post(base, genomics)
        cmp_payload = _post(base, compared)
        bad = urllib.request.Request(
            base + "/api/insight_bio", data=b'{"lengths": [-1]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("negative lengths must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        text = urllib.request.Request(
            base + "/api/insight_bio",
            data=b'{"scenario": {"model": "qwen3-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(text, timeout=30)
            raise AssertionError("a pure-text model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            err = json.loads(exc.read().decode("utf-8"))
            assert "protein" in err.get("error", "") or "genomics" in err.get("error", "")
        vlm = urllib.request.Request(
            base + "/api/insight_bio",
            data=b'{"scenario": {"model": "qwen3-vl-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(vlm, timeout=30)
            raise AssertionError("a VLM must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        gen = urllib.request.Request(
            base + "/api/insight_bio",
            data=b'{"scenario": {"model": "wan2.1-14b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(gen, timeout=30)
            raise AssertionError("a gen model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        unknown = urllib.request.Request(
            base + "/api/insight_bio",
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
    _check_payload(default_payload, DEFAULT_MODEL, "protein", False)
    _check_payload(gen_payload, GENOMICS, "genomics", False)
    _check_payload(cmp_payload, DEFAULT_MODEL, "protein", True)
    assert [row["model_id"] for row in cmp_payload["model_comparison"]] == list(COMPARE)
    assert default_payload["regime"] == "pairformer"
    assert gen_payload["baseline"]["bp_per_s"] is not None


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

