"""0.565: long-context and attention architecture scaling panel on the Insight tab.

The panel calls POST /api/insight_context (0.563) and renders that payload.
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
    "cxIntText", "cxList", "cxJoin", "cxPct", "cxArch", "cxWall", "cxLever",
    "cxSvg", "cxCross", "cxErrText", "cxReadInts", "cxReadOptFloat", "cxReadModels",
    "syncContextInputs",
    "cxSweepClass", "cxSweepMarks", "cxSweepTable", "cxSweepChart",
    "cxMarkText", "cxCmpClass", "cxCmpMarks", "cxCmpTable", "cxRecs",
    "runInsightContext",
)
IDS = (
    "ins-ctx-lens", "ins-ctx-tpot", "ins-ctx-ttft", "ins-ctx-compare", "ins-ctx-models",
    "ins-ctx-run", "ins-ctx-status", "ins-ctx-kpis", "ins-ctx-summary", "ins-ctx-recs",
    "ins-ctx-chart", "ins-ctx-tbl", "ins-ctx-cmp",
)
R_FIELDS = {
    "model_id", "chip", "n_chips", "mapping", "arch", "batch", "ctx", "prompt", "prompt_len",
    "output_len", "gen_len", "out_len", "moe", "model_max_ctx", "layout", "prompt_lens",
    "context_lens", "max_tpot_ms", "max_ttft_ms", "compare_models", "baseline",
    "context_sweep", "crossovers", "attn_crossover_tokens", "kv_crossover_tokens",
    "max_fit_context_tokens", "max_sla_context_tokens", "arch_comparison", "summary",
    "summary_zh", "recommendations", "evals", "basis", "chips",
}
SUM_FIELDS = {
    "headline", "recommendation", "summary_zh", "arch", "attn_crossover_tokens",
    "kv_crossover_tokens", "max_fit_context_tokens", "max_batch_at_longest_context",
    "max_sla_context_tokens", "first_wall", "highest_leverage_lever",
    "baseline_attn_share_pct", "baseline_kv_gib", "recommendations",
}
BASE_FIELDS = {
    "prompt_len", "ctx", "batch", "out_len", "gen_len", "feasible", "fits_hbm", "oom",
    "error", "exceeds_model_max_ctx", "ttft_ms", "prefill_tok_s", "prefill_attn_ms",
    "prefill_gemm_ms", "prefill_attn_share_pct", "prefill_ffn_share_pct",
    "prefill_gemm_share_pct", "attn_dominant", "prefill_bound", "tpot_ms", "decode_tok_s",
    "kv_bytes_per_tok", "kv_gib", "kv_bytes", "kv_traffic_bytes", "weight_traffic_bytes",
    "kv_share_of_decode_traffic_pct", "kv_dominant", "hbm_need_gib", "hbm_cap_gib",
    "hbm_util_pct", "decode_bound", "sla_ok", "warnings",
}
ROW_FIELDS = BASE_FIELDS
XO_FIELDS = {
    "attn_crossover_tokens", "kv_crossover_tokens", "max_fit_context_tokens",
    "max_batch_at_longest_context", "max_sla_context_tokens", "search_hi_tokens",
    "longest_scanned_tokens",
}
LAY_FIELDS = {"tp", "pp", "ep", "dp"}
REC_KEYS = {"kind", "text", "wall", "lever", "tokens"}
CMP_FIELDS = {"model_id", "arch", "moe", "model_max_ctx", "context_sweep", "crossovers", "marks"}
MK_FIELDS = {
    "ttft_ms", "tpot_ms", "prefill_attn_share_pct", "kv_gib", "fits_hbm",
    "attn_dominant", "kv_dominant",
}


def test_version_catalog_rules():
    assert __version__ == "0.568.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_context_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_context"] == "长上下文与注意力架构缩放"
    assert keys[keys.index("insight_power_tco") + 1] == "insight_context"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_context"]
    assert [c["fn"] for c in calls] == ["runInsightContext"]
    assert calls[0]["chan"] == "insight_context"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "prompt_lens") in calls[0]["body"]
    assert ("id", "max_tpot_ms") in calls[0]["body"]
    assert ("id", "max_ttft_ms") in calls[0]["body"]
    assert ("id", "compare_models") in calls[0]["body"]
    assert ("id", "compare") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "xo") == XO_FIELDS
    assert W.props(blob, "lay") == LAY_FIELDS
    assert W.props(blob, "rec") == REC_KEYS
    assert W.props(blob, "cmp") == CMP_FIELDS
    assert W.props(blob, "mk") == MK_FIELDS
    assert "attn_dominant" in W.strings(js)
    assert "fits_hbm" in W.strings(js)
    assert "场景基线" in W.strings(js)
    assert "SLA 通过" in W.strings(js)
    assert "SLA 未过" in W.strings(js)
    assert "注意力交叉点" in W.strings(js)
    assert "KV 交叉点" in W.strings(js)
    assert "HBM 最长上下文" in W.strings(js)
    assert "SLA 上限" in W.strings(js)
    assert W.any_string_contains(js, "自回归 LLM")
    assert W.any_string_contains(js, "OOM")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-pt-sens") < ids.index("ins-ctx-lens") < ids.index("ins-ctx-cmp")
    lens = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-ctx-lens"]
    tpot = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-ctx-tpot"]
    ttft = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-ctx-ttft"]
    compare = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-ctx-compare"]
    models = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-ctx-models"]
    assert len(lens) == 1 and lens[0].get("type") == "text"
    assert lens[0].get("value") == "2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144"
    assert len(tpot) == 1 and tpot[0].get("type") == "number"
    assert (tpot[0].get("value") or "") == ""
    assert len(ttft) == 1 and ttft[0].get("type") == "number"
    assert (ttft[0].get("value") or "") == ""
    assert len(compare) == 1
    assert W.select_options(html, "ins-ctx-compare") == ["", "default", "custom"]
    assert len(models) == 1 and models[0].get("type") == "text"
    assert (models[0].get("value") or "") == ""
    assert "运行长上下文 / 注意力缩放" in W.html_text(html)
    assert "长上下文与注意力架构缩放" in W.html_text(html)
    assert "Long-Context & Attention Architecture Scaling" in " ".join(W.html_strings(html))
    assert "上下文长度扫描" in W.html_text(html)
    assert "跨架构对比" in W.html_text(html)
    assert "262144" in W.label_text(html, "ins-ctx-lens")
    assert "GQA" in W.label_text(html, "ins-ctx-compare")
    assert "MLA" in W.label_text(html, "ins-ctx-compare")
    assert "ins-ctx-status" in W.stale_tracked(js)
    assert "/api/insight_context" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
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
    for control in ("ins-pt-run", "ins-sram-run", "ins-pd-run", "ins-spec-run", "ins-quant-run",
                    "ins-sla-run", "ins-par-run", "ins-kv-run", "ins-vec-run", "ins-dp-run",
                    "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightContext"]
    assert "ins-ctx-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-ctx-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "cxErrText" in W.idents(fn)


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
        base + "/api/insight_context", data=json.dumps(body).encode("utf-8"),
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


def _check_payload(payload, model, moe, compared):
    assert payload["model_id"] == model
    assert payload["moe"] is moe
    assert set(payload) == R_FIELDS | {"hash"}
    summary = payload["summary"]
    assert set(summary) == SUM_FIELDS
    assert isinstance(summary["headline"], str) and summary["headline"]
    assert isinstance(summary["recommendation"], str) and summary["recommendation"]
    assert isinstance(summary["summary_zh"], str) and summary["summary_zh"]
    assert payload["summary_zh"] == summary["summary_zh"]
    assert set(payload["baseline"]) == BASE_FIELDS
    assert set(payload["crossovers"]) == XO_FIELDS
    assert set(payload["layout"]) == LAY_FIELDS
    _check_rows(payload["context_sweep"], ROW_FIELDS)
    recs = payload["recommendations"]
    assert recs
    for rec in recs:
        assert "kind" in rec and "text" in rec
        assert set(rec) <= REC_KEYS
        assert rec["text"]
    lens = [row["prompt_len"] for row in payload["context_sweep"]]
    assert lens == sorted(lens) == payload["prompt_lens"] == payload["context_lens"]
    assert payload["prompt"] in lens
    assert payload["attn_crossover_tokens"] == payload["crossovers"]["attn_crossover_tokens"]
    assert payload["kv_crossover_tokens"] == payload["crossovers"]["kv_crossover_tokens"]
    assert payload["max_fit_context_tokens"] == payload["crossovers"]["max_fit_context_tokens"]
    assert payload["max_sla_context_tokens"] == payload["crossovers"]["max_sla_context_tokens"]
    assert summary["attn_crossover_tokens"] == payload["attn_crossover_tokens"]
    assert summary["kv_crossover_tokens"] == payload["kv_crossover_tokens"]
    assert summary["max_fit_context_tokens"] == payload["max_fit_context_tokens"]
    assert summary["max_sla_context_tokens"] == payload["max_sla_context_tokens"]
    assert summary["baseline_attn_share_pct"] == payload["baseline"]["prefill_attn_share_pct"]
    assert summary["baseline_kv_gib"] == payload["baseline"]["kv_gib"]
    for row in payload["context_sweep"]:
        assert isinstance(row["feasible"], bool)
        assert isinstance(row["fits_hbm"], bool)
        assert isinstance(row["attn_dominant"], bool)
        assert isinstance(row["kv_dominant"], bool)
        if row["oom"]:
            assert row["fits_hbm"] is False
    if compared:
        assert payload["compare_models"]
        assert payload["arch_comparison"]
        for cmp in payload["arch_comparison"]:
            assert set(cmp) == CMP_FIELDS
            assert cmp["arch"]
            _check_rows(cmp["context_sweep"], ROW_FIELDS)
            assert set(cmp["crossovers"]) == XO_FIELDS
            assert set(cmp["marks"]) == {"32768", "131072", "262144"}
            for mark in cmp["marks"].values():
                if mark is not None:
                    assert set(mark) == MK_FIELDS
        arches = {row["model_id"]: row["arch"] for row in payload["arch_comparison"]}
        assert "gqa" in arches.values() or "mla" in arches.values() or "hybrid" in arches.values()
    else:
        assert payload["compare_models"] is None
        assert payload["arch_comparison"] == []
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert "注意力" in summary["summary_zh"] or "KV" in summary["summary_zh"]
    assert summary["recommendations"] == payload["recommendations"]
    assert payload["arch"]
    assert payload["chips"]


def test_live_http_insight_context():
    dense = {"chip_preset": "100T", "prompt_lens": [2048, 8192],
             "scenario": {
                 "model": "qwen3-8b",
                 "serving": {"phase": "decode", "batch": 1, "ctx": 2048, "prompt": 2048, "out_len": 32}}}
    moe = {"chip_preset": "100T", "prompt_lens": [2048, 8192],
           "scenario": {
               "model": "qwen3-30b-a3b",
               "serving": {"phase": "decode", "batch": 1, "ctx": 2048, "prompt": 2048, "out_len": 16}}}
    compared = {"chip_preset": "100T", "prompt_lens": [2048, 32768],
                "compare_models": ["qwen3-8b", "deepseek-v3", "lfm2.5-1.2b"],
                "scenario": {
                    "model": "qwen3-8b",
                    "serving": {"phase": "decode", "batch": 1, "ctx": 2048, "prompt": 2048, "out_len": 32}}}
    sla = {"chip_preset": "100T", "prompt_lens": [2048, 8192],
           "max_ttft_ms": 2000.0, "max_tpot_ms": 90.0,
           "scenario": {
               "model": "qwen3-8b",
               "serving": {"phase": "decode", "batch": 1, "ctx": 2048, "prompt": 2048, "out_len": 32}}}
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
        assert b'id="ins-ctx-run"' in page and "运行长上下文 / 注意力缩放".encode() in page
        assert b'id="ins-ctx-lens"' in page and b'id="ins-ctx-tpot"' in page
        assert b'id="ins-ctx-ttft"' in page and b'id="ins-ctx-compare"' in page
        assert b'id="ins-ctx-models"' in page and b'id="ins-ctx-cmp"' in page
        assert "长上下文与注意力架构缩放".encode() in page
        assert b'id="ins-pt-run"' in page and b'id="ins-sram-run"' in page and b'id="ins-pd-run"' in page
        assert b"/api/insight_context" in script
        assert "insight_context: '长上下文与注意力架构缩放'".encode() in script
        assert b"runInsightContext" in script
        assert b"#ins-ctx-kpis" in css and b"#ins-ctx-tbl" in css
        assert b"#ins-ctx-cmp" in css and b"#ins-ctx-chart" in css
        dense_payload = _post(base, dense)
        moe_payload = _post(base, moe)
        cmp_payload = _post(base, compared)
        sla_payload = _post(base, sla)
        bad = urllib.request.Request(
            base + "/api/insight_context", data=b'{"prompt_lens": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("non-positive context length must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        bad_sla = urllib.request.Request(
            base + "/api/insight_context", data=b'{"max_tpot_ms": 0}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_sla, timeout=30)
            raise AssertionError("non-positive TPOT SLA must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        bad_cmp = urllib.request.Request(
            base + "/api/insight_context", data=b'{"compare_models": []}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_cmp, timeout=30)
            raise AssertionError("empty compare_models must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        unknown = urllib.request.Request(
            base + "/api/insight_context",
            data=b'{"scenario": {"model": "not-a-model"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(unknown, timeout=30)
            raise AssertionError("an unknown model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        video = urllib.request.Request(
            base + "/api/insight_context",
            data=json.dumps({"scenario": {"model": "wan2.1-1.3b",
                                          "serving": {"phase": "prefill", "batch": 1, "prompt": 8}},
                             "prompt_lens": [2048]}).encode("utf-8"),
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
    assert 2048 in dense_payload["prompt_lens"] and 8192 in dense_payload["prompt_lens"]
    _check_payload(dense_payload, "qwen3-8b", False, False)
    assert moe_payload["prompt"] == 2048
    _check_payload(moe_payload, "qwen3-30b-a3b", True, False)
    _check_payload(cmp_payload, "qwen3-8b", False, True)
    arches = {row["model_id"]: row["arch"] for row in cmp_payload["arch_comparison"]}
    assert arches["qwen3-8b"] == "gqa"
    assert arches["deepseek-v3"] == "mla"
    assert arches["lfm2.5-1.2b"] == "hybrid"
    assert sla_payload["max_ttft_ms"] == 2000.0
    assert sla_payload["max_tpot_ms"] == 90.0
    _check_payload(sla_payload, "qwen3-8b", False, False)


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
