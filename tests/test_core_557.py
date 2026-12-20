"""0.557: on-chip SRAM capacity and dataflow hierarchy panel on the Insight tab.

The panel calls POST /api/insight_sram (0.555) and renders that payload.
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
    "srIntText", "srList", "srJoin", "srBound", "srLimiter", "srRegime", "srPctDrop",
    "srSvg", "srCross", "srErrText", "srReadFloats", "srReadInts", "syncSramInputs",
    "srSweepClass", "srSweepMarks", "srSweepTable", "srSweepChart",
    "srBwClass", "srBwMarks", "srBwTable",
    "srXoClass", "srXoMarks", "srXoTable", "srRecs",
    "runInsightSram",
)
IDS = (
    "ins-sram-scales", "ins-sram-mib", "ins-sram-bw", "ins-sram-batches", "ins-sram-seqs",
    "ins-sram-run", "ins-sram-status", "ins-sram-kpis", "ins-sram-summary", "ins-sram-recs",
    "ins-sram-chart", "ins-sram-tbl", "ins-sram-bw-tbl", "ins-sram-xo",
)
R_FIELDS = {
    "model_id", "chip", "n_chips", "mapping", "batch", "ctx", "seq_len", "prompt",
    "prompt_len", "output_len", "gen_len", "out_len", "moe", "requested_phase", "layout",
    "baseline_sram_mib", "sram_mib_list", "sram_scales", "bw_scales", "batches", "seq_lens",
    "working_set_mib", "baseline", "sram_sweep", "bw_sweep", "knee", "workload_crossover",
    "summary", "recommendations", "evals", "basis",
}
SUM_FIELDS = {
    "headline", "recommendation", "summary_zh", "baseline_sram_mib", "baseline_bound",
    "baseline_limiter", "baseline_regime", "knee_sram_mib", "saturation_sram_mib",
    "saturated", "max_speedup", "max_hbm_reduction_pct", "best_sram_mib",
    "best_decode_tok_s", "working_set_mib", "scaled_sram_mib", "active_limiter",
    "sram_helps_any", "recommendations",
}
BASE_FIELDS = {
    "sram_mib", "sram_mb", "sram_port_Bpc", "sram_port_GBps", "hbm_GBps",
    "sram_to_hbm_bw_ratio", "mapping", "fits", "tpot_ms", "ttft_ms", "decode_tok_s",
    "prefill_tok_s", "tok_s_per_chip", "hbm_bytes", "prefill_hbm_bytes", "residency",
    "spill_frac", "decode_bound", "prefill_bound", "decode_regime", "prefill_regime",
    "decode_limiter", "prefill_limiter", "working_set_mib", "decode", "prefill",
}
ROW_FIELDS = {
    "sram_mib", "sram_mb", "sram_scale", "feasible", "oom", "tpot_ms", "ttft_ms",
    "decode_tok_s", "prefill_tok_s", "tok_s_per_chip", "hbm_bytes", "residency",
    "spill_frac", "decode_bound", "prefill_bound", "decode_regime", "prefill_regime",
    "decode_limiter", "prefill_limiter", "speedup", "tpot_speedup", "ttft_speedup",
    "hbm_reduction_pct", "beats_baseline",
}
BW_FIELDS = {
    "sram_mib", "port_scale", "sram_port_Bpc", "sram_port_GBps", "feasible", "tpot_ms",
    "ttft_ms", "decode_tok_s", "hbm_bytes", "decode_bound", "prefill_bound",
    "decode_limiter", "prefill_limiter", "decode_regime", "prefill_regime", "residency",
    "speedup", "tpot_speedup", "ttft_speedup", "hbm_reduction_pct", "beats_baseline",
}
CV_FIELDS = {
    "batch", "seq_len", "ctx", "prompt", "baseline_sram_mib", "scaled_sram_mib",
    "baseline_tpot_ms", "scaled_tpot_ms", "baseline_tok_s", "scaled_tok_s",
    "baseline_bound", "scaled_bound", "baseline_limiter", "scaled_limiter",
    "speedup", "hbm_reduction_pct", "sram_helps", "stays_hbm_bound", "feasible",
}
PAY_ROW_FIELDS = {
    "sram_mib", "sram_mb", "sram_scale", "feasible", "oom", "tpot_ms", "ttft_ms",
    "decode_tok_s", "prefill_tok_s", "tok_s_per_chip", "hbm_bytes", "prefill_hbm_bytes",
    "sram_port_bytes", "residency", "spill_frac", "pinned_hot_mib", "pinned_expert_mib",
    "kv_sram_mib", "decode_bound", "prefill_bound", "decode_regime", "prefill_regime",
    "decode_limiter", "prefill_limiter", "arithmetic_intensity", "t_dram_ms", "t_feed_ms",
    "t_mac_ms", "t_vector_ms", "prefill_t_dram_ms", "prefill_t_feed_ms",
    "dram_weights_bytes", "dram_kv_bytes", "dram_act_bytes", "speedup", "tpot_speedup",
    "ttft_speedup", "hbm_reduction_pct", "prefill_hbm_reduction_pct", "beats_baseline",
    "marginal_tok_s_per_mib", "marginal_hbm_bytes_per_mib", "marginal_tpot_ms_per_mib",
}
PAY_BW_FIELDS = {
    "sram_mib", "port_scale", "sram_port_Bpc", "sram_port_GBps", "hbm_GBps",
    "sram_to_hbm_bw_ratio", "feasible", "tpot_ms", "ttft_ms", "decode_tok_s",
    "prefill_tok_s", "hbm_bytes", "prefill_hbm_bytes", "decode_bound", "prefill_bound",
    "decode_limiter", "prefill_limiter", "decode_regime", "prefill_regime", "t_feed_ms",
    "t_dram_ms", "t_mac_ms", "prefill_t_feed_ms", "prefill_t_dram_ms", "prefill_t_mac_ms",
    "residency", "speedup", "tpot_speedup", "ttft_speedup", "hbm_reduction_pct",
    "prefill_hbm_reduction_pct", "beats_baseline",
}
PAY_CV_FIELDS = {
    "batch", "seq_len", "ctx", "prompt", "baseline_sram_mib", "scaled_sram_mib",
    "baseline_tpot_ms", "scaled_tpot_ms", "baseline_ttft_ms", "scaled_ttft_ms",
    "baseline_tok_s", "scaled_tok_s", "baseline_hbm_bytes", "scaled_hbm_bytes",
    "baseline_bound", "scaled_bound", "baseline_limiter", "scaled_limiter",
    "baseline_residency", "scaled_residency", "speedup", "hbm_reduction_pct",
    "sram_helps", "stays_hbm_bound", "feasible",
}
XO_FIELDS = {
    "curve", "sram_helps_any", "sram_helps_all", "first_unhelpful_seq_len",
    "first_unhelpful_batch", "first_hbm_bound_after_scale",
}
KNEE_FIELDS = {"knee_sram_mib", "saturation_sram_mib", "saturated", "hbm_floor_bytes"}
LAY_FIELDS = {"tp", "pp", "ep", "dp"}
REC_KEYS = {"kind", "text", "sram_mib", "limiter", "sram_helps_any"}
DEC_FIELDS = {"t_feed_ms", "t_dram_ms", "t_mac_ms"}
PRE_FIELDS = {"hbm_bytes", "t_feed_ms"}
STAGE_FIELDS = {
    "hbm_bytes", "sram_port_bytes", "residency", "spill_frac", "pinned_hot_mib",
    "pinned_expert_mib", "kv_sram_mib", "staging_mib", "stored_w_mib", "kv_total_mib",
    "arithmetic_intensity", "t_compute_ms", "t_dram_ms", "t_feed_ms", "t_mac_ms",
    "t_vector_ms", "t_array_ms", "t_link_ms", "step_ms", "array_util",
    "dram_weights_bytes", "dram_kv_bytes", "dram_act_bytes",
}


def test_version_catalog_rules():
    assert __version__ == "0.583.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_sram_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_sram"] == "片上 SRAM 与访存层次"
    assert keys[keys.index("insight_pd") + 1] == "insight_sram"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_sram"]
    assert [c["fn"] for c in calls] == ["runInsightSram"]
    assert calls[0]["chan"] == "insight_sram"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "sram_scales") in calls[0]["body"]
    assert ("id", "sram_mib_list") in calls[0]["body"]
    assert ("id", "bw_scales") in calls[0]["body"]
    assert ("id", "batches") in calls[0]["body"]
    assert ("id", "seq_lens") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "bw") == BW_FIELDS
    assert W.props(blob, "cv") == CV_FIELDS
    assert W.props(blob, "xo") == XO_FIELDS
    assert W.props(blob, "knee") == KNEE_FIELDS
    assert W.props(blob, "lay") == LAY_FIELDS
    assert W.props(blob, "rec") == REC_KEYS
    assert W.props(blob, "dec") == DEC_FIELDS
    assert W.props(blob, "pre") == PRE_FIELDS
    assert "膝点" in W.strings(js)
    assert "场景基线" in W.strings(js)
    assert "更大 SRAM 有收益" in W.strings(js)
    assert "FEED 受限" in W.strings(js)
    assert "HBM 受限" in W.strings(js)
    assert "SRAM 端口 FEED" in W.strings(js)
    assert "尚未饱和" in W.strings(js)
    assert W.any_string_contains(js, "自回归 LLM")
    assert W.any_string_contains(js, "OOM")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-pd-xo") < ids.index("ins-sram-scales") < ids.index("ins-sram-xo")
    scales = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-sram-scales"]
    mib = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-sram-mib"]
    bw = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-sram-bw"]
    batches = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-sram-batches"]
    seqs = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-sram-seqs"]
    assert len(scales) == 1 and scales[0].get("type") == "text"
    assert scales[0].get("value") == "0.25, 0.5, 1, 2, 4, 8"
    assert len(mib) == 1 and mib[0].get("type") == "text"
    assert (mib[0].get("value") or "") == ""
    assert len(bw) == 1 and bw[0].get("type") == "text"
    assert bw[0].get("value") == "0.25, 0.5, 1, 2, 4"
    assert len(batches) == 1 and batches[0].get("type") == "text"
    assert batches[0].get("value") == "1, 4, 8, 16, 32"
    assert len(seqs) == 1 and seqs[0].get("type") == "text"
    assert seqs[0].get("value") == "512, 2048, 8192"
    assert "运行 SRAM / 访存层次选型" in W.html_text(html)
    assert "片上 SRAM 与访存层次选型" in W.html_text(html)
    assert "On-Chip SRAM & Dataflow Hierarchy" in " ".join(W.html_strings(html))
    assert "SRAM 容量扫描" in W.html_text(html)
    assert "SRAM 端口带宽敏感度" in W.html_text(html)
    assert "Batch / 序列交叉" in W.html_text(html)
    assert "8" in W.label_text(html, "ins-sram-scales")
    assert "4" in W.label_text(html, "ins-sram-bw")
    assert "32" in W.label_text(html, "ins-sram-batches")
    assert "8192" in W.label_text(html, "ins-sram-seqs")
    assert "ins-sram-status" in W.stale_tracked(js)
    assert "/api/insight_sram" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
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
    for control in ("ins-pd-run", "ins-spec-run", "ins-quant-run", "ins-sla-run", "ins-par-run",
                    "ins-kv-run", "ins-vec-run", "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightSram"]
    assert "ins-sram-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-sram-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "srErrText" in W.idents(fn)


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
        base + "/api/insight_sram", data=json.dumps(body).encode("utf-8"),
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
    assert set(payload["baseline"]["decode"]) == STAGE_FIELDS
    assert set(payload["baseline"]["prefill"]) == STAGE_FIELDS
    assert summary["baseline_sram_mib"] == payload["baseline"]["sram_mib"]
    assert summary["baseline_bound"] == payload["baseline"]["decode_bound"]
    assert set(payload["layout"]) == LAY_FIELDS
    assert set(payload["knee"]) == KNEE_FIELDS
    _check_rows(payload["sram_sweep"], PAY_ROW_FIELDS)
    _check_rows(payload["bw_sweep"], PAY_BW_FIELDS)
    xo = payload["workload_crossover"]
    assert set(xo) == XO_FIELDS
    _check_rows(xo["curve"], PAY_CV_FIELDS)
    recs = payload["recommendations"]
    assert recs
    for rec in recs:
        assert "kind" in rec and "text" in rec
        assert set(rec) <= REC_KEYS
        assert rec["text"]
    caps = [row["sram_mib"] for row in payload["sram_sweep"]]
    assert caps == sorted(caps) == payload["sram_mib_list"]
    assert payload["baseline_sram_mib"] in caps
    if payload["knee"]["knee_sram_mib"] is not None:
        assert payload["knee"]["knee_sram_mib"] in caps
        assert summary["knee_sram_mib"] == payload["knee"]["knee_sram_mib"]
    ports = {(row["sram_mib"], row["port_scale"]) for row in payload["bw_sweep"]}
    assert (payload["baseline_sram_mib"], 1.0) in ports
    pairs = {(row["batch"], row["seq_len"]) for row in xo["curve"]}
    assert payload["batch"] in payload["batches"]
    assert any(seq in payload["seq_lens"] for seq in (payload["seq_len"], payload["prompt"], payload["ctx"]))
    assert pairs == {(b, s) for b in payload["batches"] for s in payload["seq_lens"]}
    for row in payload["sram_sweep"]:
        assert isinstance(row["feasible"], bool)
        if row["feasible"] and payload["baseline"]["decode_tok_s"]:
            assert row["speedup"] is not None
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert "SRAM" in summary["summary_zh"]
    assert summary["active_limiter"]
    assert summary["recommendations"] == payload["recommendations"]


def test_live_http_insight_sram():
    dense = {"chip_preset": "100T", "sram_mib_list": [16, 64, 256], "bw_scales": [0.5, 1.0],
             "batches": [1, 4], "seq_lens": [128],
             "scenario": {
                 "model": "qwen3-8b",
                 "serving": {"phase": "decode", "batch": 1, "ctx": 128, "prompt": 128, "out_len": 32}}}
    moe = {"chip_preset": "100T", "sram_mib_list": [32, 64, 128], "bw_scales": [1.0],
           "batches": [1], "seq_lens": [64],
           "scenario": {
               "model": "qwen3-30b-a3b",
               "serving": {"phase": "decode", "batch": 1, "ctx": 64, "prompt": 64, "out_len": 16}}}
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
        assert b'id="ins-sram-run"' in page and "运行 SRAM / 访存层次选型".encode() in page
        assert b'id="ins-sram-scales"' in page and b'id="ins-sram-mib"' in page
        assert b'id="ins-sram-bw"' in page and b'id="ins-sram-batches"' in page
        assert b'id="ins-sram-seqs"' in page and b'id="ins-sram-xo"' in page
        assert "片上 SRAM 与访存层次选型".encode() in page
        assert b'id="ins-pd-run"' in page and b'id="ins-spec-run"' in page and b'id="ins-quant-run"' in page
        assert b"/api/insight_sram" in script
        assert "insight_sram: '片上 SRAM 与访存层次'".encode() in script
        assert b"runInsightSram" in script
        assert b"#ins-sram-kpis" in css and b"#ins-sram-tbl" in css
        assert b"#ins-sram-bw-tbl" in css and b"#ins-sram-xo" in css
        dense_payload = _post(base, dense)
        moe_payload = _post(base, moe)
        bad = urllib.request.Request(
            base + "/api/insight_sram", data=b'{"sram_mib_list": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("non-positive SRAM capacity must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        bad_bw = urllib.request.Request(
            base + "/api/insight_sram", data=b'{"bw_scales": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_bw, timeout=30)
            raise AssertionError("non-positive SRAM port scale must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        video = urllib.request.Request(
            base + "/api/insight_sram",
            data=json.dumps({"scenario": {"model": "wan2.1-1.3b",
                                          "serving": {"phase": "prefill", "batch": 1, "prompt": 8}},
                             "sram_mib_list": [64], "bw_scales": [1.0],
                             "batches": [1], "seq_lens": [8]}).encode("utf-8"),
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
    assert dense_payload["sram_mib_list"][:3] == [16.0, 64.0, 256.0] or 64.0 in dense_payload["sram_mib_list"]
    _check_payload(dense_payload, "qwen3-8b", False)
    assert moe_payload["prompt"] == 64
    _check_payload(moe_payload, "qwen3-30b-a3b", True)


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

