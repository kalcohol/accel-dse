"""0.561: power, energy efficiency and TCO cost panel on the Insight tab.

The panel calls POST /api/insight_power_tco (0.559) and renders that payload.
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
    "ptIntText", "ptList", "ptJoin", "ptShare", "ptPct", "ptSvg", "ptCross", "ptErrText",
    "ptReadFloats", "ptReadInts", "ptReadOptFloat", "syncPowerTcoInputs",
    "ptBatchClass", "ptBatchMarks", "ptBatchTable", "ptBatchChart",
    "ptFreqClass", "ptFreqMarks", "ptFreqTable",
    "ptBreakRows", "ptBreakChart", "ptBreakTable",
    "ptSensClass", "ptSensMarks", "ptSensTable", "ptRecs",
    "runInsightPowerTco",
)
IDS = (
    "ins-pt-batches", "ins-pt-freq", "ins-pt-tdp", "ins-pt-kwh", "ins-pt-util", "ins-pt-life",
    "ins-pt-tpot", "ins-pt-ttft", "ins-pt-run", "ins-pt-status", "ins-pt-kpis", "ins-pt-summary",
    "ins-pt-recs", "ins-pt-chart", "ins-pt-tbl", "ins-pt-freq-tbl", "ins-pt-break",
    "ins-pt-break-tbl", "ins-pt-sens",
)
R_FIELDS = {
    "model_id", "chip", "n_chips", "mapping", "batch", "ctx", "prompt", "prompt_len",
    "output_len", "gen_len", "out_len", "moe", "freq_ghz", "tdp_W", "tdp_src",
    "energy_preset", "tco_preset", "cost", "pkg_usd", "usd_per_kWh", "util", "life_years",
    "max_tpot_ms", "max_ttft_ms", "layout", "batches", "freq_ghz_list", "freq_scales",
    "power_caps", "baseline", "breakdown", "batch_sweep", "freq_sweep", "power_sweep",
    "energy_optimal", "cost_optimal", "tco_sensitivity", "summary", "recommendations",
    "evals", "basis", "chips",
}
SUM_FIELDS = {
    "headline", "recommendation", "summary_zh", "baseline_avg_W", "baseline_tdp_util_pct",
    "baseline_j_per_tok", "baseline_tok_s_per_W", "baseline_usd_per_Mtok",
    "energy_optimal_batch", "cost_optimal_batch", "energy_optimal_j_per_tok",
    "cost_optimal_usd_per_Mtok", "recommendations",
}
BASE_FIELDS = {
    "avg_W", "breakdown", "capex_share", "decode_tok_s", "energy_j_per_tok",
    "energy_mJ_per_tok", "opex_share", "pkg_W", "prefill_avg_W", "prefill_j_per_prompt_tok",
    "request_j_per_out_tok", "sla_ok", "tco_share", "tdp_util_pct", "tok_s_per_W",
    "tok_s_per_chip", "tok_s_per_pkg_W", "tpot_ms", "ttft_ms", "usd_per_M_capex",
    "usd_per_M_opex", "usd_per_Mtok",
}
ROW_FIELDS = {
    "avg_W", "batch", "breakdown", "capex_share", "ctx", "decode_bound", "decode_tok_s",
    "energy_j_per_tok", "energy_mJ_per_tok", "error", "feasible", "freq_ghz", "freq_scale",
    "oom", "opex_share", "out_len", "pkg_W", "power_cap", "prefill_avg_W", "prefill_bound",
    "prefill_breakdown", "prefill_j_per_prompt_tok", "prefill_tok_s", "prompt",
    "request_j_per_out_tok", "sla_ok", "tco_error", "tco_missing", "tco_share", "tdp_W",
    "tdp_util_pct", "tok_s_per_W", "tok_s_per_chip", "tok_s_per_pkg_W", "tpot_ms", "ttft_ms",
    "usd_per_M_capex", "usd_per_M_opex", "usd_per_Mtok",
}
FQ_FIELDS = {
    "avg_W", "batch", "capex_share", "decode_bound", "decode_tok_s", "energy_j_per_tok",
    "error", "feasible", "freq_ghz", "freq_scale", "oom", "opex_share", "pareto_optimal",
    "prefill_bound", "prefill_tok_s", "sla_ok", "tdp_util_pct", "tok_s_per_W", "tpot_ms",
    "ttft_ms", "usd_per_M_capex", "usd_per_M_opex", "usd_per_Mtok",
}
SRC_FIELDS = {
    "J", "clock", "compute", "dram", "hbm", "interconnect", "io", "mac", "share", "sram",
    "static", "static_clock", "total", "vec",
}
SV_FIELDS = {
    "avg_W", "capex_share", "decode_tok_s", "energy_j_per_tok", "kind", "opex_share",
    "tco_share", "tok_s_per_W", "usd_per_M_capex", "usd_per_M_opex", "usd_per_Mtok", "value",
}
PAY_ROW_FIELDS = {
    "avg_W", "batch", "breakdown", "capex_share", "ctx", "decode_bound", "decode_tok_s",
    "energy_j_per_tok", "energy_mJ_per_tok", "error", "feasible", "freq_ghz", "freq_scale",
    "oom", "opex_share", "out_len", "pkg_W", "power_cap", "prefill_avg_W", "prefill_bound",
    "prefill_breakdown", "prefill_j_per_prompt_tok", "prefill_tok_s", "prompt",
    "request_j_per_out_tok", "sla_ok", "tco_error", "tco_missing", "tco_share", "tdp_W",
    "tdp_util_pct", "tok_s_per_W", "tok_s_per_chip", "tok_s_per_pkg_W", "tpot_ms", "ttft_ms",
    "usd_per_M_capex", "usd_per_M_opex", "usd_per_Mtok",
}
PAY_FREQ_FIELDS = PAY_ROW_FIELDS | {"pareto_optimal"}
PAY_SENS_FIELDS = SV_FIELDS
BR_FIELDS = SRC_FIELDS
SENS_FIELDS = {"electricity", "util", "life_years"}
LAY_FIELDS = {"tp", "pp", "ep", "dp"}
REC_KEYS = {"kind", "text", "batch"}
EK_FIELDS = {"batch", "energy_j_per_tok", "tok_s_per_W"}
CK_FIELDS = {"batch", "usd_per_Mtok"}
PACK_FIELDS = {"electricity", "life_years", "util"}
SHARE_FIELDS = {"energy", "io", "memory", "noc", "package", "system", "wire"}
PC_FIELDS = {"P_needed_W", "capped", "error", "feasible", "tdp_W", "throughput_factor"}
BK_FIELDS = {"J", "key", "label", "share"}
BR_JS_FIELDS = {"dram", "mac"}


def test_version_catalog_rules():
    assert __version__ == "0.571.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_power_tco_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_power_tco"] == "功耗、能效与 TCO"
    assert keys[keys.index("insight_sram") + 1] == "insight_power_tco"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_power_tco"]
    assert [c["fn"] for c in calls] == ["runInsightPowerTco"]
    assert calls[0]["chan"] == "insight_power_tco"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "batches") in calls[0]["body"]
    assert ("id", "freq_scales") in calls[0]["body"]
    assert ("id", "tdp_W") in calls[0]["body"]
    assert ("id", "usd_per_kWh") in calls[0]["body"]
    assert ("id", "util") in calls[0]["body"]
    assert ("id", "life_years") in calls[0]["body"]
    assert ("id", "max_tpot_ms") in calls[0]["body"]
    assert ("id", "max_ttft_ms") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "fq") == FQ_FIELDS
    assert W.props(blob, "src") == SRC_FIELDS
    assert W.props(blob, "sv") == SV_FIELDS
    assert W.props(blob, "ek") == EK_FIELDS
    assert W.props(blob, "ck") == CK_FIELDS
    assert W.props(blob, "lay") == LAY_FIELDS
    assert W.props(blob, "rec") == REC_KEYS
    assert W.props(blob, "pack") == PACK_FIELDS
    assert W.props(blob, "share") == SHARE_FIELDS
    assert W.props(blob, "pc") == PC_FIELDS
    assert W.props(blob, "bk") == BK_FIELDS
    assert W.props(blob, "br") == BR_JS_FIELDS
    assert "能耗最优膝点" in W.strings(js)
    assert "成本最优膝点" in W.strings(js)
    assert "场景基线" in W.strings(js)
    assert "SLA 通过" in W.strings(js)
    assert "SLA 未过" in W.strings(js)
    assert "Pareto 前沿" in W.strings(js)
    assert W.any_string_contains(js, "自回归 LLM")
    assert W.any_string_contains(js, "OOM")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-sram-xo") < ids.index("ins-pt-batches") < ids.index("ins-pt-sens")
    batches = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-pt-batches"]
    freq = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-pt-freq"]
    tdp = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-pt-tdp"]
    kwh = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-pt-kwh"]
    util = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-pt-util"]
    life = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-pt-life"]
    tpot = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-pt-tpot"]
    ttft = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-pt-ttft"]
    assert len(batches) == 1 and batches[0].get("type") == "text"
    assert batches[0].get("value") == "1, 2, 4, 8, 16, 32, 64"
    assert len(freq) == 1 and freq[0].get("type") == "text"
    assert freq[0].get("value") == "0.5, 0.75, 1, 1.25"
    assert len(tdp) == 1 and tdp[0].get("type") == "number"
    assert (tdp[0].get("value") or "") == ""
    assert tdp[0].get("placeholder") == "700"
    assert len(kwh) == 1 and kwh[0].get("type") == "number"
    assert kwh[0].get("placeholder") == "0.0891"
    assert len(util) == 1 and util[0].get("type") == "number"
    assert util[0].get("placeholder") == "1.0"
    assert len(life) == 1 and life[0].get("type") == "number"
    assert life[0].get("placeholder") == "5"
    assert len(tpot) == 1 and tpot[0].get("type") == "number"
    assert (tpot[0].get("value") or "") == ""
    assert len(ttft) == 1 and ttft[0].get("type") == "number"
    assert (ttft[0].get("value") or "") == ""
    assert "运行功耗 / 能效 / TCO 选型" in W.html_text(html)
    assert "功耗、能效与 TCO 成本选型" in W.html_text(html)
    assert "Power, Energy Efficiency & TCO Cost" in " ".join(W.html_strings(html))
    assert "Batch 能效与成本扫描" in W.html_text(html)
    assert "频率 Pareto 前沿" in W.html_text(html)
    assert "能耗分项" in W.html_text(html)
    assert "TCO 敏感度" in W.html_text(html)
    assert "64" in W.label_text(html, "ins-pt-batches")
    assert "1.25" in W.label_text(html, "ins-pt-freq")
    assert "ins-pt-status" in W.stale_tracked(js)
    assert "/api/insight_power_tco" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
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
    for control in ("ins-sram-run", "ins-pd-run", "ins-spec-run", "ins-quant-run", "ins-sla-run",
                    "ins-par-run", "ins-kv-run", "ins-vec-run", "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightPowerTco"]
    assert "ins-pt-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-pt-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "ptErrText" in W.idents(fn)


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
        base + "/api/insight_power_tco", data=json.dumps(body).encode("utf-8"),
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
    assert set(payload["baseline"]) == PAY_ROW_FIELDS
    assert set(payload["breakdown"]) == BR_FIELDS
    assert summary["baseline_avg_W"] == payload["baseline"]["avg_W"]
    assert summary["baseline_j_per_tok"] == payload["baseline"]["energy_j_per_tok"]
    assert summary["baseline_usd_per_Mtok"] == payload["baseline"]["usd_per_Mtok"]
    assert set(payload["layout"]) == LAY_FIELDS
    _check_rows(payload["batch_sweep"], PAY_ROW_FIELDS)
    _check_rows(payload["freq_sweep"], PAY_FREQ_FIELDS)
    sens = payload["tco_sensitivity"]
    assert set(sens) == SENS_FIELDS
    _check_rows(sens["electricity"], PAY_SENS_FIELDS)
    _check_rows(sens["util"], PAY_SENS_FIELDS)
    _check_rows(sens["life_years"], PAY_SENS_FIELDS)
    recs = payload["recommendations"]
    assert recs
    for rec in recs:
        assert "kind" in rec and "text" in rec
        assert set(rec) <= REC_KEYS
        assert rec["text"]
    batches = [row["batch"] for row in payload["batch_sweep"]]
    assert batches == sorted(batches) == payload["batches"]
    assert payload["batch"] in batches
    if payload["energy_optimal"] is not None:
        assert payload["energy_optimal"]["batch"] in batches
        assert summary["energy_optimal_batch"] == payload["energy_optimal"]["batch"]
        assert set(payload["energy_optimal"]) == PAY_ROW_FIELDS
    if payload["cost_optimal"] is not None:
        assert payload["cost_optimal"]["batch"] in batches
        assert summary["cost_optimal_batch"] == payload["cost_optimal"]["batch"]
        assert set(payload["cost_optimal"]) == PAY_ROW_FIELDS
    freqs = [row["freq_ghz"] for row in payload["freq_sweep"]]
    assert freqs == sorted(freqs) == payload["freq_ghz_list"]
    assert payload["freq_ghz"] in freqs
    assert any(row["pareto_optimal"] for row in payload["freq_sweep"])
    for row in payload["batch_sweep"]:
        assert isinstance(row["feasible"], bool)
        assert isinstance(row["sla_ok"], bool)
        if row["feasible"] and row["energy_j_per_tok"] is not None:
            assert row["avg_W"] is not None
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert "J/tok" in summary["summary_zh"] or "tok/s" in summary["summary_zh"]
    assert summary["recommendations"] == payload["recommendations"]
    assert payload["breakdown"]["mac"] == payload["baseline"]["breakdown"]["mac"]
    assert payload["tdp_W"] > 0
    assert payload["energy_preset"]
    assert payload["tco_preset"]


def test_live_http_insight_power_tco():
    dense = {"chip_preset": "100T", "batches": [1, 4, 16], "freq_scales": [0.5, 1.0],
             "electricity_prices": [0.0546, 0.1385], "utils": [0.5, 1.0],
             "life_years_list": [4.0, 6.0],
             "scenario": {
                 "model": "qwen3-8b",
                 "serving": {"phase": "decode", "batch": 1, "ctx": 128, "prompt": 128, "out_len": 32}}}
    moe = {"chip_preset": "100T", "batches": [1, 4], "freq_scales": [1.0],
           "electricity_prices": [0.0891], "utils": [1.0], "life_years_list": [5.0],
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
        assert b'id="ins-pt-run"' in page and "运行功耗 / 能效 / TCO 选型".encode() in page
        assert b'id="ins-pt-batches"' in page and b'id="ins-pt-freq"' in page
        assert b'id="ins-pt-tdp"' in page and b'id="ins-pt-kwh"' in page
        assert b'id="ins-pt-util"' in page and b'id="ins-pt-life"' in page
        assert b'id="ins-pt-tpot"' in page and b'id="ins-pt-ttft"' in page
        assert b'id="ins-pt-sens"' in page and b'id="ins-pt-break"' in page
        assert "功耗、能效与 TCO 成本选型".encode() in page
        assert b'id="ins-sram-run"' in page and b'id="ins-pd-run"' in page and b'id="ins-spec-run"' in page
        assert b"/api/insight_power_tco" in script
        assert "insight_power_tco: '功耗、能效与 TCO'".encode() in script
        assert b"runInsightPowerTco" in script
        assert b"#ins-pt-kpis" in css and b"#ins-pt-tbl" in css
        assert b"#ins-pt-freq-tbl" in css and b"#ins-pt-sens" in css
        dense_payload = _post(base, dense)
        moe_payload = _post(base, moe)
        bad = urllib.request.Request(
            base + "/api/insight_power_tco", data=b'{"batches": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("non-positive batch must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        bad_freq = urllib.request.Request(
            base + "/api/insight_power_tco", data=b'{"freq_scales": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_freq, timeout=30)
            raise AssertionError("non-positive frequency scale must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        bad_tdp = urllib.request.Request(
            base + "/api/insight_power_tco", data=b'{"tdp_W": 0}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_tdp, timeout=30)
            raise AssertionError("non-positive TDP must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        video = urllib.request.Request(
            base + "/api/insight_power_tco",
            data=json.dumps({"scenario": {"model": "wan2.1-1.3b",
                                          "serving": {"phase": "prefill", "batch": 1, "prompt": 8}},
                             "batches": [1], "freq_scales": [1.0],
                             "electricity_prices": [0.0891], "utils": [1.0],
                             "life_years_list": [5.0]}).encode("utf-8"),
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
    assert 1 in dense_payload["batches"] and 16 in dense_payload["batches"]
    _check_payload(dense_payload, "qwen3-8b", False)
    assert moe_payload["prompt"] == 64
    _check_payload(moe_payload, "qwen3-30b-a3b", True)


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
