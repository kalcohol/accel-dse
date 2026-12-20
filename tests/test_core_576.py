"""0.576: cross-chip fleet benchmark and Pareto frontier panel on the Insight tab.

The panel calls POST /api/insight_chip (0.575) and renders that payload.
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
from accel_dse.core.chip_insight import DEFAULT_FLEET, DEFAULT_MODEL
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
FUNCS = (
    "chIntText", "chList", "chJoin", "chPct", "chNum", "chBottleneck", "chSla",
    "chIsLlm", "chErrText", "chReadOptFloat", "chReadTp", "chNoticeText",
    "syncChipInputs", "chSwitchDefault", "chRowByChip", "chOnFront",
    "chFleetClass", "chFleetMarks", "chFleetTable", "chParetoTable",
    "chRefClass", "chRefMarks", "chRefTable", "chRecs", "runInsightChip",
)
IDS = (
    "ins-chip-notice", "ins-chip-tp-mode", "ins-chip-tp", "ins-chip-fleet",
    "ins-chip-ttft", "ins-chip-tpot", "ins-chip-run", "ins-chip-switch",
    "ins-chip-status", "ins-chip-kpis", "ins-chip-summary", "ins-chip-recs",
    "ins-chip-tbl", "ins-chip-pareto-lt", "ins-chip-pareto-lc", "ins-chip-ref",
)
R_FIELDS = {
    "basis", "batch", "best_sla_chip", "catalog_chips", "chip", "chips",
    "chips_available", "ctx", "dtype", "evals", "fastest_tpot_chip", "fleet",
    "fleet_mode", "fleet_results", "gen_len", "highest_throughput_per_chip",
    "lowest_cost_chip", "mapping", "model_id", "most_energy_efficient_chip",
    "n_chips", "out_len", "output_len", "pareto_latency_vs_cost",
    "pareto_latency_vs_throughput", "prompt_len", "recommendations",
    "reference_chip", "results", "summary", "summary_zh", "tp", "tpot_sla_ms",
    "ttft_sla_s",
}
SUM_FIELDS = {
    "best_sla_chip", "fastest_tpot_chip", "feasible_chips", "fleet_chips",
    "headline", "highest_throughput_per_chip", "lowest_cost_chip",
    "most_energy_efficient_chip", "pareto_latency_vs_cost",
    "pareto_latency_vs_throughput", "recommendation", "recommendations",
    "summary_zh",
}
ROW_FIELDS = {
    "avg_W", "chip", "cost_per_m_tok_usd", "decode_bound", "dominant_bottleneck",
    "error", "feasible", "fits_hbm", "hbm_cap_gib", "hbm_need_gib", "hbm_src",
    "hbm_used_gib", "hbm_util_pct", "meets_sla", "n_chips", "oom",
    "peak_bf16_tflops", "prefill_bound", "tdp_src", "tdp_w", "tdp_w_fleet",
    "tok_per_s_per_chip", "tok_per_s_per_watt", "tok_per_s_total", "tp_used",
    "tpot_ms", "ttft_ms", "ttft_s", "vendor", "warnings",
}
REF_FIELDS = {"chip", "comparisons", "point"}
CMP_FIELDS = {
    "chip", "cost_ratio", "energy_ratio", "throughput_ratio", "tp_ratio",
    "tpot_speedup",
}
REC_KEYS = {"chip", "chips", "kind", "text"}
M_FIELDS = {"domain", "id", "kv_cache", "label"}
SV_FIELDS = {"batch", "ctx", "out_len", "prompt"}
API_FIELDS = {
    "basis", "batch", "best_sla_chip", "catalog_chips", "chip", "chips",
    "chips_available", "ctx", "dtype", "evals", "fastest_tpot_chip", "fleet",
    "fleet_mode", "fleet_results", "gen_len", "highest_throughput_per_chip",
    "lowest_cost_chip", "mapping", "model_id", "most_energy_efficient_chip",
    "n_chips", "out_len", "output_len", "pareto_latency_vs_cost",
    "pareto_latency_vs_throughput", "prompt", "prompt_len", "recommendations",
    "reference_chip", "results", "summary", "summary_zh", "tp", "tpot_sla_ms",
    "ttft_sla_s",
}
API_ROW_FIELDS = ROW_FIELDS
API_SUM_FIELDS = SUM_FIELDS
API_REF_FIELDS = REF_FIELDS
API_CMP_FIELDS = CMP_FIELDS
API_REC_KEYS = REC_KEYS
SMALL = {"prompt_len": 128, "gen_len": 8, "batch": 1}


def test_version_catalog_rules():
    assert __version__ == "0.576.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_chip_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_chip"] == "跨芯片集群基准与 Pareto 前沿选型"
    assert keys[keys.index("insight_gen") + 1] == "insight_chip"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_chip"]
    assert [c["fn"] for c in calls] == ["runInsightChip"]
    assert calls[0]["chan"] == "insight_chip"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "fleet") in calls[0]["body"]
    assert ("id", "tp") in calls[0]["body"]
    assert ("id", "dtype") in calls[0]["body"]
    assert ("id", "batch") in calls[0]["body"]
    assert ("id", "prompt_len") in calls[0]["body"]
    assert ("id", "gen_len") in calls[0]["body"]
    assert ("id", "ttft_sla_s") in calls[0]["body"]
    assert ("id", "tpot_sla_ms") in calls[0]["body"]
    assert ("id", "reference_chip") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "ref") == REF_FIELDS
    assert W.props(blob, "cmp") == CMP_FIELDS
    assert W.props(blob, "rec") == REC_KEYS
    assert W.props(blob, "m") == M_FIELDS
    assert W.props(blob, "sv") == SV_FIELDS
    assert "fits_hbm" in W.strings(js)
    assert "results" in W.props(blob, "r")
    assert "fleet_results" in W.props(blob, "r")
    assert "pareto_latency_vs_throughput" in W.props(blob, "r")
    assert "pareto_latency_vs_cost" in W.props(blob, "r")
    assert "summary_zh" in W.props(blob, "r")
    assert "recommendations" in W.props(blob, "r")
    assert "fastest_tpot_chip" in W.props(blob, "r")
    assert "highest_throughput_per_chip" in W.props(blob, "r")
    assert "most_energy_efficient_chip" in W.props(blob, "r")
    assert "lowest_cost_chip" in W.props(blob, "r")
    assert "best_sla_chip" in W.props(blob, "r")
    assert "reference_chip" in W.props(blob, "r")
    assert W.any_string_contains(js, "不是自回归")
    assert W.any_string_contains(js, "自回归 LLM")
    assert W.any_string_contains(js, "OOM")
    assert W.any_string_contains(js, "qwen3-32b")
    assert W.any_string_contains(js, "Pareto 延迟/吞吐")
    assert W.any_string_contains(js, "Pareto 延迟/成本")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-gen-cmp") < ids.index("ins-chip-tp-mode") < ids.index("ins-chip-ref")
    mode = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-chip-tp-mode"]
    tp = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-chip-tp"]
    fleet = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-chip-fleet"]
    ttft = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-chip-ttft"]
    tpot = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-chip-tpot"]
    assert len(mode) == 1
    assert W.select_options(html, "ins-chip-tp-mode") == ["auto", "fixed"]
    assert len(tp) == 1 and tp[0].get("type") == "number"
    assert tp[0].get("value") == "1"
    assert len(fleet) == 1
    assert W.select_options(html, "ins-chip-fleet") == ["default", "all"]
    assert len(ttft) == 1 and ttft[0].get("type") == "number"
    assert (ttft[0].get("value") or "") == ""
    assert len(tpot) == 1 and tpot[0].get("type") == "number"
    assert (tpot[0].get("value") or "") == ""
    assert "运行跨芯片集群基准" in W.html_text(html)
    assert "跨芯片集群基准与 Pareto 前沿选型" in W.html_text(html)
    assert "Cross-Chip Fleet" in " ".join(W.html_strings(html))
    assert "跨厂商舰队基准" in W.html_text(html)
    assert "延迟-吞吐 Pareto 前沿" in W.html_text(html)
    assert "延迟-成本 Pareto 前沿" in W.html_text(html)
    assert "相对对照芯片" in W.html_text(html)
    assert "切换到 qwen3-32b" in W.html_text(html)
    assert "auto" in W.label_text(html, "ins-chip-tp-mode")
    assert "64" in W.label_text(html, "ins-chip-tp")
    assert "all" in W.label_text(html, "ins-chip-fleet")
    assert "ins-chip-status" in W.stale_tracked(js)
    assert "/api/insight_chip" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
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
    for control in ("ins-gen-run", "ins-omni-run", "ins-moe-run", "ins-ctx-run", "ins-pt-run",
                    "ins-sram-run", "ins-pd-run", "ins-spec-run", "ins-quant-run", "ins-sla-run",
                    "ins-par-run", "ins-kv-run", "ins-vec-run", "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightChip"]
    assert "ins-chip-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-chip-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "chErrText" in W.idents(fn)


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
        base + "/api/insight_chip", data=json.dumps(body).encode("utf-8"),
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


def _check_payload(payload, fleet_mode, sla):
    assert payload["model_id"] == DEFAULT_MODEL
    assert payload["fleet"] is True
    assert payload["fleet_mode"] == fleet_mode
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
    _check_rows(payload["results"], API_ROW_FIELDS)
    assert payload["fleet_results"] == payload["results"]
    if fleet_mode == "default":
        assert payload["chips"] == list(DEFAULT_FLEET)
        assert [row["chip"] for row in payload["results"]] == list(DEFAULT_FLEET)
    else:
        assert payload["chips"]
        assert len(payload["results"]) == len(payload["chips"])
    for row in payload["results"]:
        assert isinstance(row["fits_hbm"], bool)
        assert isinstance(row["feasible"], bool)
        if row["oom"]:
            assert row["fits_hbm"] is False
        if sla:
            assert isinstance(row["meets_sla"], bool)
        else:
            assert row["meets_sla"] is None
    assert payload["pareto_latency_vs_throughput"]
    assert payload["pareto_latency_vs_cost"]
    feas = {row["chip"] for row in payload["results"] if row["fits_hbm"]}
    assert payload["fastest_tpot_chip"] in feas
    assert payload["highest_throughput_per_chip"] in feas
    assert payload["most_energy_efficient_chip"] in feas
    if sla:
        assert payload["best_sla_chip"] in feas or payload["best_sla_chip"] is None
    else:
        assert payload["best_sla_chip"] is None
    ref = payload["reference_chip"]
    assert set(ref) == API_REF_FIELDS
    assert set(ref["point"]) == API_ROW_FIELDS
    assert ref["comparisons"]
    for cmp in ref["comparisons"]:
        assert set(cmp) == API_CMP_FIELDS
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert "芯片" in summary["summary_zh"] or "HBM" in summary["summary_zh"] or "TPOT" in summary["summary_zh"]
    assert summary["recommendations"] == payload["recommendations"]
    assert payload["catalog_chips"]
    assert payload["chips_available"]


def test_live_http_insight_chip():
    default = dict(SMALL)
    sla = dict(SMALL)
    sla["ttft_sla_s"] = 1.0
    sla["tpot_sla_ms"] = 80.0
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
        assert b'id="ins-chip-run"' in page and "运行跨芯片集群基准".encode() in page
        assert b'id="ins-chip-tp-mode"' in page and b'id="ins-chip-fleet"' in page
        assert b'id="ins-chip-ttft"' in page and b'id="ins-chip-tpot"' in page
        assert b'id="ins-chip-tbl"' in page and b'id="ins-chip-pareto-lt"' in page
        assert b'id="ins-chip-pareto-lc"' in page and b'id="ins-chip-ref"' in page
        assert b'id="ins-chip-switch"' in page
        assert "跨芯片集群基准与 Pareto 前沿选型".encode() in page
        assert b'id="ins-gen-run"' in page and b'id="ins-omni-run"' in page
        assert b"/api/insight_chip" in script
        assert "insight_chip: '跨芯片集群基准与 Pareto 前沿选型'".encode() in script
        assert b"runInsightChip" in script
        assert b"pareto_latency_vs_throughput" in script
        assert b"pareto_latency_vs_cost" in script
        assert b"fastest_tpot_chip" in script
        assert b"highest_throughput_per_chip" in script
        assert b"most_energy_efficient_chip" in script
        assert b"lowest_cost_chip" in script
        assert b"best_sla_chip" in script
        assert b"summary_zh" in script and b"recommendations" in script
        assert b"#ins-chip-kpis" in css and b"#ins-chip-tbl" in css
        assert b"#ins-chip-pareto-lt" in css and b"#ins-chip-pareto-lc" in css
        assert b"#ins-chip-ref" in css
        default_payload = _post(base, default)
        sla_payload = _post(base, sla)
        bad = urllib.request.Request(
            base + "/api/insight_chip", data=b'{"tp": 0}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("tp 0 must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        chip = urllib.request.Request(
            base + "/api/insight_chip",
            data=b'{"chips": ["not-a-chip"]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(chip, timeout=30)
            raise AssertionError("an unknown chip must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        gen = urllib.request.Request(
            base + "/api/insight_chip",
            data=b'{"scenario": {"model": "wan2.1-1.3b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(gen, timeout=30)
            raise AssertionError("a gen model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            err = json.loads(exc.read().decode("utf-8"))
            assert "autoregressive" in err.get("error", "") or "LLM" in err.get("error", "")
        unknown = urllib.request.Request(
            base + "/api/insight_chip",
            data=b'{"scenario": {"model": "not-a-model"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(unknown, timeout=30)
            raise AssertionError("an unknown model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        prompt = urllib.request.Request(
            base + "/api/insight_chip", data=b'{"prompt_len": 0}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(prompt, timeout=30)
            raise AssertionError("prompt_len 0 must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        sla_bad = urllib.request.Request(
            base + "/api/insight_chip", data=b'{"tpot_sla_ms": -1}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(sla_bad, timeout=30)
            raise AssertionError("negative tpot_sla_ms must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
    _check_payload(default_payload, "default", False)
    _check_payload(sla_payload, "default", True)
    assert sla_payload["ttft_sla_s"] == 1.0
    assert sla_payload["tpot_sla_ms"] == 80.0
    meets = [row["meets_sla"] for row in sla_payload["results"]]
    assert True in meets or False in meets


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
