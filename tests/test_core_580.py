"""0.580: hardware spec sensitivity and operator roofline panel on the Insight tab.

The panel calls POST /api/insight_roofline (0.579) and renders that payload.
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
from accel_dse.core.roofline_insight import AXES, DEFAULT_MODEL, DEFAULT_MULTIPLIERS
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
FUNCS = (
    "rfIntText", "rfList", "rfJoin", "rfPct", "rfNum", "rfAxis", "rfBottleneck", "rfRegime", "rfSat",
    "rfIsLlm", "rfErrText", "rfReadMults", "rfNoticeText", "syncRooflineInputs", "rfSwitchDefault",
    "rfPhaseMarks", "rfHwMarks", "rfRankClass", "rfRankMarks", "rfRankTable",
    "rfCoMarks", "rfCoTable", "rfSensClass", "rfSensMarks", "rfPointMarks", "rfSensTable",
    "rfStageTable", "rfOpTable", "rfRecs", "runInsightRoofline",
)
IDS = (
    "ins-rf-notice", "ins-rf-mult", "ins-rf-run", "ins-rf-switch", "ins-rf-status",
    "ins-rf-kpis", "ins-rf-summary", "ins-rf-recs",
    "ins-rf-rank-p", "ins-rf-rank-d", "ins-rf-rank-c", "ins-rf-co", "ins-rf-sens",
    "ins-rf-pre-st", "ins-rf-pre-op", "ins-rf-dec-st", "ins-rf-dec-op",
)
R_FIELDS = {
    "axes", "baseline", "basis", "batch", "chip", "chips", "co_scaling", "ctx", "dtype",
    "evals", "gen_len", "layout", "mapping", "model_id", "multipliers", "n_chips",
    "operators", "out_len", "output_len", "prompt", "prompt_len", "recommendations",
    "roofline", "sensitivity", "summary", "summary_zh", "tp", "upgrade_ranking",
}
SUM_FIELDS = {
    "decode_bottleneck", "headline", "prefill_bottleneck", "recommendation",
    "recommendations", "ridge_flop_per_byte", "summary_zh", "top_combined_axis",
    "top_decode_axis", "top_prefill_axis",
}
BASE_FIELDS = {
    "decode", "decode_achieved_tflops", "decode_arithmetic_intensity", "decode_bottleneck",
    "decode_bound", "decode_hbm_bw_util_pct", "fits_hbm", "hardware", "hbm_cap_gib",
    "hbm_need_gib", "peak_dtype_tflops", "prefill", "prefill_achieved_tflops",
    "prefill_arithmetic_intensity", "prefill_bottleneck", "prefill_bound",
    "prefill_hbm_bw_util_pct", "ridge_flop_per_byte", "tok_per_s", "tok_per_s_per_chip",
    "tpot_ms", "tpot_s", "ttft_ms", "ttft_s",
}
HW_FIELDS = {
    "chip", "dtype", "freq_ghz", "hbm_GBps", "hbm_raw_GBps", "link_GBps", "mem_id",
    "peak_bf16_tflops", "peak_dtype_tflops", "ridge_flop_per_byte", "sfu_per_cycle",
    "sram_mib", "sram_port_Bpc", "sram_port_GBps", "vector_gops", "vector_lanes",
}
LAY_FIELDS = {"dp", "ep", "pp", "tp"}
RANK_FIELDS = {"combined", "decode", "prefill", "question"}
CO_FIELDS = {"alone", "axes", "both", "decode", "multiplier", "prefill"}
OPS_FIELDS = {"decode", "prefill"}
PRE_FIELDS = {
    "achieved_tflops", "arithmetic_intensity", "bound", "dominant_bottleneck", "fits_hbm",
    "operators", "stages", "tok_per_s",
}
DEC_FIELDS = {
    "arithmetic_intensity", "bound", "dominant_bottleneck", "fits_hbm", "hbm_bw_util_pct",
    "operators", "stages",
}
OPVIEW_FIELDS = {"bound", "bound_regime", "operators", "stages"}
SW_FIELDS = {
    "axis", "decode_elasticity", "decode_saturated", "decode_speedup_at_2x",
    "decode_speedup_at_4x", "elasticity_from", "elasticity_to", "points",
    "prefill_elasticity", "prefill_saturated", "prefill_speedup_at_2x",
    "prefill_speedup_at_4x", "saturated", "speedup_at_2x", "speedup_at_4x",
}
PT_FIELDS = {
    "decode_bound", "decode_ms", "decode_s", "decode_speedup", "error", "fits_hbm",
    "multiplier", "prefill_bound", "prefill_ms", "prefill_s", "prefill_speedup",
}
ST_FIELDS = {
    "arithmetic_intensity", "bound", "bound_regime", "bytes", "flops", "index",
    "latency_ms", "layers", "share_pct", "t_compute_ms", "t_dram_ms", "t_link_ms",
    "t_sync_ms", "t_vector_ms",
}
OP_FIELDS = {
    "arithmetic_intensity", "bound_regime", "bytes", "count", "flops", "kind",
    "latency_ms", "name", "share_pct",
}
REC_KEYS = {"axes", "axis", "kind", "text"}
ROW_FIELDS = {
    "axis", "elasticity", "rank", "saturated", "score", "speedup_at_2x", "speedup_at_4x",
}
SYN_FIELDS = {
    "additive_speedup", "axis_a", "axis_b", "speedup_a", "speedup_b", "speedup_both",
    "super_additive", "synergy",
}
PH_FIELDS = {
    "achieved_tflops", "arithmetic_intensity", "bound", "bound_regime",
    "dominant_bottleneck", "dram_bytes", "error", "fits_hbm", "flops",
    "hbm_bw_util_pct", "hbm_cap_gib", "hbm_need_gib", "latency_ms", "latency_s",
    "tok_per_s", "tpot_ms", "ttft_s", "warnings",
}
M_FIELDS = {"domain", "id", "kv_cache", "label"}
API_FIELDS = R_FIELDS
API_SUM_FIELDS = SUM_FIELDS
API_BASE_FIELDS = BASE_FIELDS
API_HW_FIELDS = HW_FIELDS
API_LAY_FIELDS = LAY_FIELDS
API_RANK_FIELDS = RANK_FIELDS
API_CO_FIELDS = CO_FIELDS
API_SW_FIELDS = SW_FIELDS
API_PT_FIELDS = PT_FIELDS
API_ST_FIELDS = ST_FIELDS
API_OP_FIELDS = OP_FIELDS
API_ROW_FIELDS = ROW_FIELDS
API_SYN_FIELDS = SYN_FIELDS
API_PH_FIELDS = PH_FIELDS | {"operators", "stages"}
API_OPVIEW_FIELDS = OPVIEW_FIELDS
API_REC_KEYS = REC_KEYS
SMALL = {"multipliers": [1.0, 2.0], "prompt_len": 128, "gen_len": 4, "batch": 1}
CUSTOM = {"multipliers": [0.5, 1.0, 1.5, 2.0], "prompt_len": 128, "gen_len": 4, "batch": 1}


def test_version_catalog_rules():
    assert __version__ == "0.582.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8
    assert DEFAULT_MODEL == "qwen3-32b"
    assert DEFAULT_MULTIPLIERS == (0.5, 1.0, 1.5, 2.0, 4.0)
    assert AXES == ("compute", "hbm_bw", "interconnect", "vector", "sram")


def test_insight_roofline_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_roofline"] == "微架构规格灵敏度与算子 Roofline"
    assert keys[keys.index("insight_bio") + 1] == "insight_roofline"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_roofline"]
    assert [c["fn"] for c in calls] == ["runInsightRoofline"]
    assert calls[0]["chan"] == "insight_roofline"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "multipliers") in calls[0]["body"]
    assert ("id", "chip") in calls[0]["body"]
    assert ("id", "dtype") in calls[0]["body"]
    assert ("id", "tp") in calls[0]["body"]
    assert ("id", "batch") in calls[0]["body"]
    assert ("id", "prompt_len") in calls[0]["body"]
    assert ("id", "gen_len") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "hw") == HW_FIELDS
    assert W.props(blob, "lay") == LAY_FIELDS
    assert W.props(blob, "rank") == RANK_FIELDS
    assert W.props(blob, "co") == CO_FIELDS
    assert W.props(blob, "ops") == OPS_FIELDS
    assert W.props(blob, "pre") == PRE_FIELDS
    assert W.props(blob, "dec") == DEC_FIELDS
    assert W.props(blob, "opPre") == OPVIEW_FIELDS
    assert W.props(blob, "opDec") == OPVIEW_FIELDS
    assert W.props(blob, "sw") == SW_FIELDS
    assert W.props(blob, "pt") == PT_FIELDS
    assert W.props(blob, "st") == ST_FIELDS
    assert W.props(blob, "op") == OP_FIELDS
    assert W.props(blob, "rec") == REC_KEYS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "syn") == SYN_FIELDS
    assert W.props(blob, "ph") == PH_FIELDS
    assert W.props(blob, "m") == M_FIELDS
    assert "fits_hbm" in W.strings(js)
    assert "场景基线" in W.strings(js) or "倍率" in W.strings(js)
    assert "baseline" in W.props(blob, "r")
    assert "upgrade_ranking" in W.props(blob, "r")
    assert "co_scaling" in W.props(blob, "r")
    assert "sensitivity" in W.props(blob, "r")
    assert "operators" in W.props(blob, "r")
    assert "summary_zh" in W.props(blob, "r")
    assert "recommendations" in W.props(blob, "r")
    assert W.any_string_contains(js, "不是自回归")
    assert W.any_string_contains(js, "自回归 LLM")
    assert W.any_string_contains(js, "OOM")
    assert W.any_string_contains(js, "qwen3-32b")
    assert W.any_string_contains(js, "ridge")
    assert W.any_string_contains(js, "饱和")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-bio-cmp") < ids.index("ins-rf-mult") < ids.index("ins-rf-dec-op")
    mult = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-rf-mult"]
    assert len(mult) == 1 and mult[0].get("type") == "text"
    assert mult[0].get("value") == "0.5, 1, 1.5, 2, 4"
    assert "运行微架构规格灵敏度" in W.html_text(html)
    assert "微架构规格灵敏度与算子 Roofline" in W.html_text(html)
    assert "Hardware Spec Sensitivity" in " ".join(W.html_strings(html))
    assert "Prefill 升级排序" in W.html_text(html)
    assert "Decode 升级排序" in W.html_text(html)
    assert "综合升级排序" in W.html_text(html)
    assert "双瓶颈 2x 协同放大" in W.html_text(html)
    assert "五轴规格灵敏度" in W.html_text(html)
    assert "Prefill 算子 Roofline" in W.html_text(html)
    assert "Decode 算子 Roofline" in W.html_text(html)
    assert "切换到 qwen3-32b" in W.html_text(html)
    assert "0.5" in W.label_text(html, "ins-rf-mult")
    assert "4" in W.label_text(html, "ins-rf-mult")
    assert "ins-rf-status" in W.stale_tracked(js)
    assert "/api/insight_roofline" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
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
    for control in ("ins-bio-run", "ins-chip-run", "ins-gen-run", "ins-omni-run", "ins-moe-run",
                    "ins-ctx-run", "ins-pt-run", "ins-sram-run", "ins-pd-run", "ins-spec-run",
                    "ins-quant-run", "ins-sla-run", "ins-par-run", "ins-kv-run", "ins-vec-run",
                    "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightRoofline"]
    assert "ins-rf-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-rf-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "rfErrText" in W.idents(fn)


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
        base + "/api/insight_roofline", data=json.dumps(body).encode("utf-8"),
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


def _check_payload(payload, model, multipliers):
    assert payload["model_id"] == model
    assert payload["roofline"] is True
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
    base = payload["baseline"]
    assert set(base) == API_BASE_FIELDS
    assert set(base["hardware"]) == API_HW_FIELDS
    assert set(base["prefill"]) == API_PH_FIELDS
    assert set(base["decode"]) == API_PH_FIELDS
    assert set(payload["layout"]) == API_LAY_FIELDS
    assert set(payload["operators"]) == OPS_FIELDS
    for phase in ("prefill", "decode"):
        view = payload["operators"][phase]
        assert set(view) == API_OPVIEW_FIELDS
        _check_rows(view["stages"], API_ST_FIELDS)
        _check_rows(view["operators"], API_OP_FIELDS)
    assert payload["multipliers"] == sorted(set(float(x) for x in multipliers) | {1.0})
    assert payload["axes"] == list(AXES)
    _check_rows(payload["sensitivity"], API_SW_FIELDS)
    assert [sw["axis"] for sw in payload["sensitivity"]] == list(AXES)
    for sw in payload["sensitivity"]:
        _check_rows(sw["points"], API_PT_FIELDS)
        assert isinstance(sw["saturated"], bool) or sw["saturated"] is None
    rank = payload["upgrade_ranking"]
    assert set(rank) == API_RANK_FIELDS
    for key in ("prefill", "decode", "combined"):
        _check_rows(rank[key], API_ROW_FIELDS)
        assert [row["rank"] for row in rank[key]] == list(range(1, len(rank[key]) + 1))
    co = payload["co_scaling"]
    assert co is not None
    assert set(co) == API_CO_FIELDS
    assert set(co["prefill"]) == API_SYN_FIELDS
    assert set(co["decode"]) == API_SYN_FIELDS
    assert set(co["both"]) == {"prefill_speedup", "decode_speedup"}
    for axis in co["axes"]:
        assert set(co["alone"][axis]) == {"prefill_speedup", "decode_speedup"}
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert ("ridge" in summary["summary_zh"] or "HBM" in summary["summary_zh"]
            or "ROI" in summary["summary_zh"])
    assert summary["recommendations"] == payload["recommendations"]
    assert payload["chips"]
    assert base["ttft_s"] is not None
    assert base["tpot_ms"] is not None
    assert "fits_hbm" in base
    assert base["ridge_flop_per_byte"] is not None
    assert summary["top_prefill_axis"] in AXES
    assert summary["top_decode_axis"] in AXES
    assert summary["top_combined_axis"] in AXES


def test_live_http_insight_roofline():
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
        assert b'id="ins-rf-run"' in page and "运行微架构规格灵敏度".encode() in page
        assert b'id="ins-rf-mult"' in page and b'id="ins-rf-rank-p"' in page
        assert b'id="ins-rf-co"' in page and b'id="ins-rf-sens"' in page
        assert b'id="ins-rf-pre-op"' in page and b'id="ins-rf-dec-op"' in page
        assert b'id="ins-rf-switch"' in page
        assert "微架构规格灵敏度与算子 Roofline".encode() in page
        assert b'id="ins-bio-run"' in page and b'id="ins-chip-run"' in page
        assert b"/api/insight_roofline" in script
        assert "insight_roofline: '微架构规格灵敏度与算子 Roofline'".encode() in script
        assert b"runInsightRoofline" in script
        assert b"upgrade_ranking" in script and b"co_scaling" in script
        assert b"sensitivity" in script and b"operators" in script
        assert b"summary_zh" in script and b"recommendations" in script
        assert b"baseline" in script
        assert b"#ins-rf-kpis" in css and b"#ins-rf-sens" in css
        assert b"#ins-rf-rank-p" in css and b"#ins-rf-co" in css
        assert b"#ins-rf-pre-op" in css and b"#ins-rf-dec-op" in css
        default_payload = _post(base, default)
        custom_payload = _post(base, custom)
        bad = urllib.request.Request(
            base + "/api/insight_roofline", data=b'{"multipliers": [-1]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("negative multipliers must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        empty = urllib.request.Request(
            base + "/api/insight_roofline", data=b'{"multipliers": []}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(empty, timeout=30)
            raise AssertionError("empty multipliers must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        chip = urllib.request.Request(
            base + "/api/insight_roofline",
            data=b'{"chip": "not-a-chip"}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(chip, timeout=30)
            raise AssertionError("an unknown chip must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        unknown = urllib.request.Request(
            base + "/api/insight_roofline",
            data=b'{"scenario": {"model": "not-a-model"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(unknown, timeout=30)
            raise AssertionError("an unknown model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        protein = urllib.request.Request(
            base + "/api/insight_roofline",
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
            base + "/api/insight_roofline",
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
    _check_payload(default_payload, DEFAULT_MODEL, SMALL["multipliers"])
    _check_payload(custom_payload, "qwen3-8b", CUSTOM["multipliers"])
    assert custom_payload["batch"] == 1
    assert custom_payload["prompt_len"] == 128


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

