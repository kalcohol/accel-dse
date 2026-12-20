"""0.553: prefill-decode disaggregation and ratio sizing panel on the Insight tab.

The panel calls POST /api/insight_pd (0.551) and renders that payload.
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
    "pdIntText", "pdList", "pdJoin", "pdBound", "pdBottleneck", "pdSpeedup",
    "pdSvg", "pdCross", "pdErrText", "pdPoolOr8", "pdReadChips", "pdReadInts", "pdReadBws",
    "syncPdInputs",
    "pdRatioClass", "pdRatioMarks", "pdRatioTable", "pdRatioChart",
    "pdKvClass", "pdKvMarks", "pdKvTable", "pdKvChart",
    "pdXoClass", "pdXoMarks", "pdXoTable",
    "runInsightPd",
)
IDS = (
    "ins-pd-chips", "ins-pd-kv", "ins-pd-prompts", "ins-pd-run", "ins-pd-status",
    "ins-pd-kpis", "ins-pd-summary", "ins-pd-chart", "ins-pd-tbl",
    "ins-pd-kv-chart", "ins-pd-kv-tbl", "ins-pd-xo",
)
R_FIELDS = {
    "model_id", "chip", "n_chips", "total_chips", "total_instances", "batch", "ctx",
    "prompt", "prompt_len", "output_len", "out_len", "moe", "layout", "prefill_layout",
    "replica_cards", "kv_bw_gbps", "kv_bw_gbps_list", "prompt_lens", "splits",
    "baseline", "ratio_sweep", "optimal", "kv_sweep", "kv_bw_floor_gbps",
    "workload_crossover", "summary", "evals", "basis",
}
SUM_FIELDS = {
    "headline", "recommendation", "summary_zh", "best_n_prefill_instances",
    "best_n_decode_instances", "best_prefill_cards", "best_decode_cards",
    "best_speedup", "best_ttft_ms", "best_tpot_ms", "best_ttft_speedup",
    "best_tpot_speedup", "best_throughput_tok_s", "bottleneck", "kv_bw_floor_gbps",
    "colocated_tok_s", "colocated_ttft_ms", "colocated_tpot_eff_ms",
    "crossover_prompt_len", "throughput_crossover_prompt_len",
    "isolation_crossover_prompt_len", "pd_wins_throughput", "pd_wins_isolation",
}
BASE_FIELDS = {
    "cards", "replicas", "idle_cards", "layout", "batch", "prefill_batch", "fits",
    "ttft_ms", "tpot_ms", "tpot_eff_ms", "decode_share", "prefill_util", "decode_util",
    "throughput_tok_s", "throughput_req_s", "goodput_tok_s", "goodput_per_card",
    "decode_tok_s_replica", "prefill_tok_s_replica", "prefill_bound", "decode_bound",
    "energy_j_per_tok", "prefill_energy_j_per_tok", "ttft_ok",
}
ROW_FIELDS = {
    "n_prefill_instances", "n_decode_instances", "prefill_cards", "decode_cards",
    "prefill_share", "feasible", "prefill_cap_req_s", "decode_cap_req_s", "kv_cap_req_s",
    "req_s", "throughput_tok_s", "throughput_req_s", "goodput_tok_s", "goodput_per_card",
    "ttft_ms", "tpot_ms", "prefill_ttft_ms", "kv_transfer_ms", "kv_exposed_ms",
    "kv_share_of_ttft", "kv_GBps", "prefill_util", "decode_util", "kv_util",
    "prefill_batch", "prefill_bound", "decode_bound", "bottleneck", "engine_bottleneck",
    "speedup_vs_colocated", "ttft_speedup", "tpot_speedup",
    "beats_colocated_throughput", "beats_colocated_ttft", "beats_colocated_tpot", "pd_wins",
}
KV_FIELDS = {
    "kv_bw_gbps", "kv_transfer_ms", "kv_exposed_ms", "ttft_ms", "tpot_ms",
    "kv_share_of_ttft", "throughput_tok_s", "req_s", "kv_cap_req_s", "bottleneck",
    "engine_bottleneck", "kv_stops_dominating", "speedup_vs_colocated",
}
CV_FIELDS = {
    "prompt_len", "output_len", "io_ratio", "colocated_tok_s", "colocated_ttft_ms",
    "colocated_tpot_ms", "colocated_tpot_eff_ms", "colocated_decode_share",
    "pd_tok_s", "pd_ttft_ms", "pd_tpot_ms", "n_prefill_instances", "n_decode_instances",
    "bottleneck", "speedup_vs_colocated", "ttft_speedup", "tpot_speedup",
    "beats_colocated_throughput", "beats_colocated_ttft", "beats_colocated_tpot",
    "pd_wins", "feasible",
}
XO_FIELDS = {
    "curve", "crossover_prompt_len", "throughput_crossover_prompt_len",
    "isolation_crossover_prompt_len", "pd_wins_any", "pd_wins_throughput_any",
    "pd_wins_isolation_any",
}
LAY_FIELDS = {"tp", "pp", "ep", "dp"}
PRE_FIELDS = {"tp", "pp", "ep", "dp"}
REP_FIELDS = {"prefill", "decode"}
SPL_FIELDS = {"n_prefill_instances", "n_decode_instances"}


def test_version_catalog_rules():
    assert __version__ == "0.570.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_pd_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_pd"] == "Prefill-Decode 分离"
    assert keys[keys.index("insight_spec") + 1] == "insight_pd"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_pd"]
    assert [c["fn"] for c in calls] == ["runInsightPd"]
    assert calls[0]["chan"] == "insight_pd"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "total_chips") in calls[0]["body"]
    assert ("id", "kv_bw_gbps_list") in calls[0]["body"]
    assert ("id", "prompt_lens") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "kv") == KV_FIELDS
    assert W.props(blob, "cv") == CV_FIELDS
    assert W.props(blob, "xo") == XO_FIELDS
    assert W.props(blob, "opt") == ROW_FIELDS
    assert W.props(blob, "lay") == LAY_FIELDS
    assert W.props(blob, "pre") == PRE_FIELDS
    assert W.props(blob, "rep") == REP_FIELDS
    assert W.props(blob, "sp") == SPL_FIELDS
    assert "最优切分" in W.strings(js)
    assert "PD 占优" in W.strings(js)
    assert "带宽下限" in W.strings(js)
    assert "交叉 prompt" in W.strings(js)
    assert "场景基线" in W.strings(js)
    assert "场景 prompt" in W.strings(js)
    assert "KV 不再主导" in W.strings(js)
    assert W.any_string_contains(js, "总卡数须为不小于 2")
    assert W.any_string_contains(js, "OOM")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-spec-be") < ids.index("ins-pd-chips") < ids.index("ins-pd-xo")
    chips = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-pd-chips"]
    kv = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-pd-kv"]
    prompts = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-pd-prompts"]
    assert len(chips) == 1 and chips[0].get("type") == "number" and chips[0].get("value") == "8"
    assert chips[0].get("min") == "2" and chips[0].get("max") == "256"
    assert len(kv) == 1 and kv[0].get("type") == "text"
    assert kv[0].get("value") == "25, 50, 100, 200, 400"
    assert len(prompts) == 1 and prompts[0].get("type") == "text"
    assert prompts[0].get("value") == "512, 2048, 8192, 32768"
    assert "运行 PD 分离 / 比例选型" in W.html_text(html)
    assert "Prefill-Decode 分离与比例选型" in W.html_text(html)
    assert "Prefill-Decode Disaggregation & Ratio Sizing" in " ".join(W.html_strings(html))
    assert "PD 比例扫描" in W.html_text(html)
    assert "KV 传输带宽敏感度" in W.html_text(html)
    assert "Prompt 长度交叉" in W.html_text(html)
    assert "8" in W.label_text(html, "ins-pd-chips")
    assert "400" in W.label_text(html, "ins-pd-kv")
    assert "32768" in W.label_text(html, "ins-pd-prompts")
    assert "ins-pd-status" in W.stale_tracked(js)
    assert "/api/insight_pd" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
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
    for control in ("ins-spec-run", "ins-quant-run", "ins-sla-run", "ins-par-run", "ins-kv-run",
                    "ins-vec-run", "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightPd"]
    assert "ins-pd-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-pd-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "pdErrText" in W.idents(fn)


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
        base + "/api/insight_pd", data=json.dumps(body).encode("utf-8"),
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
    assert summary["colocated_tok_s"] == payload["baseline"]["throughput_tok_s"]
    assert summary["colocated_ttft_ms"] == payload["baseline"]["ttft_ms"]
    assert summary["colocated_tpot_eff_ms"] == payload["baseline"]["tpot_eff_ms"]
    assert set(payload["layout"]) == LAY_FIELDS
    assert set(payload["prefill_layout"]) == PRE_FIELDS
    assert set(payload["replica_cards"]) == REP_FIELDS
    _check_rows(payload["splits"], SPL_FIELDS)
    _check_rows(payload["ratio_sweep"], ROW_FIELDS)
    xo = payload["workload_crossover"]
    assert set(xo) == XO_FIELDS
    _check_rows(xo["curve"], CV_FIELDS)
    if payload["kv_sweep"]:
        _check_rows(payload["kv_sweep"], KV_FIELDS)
    if payload["optimal"] is None:
        assert summary["best_n_prefill_instances"] is None
        assert summary["best_speedup"] is None
    else:
        assert set(payload["optimal"]) == ROW_FIELDS
        assert payload["optimal"]["n_prefill_instances"] == summary["best_n_prefill_instances"]
        assert payload["optimal"]["n_decode_instances"] == summary["best_n_decode_instances"]
        assert payload["optimal"]["speedup_vs_colocated"] == summary["best_speedup"]
        assert payload["optimal"]["ttft_ms"] == summary["best_ttft_ms"]
        assert payload["optimal"]["tpot_ms"] == summary["best_tpot_ms"]
        assert payload["optimal"]["throughput_tok_s"] == summary["best_throughput_tok_s"]
        assert payload["optimal"]["bottleneck"] == summary["bottleneck"]
    splits = [(row["n_prefill_instances"], row["n_decode_instances"]) for row in payload["ratio_sweep"]]
    want = [(row["n_prefill_instances"], row["n_decode_instances"]) for row in payload["splits"]]
    assert splits == want
    for row in payload["ratio_sweep"]:
        assert isinstance(row["feasible"], bool)
        assert isinstance(row["pd_wins"], bool)
        if row["feasible"] and payload["baseline"]["throughput_tok_s"]:
            assert row["speedup_vs_colocated"] is not None
    bws = [row["kv_bw_gbps"] for row in payload["kv_sweep"]]
    assert bws == sorted(bws)
    if payload["kv_bw_floor_gbps"] is not None:
        assert payload["kv_bw_floor_gbps"] in payload["kv_bw_gbps_list"]
        assert summary["kv_bw_floor_gbps"] == payload["kv_bw_floor_gbps"]
        hit = next(row for row in payload["kv_sweep"] if row["kv_bw_gbps"] == payload["kv_bw_floor_gbps"])
        assert hit["kv_stops_dominating"] is True
    prompts = [row["prompt_len"] for row in xo["curve"]]
    assert prompts == payload["prompt_lens"] == sorted(set(prompts))
    assert payload["prompt"] in prompts
    if xo["crossover_prompt_len"] is not None:
        assert xo["crossover_prompt_len"] in prompts
        assert xo["pd_wins_any"] is True
        assert summary["crossover_prompt_len"] == xo["crossover_prompt_len"]
    else:
        assert summary["crossover_prompt_len"] is None
        assert xo["pd_wins_any"] is False
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert payload["total_chips"] >= 2
    assert "加速" in summary["summary_zh"] or "切分" in summary["summary_zh"] or "PD" in summary["summary_zh"]


def test_live_http_insight_pd():
    dense = {"chip_preset": "100T", "total_chips": 4, "kv_bw_gbps_list": [25, 100],
             "prompt_lens": [128, 512],
             "scenario": {
                 "model": "qwen3-8b",
                 "serving": {"phase": "decode", "batch": 4, "ctx": 160, "prompt": 128, "out_len": 32}}}
    moe = {"chip_preset": "100T", "total_chips": 4, "kv_bw_gbps_list": [25, 100],
           "prompt_lens": [64, 256],
           "scenario": {
               "model": "qwen3-30b-a3b",
               "serving": {"phase": "decode", "batch": 2, "ctx": 96, "prompt": 64, "out_len": 16}}}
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
        assert b'id="ins-pd-run"' in page and "运行 PD 分离 / 比例选型".encode() in page
        assert b'id="ins-pd-chips"' in page and b'id="ins-pd-kv"' in page
        assert b'id="ins-pd-prompts"' in page and b'id="ins-pd-xo"' in page
        assert "Prefill-Decode 分离与比例选型".encode() in page
        assert b'id="ins-spec-run"' in page and b'id="ins-quant-run"' in page and b'id="ins-sla-run"' in page
        assert b"/api/insight_pd" in script
        assert "insight_pd: 'Prefill-Decode 分离'".encode() in script
        assert b"runInsightPd" in script
        assert b"#ins-pd-kpis" in css and b"#ins-pd-tbl" in css
        assert b"#ins-pd-kv-tbl" in css and b"#ins-pd-xo" in css
        dense_payload = _post(base, dense)
        moe_payload = _post(base, moe)
        bad = urllib.request.Request(
            base + "/api/insight_pd", data=b'{"total_chips": 1}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("total_chips < 2 must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        bad_bw = urllib.request.Request(
            base + "/api/insight_pd", data=b'{"kv_bw_gbps_list": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_bw, timeout=30)
            raise AssertionError("non-positive KV bandwidth must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        video = urllib.request.Request(
            base + "/api/insight_pd",
            data=json.dumps({"scenario": {"model": "wan2.1-1.3b",
                                          "serving": {"phase": "prefill", "batch": 1, "prompt": 8}},
                             "total_chips": 4, "kv_bw_gbps_list": [50],
                             "prompt_lens": [8]}).encode("utf-8"),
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
    assert dense_payload["total_chips"] == 4
    assert dense_payload["prompt_lens"][:2] == [128, 512] or 128 in dense_payload["prompt_lens"]
    _check_payload(dense_payload, "qwen3-8b", False)
    assert moe_payload["prompt"] == 64
    _check_payload(moe_payload, "qwen3-30b-a3b", True)


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
