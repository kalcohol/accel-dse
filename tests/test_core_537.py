"""0.537: TP/PP/EP and interconnect panel on the Insight tab.

The panel calls POST /api/insight_parallel (0.535) and renders that payload.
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
    "parIntText", "parList", "parJoin", "parScaleText", "parBound", "parSameTopo",
    "parRowClass", "parMarks", "parSvg", "parCross", "parTopoTable", "parTopoChart",
    "parScaleTable", "parScaleChart", "parBwTable", "parBwChart", "parCardsOr8",
    "parReadInt", "syncParChips", "runInsightParallel",
)
IDS = (
    "ins-par-chips", "ins-par-max", "ins-par-run", "ins-par-status", "ins-par-kpis",
    "ins-par-summary", "ins-par-chart", "ins-par-tbl", "ins-par-scale-chart",
    "ins-par-scale", "ins-par-bw-chart", "ins-par-bw",
)
R_FIELDS = {
    "model_id", "n_chips", "max_chips", "moe", "n_layers", "chip", "link_GBps", "link_field",
    "requested_phase", "batch", "ctx", "prompt", "chip_counts", "bw_scales", "summary",
    "topologies", "best_tpot", "best_throughput", "best_ttft", "pareto_front",
    "chip_sweep", "bw_sweep", "evals",
}
SUM_FIELDS = {
    "headline", "recommendation", "min_chips_no_oom", "best_topology_at_n",
    "is_comm_bound", "bw_topology",
}
TOPO_FIELDS = {"tp", "pp", "ep"}
ROW_FIELDS = {
    "tp", "pp", "ep", "dp", "etp", "n_chips", "layout", "feasible", "oom", "error", "reason",
    "ttft_ms", "tpot_ms", "throughput_tok_s", "tok_s_per_chip", "hbm_used_GB", "hbm_headroom_GB",
    "comm_share", "comm_share_prefill", "bottleneck", "bottleneck_prefill", "scaling_efficiency",
}
TPOT_FIELDS = {"tp", "pp", "ep", "layout", "tpot_ms", "throughput_tok_s", "bottleneck"}
THR_FIELDS = {"tp", "pp", "ep", "layout", "tpot_ms", "throughput_tok_s", "tok_s_per_chip", "bottleneck"}
TTFT_FIELDS = {"tp", "pp", "ep", "layout", "ttft_ms"}
SW_FIELDS = {
    "n_chips", "n_topologies", "n_feasible", "oom_only", "best_tpot", "best_throughput",
    "tok_s_per_chip", "scaling_efficiency", "comm_share", "comm_share_prefill", "bottleneck",
}
SW_TPOT_FIELDS = {"tp", "pp", "ep", "tpot_ms"}
SW_THR_FIELDS = {"tp", "pp", "ep", "throughput_tok_s", "bottleneck"}
BW_FIELDS = {
    "scale", "link_GBps", "link_field", "tp", "pp", "ep", "dp", "etp", "n_chips", "layout",
    "feasible", "oom", "error", "reason", "ttft_ms", "tpot_ms", "throughput_tok_s",
    "tok_s_per_chip", "hbm_used_GB", "hbm_headroom_GB", "comm_share", "comm_share_prefill",
    "bottleneck", "comm_bound", "speedup_vs_1x",
}


def test_version_catalog_rules():
    assert __version__ == "0.538.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 28
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_parallel_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_parallel"] == "多芯片并行"
    assert keys[keys.index("insight_kv") + 1] == "insight_parallel"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_parallel"]
    assert [c["fn"] for c in calls] == ["runInsightParallel"]
    assert calls[0]["chan"] == "insight_parallel"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "n_chips") in calls[0]["body"]
    assert ("id", "max_chips") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "pin") == TOPO_FIELDS
    assert W.props(blob, "bwTop") == TOPO_FIELDS
    assert W.props(blob, "tpot") == TPOT_FIELDS
    assert W.props(blob, "thr") == THR_FIELDS
    assert W.props(blob, "ttft") == TTFT_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "sw") == SW_FIELDS
    assert W.props(blob, "swTpot") == SW_TPOT_FIELDS
    assert W.props(blob, "swThr") == SW_THR_FIELDS
    assert W.props(blob, "bw") == BW_FIELDS
    assert "Pareto" in W.strings(js)
    assert "最优 TPOT" in W.strings(js)
    assert "最优吞吐" in W.strings(js)
    assert "没有可行拓扑" in W.strings(js)
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-kv-sweep") < ids.index("ins-par-chips") < ids.index("ins-par-bw")
    chips = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-par-chips"]
    cap = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-par-max"]
    assert len(chips) == 1 and chips[0].get("type") == "number"
    assert chips[0].get("min") == "1" and chips[0].get("max") == "64" and chips[0].get("value") == "8"
    assert len(cap) == 1 and cap[0].get("type") == "number"
    assert cap[0].get("min") == "1" and cap[0].get("max") == "64" and cap[0].get("value") == "16"
    assert "运行并行 / 互联选型" in W.html_text(html)
    assert "多芯片并行 (TP/PP/EP) 扩展选型" in W.html_text(html)
    assert "该芯片数的拓扑对比" in W.html_text(html)
    assert "芯片数扩展" in W.html_text(html)
    assert "片间带宽敏感度" in W.html_text(html)
    assert "场景卡数" in W.label_text(html, "ins-par-chips")
    assert "16" in W.label_text(html, "ins-par-max")
    assert "ins-par-status" in W.stale_tracked(js)
    assert "/api/insight_parallel" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
        ("/api/insight_kv", "runInsightKv"),
        ("/api/insight_vec", "runInsightVec"),
        ("/api/insight_dispatch", "runInsightDispatch"),
        ("/api/insight_noc", "runInsightNoc"),
    ):
        assert fn in [c["fn"] for c in W.req_calls(js) if c["path"] == path]
    for control in ("ins-kv-run", "ins-vec-run", "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightParallel"]
    assert "ins-par-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-par-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))


def test_app_js_syntax():
    node = shutil.which("node")
    if not node:
        return
    proc = subprocess.run(
        [node, "--check", str(ROOT / "accel_dse/web/app.js")],
        capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def _post(base, body):
    req = urllib.request.Request(
        base + "/api/insight_parallel", data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            assert resp.status == 200
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
    return json.loads(raw.decode("utf-8"))


def _has(obj, fields):
    for key in fields:
        assert key in obj, key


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
    assert summary["min_chips_no_oom"] is None or isinstance(summary["min_chips_no_oom"], int)
    assert isinstance(summary["is_comm_bound"], bool)
    assert set(summary["bw_topology"]) == TOPO_FIELDS
    if summary["best_topology_at_n"] is not None:
        _has(summary["best_topology_at_n"], TOPO_FIELDS)
    _check_rows(payload["topologies"], ROW_FIELDS)
    _check_rows(payload["chip_sweep"], SW_FIELDS)
    _check_rows(payload["bw_sweep"], BW_FIELDS)
    for row in payload["topologies"]:
        assert row["tp"] * row["pp"] * row["ep"] == row["n_chips"] == payload["n_chips"]
        if moe:
            assert row["dp"] == row["ep"] and row["etp"] == row["tp"]
        else:
            assert row["ep"] == 1 and row["dp"] == 1 and row["etp"] == 1
    if moe:
        assert any(row["ep"] > 1 for row in payload["topologies"])
        assert any(row["ep"] == 1 for row in payload["topologies"])
    for name, fields in (
        ("best_tpot", TPOT_FIELDS),
        ("best_throughput", THR_FIELDS),
        ("best_ttft", TTFT_FIELDS),
    ):
        best = payload[name]
        if best is None:
            continue
        assert set(best) == ROW_FIELDS
        _has(best, fields)
    front = payload["pareto_front"]
    triples = {(row["tp"], row["pp"], row["ep"]) for row in payload["topologies"]}
    for point in front:
        assert set(point) == ROW_FIELDS
        assert point["feasible"] is True
        assert (point["tp"], point["pp"], point["ep"]) in triples
    for sw in payload["chip_sweep"]:
        assert isinstance(sw["oom_only"], bool)
        if sw["best_tpot"] is not None:
            assert set(sw["best_tpot"]) == ROW_FIELDS
            _has(sw["best_tpot"], SW_TPOT_FIELDS)
        if sw["best_throughput"] is not None:
            assert set(sw["best_throughput"]) == ROW_FIELDS
            _has(sw["best_throughput"], SW_THR_FIELDS)
    one = next(point for point in payload["bw_sweep"] if point["scale"] == 1 or point["scale"] == 1.0)
    if one["throughput_tok_s"] is not None:
        assert abs(one["speedup_vs_1x"] - 1.0) <= 1e-12
    for point in payload["bw_sweep"]:
        assert isinstance(point["comm_bound"], bool)
        assert point["comm_bound"] is (point["bottleneck"] == "LINK")
        assert point["link_GBps"] == payload["link_GBps"] * point["scale"]
    assert isinstance(payload["hash"], str) and payload["hash"]


def test_live_http_insight_parallel():
    dense = {"chip_preset": "100T", "n_chips": 4, "max_chips": 4, "scenario": {
        "model": "qwen3-0.6b",
        "serving": {"phase": "prefill", "batch": 1, "ctx": 128, "prompt": 128}}}
    moe = {"chip_preset": "100T", "n_chips": 4, "max_chips": 4,
           "chip_counts": [1, 4], "bw_scales": [0.5, 1, 2], "scenario": {
               "model": "ling-3.0-tiny",
               "serving": {"phase": "decode", "batch": 1, "ctx": 128, "prompt": 128}}}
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
        assert b'id="ins-par-run"' in page and "运行并行 / 互联选型".encode() in page
        assert b'id="ins-par-chips"' in page and b'id="ins-par-max"' in page
        assert "多芯片并行 (TP/PP/EP) 扩展选型".encode() in page
        assert b'id="ins-kv-run"' in page and b'id="ins-vec-run"' in page
        assert b"/api/insight_parallel" in script
        assert "insight_parallel: '多芯片并行'".encode() in script
        assert b"runInsightParallel" in script
        assert b"#ins-par-kpis" in css and b"#ins-par-tbl" in css
        assert b"#ins-par-scale" in css and b"#ins-par-bw" in css
        dense_payload = _post(base, dense)
        moe_payload = _post(base, moe)
    finally:
        srv.shutdown()
        srv.server_close()
    assert dense_payload["n_chips"] == 4 and dense_payload["max_chips"] == 4
    assert dense_payload["chip_counts"] == [1, 2, 4]
    assert [point["scale"] for point in dense_payload["bw_sweep"]] == [0.25, 0.5, 1.0, 2.0, 4.0]
    assert dense_payload["best_throughput"] is not None
    assert dense_payload["pareto_front"]
    _check_payload(dense_payload, "qwen3-0.6b", False)
    assert moe_payload["n_chips"] == 4 and moe_payload["chip_counts"] == [1, 4]
    assert [point["scale"] for point in moe_payload["bw_sweep"]] == [0.5, 1.0, 2.0]
    _check_payload(moe_payload, "ling-3.0-tiny", True)


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
