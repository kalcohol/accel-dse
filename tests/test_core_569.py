"""0.569: MoE expert parallelism and All-to-All communication panel on the Insight tab.

The panel calls POST /api/insight_moe (0.567) and renders that payload.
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
    "meIntText", "meList", "meJoin", "mePct", "mePair", "meKind", "meWall",
    "meSvg", "meCross", "meErrText", "meReadInts", "meReadFloats", "meReadOptInt",
    "meReadGrid", "syncMoeInputs",
    "mePointMarks", "meSweepClass", "meSweepMarks", "meSweepTable", "meSweepChart",
    "meBatchClass", "meBatchMarks", "meBatchTable", "meBatchChart",
    "meBwClass", "meBwMarks", "meBwTable",
    "meImbClass", "meImbMarks", "meImbTable",
    "meHbmClass", "meHbmMarks", "meHbmTable", "meRecs",
    "runInsightMoe",
)
IDS = (
    "ins-moe-chips", "ins-moe-max", "ins-moe-grid", "ins-moe-batches", "ins-moe-bw",
    "ins-moe-skews", "ins-moe-run", "ins-moe-status", "ins-moe-kpis", "ins-moe-summary",
    "ins-moe-recs", "ins-moe-chart", "ins-moe-tbl", "ins-moe-batch-chart",
    "ins-moe-batch-tbl", "ins-moe-bw-tbl", "ins-moe-imb-tbl", "ins-moe-hbm-tbl",
)
R_FIELDS = {
    "model_id", "chip", "n_chips", "max_chips", "mapping", "moe", "n_experts", "top_k",
    "n_layers", "batch", "ctx", "prompt", "prompt_len", "output_len", "gen_len", "out_len",
    "link_GBps", "link_field", "layout", "tp_ep_grid", "batches", "bw_scales", "skews",
    "baseline", "ep_tp_sweep", "batch_sweep", "bw_sensitivity", "imbalance_sensitivity",
    "ep_hbm_sweep", "best_throughput", "best_tpot", "best_ttft", "pure_tp",
    "ep_vs_tp_crossover", "min_hbm_fitting_ep", "optimal_tp_ep_throughput",
    "optimal_tp_ep_ttft", "summary", "summary_zh", "recommendations", "evals", "basis",
    "chips",
}
SUM_FIELDS = {
    "headline", "recommendation", "summary_zh", "first_wall", "best_throughput",
    "best_ttft", "ep_vs_tp_crossover", "min_hbm_fitting_ep", "recommendations",
}
PT_FIELDS = {
    "tp", "ep", "dp", "etp", "pp", "n_chips", "layout", "batch", "prompt_len", "out_len",
    "link_GBps", "moe_skew", "feasible", "fits_hbm", "oom", "error", "ttft_ms", "tpot_ms",
    "decode_tok_s", "tok_s", "tok_s_per_chip", "prefill_tok_s", "a2a_ms", "tp_comm_ms",
    "other_comm_ms", "comm_ms", "a2a_share_pct", "tp_comm_share_pct", "comm_share_pct",
    "a2a_bytes", "tp_comm_bytes", "prefill_a2a_ms", "prefill_tp_comm_ms", "prefill_comm_ms",
    "prefill_a2a_share_pct", "prefill_tp_comm_share_pct", "weight_gib", "expert_weight_gib",
    "hot_weight_gib", "kv_gib", "hbm_need_gib", "hbm_cap_gib", "hbm_util_pct",
    "weight_hbm_util_pct", "kv_hbm_util_pct", "weight_bytes", "expert_weight_bytes",
    "kv_bytes", "tokens_per_expert", "local_tokens_per_expert", "pairs_local",
    "hit_experts", "n_local_experts", "m_e", "arithmetic_intensity", "decode_bound",
    "prefill_bound", "decode_bound_kind", "prefill_bound_kind", "comm_bound",
    "compute_bound", "memory_bound", "warnings",
}
BASE_FIELDS = {
    "tp", "ep", "decode_bound_kind", "feasible", "fits_hbm", "oom", "hbm_util_pct",
    "hbm_need_gib", "hbm_cap_gib", "expert_weight_gib", "moe_skew",
}
ROW_FIELDS = {
    "tp", "ep", "ttft_ms", "tpot_ms", "decode_tok_s", "tok_s_per_chip", "a2a_ms",
    "tp_comm_ms", "a2a_share_pct", "tp_comm_share_pct", "hbm_util_pct", "fits_hbm",
    "decode_bound_kind", "feasible", "oom",
}
BAT_FIELDS = {
    "batch", "tokens_per_expert", "local_tokens_per_expert", "arithmetic_intensity",
    "tpot_ms", "decode_tok_s", "a2a_share_pct", "feasible", "oom", "fits_hbm",
}
BW_JS_FIELDS = {
    "scale", "link_GBps", "tpot_ms", "decode_tok_s", "a2a_ms", "a2a_share_pct",
    "decode_bound_kind", "feasible", "oom", "fits_hbm", "link_field",
}
IMB_JS_FIELDS = {
    "skew", "local_tokens_per_expert", "tpot_ms", "decode_tok_s", "a2a_ms",
    "a2a_share_pct", "feasible", "oom", "fits_hbm", "source",
}
HB_JS_FIELDS = {
    "ep", "expert_weight_gib", "weight_gib", "hbm_util_pct", "fits_hbm", "decode_tok_s",
    "feasible", "oom",
}
LAY_FIELDS = {"tp", "pp", "ep", "dp", "etp"}
XO_FIELDS = {
    "tp", "ep", "speedup_vs_pure_tp", "pure_tp_tok_s", "best_ep_tok_s",
    "pure_tp_tpot_ms", "best_ep_tpot_ms",
}
REC_KEYS = {"kind", "text", "wall", "tp", "ep", "speedup"}
PAIR_FIELDS = {"tp", "ep"}
OPT_FIELDS = {"tp", "ep"}
BW_FIELDS = PT_FIELDS | {"scale", "link_field"}
IMB_FIELDS = PT_FIELDS | {"skew", "source"}
SUM_OPT_FIELDS = {"tp", "ep", "decode_tok_s", "tpot_ms", "ttft_ms"}
SUM_TTFT_FIELDS = {"tp", "ep", "ttft_ms", "decode_tok_s"}


def test_version_catalog_rules():
    assert __version__ == "0.571.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_moe_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_moe"] == "MoE 专家并行与 All-to-All 通信选型"
    assert keys[keys.index("insight_context") + 1] == "insight_moe"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_moe"]
    assert [c["fn"] for c in calls] == ["runInsightMoe"]
    assert calls[0]["chan"] == "insight_moe"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "n_chips") in calls[0]["body"]
    assert ("id", "max_chips") in calls[0]["body"]
    assert ("id", "tp_ep_grid") in calls[0]["body"]
    assert ("id", "batches") in calls[0]["body"]
    assert ("id", "bw_scales") in calls[0]["body"]
    assert ("id", "skews") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "pt") == PT_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "bat") == BAT_FIELDS
    assert W.props(blob, "bw") == BW_JS_FIELDS
    assert W.props(blob, "imb") == IMB_JS_FIELDS
    assert W.props(blob, "hb") == HB_JS_FIELDS
    assert W.props(blob, "lay") == LAY_FIELDS
    assert W.props(blob, "xo") == XO_FIELDS
    assert W.props(blob, "rec") == REC_KEYS
    assert W.props(blob, "pair") == PAIR_FIELDS
    assert "fits_hbm" in W.strings(js)
    assert "场景基线" in W.strings(js)
    assert "decode 最优" in W.strings(js)
    assert "TTFT 最优" in W.strings(js)
    assert "纯 TP" in W.strings(js)
    assert "最小可放下 EP" in W.strings(js)
    assert "Decode 最优 (tp, ep)" in W.strings(js)
    assert "TTFT 最优 (tp, ep)" in W.strings(js)
    assert "相对纯 TP 加速" in W.strings(js)
    assert "comm" in W.strings(js)
    assert "compute" in W.strings(js)
    assert "memory" in W.strings(js)
    assert W.any_string_contains(js, "自回归 LLM")
    assert W.any_string_contains(js, "稠密模型")
    assert W.any_string_contains(js, "OOM")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-ctx-cmp") < ids.index("ins-moe-chips") < ids.index("ins-moe-hbm-tbl")
    chips = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-moe-chips"]
    mx = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-moe-max"]
    grid = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-moe-grid"]
    batches = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-moe-batches"]
    bw = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-moe-bw"]
    skews = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-moe-skews"]
    assert len(chips) == 1 and chips[0].get("type") == "number"
    assert chips[0].get("value") == "8"
    assert len(mx) == 1 and mx[0].get("type") == "number"
    assert (mx[0].get("value") or "") == ""
    assert mx[0].get("placeholder") == "16"
    assert len(grid) == 1 and grid[0].get("type") == "text"
    assert (grid[0].get("value") or "") == ""
    assert len(batches) == 1 and batches[0].get("type") == "text"
    assert batches[0].get("value") == "1, 4, 16, 32, 64, 128, 256"
    assert len(bw) == 1 and bw[0].get("type") == "text"
    assert bw[0].get("value") == "0.25, 0.5, 1, 2, 4"
    assert len(skews) == 1 and skews[0].get("type") == "text"
    assert skews[0].get("value") == "1, 1.25, 1.5, 2, 4"
    assert "运行 MoE / All-to-All 选型" in W.html_text(html)
    assert "MoE 专家并行与 All-to-All 通信选型" in W.html_text(html)
    assert "MoE Expert Parallelism & All-to-All Communication" in " ".join(W.html_strings(html))
    assert "(tp, ep) 分解扫描" in W.html_text(html)
    assert "Batch 与每专家 token" in W.html_text(html)
    assert "链路带宽敏感度" in W.html_text(html)
    assert "moe_skew 负载不均衡" in W.html_text(html)
    assert "EP 与每卡专家权重" in W.html_text(html)
    assert "256" in W.label_text(html, "ins-moe-batches")
    assert "0.25" in W.label_text(html, "ins-moe-bw")
    assert "1.25" in W.label_text(html, "ins-moe-skews")
    assert "ins-moe-status" in W.stale_tracked(js)
    assert "/api/insight_moe" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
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
    for control in ("ins-ctx-run", "ins-pt-run", "ins-sram-run", "ins-pd-run", "ins-spec-run",
                    "ins-quant-run", "ins-sla-run", "ins-par-run", "ins-kv-run", "ins-vec-run",
                    "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightMoe"]
    assert "ins-moe-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-moe-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "meErrText" in W.idents(fn)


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
        base + "/api/insight_moe", data=json.dumps(body).encode("utf-8"),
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


def _check_payload(payload, model, grid):
    assert payload["model_id"] == model
    assert payload["moe"] is True
    assert set(payload) == R_FIELDS | {"hash"}
    summary = payload["summary"]
    assert set(summary) == SUM_FIELDS
    assert isinstance(summary["headline"], str) and summary["headline"]
    assert isinstance(summary["recommendation"], str) and summary["recommendation"]
    assert isinstance(summary["summary_zh"], str) and summary["summary_zh"]
    assert payload["summary_zh"] == summary["summary_zh"]
    assert set(payload["baseline"]) == PT_FIELDS
    assert set(payload["layout"]) == LAY_FIELDS
    assert set(payload["ep_vs_tp_crossover"]) == XO_FIELDS
    _check_rows(payload["ep_tp_sweep"], PT_FIELDS)
    _check_rows(payload["batch_sweep"], PT_FIELDS)
    _check_rows(payload["bw_sensitivity"], BW_FIELDS)
    _check_rows(payload["imbalance_sensitivity"], IMB_FIELDS)
    _check_rows(payload["ep_hbm_sweep"], PT_FIELDS)
    recs = payload["recommendations"]
    assert recs
    for rec in recs:
        assert "kind" in rec and "text" in rec
        assert set(rec) <= REC_KEYS
        assert rec["text"]
    pairs = [(p["tp"], p["ep"]) for p in payload["tp_ep_grid"]]
    assert pairs == [(row["tp"], row["ep"]) for row in payload["ep_tp_sweep"]]
    if grid is not None:
        assert pairs == list(grid)
    for pair in payload["tp_ep_grid"]:
        assert set(pair) == PAIR_FIELDS
        assert pair["tp"] * pair["ep"] == payload["n_chips"]
    if payload["optimal_tp_ep_throughput"] is not None:
        assert set(payload["optimal_tp_ep_throughput"]) == OPT_FIELDS
    if payload["optimal_tp_ep_ttft"] is not None:
        assert set(payload["optimal_tp_ep_ttft"]) == OPT_FIELDS
    if payload["best_throughput"] is not None:
        assert set(payload["best_throughput"]) == PT_FIELDS
    if payload["best_ttft"] is not None:
        assert set(payload["best_ttft"]) == PT_FIELDS
    if payload["best_tpot"] is not None:
        assert set(payload["best_tpot"]) == PT_FIELDS
    if payload["pure_tp"] is not None:
        assert set(payload["pure_tp"]) == PT_FIELDS
        assert payload["pure_tp"]["ep"] == 1
    if summary["best_throughput"] is not None:
        assert set(summary["best_throughput"]) == SUM_OPT_FIELDS
    if summary["best_ttft"] is not None:
        assert set(summary["best_ttft"]) == SUM_TTFT_FIELDS
    assert set(summary["ep_vs_tp_crossover"]) == XO_FIELDS
    assert payload["min_hbm_fitting_ep"] == summary["min_hbm_fitting_ep"]
    for row in payload["ep_tp_sweep"]:
        assert isinstance(row["feasible"], bool)
        assert isinstance(row["fits_hbm"], bool)
        assert row["decode_bound_kind"] in ("comm", "compute", "memory", None) or isinstance(
            row["decode_bound_kind"], str)
        if row["oom"]:
            assert row["fits_hbm"] is False
        if row["ep"] == 1:
            assert row["a2a_ms"] == 0.0
    tok = [row["tokens_per_expert"] for row in payload["batch_sweep"]]
    assert all(tok[i] < tok[i + 1] for i in range(len(tok) - 1)), tok
    expert = [row["expert_weight_gib"] for row in payload["ep_hbm_sweep"]]
    assert all(expert[i] > expert[i + 1] for i in range(len(expert) - 1)), expert
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert "EP" in summary["summary_zh"] or "专家" in summary["summary_zh"]
    assert summary["recommendations"] == payload["recommendations"]
    assert payload["n_experts"] >= 1 and payload["top_k"] >= 1
    assert payload["chips"]


def test_live_http_insight_moe():
    moe = {"chip_preset": "100T", "n_chips": 8, "batches": [1, 4, 16],
           "bw_scales": [0.5, 1.0, 2.0], "skews": [1.0, 2.0],
           "scenario": {
               "model": "qwen3-30b-a3b",
               "serving": {"phase": "decode", "batch": 8, "ctx": 128, "prompt": 128, "out_len": 32}}}
    grid = {"chip_preset": "100T", "n_chips": 8, "tp_ep_grid": [[8, 1], [4, 2]],
            "batches": [8], "bw_scales": [1.0], "skews": [1.0],
            "scenario": {
                "model": "qwen3-30b-a3b",
                "serving": {"phase": "decode", "batch": 8, "ctx": 128, "prompt": 128, "out_len": 32}}}
    deepseek = {"chip_preset": "100T", "n_chips": 8, "batches": [1, 4],
                "bw_scales": [1.0, 2.0], "skews": [1.0, 2.0],
                "scenario": {
                    "model": "deepseek-v3",
                    "serving": {"phase": "decode", "batch": 4, "ctx": 128, "prompt": 128, "out_len": 16}}}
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
        assert b'id="ins-moe-run"' in page and "运行 MoE / All-to-All 选型".encode() in page
        assert b'id="ins-moe-chips"' in page and b'id="ins-moe-grid"' in page
        assert b'id="ins-moe-batches"' in page and b'id="ins-moe-bw"' in page
        assert b'id="ins-moe-skews"' in page and b'id="ins-moe-hbm-tbl"' in page
        assert "MoE 专家并行与 All-to-All 通信选型".encode() in page
        assert b'id="ins-ctx-run"' in page and b'id="ins-pt-run"' in page and b'id="ins-sram-run"' in page
        assert b"/api/insight_moe" in script
        assert "insight_moe: 'MoE 专家并行与 All-to-All 通信选型'".encode() in script
        assert b"runInsightMoe" in script
        assert b"#ins-moe-kpis" in css and b"#ins-moe-tbl" in css
        assert b"#ins-moe-batch-tbl" in css and b"#ins-moe-chart" in css
        assert b"#ins-moe-bw-tbl" in css and b"#ins-moe-imb-tbl" in css
        assert b"#ins-moe-hbm-tbl" in css
        moe_payload = _post(base, moe)
        grid_payload = _post(base, grid)
        ds_payload = _post(base, deepseek)
        bad = urllib.request.Request(
            base + "/api/insight_moe", data=b'{"batches": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("non-positive batch must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        bad_chips = urllib.request.Request(
            base + "/api/insight_moe", data=b'{"n_chips": 0}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_chips, timeout=30)
            raise AssertionError("non-positive chip budget must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        bad_grid = urllib.request.Request(
            base + "/api/insight_moe", data=b'{"n_chips": 8, "tp_ep_grid": [[8, 2]]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_grid, timeout=30)
            raise AssertionError("invalid (tp, ep) grid must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        dense = urllib.request.Request(
            base + "/api/insight_moe",
            data=b'{"scenario": {"model": "qwen3-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(dense, timeout=30)
            raise AssertionError("a dense model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            err = json.loads(exc.read().decode("utf-8"))
            assert "MoE" in err.get("error", "")
        unknown = urllib.request.Request(
            base + "/api/insight_moe",
            data=b'{"scenario": {"model": "not-a-model"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(unknown, timeout=30)
            raise AssertionError("an unknown model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        video = urllib.request.Request(
            base + "/api/insight_moe",
            data=json.dumps({"scenario": {"model": "wan2.1-1.3b",
                                          "serving": {"phase": "prefill", "batch": 1, "prompt": 8}},
                             "n_chips": 8, "batches": [8], "bw_scales": [1.0],
                             "skews": [1.0]}).encode("utf-8"),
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
    assert moe_payload["n_chips"] == 8
    _check_payload(moe_payload, "qwen3-30b-a3b", None)
    _check_payload(grid_payload, "qwen3-30b-a3b", [(8, 1), (4, 2)])
    _check_payload(ds_payload, "deepseek-v3", None)


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

