"""0.533: KV-cache and context panel on the Insight tab.

The panel calls POST /api/insight_kv (0.531) and renders that payload.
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
from accel_dse.core.kv_insight import DEFAULT_CTX_POINTS, KV_DTYPES
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
FUNCS = (
    "kvCrossText", "kvFitsText", "kvLimitLabel", "kvStateNote", "kvList",
    "kvDtypeTable", "kvPointClass", "kvPointMarks", "kvCtxTable", "kvCtxChart", "runInsightKv",
)
IDS = (
    "ins-kv-run", "ins-kv-status", "ins-kv-kpis", "ins-kv-summary",
    "ins-kv-tbl", "ins-kv-chart", "ins-kv-sweep",
)
R_FIELDS = {
    "model", "phase", "requested_phase", "batch", "ctx", "kv_dtype", "model_max_ctx",
    "memory", "decode", "max_ctx_at_batch", "max_ctx_bounded_by",
    "max_batch_at_ctx", "max_batch_bounded_by", "kv_crossover_ctx",
    "ctx_sweep", "kv_dtype_sweep", "evals",
}
MEM_FIELDS = {
    "weights_gb", "kv_gb", "state_gb", "act_gb", "reserve_gb", "total_gb",
    "mem_cap_gb", "headroom_gb", "fits", "kv_share_of_mem_pct",
    "kv_bytes_per_tok", "state_bytes_per_seq",
}
DEC_FIELDS = {
    "step_ms", "tok_per_s", "bound", "kv_traffic_gb", "weight_traffic_gb",
    "state_traffic_gb", "kv_share_of_traffic_pct",
}
ROW_FIELDS = {
    "kv_dtype", "kv_gb", "fits", "step_ms", "tok_per_s", "speedup_vs_baseline",
    "max_ctx_at_batch", "max_batch_at_ctx", "kv_crossover_ctx",
}
PT_FIELDS = {
    "ctx", "fits", "exceeds_model_max_ctx", "kv_gb", "total_gb",
    "step_ms", "tok_per_s", "bound", "kv_share_of_traffic_pct",
}


def test_version_catalog_rules():
    assert __version__ == "0.566.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8


def test_insight_kv_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_kv"] == "KV-Cache 与上下文"
    assert keys[keys.index("insight_vec") + 1] == "insight_kv"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_kv"]
    assert [c["fn"] for c in calls] == ["runInsightKv"]
    assert calls[0]["chan"] == "insight_kv"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "mem") == MEM_FIELDS
    assert W.props(blob, "dec") == DEC_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "pt") == PT_FIELDS
    for name in KV_DTYPES:
        assert name in W.strings(js)
    assert "未在 max_ctx 内交叉" in W.strings(js)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-vec-sweep") < ids.index("ins-kv-run")
    assert "运行 KV / 上下文选型" in W.html_text(html)
    assert "KV-Cache 与上下文扩展选型" in W.html_text(html)
    assert "ins-kv-status" in W.stale_tracked(js)
    assert "/api/insight_kv" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    for path, fn in (
        ("/api/insight_vec", "runInsightVec"),
        ("/api/insight_dispatch", "runInsightDispatch"),
        ("/api/insight_noc", "runInsightNoc"),
        ("/api/insight_slc", "runInsightSlc"),
    ):
        assert fn in [c["fn"] for c in W.req_calls(js) if c["path"] == path]
    for control in ("ins-vec-run", "ins-dp-run", "ins-noc-run", "ins-slc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightKv"]
    assert "ins-kv-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))


def test_app_js_syntax():
    node = shutil.which("node")
    if not node:
        return
    proc = subprocess.run(
        [node, "--check", str(ROOT / "accel_dse/web/app.js")],
        capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_live_http_insight_kv():
    body = {"chip_preset": "100T", "scenario": {
        "model": "qwen3-0.6b",
        "serving": {"phase": "prefill", "batch": 1, "ctx": 512, "prompt": 128}}}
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
        assert b'id="ins-kv-run"' in page and "运行 KV / 上下文选型".encode() in page
        assert b'id="ins-vec-run"' in page and "运行向量 / SFU 选型".encode() in page
        assert b"/api/insight_kv" in script and "insight_kv: 'KV-Cache 与上下文'".encode() in script
        assert b"runInsightKv" in script and "未在 max_ctx 内交叉".encode() in script
        assert b"#ins-kv-kpis" in css and b"#ins-kv-tbl" in css and b"#ins-kv-sweep" in css
        req = urllib.request.Request(
            base + "/api/insight_kv", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        payload = json.loads(raw.decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()
    assert payload["model"] == "qwen3-0.6b" and payload["phase"] == "decode"
    assert payload["requested_phase"] == "prefill" and payload["ctx"] == 512
    for key in R_FIELDS:
        assert key in payload
    mem = payload["memory"]
    for key in MEM_FIELDS:
        assert key in mem
    assert mem["kv_bytes_per_tok"] > 0 and mem["state_bytes_per_seq"] == 0.0
    assert mem["fits"] is True and mem["headroom_gb"] == mem["mem_cap_gb"] - mem["total_gb"]
    dec = payload["decode"]
    for key in DEC_FIELDS:
        assert key in dec
    assert dec["step_ms"] > 0 and dec["tok_per_s"] > 0
    rows = payload["kv_dtype_sweep"]
    assert [row["kv_dtype"] for row in rows] == list(KV_DTYPES)
    base = None
    for row in rows:
        for key in ROW_FIELDS:
            assert key in row
        if row["kv_dtype"] == payload["kv_dtype"]:
            base = row
    assert base is not None
    assert base["max_ctx_at_batch"] == payload["max_ctx_at_batch"]
    assert base["max_batch_at_ctx"] == payload["max_batch_at_ctx"]
    assert base["kv_crossover_ctx"] == payload["kv_crossover_ctx"]
    assert abs(base["speedup_vs_baseline"] - 1.0) <= 1e-12
    assert payload["kv_crossover_ctx"] is not None
    points = payload["ctx_sweep"]
    assert [pt["ctx"] for pt in points] == list(DEFAULT_CTX_POINTS)
    saw_over = False
    for pt in points:
        for key in PT_FIELDS:
            assert key in pt
        assert isinstance(pt["fits"], bool)
        over = bool(payload["model_max_ctx"]) and pt["ctx"] > payload["model_max_ctx"]
        assert pt["exceeds_model_max_ctx"] is over
        saw_over = saw_over or over
    assert saw_over
    assert "hash" in payload


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
