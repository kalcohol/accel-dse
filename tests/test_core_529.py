"""0.529: Vector ALU / SFU sizing panel on the Insight tab.

The panel calls POST /api/insight_vec (0.527) and renders that payload.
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
FAMILIES = ("norm", "mlp_mul", "act", "softmax", "rope", "quant_cast", "other")
FUNCS = (
    "vecFamLabel", "vecKneeText", "vecKneeCard", "vecBoundCard", "vecPhaseNote",
    "vecFamilyTable", "vecScaleLabel", "vecList", "vecScaleOf", "vecLane", "vecGops",
    "vecStep", "vecOnKnee", "vecSweepMarks", "vecSweepChart", "vecSweepTable", "runInsightVec",
)
IDS = (
    "ins-vec-run", "ins-vec-phases", "ins-vec-status", "ins-vec-kpis",
    "ins-vec-summary", "ins-vec-tbl", "ins-vec-chart", "ins-vec-sweep",
)
R_FIELDS = {"model", "phase", "breakdown", "sizing", "phases", "vec_floor_phase", "sfu_floor_phase"}
BD_FIELDS = {
    "baseline", "bound", "critical_path", "dominant_family", "families", "sfu_critical",
    "sfu_overhead_pct", "step_ms", "step_no_sfu_ms", "step_no_vec_ms", "vec_critical", "vec_overhead_pct",
}
BASE_FIELDS = {"freq_ghz", "sfu_gops", "sfu_per_cycle", "vector_gops", "vector_lanes"}
FAM_FIELDS = {"count", "cycles", "sfu_ops", "vec_ms", "vec_ops"}
SZ_FIELDS = {
    "limit_sfu_ms", "limit_vec_ms", "sfu_10pct", "sfu_5pct", "sfu_sweep",
    "vec_10pct", "vec_5pct", "vec_sweep",
}
PT_FIELDS = {"gops", "limit", "per_cycle", "scale", "step_ms"}
KNEE_FIELDS = {"gops", "limit_ms", "pct", "per_cycle", "ratio", "ratio_basis", "step_ms", "target_ms"}
PH_FIELDS = {
    "dominant_family", "sfu_10pct_gops", "sfu_10pct_ratio", "sfu_critical", "sfu_overhead_pct",
    "step_ms", "vec_10pct_gops", "vec_10pct_ratio", "vec_critical", "vec_overhead_pct",
}


def test_version_catalog_rules():
    assert __version__ == "0.574.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42


def test_insight_vec_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    for name in FUNCS:
        blob += W.functions(js)[name]
    assert W.object_dict(W.literal(js, "STAGE"))["insight_vec"] == "向量 / SFU 选型"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_vec"]
    assert [c["fn"] for c in calls] == ["runInsightVec"]
    assert calls[0]["chan"] == "insight_vec"
    assert any(tok == ("id", "phases") for tok in calls[0]["body"])
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "bd") == BD_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "fam") == FAM_FIELDS
    assert W.props(blob, "sz") == SZ_FIELDS
    assert W.props(blob, "pt") == PT_FIELDS
    assert W.props(blob, "knee") == KNEE_FIELDS
    assert W.props(blob, "ph") == PH_FIELDS | {"error"}
    for name in FAMILIES:
        assert name in W.strings(js)
    assert set(IDS) <= W.html_ids(html)
    box = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-vec-phases"]
    assert len(box) == 1 and "checked" in box[0] and box[0].get("type") == "checkbox"
    assert "运行向量 / SFU 选型" in W.html_text(html)
    assert "prefill" in W.label_text(html, "ins-vec-phases")
    assert "ins-vec-status" in W.stale_tracked(js)
    assert "/api/insight_vec" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    for path, fn in (
        ("/api/insight_dispatch", "runInsightDispatch"),
        ("/api/insight_noc", "runInsightNoc"),
        ("/api/insight_slc", "runInsightSlc"),
    ):
        assert fn in [c["fn"] for c in W.req_calls(js) if c["path"] == path]
    fn = W.functions(js)["runInsightVec"]
    assert "ins-vec-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))


def test_app_js_syntax():
    node = shutil.which("node")
    if not node:
        return
    proc = subprocess.run(
        [node, "--check", str(ROOT / "accel_dse/web/app.js")],
        capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_live_http_insight_vec():
    body = {"chip_preset": "100T", "phases": True, "scenario": {
        "model": "qwen3-0.6b",
        "serving": {"phase": "prefill", "batch": 1, "ctx": 128, "prompt": 128},
        "chip": {"vector_lanes": 32, "sfu_per_cycle": 4.0}}}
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
        assert b'id="ins-vec-run"' in page and "运行向量 / SFU 选型".encode() in page
        assert b'id="ins-vec-phases"' in page and b"checked" in page
        assert b"/api/insight_vec" in script and "insight_vec: '向量 / SFU 选型'".encode() in script
        assert b"runInsightVec" in script
        assert b"#ins-vec-kpis" in css
        req = urllib.request.Request(
            base + "/api/insight_vec", data=json.dumps(body).encode("utf-8"),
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
    assert payload["model"] == "qwen3-0.6b" and payload["phase"] == "prefill"
    assert payload["vec_floor_phase"] in ("prefill", "decode")
    assert payload["sfu_floor_phase"] in ("prefill", "decode")
    bd = payload["breakdown"]
    for key in BD_FIELDS:
        assert key in bd
    assert bd["bound"] and bd["dominant_family"] in FAMILIES
    assert bd["step_ms"] > 0
    for key in BASE_FIELDS:
        assert key in bd["baseline"]
    assert set(bd["families"]) == set(FAMILIES)
    for name in FAMILIES:
        row = bd["families"][name]
        for key in FAM_FIELDS:
            assert key in row
        assert row["count"] >= 0
    assert bd["families"]["mlp_mul"]["count"] > 0
    sz = payload["sizing"]
    for key in SZ_FIELDS:
        assert key in sz
    assert [row["scale"] for row in sz["vec_sweep"][:7]] == [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
    assert sz["vec_sweep"][-1]["limit"] is True and sz["sfu_sweep"][-1]["limit"] is True
    for row in sz["vec_sweep"] + sz["sfu_sweep"]:
        for key in PT_FIELDS:
            assert key in row
        assert row["step_ms"] > 0
    one = next(row for row in sz["vec_sweep"] if row["scale"] == 1.0)
    assert abs(one["step_ms"] - bd["step_ms"]) <= 1e-6 * bd["step_ms"]
    for key in ("vec_5pct", "vec_10pct", "sfu_5pct", "sfu_10pct"):
        knee = sz[key]
        assert isinstance(knee, dict), key
        for field in KNEE_FIELDS:
            assert field in knee
        assert knee["per_cycle"] > 0 and knee["gops"] > 0 and knee["ratio"] > 0
    for phase in ("prefill", "decode"):
        row = payload["phases"][phase]
        assert "error" not in row
        for key in PH_FIELDS:
            assert key in row
    assert "hash" in payload


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
