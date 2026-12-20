"""0.584: prefix caching, KV-cache hit-rate and multi-turn session reuse panel on the Insight tab.

The panel calls POST /api/insight_prefix (0.583) and renders that payload.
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
from accel_dse.core.prefix_insight import (DEFAULT_DECODE_LEN, DEFAULT_HIT_RATES,
                                          DEFAULT_HOST_BW_GB_S, DEFAULT_HOST_DRAM_GB,
                                          DEFAULT_MODEL, DEFAULT_NVME_BW_GB_S,
                                          DEFAULT_PROMPT_LEN)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
FUNCS = (
    "pxIntText", "pxList", "pxJoin", "pxPct", "pxNum", "pxSpeed", "pxVerdict", "pxTierName",
    "pxIsLlm", "pxErrText", "pxReadRates", "pxReadOptFloat", "pxNoticeText", "syncPrefixInputs",
    "pxSwitchDefault", "pxCurveAt", "pxCurveClass", "pxCurveMarks", "pxCurveTable",
    "pxTierRows", "pxTierClass", "pxTierMarks", "pxTierTable",
    "pxWorkClass", "pxWorkMarks", "pxWorkTable", "pxRecs", "runInsightPrefix",
)
IDS = (
    "ins-px-notice", "ins-px-rates", "ins-px-dram", "ins-px-hostbw", "ins-px-nvme",
    "ins-px-run", "ins-px-switch", "ins-px-status", "ins-px-kpis", "ins-px-summary",
    "ins-px-recs", "ins-px-curve", "ins-px-tiers", "ins-px-work",
)
R_FIELDS = {
    "basis", "batch", "batch_size", "chip", "chips", "decode_len", "dtype", "evals",
    "gen_len", "hit_rate_curve", "hit_rates", "host_bw_gb_s", "host_dram_gb", "kv_dtype",
    "kv_pool_tiers", "layout", "mapping", "model_id", "n_chips", "nvme_bw_gb_s",
    "output_len", "prefix_insight", "prompt_len", "recommendations",
    "recompute_vs_dram_verdict", "recompute_vs_nvme_verdict", "summary", "summary_zh",
    "tp", "workloads", "baseline",
}
SUM_FIELDS = {"headline", "recommendation", "recommendations", "summary_zh"}
BASE_FIELDS = {
    "active_kv_gb", "cold_e2e_ms", "cold_ttft_ms", "fits_hbm", "free_hbm_gb",
    "hbm_bw_gb_s", "hbm_capacity_gb", "hbm_used_gb", "kv_bytes_per_token", "kv_cache_gb",
    "prefix_kv_mb", "tpot_ms", "weights_gb",
}
LAY_FIELDS = {"dp", "ep", "pp", "tp"}
TIER_FIELDS = {"hbm", "host_dram", "nvme"}
ROW_FIELDS = {
    "cached_tokens", "dram_reload_ms", "e2e_ms_hbm", "e2e_speedup_hbm", "error",
    "fits_hbm", "hbm_kv_read_ms", "hit_rate", "nvme_reload_ms", "prefill_compute_saved_pct",
    "recompute_faster_than_dram", "recompute_faster_than_nvme", "ttft_dram_hit_ms",
    "ttft_hbm_hit_ms", "ttft_nvme_hit_ms", "ttft_speedup_dram", "ttft_speedup_hbm",
    "ttft_speedup_nvme", "uncached_prefill_ms", "uncached_tokens",
}
TR_FIELDS = {
    "bandwidth_gb_s", "beats_recompute", "capacity_gb", "capacity_tokens", "prefix_slots",
    "reload_ms_at_75pct_hit", "tier",
}
W_FIELDS = {
    "cached_ttft_hbm_ms", "cold_ttft_ms", "effective_prefill_capacity_multiplier",
    "hit_rate", "id", "label_zh", "prefill_compute_saved_pct", "ttft_speedup",
}
REC_KEYS = {"kind", "text"}
M_FIELDS = {"domain", "id", "kv_cache", "label"}
API_FIELDS = R_FIELDS
API_SUM_FIELDS = SUM_FIELDS
API_BASE_FIELDS = BASE_FIELDS
API_LAY_FIELDS = LAY_FIELDS
API_TIER_FIELDS = TIER_FIELDS
API_ROW_FIELDS = ROW_FIELDS
API_TR_FIELDS = TR_FIELDS
API_W_FIELDS = W_FIELDS
API_REC_KEYS = REC_KEYS
SMALL = {"hit_rates": [0.0, 0.75], "prompt_len": 128, "decode_len": 4, "batch": 1}
CUSTOM = {"hit_rates": [0.0, 0.5, 0.9], "prompt_len": 128, "decode_len": 4, "batch": 1,
          "host_dram_gb": 256.0, "host_bw_gb_s": 32.0, "nvme_bw_gb_s": 7.0}


def test_version_catalog_rules():
    assert __version__ == "0.584.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert len(vr.RULES) == 8
    assert DEFAULT_MODEL == "qwen3-32b"
    assert DEFAULT_HIT_RATES == (0.0, 0.25, 0.5, 0.75, 0.9, 0.95)
    assert DEFAULT_PROMPT_LEN == 4096 and DEFAULT_DECODE_LEN == 256
    assert DEFAULT_HOST_DRAM_GB == 512.0
    assert DEFAULT_HOST_BW_GB_S == 64.0 and DEFAULT_NVME_BW_GB_S == 14.0


def test_insight_prefix_panel_wiring():
    from tests import webstruct as W
    js = W.read()
    html = W.read(W.INDEX_HTML)
    blob = []
    fns = W.functions(js)
    for name in FUNCS:
        blob += fns[name]
    stage = W.object_dict(W.literal(js, "STAGE"))
    keys = W.object_keys(W.literal(js, "STAGE"))
    assert stage["insight_prefix"] == "Prefix Caching 前缀复用与多轮会话加速"
    assert keys[keys.index("insight_batch") + 1] == "insight_prefix"
    calls = [c for c in W.req_calls(js) if c["path"] == "/api/insight_prefix"]
    assert [c["fn"] for c in calls] == ["runInsightPrefix"]
    assert calls[0]["chan"] == "insight_prefix"
    assert calls[0]["body"][:2] == [("id", "body"), ("punct", "(")]
    assert ("id", "hit_rates") in calls[0]["body"]
    assert ("id", "host_dram_gb") in calls[0]["body"]
    assert ("id", "host_bw_gb_s") in calls[0]["body"]
    assert ("id", "nvme_bw_gb_s") in calls[0]["body"]
    assert ("id", "chip") in calls[0]["body"]
    assert ("id", "dtype") in calls[0]["body"]
    assert ("id", "kv_dtype") in calls[0]["body"]
    assert ("id", "tp") in calls[0]["body"]
    assert ("id", "batch") in calls[0]["body"]
    assert ("id", "prompt_len") in calls[0]["body"]
    assert ("id", "decode_len") in calls[0]["body"]
    assert W.props(blob, "r") == R_FIELDS
    assert W.props(blob, "sum") == SUM_FIELDS
    assert W.props(blob, "base") == BASE_FIELDS
    assert W.props(blob, "lay") == LAY_FIELDS
    assert W.props(blob, "tiers") == TIER_FIELDS
    assert W.props(blob, "row") == ROW_FIELDS
    assert W.props(blob, "tr") == TR_FIELDS
    assert W.props(blob, "w") == W_FIELDS
    assert W.props(blob, "rec") == REC_KEYS
    assert W.props(blob, "m") == M_FIELDS
    assert "fits_hbm" in W.strings(js)
    assert "baseline" in W.props(blob, "r")
    assert "hit_rate_curve" in W.props(blob, "r")
    assert "kv_pool_tiers" in W.props(blob, "r")
    assert "workloads" in W.props(blob, "r")
    assert "summary_zh" in W.props(blob, "r")
    assert "recommendations" in W.props(blob, "r")
    assert W.any_string_contains(js, "不是自回归")
    assert W.any_string_contains(js, "自回归 LLM")
    assert W.any_string_contains(js, "OOM")
    assert W.any_string_contains(js, "qwen3-32b")
    assert W.any_string_contains(js, "TTFT")
    assert W.any_string_contains(js, "前缀")
    assert "textContent" in W.idents(blob)
    assert set(IDS) <= W.html_ids(html)
    ids = W.parse_html(html).ids
    assert ids.index("ins-bt-chunk") < ids.index("ins-px-rates") < ids.index("ins-px-work")
    rates = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-px-rates"]
    dram = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-px-dram"]
    hostbw = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-px-hostbw"]
    nvme = [a for _tag, a in W.parse_html(html).attrs if a.get("id") == "ins-px-nvme"]
    assert len(rates) == 1 and rates[0].get("type") == "text"
    assert rates[0].get("value") == "0, 0.25, 0.5, 0.75, 0.9, 0.95"
    assert len(dram) == 1 and dram[0].get("type") == "number"
    assert dram[0].get("value") == "512"
    assert len(hostbw) == 1 and hostbw[0].get("type") == "number"
    assert hostbw[0].get("value") == "64"
    assert len(nvme) == 1 and nvme[0].get("type") == "number"
    assert nvme[0].get("value") == "14"
    assert "运行 Prefix Caching 洞察" in W.html_text(html)
    assert "Prefix Caching 前缀复用与多轮会话加速" in W.html_text(html)
    assert "Prefix Caching, Hit-Rate Reuse" in " ".join(W.html_strings(html))
    assert "命中率曲线" in W.html_text(html)
    assert "KV 池三层对比" in W.html_text(html)
    assert "典型负载前缀复用" in W.html_text(html)
    assert "切换到 qwen3-32b" in W.html_text(html)
    assert "0.95" in W.label_text(html, "ins-px-rates")
    assert "512" in W.label_text(html, "ins-px-dram")
    assert "64" in W.label_text(html, "ins-px-hostbw")
    assert "14" in W.label_text(html, "ins-px-nvme")
    assert "ins-px-status" in W.stale_tracked(js)
    assert "/api/insight_prefix" in W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "innerHTML" not in W.idents(blob)
    assert "insertAdjacentHTML" not in W.idents(blob)
    for path, fn in (
        ("/api/insight_batch", "runInsightBatch"),
        ("/api/insight_roofline", "runInsightRoofline"),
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
    for control in ("ins-bt-run", "ins-rf-run", "ins-bio-run", "ins-chip-run", "ins-gen-run",
                    "ins-omni-run", "ins-moe-run", "ins-ctx-run", "ins-pt-run", "ins-sram-run",
                    "ins-pd-run", "ins-spec-run", "ins-quant-run", "ins-sla-run", "ins-par-run",
                    "ins-kv-run", "ins-vec-run", "ins-dp-run", "ins-noc-run"):
        assert control in W.html_ids(html)
    fn = fns["runInsightPrefix"]
    assert "ins-px-status" in W.element_writes(fn, "dataset.done", W.element_aliases(fn))
    assert "ins-px-status" in W.element_writes(fn, "textContent", W.element_aliases(fn))
    assert "pxErrText" in W.idents(fn)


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
        base + "/api/insight_prefix", data=json.dumps(body).encode("utf-8"),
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


def _check_payload(payload, model, rates):
    assert payload["model_id"] == model
    assert payload["prefix_insight"] is True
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
    assert set(payload["layout"]) == API_LAY_FIELDS
    assert payload["hit_rates"] == sorted(set(float(x) for x in rates))
    _check_rows(payload["hit_rate_curve"], API_ROW_FIELDS)
    assert [row["hit_rate"] for row in payload["hit_rate_curve"]] == payload["hit_rates"]
    tiers = payload["kv_pool_tiers"]
    assert set(tiers) == API_TIER_FIELDS
    for key in ("hbm", "host_dram", "nvme"):
        assert set(tiers[key]) == API_TR_FIELDS
        assert tiers[key]["tier"] == key
        assert isinstance(tiers[key]["beats_recompute"], bool)
    assert payload["recompute_vs_dram_verdict"] in (
        "reload_beats_recompute", "recompute_beats_reload", "tie", "unknown")
    assert payload["recompute_vs_nvme_verdict"] in (
        "reload_beats_recompute", "recompute_beats_reload", "tie", "unknown")
    workloads = payload["workloads"]
    assert [w["id"] for w in workloads] == [
        "system_prompt_chat", "rag_shared_docs", "coding_agent_multi_turn", "few_shot_eval"]
    _check_rows(workloads, API_W_FIELDS)
    assert isinstance(payload["hash"], str) and payload["hash"]
    assert payload["evals"] >= 1
    assert ("TTFT" in summary["summary_zh"] or "HBM" in summary["summary_zh"]
            or "前缀" in summary["summary_zh"])
    assert summary["recommendations"] == payload["recommendations"]
    assert payload["chips"]
    assert payload["prompt_len"] >= 1
    assert payload["decode_len"] >= 1
    assert base["cold_ttft_ms"] is not None
    assert "fits_hbm" in base


def test_live_http_insight_prefix():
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
        assert b'id="ins-px-run"' in page and "运行 Prefix Caching 洞察".encode() in page
        assert b'id="ins-px-rates"' in page and b'id="ins-px-curve"' in page
        assert b'id="ins-px-tiers"' in page and b'id="ins-px-work"' in page
        assert b'id="ins-px-dram"' in page and b'id="ins-px-hostbw"' in page
        assert b'id="ins-px-nvme"' in page and b'id="ins-px-switch"' in page
        assert "Prefix Caching 前缀复用与多轮会话加速".encode() in page
        assert b'id="ins-bt-run"' in page and b'id="ins-rf-run"' in page
        assert b"/api/insight_prefix" in script
        assert "insight_prefix: 'Prefix Caching 前缀复用与多轮会话加速'".encode() in script
        assert b"runInsightPrefix" in script
        assert b"hit_rate_curve" in script and b"kv_pool_tiers" in script
        assert b"workloads" in script
        assert b"summary_zh" in script and b"recommendations" in script
        assert b"baseline" in script
        assert b"#ins-px-kpis" in css and b"#ins-px-curve" in css
        assert b"#ins-px-tiers" in css and b"#ins-px-work" in css
        default_payload = _post(base, default)
        custom_payload = _post(base, custom)
        bad = urllib.request.Request(
            base + "/api/insight_prefix", data=b'{"hit_rates": [1.0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad, timeout=30)
            raise AssertionError("out-of-range hit_rates must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        empty = urllib.request.Request(
            base + "/api/insight_prefix", data=b'{"hit_rates": []}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(empty, timeout=30)
            raise AssertionError("empty hit_rates must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        bw = urllib.request.Request(
            base + "/api/insight_prefix", data=b'{"host_bw_gb_s": 0}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bw, timeout=30)
            raise AssertionError("non-positive host bandwidth must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        nvme = urllib.request.Request(
            base + "/api/insight_prefix", data=b'{"nvme_bw_gb_s": -1}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(nvme, timeout=30)
            raise AssertionError("negative NVMe bandwidth must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        dram = urllib.request.Request(
            base + "/api/insight_prefix", data=b'{"host_dram_gb": 0}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(dram, timeout=30)
            raise AssertionError("non-positive Host DRAM must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        chip = urllib.request.Request(
            base + "/api/insight_prefix",
            data=b'{"chip": "not-a-chip"}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(chip, timeout=30)
            raise AssertionError("an unknown chip must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        unknown = urllib.request.Request(
            base + "/api/insight_prefix",
            data=b'{"scenario": {"model": "not-a-model"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(unknown, timeout=30)
            raise AssertionError("an unknown model must be HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        protein = urllib.request.Request(
            base + "/api/insight_prefix",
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
            base + "/api/insight_prefix",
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
    _check_payload(default_payload, DEFAULT_MODEL, SMALL["hit_rates"])
    _check_payload(custom_payload, "qwen3-8b", CUSTOM["hit_rates"])
    assert custom_payload["prompt_len"] == 128
    assert custom_payload["decode_len"] == 4
    assert custom_payload["host_dram_gb"] == 256.0
    assert custom_payload["host_bw_gb_s"] == 32.0
    assert custom_payload["nvme_bw_gb_s"] == 7.0
    assert custom_payload["kv_pool_tiers"]["host_dram"]["capacity_gb"] == 256.0


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

