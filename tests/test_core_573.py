"""0.573: diffusion / DiT image and video generation insight is real evaluate().

Every reported latency, step time, throughput, HBM byte count and fits flag
matches a direct evaluate() after replacing workload.steps, workload.cfg,
serving.batch, layout.tp or the output size. More denoising steps never
decrease total latency. Non-gen models and bad API bodies are HTTP 400.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

from accel_dse import __version__, serve
from accel_dse.core.catalog import entries
from accel_dse.core.evaluate import evaluate
from accel_dse.core.gen_insight import (DEFAULT_BATCHES, DEFAULT_CFG, DEFAULT_COMPARE_MODELS,
                                        DEFAULT_MODEL, DEFAULT_STEPS, DEFAULT_TP,
                                        compute_gen_insight)
from accel_dse.core.parallel import Layout
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
STEPS_GRID = (4, 8, 20, 50)
TP_GRID = (1, 2, 4)
CFG_GRID = (1, 2)
BATCH_GRID = (1, 2)
RES_GRID = ((832, 480),)
IMAGE_MODEL = "flux.2-klein-4b"
COMPARE = ("wan2.1-1.3b", "flux.2-klein-4b")


def _scn(mid: str = "wan2.1-1.3b", batch: int = 1) -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="prefill", batch=batch, ctx=128,
                                               prompt=128, out_len=8))


def _eval(scn: Scenario, steps: int | None = None, cfg: int | None = None,
          batch: int | None = None, tp: int | None = None, frames: int | None = None,
          height: int | None = None, width: int | None = None, mid: str | None = None):
    base = scn if mid is None else replace(scn, model=mid)
    wl = base.workload
    kw = {}
    if steps is not None:
        kw["steps"] = steps
    if cfg is not None:
        kw["cfg"] = cfg
    if frames is not None:
        kw["frames"] = frames
    if height is not None:
        kw["height"] = height
    if width is not None:
        kw["width"] = width
    if kw:
        wl = replace(wl, **kw)
    sv = base.serving if batch is None else replace(base.serving, batch=batch)
    lay = base.layout if tp is None else Layout(pp=base.layout.pp, tp=tp, dp=base.layout.dp,
                                                ep=1, etp=1, sp=base.layout.sp)
    return evaluate(replace(base, workload=wl, serving=sv, layout=lay))


def _insight(scn: Scenario | None = None, **kw):
    args = {"steps_grid": list(STEPS_GRID), "tp_grid": list(TP_GRID),
            "cfg_grid": list(CFG_GRID), "batches": list(BATCH_GRID),
            "resolutions": [list(p) for p in RES_GRID]}
    args.update(kw)
    return compute_gen_insight(_scn() if scn is None else scn, **args)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.580.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert DEFAULT_MODEL == "wan2.1-14b"
    assert DEFAULT_STEPS == (4, 8, 12, 20, 30, 50)
    assert DEFAULT_TP == (1, 2, 4, 8)
    assert DEFAULT_CFG == (1, 2)
    assert DEFAULT_BATCHES == (1, 2, 4, 8)
    assert DEFAULT_COMPARE_MODELS == ("wan2.1-14b", "wan2.1-1.3b", "hunyuanvideo",
                                      "lingbot-video-moe-dmd", "flux.2-klein-4b", "qwen-image")
    assert "/api/insight_gen" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_gen" in slow
    assert "/api/insight_omni" in slow and "/api/insight_moe" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_monotonicity_and_compare():
    scn = _scn()
    out = _insight(scn)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == "wan2.1-1.3b"
    assert out["mode"] == "video" and out["image"] is False
    assert out["batch"] == 1 and out["steps"] == 50 and out["cfg"] == 2
    base = _eval(scn)
    g = base.domain_summary()
    heavy = base.stages[base.heaviest_stage]
    t = heavy.time
    assert out["baseline"]["total_s"] == base.latency
    assert out["baseline"]["per_step_ms"] == g["step_ms"]
    assert out["baseline"]["denoise_s"] == g["denoise_s"]
    assert out["baseline"]["throughput"] == base.throughput
    assert out["baseline"]["frames_per_s"] == base.throughput
    assert out["baseline"]["fits_hbm"] is base.fits
    assert out["baseline"]["bound"] == base.bound
    assert out["baseline"]["latent_tokens"] == g["workload"]["video_tokens"]
    assert out["baseline"]["seq_tokens"] == g["workload"]["seq_tokens"]
    assert out["baseline"]["hbm_need_gib"] == heavy.mem.dram_need / (1024.0 ** 3)
    assert out["baseline"]["compute_ms"] == t.t_compute * 1e3
    assert out["baseline"]["memory_ms"] == max(t.t_dram, t.t_slc) * 1e3
    assert out["baseline"]["comm_ms"] == t.t_link * 1e3
    if t.dram_bytes > 0.0:
        assert out["baseline"]["arithmetic_intensity"] == t.flops / t.dram_bytes
    sweep = out["steps_sweep"]
    assert [r["steps"] for r in sweep] == list(STEPS_GRID)
    lats = []
    denoise = []
    for row in sweep:
        r = _eval(scn, steps=row["steps"])
        gg = r.domain_summary()
        assert row["total_s"] == r.latency
        assert row["per_step_ms"] == gg["step_ms"]
        assert row["denoise_s"] == gg["denoise_s"]
        assert row["fits_hbm"] is r.fits
        lats.append(row["total_s"])
        denoise.append(row["denoise_s"])
    assert all(lats[i] < lats[i + 1] for i in range(len(lats) - 1)), lats
    assert all(denoise[i] < denoise[i + 1] for i in range(len(denoise) - 1)), denoise
    assert abs(denoise[-1] / denoise[0] - STEPS_GRID[-1] / STEPS_GRID[0]) < 1e-9
    for row in out["tp_sweep"]:
        r = _eval(scn, tp=row["tp"])
        assert row["total_s"] == r.latency
        assert row["fits_hbm"] is r.fits
        assert row["bound"] == r.bound
        if row["tp"] == 1:
            assert row["speedup_vs_baseline"] == 1.0
        else:
            assert row["total_s"] < out["baseline"]["total_s"]
            assert row["comm_ms"] > 0.0
    for row in out["cfg_sweep"]:
        r = _eval(scn, cfg=row["cfg"])
        assert row["total_s"] == r.latency
        assert row["fits_hbm"] is r.fits
    assert out["cfg_sweep"][0]["total_s"] < out["cfg_sweep"][1]["total_s"]
    for row in out["batch_sweep"]:
        r = _eval(scn, batch=row["batch"])
        assert row["total_s"] == r.latency
        assert row["throughput"] == r.throughput
    sla = _insight(scn, target_latency_s=60.0)
    sla_n = sla["max_sla_steps"]
    assert sla_n is not None
    ok = _eval(scn, steps=sla_n)
    assert ok.fits and ok.latency <= 60.0
    if sla_n < 1000:
        bad = _eval(scn, steps=sla_n + 1)
        assert (not bad.fits) or bad.latency > 60.0
    img = compute_gen_insight(_scn(IMAGE_MODEL), steps_grid=[4, 8], tp_grid=[1],
                              cfg_grid=[1], batches=[1], resolutions=[1024])
    assert img["mode"] == "image" and img["image"] is True
    img_r = _eval(_scn(IMAGE_MODEL))
    assert img["baseline"]["total_s"] == img_r.latency
    assert img["baseline"]["images_per_s"] == img_r.throughput
    cmp = _insight(scn, compare_models=list(COMPARE))
    ids = [row["model_id"] for row in cmp["model_comparison"]]
    assert ids == list(COMPARE)
    for row in cmp["model_comparison"]:
        mid = row["model_id"]
        native = _scn(mid)
        r = _eval(native, steps=cmp["steps"], cfg=cmp["cfg"], batch=cmp["batch"], tp=cmp["tp"])
        assert row["total_s"] == r.latency
        assert row["fits_hbm"] is r.fits
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert out["summary_zh"] == s["summary_zh"]
    assert out["recommendations"]
    assert "DiT" in s["summary_zh"] or "计算" in s["summary_zh"] or "HBM" in s["summary_zh"]


def test_aliases_and_rejection():
    scn = _scn()
    alias = compute_gen_insight(scn, num_steps_grid=[4, 8], batch_sizes=[1],
                                tp_grid=[1], cfg_grid=[2], resolutions=[[832, 480]],
                                num_steps=8, batch_size=1)
    assert alias["steps"] == 8 and alias["batch"] == 1
    assert 4 in alias["steps_grid"] and 8 in alias["steps_grid"]
    bad = (
        {"steps_grid": []}, {"steps_grid": [0]}, {"steps_grid": [-1]},
        {"num_steps_grid": [0]}, {"tp_grid": []}, {"tp_grid": [0]},
        {"cfg_grid": []}, {"cfg_grid": [0]}, {"cfg_grid": [3]},
        {"batches": []}, {"batches": [0]}, {"batch_sizes": [-1]},
        {"resolutions": []}, {"resolutions": [0]},
        {"steps": 0}, {"num_steps": -1}, {"cfg": 0}, {"cfg": 3},
        {"batch_size": 0}, {"tp": 0}, {"frames": 0}, {"height": 0}, {"width": -1},
        {"target_latency_s": 0}, {"clip_slo_s": -1},
        {"steps": 8, "num_steps": 4},
        {"target_latency_s": 10.0, "clip_slo_s": 20.0},
        {"steps_grid": [True]}, {"compare_models": []},
        {"compare_models": ["not-a-model"]},
        {"compare_models": [1]},
        {"compare_models": ["qwen3-8b"]},
    )
    for kw in bad:
        try:
            compute_gen_insight(scn, **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        compute_gen_insight(_scn("qwen3-8b"), steps_grid=[4], tp_grid=[1],
                            cfg_grid=[1], batches=[1], resolutions=[512])
    except ValueError as exc:
        assert "diffusion" in str(exc) or "DiT" in str(exc)
    else:
        raise AssertionError("a pure LLM must be rejected")
    try:
        compute_gen_insight(_scn("qwen3-vl-8b"), steps_grid=[4], tp_grid=[1],
                            cfg_grid=[1], batches=[1], resolutions=[512])
    except ValueError as exc:
        assert "diffusion" in str(exc) or "DiT" in str(exc)
    else:
        raise AssertionError("a VLM must be rejected")
    try:
        compute_gen_insight(_scn("omniasr-ctc-1b-v2"), steps_grid=[4], tp_grid=[1],
                            cfg_grid=[1], batches=[1], resolutions=[512])
    except ValueError as exc:
        assert "diffusion" in str(exc) or "DiT" in str(exc)
    else:
        raise AssertionError("an ASR model must be rejected")
    try:
        compute_gen_insight(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        compute_gen_insight(_scn("not-a-model"), steps_grid=[4], tp_grid=[1],
                            cfg_grid=[1], batches=[1], resolutions=[512])
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "wan2.1-1.3b",
                         "serving": {"batch": 1, "ctx": 128, "prompt": 128, "out_len": 8}},
            "steps_grid": [4, 8, 20], "tp_grid": [1, 2], "cfg_grid": [1, 2],
            "batches": [1], "resolutions": [[832, 480]]}
    status, raw = serve.respond("POST", "/api/insight_gen", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "wan2.1-1.3b" and payload["hash"]
    ref = compute_gen_insight(_scn(), steps_grid=[4, 8, 20], tp_grid=[1, 2],
                              cfg_grid=[1, 2], batches=[1], resolutions=[[832, 480]])
    assert payload["baseline"]["total_s"] == ref["baseline"]["total_s"]
    assert payload["baseline"]["per_step_ms"] == ref["baseline"]["per_step_ms"]
    omitted = serve.respond("POST", "/api/insight_gen",
                            json.dumps({"steps_grid": [4], "tp_grid": [1], "cfg_grid": [2],
                                        "batches": [1], "resolutions": [[1280, 720]]}).encode())
    assert omitted[0] == 200, omitted[1]
    omitted_payload = json.loads(omitted[1])
    assert omitted_payload["model_id"] == DEFAULT_MODEL
    assert omitted_payload["mode"] == "video"
    image_body = {"scenario": {"model": IMAGE_MODEL},
                  "steps_grid": [4], "tp_grid": [1], "cfg_grid": [1],
                  "batches": [1], "resolutions": [1024]}
    status, raw = serve.respond("POST", "/api/insight_gen", json.dumps(image_body).encode())
    assert status == 200, raw
    image_payload = json.loads(raw)
    assert image_payload["mode"] == "image" and image_payload["baseline"]["images_per_s"]
    cmp_status, cmp_raw = serve.respond(
        "POST", "/api/insight_gen",
        json.dumps({"scenario": {"model": "wan2.1-1.3b"},
                    "steps_grid": [8], "tp_grid": [1], "cfg_grid": [2],
                    "batches": [1], "resolutions": [[832, 480]], "compare": True}).encode())
    assert cmp_status == 200, cmp_raw
    cmp_payload = json.loads(cmp_raw)
    assert [row["model_id"] for row in cmp_payload["model_comparison"]] == list(DEFAULT_COMPARE_MODELS)
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"steps_grid": []}',
        b'{"steps_grid": [0]}',
        b'{"steps_grid": [-1]}',
        b'{"tp_grid": [0]}',
        b'{"cfg_grid": [3]}',
        b'{"batches": [0]}',
        b'{"batch_size": 0}',
        b'{"steps": 0}',
        b'{"cfg": 3}',
        b'{"target_latency_s": 0}',
        b'{"compare_models": []}',
        b'{"compare_models": ["not-a-model"]}',
        b'{"compare_models": ["qwen3-8b"]}',
        b'{"scenario": {"model": "qwen3-8b"}}',
        b'{"scenario": {"model": "qwen3-vl-8b"}}',
        b'{"scenario": {"model": "omniasr-ctc-1b-v2"}}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"batch": -1}}}',
        b'{"scenario": {"model": "wan2.1-1.3b", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
        b'{"steps_grid": [true]}',
        b'{"chip_preset": "not-a-chip"}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_gen", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-gen", "--model", "wan2.1-1.3b",
         "--batch", "1", "--steps-grid", "4,8,20", "--tp-grid", "1,2", "--cfg-grid", "1,2",
         "--batches", "1", "--resolutions", "832x480", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "wan2.1-1.3b"
    assert got["baseline"]["total_s"] == payload["baseline"]["total_s"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-gen", "--model", "wan2.1-1.3b",
         "--batch", "1", "--steps-grid", "4,8", "--tp-grid", "1", "--cfg-grid", "2",
         "--batches", "1", "--resolutions", "832x480"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "wan2.1-1.3b" in human.stdout and "建议" in human.stdout and "frames/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-gen", "--model", "not-a-model",
         "--steps-grid", "4"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    text = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-gen", "--model", "qwen3-8b",
         "--steps-grid", "4"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert text.returncode == 2 and "error:" in text.stderr
    vlm = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-gen", "--model", "qwen3-vl-8b",
         "--steps-grid", "4"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert vlm.returncode == 2 and "error:" in vlm.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-gen", "--model", "wan2.1-1.3b",
         "--steps-grid=-1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_gen", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_gen", data=b'{"steps_grid": [-1]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_req, timeout=30)
            raise AssertionError("bad live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        llm_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_gen",
            data=b'{"scenario": {"model": "qwen3-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(llm_req, timeout=30)
            raise AssertionError("pure-LLM live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        vlm_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_gen",
            data=b'{"scenario": {"model": "qwen3-vl-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(vlm_req, timeout=30)
            raise AssertionError("VLM live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        default_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_gen",
            data=json.dumps({"steps_grid": [4], "tp_grid": [1], "cfg_grid": [2],
                             "batches": [1], "resolutions": [[1280, 720]]}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(default_req, timeout=180) as resp:
            live_default = json.loads(resp.read().decode("utf-8"))
        image_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_gen", data=json.dumps(image_body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(image_req, timeout=180) as resp:
            live_image = json.loads(resp.read().decode("utf-8"))
        cmp_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_gen",
            data=json.dumps({"scenario": {"model": "wan2.1-1.3b"},
                             "steps_grid": [8], "tp_grid": [1], "cfg_grid": [2],
                             "batches": [1], "resolutions": [[832, 480]],
                             "compare": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(cmp_req, timeout=180) as resp:
            live_cmp = json.loads(resp.read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["model_id"] == "wan2.1-1.3b"
    assert live["baseline"]["total_s"] == payload["baseline"]["total_s"]
    assert live_default["model_id"] == DEFAULT_MODEL
    assert live_image["mode"] == "image"
    assert live_cmp["model_comparison"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
