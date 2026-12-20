"""0.571: multimodal vision / audio tower insight is real evaluate().

Every reported TTFT, TPOT, tower time, visual / audio token count, KV byte
count and fits flag matches a direct evaluate() after replacing serving.images,
image resolution or serving.audio_s. More images never decrease vision tower
time, total TTFT or KV bytes. Pure-text models and bad API bodies are HTTP 400.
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
from accel_dse.core.omni_insight import (DEFAULT_AUDIO_S, DEFAULT_COMPARE_MODELS,
                                         DEFAULT_IMAGE_COUNTS, DEFAULT_MODEL,
                                         DEFAULT_RESOLUTIONS, compute_omni_insight)
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
IMAGE_GRID = (0, 1, 2, 4, 8)
RES_GRID = (768, 1024)
AUDIO_GRID = (0.0, 5.0, 10.0)
COMPARE = ("qwen3-vl-8b", "qwen2.5-omni-7b")
OMNI_MODEL = "qwen2.5-omni-7b"


def _scn(mid: str = DEFAULT_MODEL, batch: int = 1, ctx: int = 128, prompt: int = 128,
         out_len: int = 32, images: int = 1, audio_s: float = 0.0) -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="decode", batch=batch, ctx=ctx,
                                               prompt=prompt, out_len=out_len,
                                               images=images, audio_s=audio_s))


def _eval_pair(scn: Scenario, images: int | None = None, image_w: int | None = None,
               image_h: int | None = None, audio_s: float | None = None,
               mid: str | None = None):
    sv = scn.serving
    base = scn if mid is None else replace(scn, model=mid)
    kw = {}
    if images is not None:
        kw["images"] = images
    if image_w is not None:
        kw["image_w"] = image_w
    if image_h is not None:
        kw["image_h"] = image_h
    if audio_s is not None:
        kw["audio_s"] = audio_s
    base = replace(base, serving=replace(sv, image_tokens=0, **kw))
    dec = evaluate(replace(base, serving=replace(base.serving, phase="decode")))
    pre = evaluate(replace(base, serving=replace(base.serving, phase="prefill")))
    return dec, pre


def _split(pre):
    vis = pre.vision or {}
    audio = vis.get("audio") or {}
    tower = float(vis.get("s") or 0.0)
    audio_s = float(audio.get("s") or 0.0)
    vision_s = max(0.0, tower - audio_s)
    llm = float(pre.ttft) - tower
    image_tokens = int(pre.scenario.serving.image_tokens or vis.get("image_tokens") or 0)
    audio_tokens = int(audio.get("tokens") or 0)
    return vision_s, audio_s, tower, llm, image_tokens, audio_tokens


def _kv_bytes(dec) -> float:
    return sum(stage.mem.kv_total for stage in dec.stages)


def _insight(scn: Scenario | None = None, **kw):
    args = {"image_counts": list(IMAGE_GRID), "resolutions": list(RES_GRID)}
    args.update(kw)
    return compute_omni_insight(_scn() if scn is None else scn, **args)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.584.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert DEFAULT_MODEL == "qwen3-vl-8b"
    assert DEFAULT_IMAGE_COUNTS == (0, 1, 2, 4, 8, 16, 32)
    assert DEFAULT_RESOLUTIONS == (448, 768, 1024, 1280)
    assert DEFAULT_AUDIO_S == (0.0, 1.0, 5.0, 10.0, 30.0)
    assert DEFAULT_COMPARE_MODELS == ("qwen3-vl-8b", "qwen2.5-omni-7b", "qwen3-omni-30b-a3b")
    assert "/api/insight_omni" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_omni" in slow
    assert "/api/insight_moe" in slow and "/api/insight_context" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_monotonicity_crossover_hbm_and_compare():
    scn = _scn()
    out = _insight(scn)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == DEFAULT_MODEL
    assert out["batch"] == 1 and out["prompt"] == 128 and out["output_len"] == 32
    assert out["images"] == 1 and out["has_vision"] is True and out["has_audio"] is False
    assert out["audio_sweep"] is None
    base_dec, base_pre = _eval_pair(scn, images=1)
    vision_s, audio_s, tower, llm, image_tokens, audio_tokens = _split(base_pre)
    assert out["baseline"]["ttft_ms"] == base_pre.ttft * 1e3
    assert out["baseline"]["tpot_ms"] == base_dec.tpot * 1e3
    assert out["baseline"]["prefill_tok_s"] == base_pre.throughput
    assert out["baseline"]["decode_tok_s"] == base_dec.throughput
    assert out["baseline"]["vision_tower_ms"] == vision_s * 1e3
    assert out["baseline"]["audio_encoder_ms"] == audio_s * 1e3
    assert out["baseline"]["tower_ms"] == tower * 1e3
    assert out["baseline"]["llm_prefill_ms"] == llm * 1e3
    assert out["baseline"]["image_tokens"] == image_tokens
    assert out["baseline"]["audio_tokens"] == audio_tokens
    assert out["baseline"]["kv_bytes"] == _kv_bytes(base_dec)
    assert out["baseline"]["fits_hbm"] is (base_dec.fits and base_pre.fits)
    assert out["tower"]["vision_depth"] > 0 and out["tower"]["vision_hidden"] > 0
    sweep = out["vision_sweep"]
    assert [r["images"] for r in sweep] == list(IMAGE_GRID)
    vis_t = []
    ttft = []
    kv = []
    for row in sweep:
        dec, pre = _eval_pair(scn, images=row["images"])
        vision_s, audio_s, tower, llm, image_tokens, audio_tokens = _split(pre)
        assert row["ttft_ms"] == pre.ttft * 1e3
        assert row["tpot_ms"] == dec.tpot * 1e3
        assert row["vision_tower_ms"] == vision_s * 1e3
        assert row["llm_prefill_ms"] == llm * 1e3
        assert row["image_tokens"] == image_tokens
        assert row["kv_bytes"] == _kv_bytes(dec)
        assert row["fits_hbm"] is (dec.fits and pre.fits)
        vis_t.append(row["vision_tower_ms"])
        ttft.append(row["ttft_ms"])
        kv.append(row["kv_bytes"])
    assert all(vis_t[i] <= vis_t[i + 1] for i in range(len(vis_t) - 1)), vis_t
    assert all(ttft[i] <= ttft[i + 1] for i in range(len(ttft) - 1)), ttft
    assert all(kv[i] <= kv[i + 1] for i in range(len(kv) - 1)), kv
    assert vis_t[0] == 0.0 and vis_t[-1] > vis_t[0]
    res_rows = out["resolution_sweep"]
    sides = [r["image_w"] for r in res_rows]
    assert 768 in sides and 1024 in sides
    for row in res_rows:
        dec, pre = _eval_pair(scn, images=1, image_w=row["image_w"], image_h=row["image_h"])
        vision_s, _a, _t, llm, image_tokens, _at = _split(pre)
        assert row["ttft_ms"] == pre.ttft * 1e3
        assert row["vision_tower_ms"] == vision_s * 1e3
        assert row["llm_prefill_ms"] == llm * 1e3
        assert row["image_tokens"] == image_tokens
        assert row["kv_bytes"] == _kv_bytes(dec)
    xo = out["crossovers"]
    fit_x = xo["max_fit_images"]
    assert fit_x is not None
    fit_dec, fit_pre = _eval_pair(scn, images=fit_x)
    assert fit_dec.fits and fit_pre.fits
    if fit_x < 64:
        nxt_dec, nxt_pre = _eval_pair(scn, images=fit_x + 1)
        assert not (nxt_dec.fits and nxt_pre.fits)
    sla = _insight(scn, max_ttft_ms=300.0)
    sla_x = sla["max_sla_images"]
    assert sla_x is not None
    d_ok, p_ok = _eval_pair(scn, images=sla_x)
    assert d_ok.fits and p_ok.fits and p_ok.ttft * 1e3 <= 300.0
    if sla_x < 64:
        d_bad, p_bad = _eval_pair(scn, images=sla_x + 1)
        assert (not (d_bad.fits and p_bad.fits)) or p_bad.ttft * 1e3 > 300.0
    omni = compute_omni_insight(_scn(OMNI_MODEL, images=1, audio_s=5.0),
                                image_counts=list(IMAGE_GRID), resolutions=list(RES_GRID),
                                audio_seconds=list(AUDIO_GRID))
    assert omni["has_audio"] is True and omni["audio_sweep"] is not None
    for row in omni["audio_sweep"]:
        dec, pre = _eval_pair(_scn(OMNI_MODEL, images=1, audio_s=5.0), audio_s=row["audio_s"])
        vision_s, audio_enc, tower, llm, image_tokens, audio_tokens = _split(pre)
        assert row["ttft_ms"] == pre.ttft * 1e3
        assert row["audio_encoder_ms"] == audio_enc * 1e3
        assert row["llm_prefill_ms"] == llm * 1e3
        assert row["audio_tokens"] == audio_tokens
        if row["audio_s"] > 0.0:
            assert row["rtf"] == audio_enc / row["audio_s"]
        else:
            assert row["rtf"] is None
        assert row["tpot_ms"] == dec.tpot * 1e3
    cmp = _insight(scn, compare_models=list(COMPARE))
    ids = [row["model_id"] for row in cmp["model_comparison"]]
    assert ids == list(COMPARE)
    for row in cmp["model_comparison"]:
        dec, pre = _eval_pair(scn, images=1, mid=row["model_id"])
        assert row["ttft_ms"] == pre.ttft * 1e3
        assert row["tpot_ms"] == dec.tpot * 1e3
        assert row["fits_hbm"] is (dec.fits and pre.fits)
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert out["summary_zh"] == s["summary_zh"]
    assert out["recommendations"]
    assert "视觉" in s["summary_zh"] or "LLM" in s["summary_zh"]


def test_aliases_and_rejection():
    scn = _scn()
    alias = compute_omni_insight(scn, n_images=[0, 1, 2], batch_size=1,
                                 prompt_len=128, gen_len=32, output_len=32,
                                 resolutions=[1024])
    assert alias["batch"] == 1
    assert 0 in alias["image_counts"] and 2 in alias["image_counts"]
    audio_alias = compute_omni_insight(_scn(OMNI_MODEL, audio_s=5.0),
                                       image_counts=[1], resolutions=[1024],
                                       audio_s_list=[0.0, 5.0])
    assert 5.0 in audio_alias["audio_seconds"]
    bad = (
        {"image_counts": []}, {"image_counts": [-1]}, {"n_images": [-2]},
        {"resolutions": []}, {"resolutions": [0]}, {"resolutions": [-8]},
        {"batch_size": 0}, {"batch_size": -1}, {"prompt_len": 0},
        {"gen_len": 0}, {"output_len": -1},
        {"max_tpot_ms": 0}, {"max_ttft_ms": -1},
        {"image_counts": [1], "n_images": [2]},
        {"gen_len": 32, "output_len": 16},
        {"image_counts": [True]}, {"compare_models": []},
        {"compare_models": ["not-a-model"]},
        {"compare_models": [1]},
        {"images": -1}, {"image_w": 0}, {"audio_s": -1},
        {"audio_seconds": []}, {"audio_seconds": [-1]},
    )
    for kw in bad:
        try:
            compute_omni_insight(scn, **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        compute_omni_insight(_scn("qwen3-8b", images=0), image_counts=[1], resolutions=[1024])
    except ValueError as exc:
        assert "vision or audio tower" in str(exc)
    else:
        raise AssertionError("a pure-text model must be rejected")
    try:
        compute_omni_insight(_scn("llama-3.1-8b", images=0), image_counts=[1], resolutions=[1024])
    except ValueError as exc:
        assert "vision or audio tower" in str(exc)
    else:
        raise AssertionError("a pure-text llama model must be rejected")
    try:
        compute_omni_insight(_scn("wan2.1-1.3b", images=0), image_counts=[1])
    except ValueError as exc:
        assert "autoregressive" in str(exc)
    else:
        raise AssertionError("a non-LLM must be rejected")
    try:
        compute_omni_insight(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        compute_omni_insight(_scn("not-a-model"), image_counts=[1], resolutions=[1024])
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")
    try:
        compute_omni_insight(scn, audio_seconds=[1.0])
    except ValueError as exc:
        assert "audio encoder" in str(exc)
    else:
        raise AssertionError("audio_seconds on a vision-only model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-vl-8b",
                         "serving": {"batch": 1, "ctx": 128, "prompt": 128, "out_len": 32,
                                     "images": 1}},
            "image_counts": [0, 1, 2, 4], "resolutions": [1024]}
    status, raw = serve.respond("POST", "/api/insight_omni", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-vl-8b" and payload["hash"]
    ref = compute_omni_insight(_scn(), image_counts=[0, 1, 2, 4], resolutions=[1024])
    assert payload["baseline"]["ttft_ms"] == ref["baseline"]["ttft_ms"]
    assert payload["baseline"]["kv_bytes"] == ref["baseline"]["kv_bytes"]
    omitted = serve.respond("POST", "/api/insight_omni",
                            json.dumps({"image_counts": [1], "resolutions": [1024],
                                        "batch_size": 1, "prompt_len": 128,
                                        "gen_len": 32, "images": 1}).encode())
    assert omitted[0] == 200, omitted[1]
    assert json.loads(omitted[1])["model_id"] == DEFAULT_MODEL
    omni_body = {"scenario": {"model": OMNI_MODEL,
                              "serving": {"batch": 1, "ctx": 128, "prompt": 128, "out_len": 32,
                                          "images": 1, "audio_s": 5.0}},
                 "image_counts": [1], "resolutions": [1024], "audio_seconds": [0.0, 5.0]}
    status, raw = serve.respond("POST", "/api/insight_omni", json.dumps(omni_body).encode())
    assert status == 200, raw
    omni_payload = json.loads(raw)
    assert omni_payload["has_audio"] is True and omni_payload["audio_sweep"]
    cmp_status, cmp_raw = serve.respond(
        "POST", "/api/insight_omni",
        json.dumps({"scenario": {"model": "qwen3-vl-8b",
                                 "serving": {"batch": 1, "ctx": 128, "prompt": 128,
                                             "out_len": 32, "images": 1}},
                    "image_counts": [1], "resolutions": [1024], "compare": True}).encode())
    assert cmp_status == 200, cmp_raw
    cmp_payload = json.loads(cmp_raw)
    assert [row["model_id"] for row in cmp_payload["model_comparison"]] == list(DEFAULT_COMPARE_MODELS)
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"image_counts": []}',
        b'{"image_counts": [-1]}',
        b'{"resolutions": [0]}',
        b'{"batch_size": 0}',
        b'{"prompt_len": 0}',
        b'{"gen_len": 0}',
        b'{"max_tpot_ms": 0}',
        b'{"max_ttft_ms": -1}',
        b'{"compare_models": []}',
        b'{"compare_models": ["not-a-model"]}',
        b'{"audio_seconds": [-1]}',
        b'{"scenario": {"model": "qwen3-8b", "serving": {"batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "llama-3.1-8b", "serving": {"batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"phase": "prefill", "batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "qwen3-vl-8b", "serving": {"batch": -1}}}',
        b'{"scenario": {"model": "qwen3-vl-8b", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
        b'{"image_counts": [true]}',
        b'{"chip_preset": "not-a-chip"}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_omni", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-omni", "--model", "qwen3-vl-8b",
         "--ctx", "128", "--prompt", "128", "--out-len", "32", "--batch", "1",
         "--images", "1", "--image-counts", "0,1,2,4", "--resolutions", "1024", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-vl-8b"
    assert got["baseline"]["ttft_ms"] == payload["baseline"]["ttft_ms"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-omni", "--model", "qwen3-vl-8b",
         "--ctx", "128", "--prompt", "128", "--out-len", "32", "--batch", "1",
         "--images", "1", "--image-counts", "0,1,2", "--resolutions", "1024"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-vl-8b" in human.stdout and "建议" in human.stdout and "tok/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-omni", "--model", "not-a-model",
         "--image-counts", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    text = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-omni", "--model", "qwen3-8b",
         "--image-counts", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert text.returncode == 2 and "error:" in text.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-omni", "--model", "qwen3-vl-8b",
         "--image-counts=-1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_omni", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_omni", data=b'{"image_counts": [-1]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_req, timeout=30)
            raise AssertionError("bad live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        text_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_omni",
            data=b'{"scenario": {"model": "qwen3-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(text_req, timeout=30)
            raise AssertionError("pure-text live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        omni_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_omni", data=json.dumps(omni_body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(omni_req, timeout=180) as resp:
            live_omni = json.loads(resp.read().decode("utf-8"))
        cmp_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_omni",
            data=json.dumps({"scenario": {"model": "qwen3-vl-8b",
                                          "serving": {"batch": 1, "ctx": 128, "prompt": 128,
                                                      "out_len": 32, "images": 1}},
                             "image_counts": [1], "resolutions": [1024],
                             "compare": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(cmp_req, timeout=180) as resp:
            live_cmp = json.loads(resp.read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["model_id"] == "qwen3-vl-8b"
    assert live["baseline"]["ttft_ms"] == payload["baseline"]["ttft_ms"]
    assert live["max_fit_images"] == payload["max_fit_images"]
    assert live_omni["has_audio"] is True
    assert live_cmp["model_comparison"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

