"""0.579: hardware spec sensitivity and operator roofline is real evaluate().

Every reported TTFT, TPOT, token rate, FLOP count, DRAM byte count and
speedup matches a direct evaluate() after replacing one hardware axis.
The 1.0x multiplier matches the baseline identically and the global chip
registry is not mutated. Raising a hardware multiplier never increases
latency. Decode-bound LLM ranks HBM bandwidth first; large-batch prefill
ranks tensor compute first. Bad API bodies are HTTP 400.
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
from accel_dse.core.evaluate import evaluate
from accel_dse.core.hardware import CHIPS
from accel_dse.core.catalog import entries
from accel_dse.core.roofline_insight import (AXES, DEFAULT_MODEL, DEFAULT_MULTIPLIERS,
                                            compute_roofline_insight)
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
MULT = (0.5, 1.0, 2.0, 4.0)


def _scn(mid: str = "qwen3-8b", batch: int = 1, prompt: int = 512) -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="decode", batch=batch, ctx=prompt,
                                               prompt=prompt, out_len=8))


def _phase(scn: Scenario, phase: str, batch: int, prompt: int, out_len: int) -> Scenario:
    ctx = prompt if scn.serving.ctx < prompt else max(int(scn.serving.ctx), prompt)
    return replace(scn, serving=replace(scn.serving, phase=phase, batch=batch, ctx=ctx,
                                        prompt=prompt, out_len=out_len))


def _eval_pair(scn: Scenario, batch: int, prompt: int, out_len: int):
    rp = evaluate(_phase(scn, "prefill", batch, prompt, out_len))
    rd = evaluate(_phase(scn, "decode", batch, prompt, out_len))
    return rp, rd


def _insight(scn: Scenario | None = None, **kw):
    args = {"multipliers": list(MULT), "prompt_len": 512, "gen_len": 8, "batch": 1}
    args.update(kw)
    return compute_roofline_insight(_scn() if scn is None else scn, **args)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.582.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert DEFAULT_MODEL == "qwen3-32b"
    assert DEFAULT_MULTIPLIERS == (0.5, 1.0, 1.5, 2.0, 4.0)
    assert AXES == ("compute", "hbm_bw", "interconnect", "vector", "sram")
    assert "/api/insight_roofline" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_roofline" in slow
    assert "/api/insight_bio" in slow and "/api/insight_chip" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_monotonicity_ranking_and_coscale():
    snap = {name: (chip.freq_ghz, chip.sram_mib, chip.vector_lanes, chip.sram_port_Bpc)
            for name, chip in CHIPS.items()}
    scn = _scn()
    out = _insight(scn)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == "qwen3-8b"
    assert out["batch"] == 1 and out["prompt_len"] == 512 and out["gen_len"] == 8
    rp, rd = _eval_pair(scn, 1, 512, 8)
    assert out["baseline"]["ttft_s"] == rp.ttft
    assert out["baseline"]["tpot_ms"] == rd.tpot * 1e3
    assert out["baseline"]["tok_per_s"] == rd.throughput
    assert out["baseline"]["fits_hbm"] is (rp.fits and rd.fits)
    assert out["baseline"]["prefill_bound"] == rp.bound
    assert out["baseline"]["decode_bound"] == rd.bound
    heavy_p = rp.stages[rp.heaviest_stage].time
    heavy_d = rd.stages[rd.heaviest_stage].time
    if heavy_p.dram_bytes > 0.0:
        assert out["baseline"]["prefill_arithmetic_intensity"] == heavy_p.flops / heavy_p.dram_bytes
    if heavy_d.dram_bytes > 0.0:
        assert out["baseline"]["decode_arithmetic_intensity"] == heavy_d.flops / heavy_d.dram_bytes
    assert out["operators"]["prefill"]["stages"]
    assert out["operators"]["decode"]["operators"]
    for sw in out["sensitivity"]:
        one = next(p for p in sw["points"] if p["multiplier"] == 1.0)
        assert one["prefill_s"] == out["baseline"]["ttft_s"]
        assert one["decode_s"] == out["baseline"]["tpot_s"]
        assert one["prefill_speedup"] == 1.0 and one["decode_speedup"] == 1.0
        pts = sorted(sw["points"], key=lambda p: p["multiplier"])
        for a, b in zip(pts, pts[1:]):
            assert b["prefill_s"] <= a["prefill_s"] + 1e-12, (sw["axis"], a, b)
            assert b["decode_s"] <= a["decode_s"] + 1e-12, (sw["axis"], a, b)
        two = next(p for p in sw["points"] if p["multiplier"] == 2.0)
        axis = sw["axis"]
        sc2 = scn
        if axis == "compute":
            sc2 = replace(scn, chip=replace(scn.chip, freq_ghz=scn.chip.freq_ghz * 2.0))
        elif axis == "hbm_bw":
            from accel_dse.mem_catalog import parse_mem_id
            spec = parse_mem_id(scn.mem_id)
            sc2 = replace(scn, mem_id=replace(spec, rate_MTps=max(1, int(round(spec.rate_MTps * 2.0)))).id)
        elif axis == "interconnect":
            sc2 = replace(scn, link=replace(scn.link, GBps=scn.link.GBps * 2.0))
        elif axis == "vector":
            sc2 = replace(scn, chip=replace(scn.chip, vector_lanes=max(1, int(round(scn.chip.lanes * 2.0)))))
        elif axis == "sram":
            sc2 = replace(scn, chip=replace(scn.chip, sram_mib=scn.chip.sram_mib * 2.0,
                                            sram_port_Bpc=scn.chip.port_Bpc * 2.0,
                                            sram_port_Bpc_per_engine=None))
        rp2, rd2 = _eval_pair(sc2, 1, 512, 8)
        assert two["prefill_s"] == rp2.ttft
        assert two["decode_s"] == rd2.tpot
    assert out["upgrade_ranking"]["decode"][0]["axis"] == "hbm_bw"
    fat = _insight(_scn(batch=32), batch=32, prompt_len=2048, gen_len=8)
    assert fat["upgrade_ranking"]["prefill"][0]["axis"] == "compute"
    co = out["co_scaling"]
    assert co is not None and len(co["axes"]) == 2
    a, b = co["axes"]
    assert co["decode"]["speedup_both"] + 1e-12 >= max(co["decode"]["speedup_a"],
                                                       co["decode"]["speedup_b"])
    assert co["prefill"]["speedup_both"] + 1e-12 >= max(co["prefill"]["speedup_a"],
                                                        co["prefill"]["speedup_b"])
    chip_out = compute_roofline_insight(_scn(), chip="h100-sxm", multipliers=[1.0, 2.0],
                                        prompt_len=512, gen_len=8, batch=1)
    assert chip_out["chip"].startswith("H100-SXM")
    assert chip_out["baseline"]["fits_hbm"]
    for name, chip in CHIPS.items():
        assert (chip.freq_ghz, chip.sram_mib, chip.vector_lanes, chip.sram_port_Bpc) == snap[name]
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert out["summary_zh"] == s["summary_zh"]
    assert out["recommendations"]
    assert "ridge" in s["summary_zh"] or "HBM" in s["summary_zh"] or "ROI" in s["summary_zh"]
    assert a and b


def test_aliases_and_rejection():
    scn = _scn()
    alias = compute_roofline_insight(scn, batch_size=1, output_len=8, prompt_len=512,
                                     multipliers=[1.0, 2.0], axes=["hbm", "tensor"])
    assert alias["batch"] == 1 and alias["gen_len"] == 8
    assert alias["axes"] == ["hbm_bw", "compute"]
    bad = (
        {"multipliers": []}, {"multipliers": [0]}, {"multipliers": [-1]},
        {"axes": []}, {"axes": ["nope"]},
        {"batch": 0}, {"batch_size": -1}, {"prompt_len": 0}, {"gen_len": 0},
        {"output_len": -1}, {"tp": 0},
        {"dtype": "fp4"}, {"chip": "not-a-chip"},
        {"model": "not-a-model"},
        {"batch": 1, "batch_size": 2},
        {"gen_len": 8, "output_len": 16},
        {"multipliers": [True]},
    )
    for kw in bad:
        try:
            compute_roofline_insight(scn, **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        compute_roofline_insight(_scn("boltz-1"), multipliers=[1.0], prompt_len=128,
                                 gen_len=8, batch=1)
    except ValueError as exc:
        assert "autoregressive" in str(exc) or "LLM" in str(exc)
    else:
        raise AssertionError("a protein model must be rejected")
    try:
        compute_roofline_insight(_scn("wan2.1-14b"), multipliers=[1.0], prompt_len=128,
                                 gen_len=8, batch=1)
    except ValueError as exc:
        assert "autoregressive" in str(exc) or "LLM" in str(exc)
    else:
        raise AssertionError("a gen model must be rejected")
    try:
        compute_roofline_insight(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        compute_roofline_insight(_scn("not-a-model"), multipliers=[1.0])
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-8b",
                         "serving": {"batch": 1, "ctx": 512, "prompt": 512, "out_len": 8}},
            "multipliers": [1.0, 2.0], "prompt_len": 512, "gen_len": 8, "batch": 1}
    status, raw = serve.respond("POST", "/api/insight_roofline", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-8b" and payload["hash"]
    ref = compute_roofline_insight(_scn(), multipliers=[1.0, 2.0], prompt_len=512,
                                   gen_len=8, batch=1)
    assert payload["baseline"]["ttft_s"] == ref["baseline"]["ttft_s"]
    assert payload["baseline"]["tpot_ms"] == ref["baseline"]["tpot_ms"]
    omitted = serve.respond("POST", "/api/insight_roofline",
                            json.dumps({"multipliers": [1.0], "prompt_len": 128,
                                        "gen_len": 4, "batch": 1}).encode())
    assert omitted[0] == 200, omitted[1]
    omitted_payload = json.loads(omitted[1])
    assert omitted_payload["model_id"] == DEFAULT_MODEL
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"multipliers": []}',
        b'{"multipliers": [0]}',
        b'{"multipliers": [-1]}',
        b'{"batch": 0}',
        b'{"prompt_len": 0}',
        b'{"gen_len": 0}',
        b'{"tp": 0}',
        b'{"chip": "not-a-chip"}',
        b'{"axes": []}',
        b'{"axes": ["nope"]}',
        b'{"scenario": {"model": "boltz-1"}}',
        b'{"scenario": {"model": "wan2.1-14b"}}',
        b'{"scenario": {"model": "qwen3-8b", "serving": {"batch": -1}}}',
        b'{"scenario": NaN}',
        b'{"multipliers": [true]}',
        b'{"chip_preset": "not-a-chip"}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_roofline", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-roofline", "--model", "qwen3-8b",
         "--batch", "1", "--prompt-len", "512", "--gen-len", "8",
         "--multipliers", "1,2", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-8b"
    assert got["baseline"]["ttft_s"] == payload["baseline"]["ttft_s"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-roofline", "--model", "qwen3-8b",
         "--batch", "1", "--prompt-len", "512", "--gen-len", "8",
         "--multipliers", "1,2"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-8b" in human.stdout and "建议" in human.stdout and "TPOT" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-roofline", "--model", "not-a-model",
         "--multipliers", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    text = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-roofline", "--model", "boltz-1",
         "--multipliers", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert text.returncode == 2 and "error:" in text.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-roofline", "--model", "qwen3-8b",
         "--multipliers=-1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_roofline", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_roofline", data=b'{"multipliers": [-1]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_req, timeout=30)
            raise AssertionError("bad live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        protein_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_roofline",
            data=b'{"scenario": {"model": "boltz-1"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(protein_req, timeout=30)
            raise AssertionError("protein live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        default_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_roofline",
            data=json.dumps({"multipliers": [1.0], "prompt_len": 128,
                             "gen_len": 4, "batch": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(default_req, timeout=180) as resp:
            live_default = json.loads(resp.read().decode("utf-8"))
        chip_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_roofline",
            data=json.dumps({"scenario": {"model": "qwen3-8b"}, "chip": "b200",
                             "multipliers": [1.0], "prompt_len": 256,
                             "gen_len": 4, "batch": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(chip_req, timeout=180) as resp:
            live_chip = json.loads(resp.read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["model_id"] == "qwen3-8b"
    assert live["baseline"]["ttft_s"] == payload["baseline"]["ttft_s"]
    assert live_default["model_id"] == DEFAULT_MODEL
    assert live_chip["chip"].startswith("B200")


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

