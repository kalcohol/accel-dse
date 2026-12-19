"""0.559: power / energy / TCO insight is real evaluate() + energy_report() + eval_tco().

Every reported watt, J/tok, tok/s/W, breakdown joule and $/1M token matches a
direct engine call after replacing serving.batch or chip.freq_ghz. J/tok and
$/1M fall as batch grows on the default qwen3-8b point. Higher $/kWh raises
OpEx. Bad API bodies are HTTP 400.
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
from accel_dse.core.energy import EnergyTable, apply_energy_preset, energy_report
from accel_dse.core.evaluate import evaluate
from accel_dse.core.power_tco_insight import (DEFAULT_BATCHES, DEFAULT_COST_PRESET,
                                              DEFAULT_ELECTRICITY, DEFAULT_ENERGY_PRESET,
                                              DEFAULT_FREQ_SCALES, DEFAULT_LIFE_YEARS,
                                              DEFAULT_MODEL, DEFAULT_TCO_PRESET, DEFAULT_TDP_W,
                                              DEFAULT_UTILS, compute_power_tco_insight)
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core.tco import eval_tco
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
BATCH_GRID = (1, 4, 16)
FREQ_GRID = (0.5, 1.0)
KWH_GRID = (0.0546, 0.1385)
UTIL_GRID = (0.5, 1.0)
LIFE_GRID = (4.0, 6.0)
TCO_SPEC = {"preset": DEFAULT_TCO_PRESET, "cost": DEFAULT_COST_PRESET}


def _scn(mid: str = DEFAULT_MODEL, batch: int = 1, ctx: int = 128, prompt: int = 128,
         out_len: int = 32) -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="decode", batch=batch, ctx=ctx,
                                               prompt=prompt, out_len=out_len))


def _table() -> EnergyTable:
    return EnergyTable.from_dict(apply_energy_preset(
        {"energy_preset": DEFAULT_ENERGY_PRESET, "tdp_W": DEFAULT_TDP_W}))


def _eval_point(scn: Scenario, batch: int | None = None, freq_ghz: float | None = None,
                tco_over: dict | None = None):
    sv = scn.serving
    b = sv.batch if batch is None else batch
    chip = scn.chip if freq_ghz is None else replace(scn.chip, freq_ghz=float(freq_ghz))
    base = replace(scn, chip=chip, serving=replace(sv, batch=b))
    dec = evaluate(replace(base, serving=replace(base.serving, phase="decode")))
    pre = evaluate(replace(base, serving=replace(base.serving, phase="prefill")))
    table = _table()
    ed = energy_report(dec, table)
    ep = energy_report(pre, table)
    spec = dict(TCO_SPEC)
    if tco_over:
        spec.update(tco_over)
    tco = eval_tco(spec, scn=replace(base, serving=replace(base.serving, phase="decode")),
                   r=dec, energy=ed, die_mm2=dec.shoreline.get("die_mm2"),
                   unit=ed.get("unit") or "token")
    return dec, pre, ed, ep, tco


def _insight(scn: Scenario | None = None, **kw):
    args = {"batches": list(BATCH_GRID), "freq_scales": list(FREQ_GRID),
            "electricity_prices": list(KWH_GRID), "utils": list(UTIL_GRID),
            "life_years_list": list(LIFE_GRID)}
    args.update(kw)
    return compute_power_tco_insight(_scn() if scn is None else scn, **args)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.561.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 34
    assert DEFAULT_MODEL == "qwen3-8b"
    assert DEFAULT_BATCHES == (1, 2, 4, 8, 16, 32, 64)
    assert DEFAULT_FREQ_SCALES == (0.5, 0.75, 1.0, 1.25)
    assert DEFAULT_ENERGY_PRESET == "tpuv4i_7nm"
    assert DEFAULT_TDP_W == 700.0
    assert DEFAULT_TCO_PRESET == "accel_2026"
    assert DEFAULT_COST_PRESET == "n5_cowos_s"
    assert DEFAULT_ELECTRICITY == (0.0546, 0.0891, 0.1385)
    assert DEFAULT_UTILS == (0.5, 0.75, 1.0)
    assert DEFAULT_LIFE_YEARS == (4.0, 5.0, 6.0)
    assert "/api/insight_power_tco" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_power_tco" in slow
    assert "/api/insight_sram" in slow and "/api/insight_pd" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_monotonicity_knee_and_sensitivity():
    scn = _scn()
    out = _insight(scn)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == DEFAULT_MODEL
    assert out["batch"] == 1 and out["prompt"] == 128 and out["output_len"] == 32
    dec, pre, ed, ep, tco = _eval_point(scn)
    cards = scn.layout.cards
    assert out["baseline"]["tpot_ms"] == dec.tpot * 1e3
    assert out["baseline"]["ttft_ms"] == pre.ttft * 1e3
    assert out["baseline"]["decode_tok_s"] == dec.throughput
    assert out["baseline"]["prefill_tok_s"] == pre.throughput
    assert out["baseline"]["avg_W"] == ed["avg_W_per_card"]
    assert out["baseline"]["energy_j_per_tok"] == ed["J_per_unit"]
    assert out["baseline"]["prefill_j_per_prompt_tok"] == ep["J_per_unit"]
    assert out["baseline"]["tok_s_per_W"] == dec.throughput / (ed["avg_W_per_card"] * cards)
    assert out["baseline"]["tdp_util_pct"] == ed["avg_W_per_card"] / DEFAULT_TDP_W * 100.0
    assert out["baseline"]["usd_per_Mtok"] == tco["usd_per_Munit"]
    assert out["baseline"]["tco_share"] == tco["share"]
    assert out["breakdown"]["J"] == ed["breakdown"]["J"]
    assert out["breakdown"]["mac"] == ed["breakdown"]["J"]["mac"]
    assert out["breakdown"]["dram"] == ed["breakdown"]["J"]["dram"]
    assert out["breakdown"]["sram"] == ed["breakdown"]["J"]["sram"]
    sweep = out["batch_sweep"]
    assert [r["batch"] for r in sweep] == sorted(r["batch"] for r in sweep)
    joule = []
    usd = []
    tok = []
    for row in sweep:
        d, p, e, epre, tc = _eval_point(scn, batch=row["batch"])
        assert row["tpot_ms"] == d.tpot * 1e3
        assert row["ttft_ms"] == p.ttft * 1e3
        assert row["decode_tok_s"] == d.throughput
        assert row["prefill_tok_s"] == p.throughput
        assert row["avg_W"] == e["avg_W_per_card"]
        assert row["energy_j_per_tok"] == e["J_per_unit"]
        assert row["prefill_j_per_prompt_tok"] == epre["J_per_unit"]
        assert row["usd_per_Mtok"] == tc["usd_per_Munit"]
        assert row["usd_per_M_opex"] == tc["usd_per_Munit"] * tc["share"]["energy"]
        capex = tc["share"]["package"] + tc["share"]["memory"] + tc["share"]["system"]
        assert row["usd_per_M_capex"] == tc["usd_per_Munit"] * capex
        assert row["breakdown"]["J"] == e["breakdown"]["J"]
        joule.append(row["energy_j_per_tok"])
        usd.append(row["usd_per_Mtok"])
        tok.append(row["decode_tok_s"])
    assert all(joule[i] >= joule[i + 1] - 1e-12 for i in range(len(joule) - 1)), joule
    assert all(usd[i] >= usd[i + 1] - 1e-12 for i in range(len(usd) - 1)), usd
    assert all(tok[i] <= tok[i + 1] + 1e-12 for i in range(len(tok) - 1)), tok
    assert sweep[-1]["energy_j_per_tok"] < sweep[0]["energy_j_per_tok"]
    assert sweep[-1]["usd_per_Mtok"] < sweep[0]["usd_per_Mtok"]
    assert out["energy_optimal"]["batch"] == 16
    assert out["cost_optimal"]["batch"] == 16
    assert out["summary"]["energy_optimal_batch"] == 16
    assert out["summary"]["cost_optimal_batch"] == 16
    sla = _insight(scn, max_tpot_ms=80.0)
    assert sla["energy_optimal"]["batch"] in (1, 4)
    assert sla["energy_optimal"]["tpot_ms"] <= 80.0
    for row in out["freq_sweep"]:
        d, p, e, _, tc = _eval_point(scn, freq_ghz=row["freq_ghz"])
        assert row["tpot_ms"] == d.tpot * 1e3
        assert row["ttft_ms"] == p.ttft * 1e3
        assert row["decode_tok_s"] == d.throughput
        assert row["avg_W"] == e["avg_W_per_card"]
        assert row["energy_j_per_tok"] == e["J_per_unit"]
        assert row["usd_per_Mtok"] == tc["usd_per_Munit"]
        assert row["tok_s_per_W"] == d.throughput / (e["avg_W_per_card"] * cards)
    lo = next(r for r in out["freq_sweep"] if r["freq_ghz"] == 0.5)
    hi = next(r for r in out["freq_sweep"] if r["freq_ghz"] == 1.0)
    assert lo["avg_W"] < hi["avg_W"]
    assert any(r["pareto_optimal"] for r in out["freq_sweep"])
    elec = out["tco_sensitivity"]["electricity"]
    assert [r["value"] for r in elec] == list(KWH_GRID)
    for row in elec:
        _, _, _, _, tc = _eval_point(scn, tco_over={"usd_per_kWh": row["value"]})
        assert row["usd_per_Mtok"] == tc["usd_per_Munit"]
        assert row["opex_share"] == tc["share"]["energy"]
        assert row["usd_per_M_opex"] == tc["usd_per_Munit"] * tc["share"]["energy"]
    assert elec[1]["usd_per_Mtok"] > elec[0]["usd_per_Mtok"]
    assert elec[1]["opex_share"] > elec[0]["opex_share"]
    lives = out["tco_sensitivity"]["life_years"]
    for row in lives:
        _, _, _, _, tc = _eval_point(scn, tco_over={"life_years": row["value"]})
        assert row["usd_per_Mtok"] == tc["usd_per_Munit"]
        assert row["capex_share"] == (tc["share"]["package"] + tc["share"]["memory"]
                                      + tc["share"]["system"])
    assert lives[0]["usd_per_Mtok"] > lives[1]["usd_per_Mtok"]
    assert lives[0]["capex_share"] > lives[1]["capex_share"]
    utils = out["tco_sensitivity"]["util"]
    for row in utils:
        _, _, _, _, tc = _eval_point(scn, tco_over={"util": row["value"]})
        assert row["usd_per_Mtok"] == tc["usd_per_Munit"]
    assert utils[0]["usd_per_Mtok"] > utils[1]["usd_per_Mtok"]
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert out["recommendations"]
    assert "J/tok" in s["summary_zh"] or "tok/s" in s["summary_zh"]


def test_aliases_and_rejection():
    scn = _scn()
    alias = compute_power_tco_insight(scn, batch_sizes=[1, 4], freq_ghz_list=[0.5, 1.0],
                                      batch_size=1, prompt_len=128, gen_len=32, output_len=32,
                                      electricity_prices=[0.0891], utils=[1.0],
                                      life_years_list=[5.0])
    assert alias["batch"] == 1
    assert 1 in alias["batches"] and 4 in alias["batches"]
    assert alias["freq_ghz_list"] == [0.5, 1.0]
    bad = (
        {"batches": []}, {"batches": [0]}, {"batches": [-1]},
        {"batch_sizes": [0]}, {"freq_scales": []}, {"freq_scales": [0]},
        {"freq_scales": [-0.5]}, {"freq_ghz_list": [0]}, {"freq_ghz_list": [-1]},
        {"power_caps": []}, {"power_caps": [0]}, {"power_caps": [-1]},
        {"batch_size": 0}, {"batch_size": -1}, {"prompt_len": 0},
        {"gen_len": 0}, {"output_len": -1},
        {"usd_per_kWh": 0}, {"usd_per_kWh": -0.1},
        {"life_years": 0}, {"life_years": -1},
        {"util": 0}, {"util": 1.5}, {"tdp_W": 0}, {"tdp_W": -1},
        {"electricity_prices": []}, {"electricity_prices": [0]},
        {"utils": []}, {"utils": [0]}, {"life_years_list": []}, {"life_years_list": [0]},
        {"max_tpot_ms": 0}, {"max_ttft_ms": -1},
        {"batches": [1], "batch_sizes": [2]},
        {"freq_scales": [1.0], "freq_ghz_list": [1.0]},
        {"gen_len": 32, "output_len": 16},
        {"batches": [True]}, {"freq_scales": [True]},
        {"energy_preset": "not-a-preset"},
    )
    base_kw = {"batches": [1], "freq_scales": [1.0], "electricity_prices": [0.0891],
               "utils": [1.0], "life_years_list": [5.0]}
    for kw in bad:
        merged = {**base_kw, **kw}
        try:
            compute_power_tco_insight(scn, **merged)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        compute_power_tco_insight(_scn("wan2.1-1.3b"), batches=[1], freq_scales=[1.0],
                                  electricity_prices=[0.0891], utils=[1.0],
                                  life_years_list=[5.0])
    except ValueError as exc:
        assert "autoregressive" in str(exc)
    else:
        raise AssertionError("a non-LLM must be rejected")
    try:
        compute_power_tco_insight(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        compute_power_tco_insight(_scn("not-a-model"), batches=[1], freq_scales=[1.0],
                                  electricity_prices=[0.0891], utils=[1.0],
                                  life_years_list=[5.0])
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "qwen3-8b",
                         "serving": {"batch": 1, "ctx": 128, "prompt": 128, "out_len": 32}},
            "batches": [1, 4, 16], "freq_scales": [0.5, 1.0],
            "electricity_prices": [0.0546, 0.1385], "utils": [0.5, 1.0],
            "life_years_list": [4.0, 6.0]}
    status, raw = serve.respond("POST", "/api/insight_power_tco", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "qwen3-8b" and payload["hash"]
    ref = _insight(_scn())
    assert payload["baseline"]["tpot_ms"] == ref["baseline"]["tpot_ms"]
    assert payload["baseline"]["avg_W"] == ref["baseline"]["avg_W"]
    assert payload["baseline"]["usd_per_Mtok"] == ref["baseline"]["usd_per_Mtok"]
    omitted = serve.respond("POST", "/api/insight_power_tco",
                            json.dumps({"batches": [1], "freq_scales": [1.0],
                                        "electricity_prices": [0.0891], "utils": [1.0],
                                        "life_years_list": [5.0],
                                        "batch_size": 1, "prompt_len": 128,
                                        "gen_len": 32}).encode())
    assert omitted[0] == 200, omitted[1]
    assert json.loads(omitted[1])["model_id"] == DEFAULT_MODEL
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"batches": []}',
        b'{"batches": [0]}',
        b'{"batches": [-8]}',
        b'{"freq_scales": []}',
        b'{"freq_scales": [0]}',
        b'{"freq_ghz_list": [0]}',
        b'{"power_caps": [0]}',
        b'{"batch_size": 0}',
        b'{"prompt_len": 0}',
        b'{"gen_len": 0}',
        b'{"usd_per_kWh": 0}',
        b'{"life_years": 0}',
        b'{"util": 0}',
        b'{"tdp_W": 0}',
        b'{"electricity_prices": [0]}',
        b'{"scenario": {"model": "wan2.1-1.3b", "serving": {"phase": "prefill", "batch": 1, "prompt": 8}}}',
        b'{"scenario": {"model": "qwen3-8b", "serving": {"batch": -1}}}',
        b'{"scenario": {"model": "qwen3-8b", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
        b'{"batches": [true]}',
        b'{"freq_scales": [true]}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_power_tco", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-power-tco", "--model", "qwen3-8b",
         "--ctx", "128", "--prompt", "128", "--out-len", "32", "--batch", "1",
         "--batches", "1,4,16", "--freq-scales", "0.5,1", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "qwen3-8b"
    assert got["baseline"]["tpot_ms"] == payload["baseline"]["tpot_ms"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-power-tco", "--model", "qwen3-8b",
         "--ctx", "128", "--prompt", "128", "--out-len", "32", "--batch", "1",
         "--batches", "1,16", "--freq-scales", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "qwen3-8b" in human.stdout and "建议" in human.stdout and "tok/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-power-tco", "--model", "not-a-model",
         "--batches", "1", "--freq-scales", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-power-tco", "--model", "qwen3-8b",
         "--batches", "0", "--freq-scales", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_power_tco", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_power_tco", data=b'{"batches": [0]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_req, timeout=30)
            raise AssertionError("bad live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["model_id"] == "qwen3-8b"
    assert live["baseline"]["tpot_ms"] == payload["baseline"]["tpot_ms"]
    assert live["summary"]["cost_optimal_batch"] == payload["summary"]["cost_optimal_batch"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

