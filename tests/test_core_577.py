"""0.577: Bio-AI protein folding and genomics length scaling is real evaluate().

Every reported latency, throughput, HBM byte count and fits flag matches a
direct evaluate() after replacing workload.seq_len, serving.batch, layout.tp
or layout.sp. Longer sequences never decrease latency or HBM footprint.
Non-bio models and bad API bodies are HTTP 400.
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
from accel_dse.core.bio_insight import (DEFAULT_BATCHES, DEFAULT_COMPARE_MODELS,
                                        DEFAULT_GENOMICS_LENGTHS, DEFAULT_MODEL,
                                        DEFAULT_PROTEIN_LENGTHS, DEFAULT_SP,
                                        DEFAULT_TP, compute_bio_insight)
from accel_dse.core.catalog import entries
from accel_dse.core.evaluate import evaluate
from accel_dse.core.parallel import Layout
from accel_dse.core.scenario import Scenario, Serving, Workload
from accel_dse.core import vector_rules as vr
from tests import webstruct as W
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


ROOT = Path(__file__).resolve().parents[1]
LEN_GRID = (128, 256, 512)
GEN_LEN_GRID = (4096, 8192, 16384)
TP_GRID = (1, 2)
SP_GRID = (1, 2)
BATCH_GRID = (1, 2)
GENOMICS = "carbon-a-1.2b"
FOLD = "alphafold2"
COMPARE = ("boltz-1", "carbon-a-1.2b")


def _scn(mid: str = DEFAULT_MODEL, batch: int = 1) -> Scenario:
    return Scenario(model=mid, serving=Serving(phase="prefill", batch=batch, ctx=128,
                                               prompt=128, out_len=8))


def _eval(scn: Scenario, seq_len: int | None = None, batch: int | None = None,
          tp: int | None = None, sp: int | None = None, mid: str | None = None):
    base = scn if mid is None else replace(scn, model=mid)
    wl = base.workload if seq_len is None else replace(base.workload, seq_len=seq_len)
    sv = base.serving if batch is None else replace(base.serving, batch=batch)
    lay = base.layout
    if tp is not None or sp is not None:
        lay = Layout(pp=lay.pp, tp=lay.tp if tp is None else tp, dp=lay.dp,
                     ep=1, etp=1, sp=lay.sp if sp is None else sp)
    return evaluate(replace(base, workload=wl, serving=sv, layout=lay))


def _tight(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem


def _insight(scn: Scenario | None = None, **kw):
    args = {"lengths": list(LEN_GRID), "tp_grid": [1], "sp_grid": list(SP_GRID),
            "batches": list(BATCH_GRID)}
    args.update(kw)
    return compute_bio_insight(_scn() if scn is None else scn, **args)


def test_version_catalog_rules_and_shim():
    assert __version__ == "0.577.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert DEFAULT_MODEL == "boltz-1"
    assert DEFAULT_PROTEIN_LENGTHS == (128, 256, 384, 512, 768, 1024)
    assert DEFAULT_GENOMICS_LENGTHS == (2048, 4096, 8192, 16384, 32768)
    assert DEFAULT_TP == (1, 2, 4, 8)
    assert DEFAULT_SP == (1, 2, 4, 8)
    assert DEFAULT_BATCHES == (1, 2, 4, 8)
    assert DEFAULT_COMPARE_MODELS == ("alphafold2", "boltz-1", "protenix", "esmfold",
                                      "esm2-3b", "carbon-a-1.2b")
    assert "/api/insight_bio" in serve.POST_ROUTES
    slow = W.list_values(W.read(W.SHIM_JS), "slowRoutes")
    assert "/api/insight_bio" in slow
    assert "/api/insight_chip" in slow and "/api/insight_gen" in slow
    proc = subprocess.run(["node", "--check", str(ROOT / "web-static" / "pyodide-shim.js")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_engine_parity_monotonicity_and_compare():
    scn = _scn()
    out = _insight(scn)
    json.dumps(out, allow_nan=False)
    assert out["model_id"] == "boltz-1"
    assert out["domain"] == "protein" and out["regime"] == "pairformer"
    assert out["structure"] is True
    assert out["batch"] == 1 and out["seq_len"] == 512 and out["tp"] == 1
    base = _eval(scn)
    g = base.domain_summary()
    heavy = base.stages[base.heaviest_stage]
    t = heavy.time
    tight = _tight(base)
    assert out["baseline"]["total_s"] == base.latency
    assert out["baseline"]["batch_ms"] == g["batch_ms"]
    assert out["baseline"]["throughput"] == base.throughput
    assert out["baseline"]["seq_per_s"] == g["seq_per_s_card"]
    assert out["baseline"]["residues_per_s"] == g["residues_per_s_card"]
    assert out["baseline"]["fits_hbm"] is base.fits
    assert out["baseline"]["bound"] == base.bound
    assert out["baseline"]["seq_len"] == g["workload"]["seq_len"]
    assert out["baseline"]["hbm_need_gib"] == tight.dram_need / (1024.0 ** 3)
    assert out["baseline"]["compute_ms"] == t.t_compute * 1e3
    assert out["baseline"]["memory_ms"] == max(t.t_dram, t.t_slc) * 1e3
    assert out["baseline"]["comm_ms"] == t.t_link * 1e3
    if t.dram_bytes > 0.0:
        assert out["baseline"]["arithmetic_intensity"] == t.flops / t.dram_bytes
    sweep = out["length_sweep"]
    assert [r["seq_len"] for r in sweep] == list(LEN_GRID)
    lats = []
    hbms = []
    for row in sweep:
        r = _eval(scn, seq_len=row["seq_len"])
        gg = r.domain_summary()
        mem = _tight(r)
        assert row["total_s"] == r.latency
        assert row["residues_per_s"] == gg["residues_per_s_card"]
        assert row["fits_hbm"] is r.fits
        assert row["hbm_need_gib"] == mem.dram_need / (1024.0 ** 3)
        lats.append(row["total_s"])
        hbms.append(row["hbm_need_gib"])
    assert all(lats[i] < lats[i + 1] for i in range(len(lats) - 1)), lats
    assert all(hbms[i] < hbms[i + 1] for i in range(len(hbms) - 1)), hbms
    assert sweep[0]["scaling_exponent"] is None
    assert sweep[1]["scaling_exponent"] is not None
    for row in out["sp_sweep"]:
        r = _eval(scn, sp=row["sp"])
        assert row["total_s"] == r.latency
        assert row["fits_hbm"] is r.fits
        assert row["bound"] == r.bound
        if row["sp"] == 1:
            assert row["speedup_vs_baseline"] == 1.0
        else:
            assert row["total_s"] < out["baseline"]["total_s"]
    for row in out["batch_sweep"]:
        r = _eval(scn, batch=row["batch"])
        assert row["total_s"] == r.latency
        assert row["throughput"] == r.throughput
        assert row["fits_hbm"] is r.fits
    fit_n = out["max_fit_seq_len"]
    assert fit_n is not None
    ok = _eval(scn, seq_len=fit_n)
    assert ok.fits
    if fit_n < 65536:
        bad = _eval(scn, seq_len=fit_n + 1)
        assert not bad.fits
    sla = _insight(scn, target_latency_s=20.0)
    sla_n = sla["max_sla_seq_len"]
    assert sla_n is not None
    ok_sla = _eval(scn, seq_len=sla_n)
    assert ok_sla.fits and ok_sla.latency <= 20.0
    if sla_n < 65536:
        bad_sla = _eval(scn, seq_len=sla_n + 1)
        assert (not bad_sla.fits) or bad_sla.latency > 20.0
    fold = compute_bio_insight(_scn(FOLD), lengths=[128, 256], tp_grid=[1],
                               sp_grid=[1], batches=[1])
    fold_r = _eval(_scn(FOLD))
    assert fold["regime"] == "evoformer"
    assert fold["baseline"]["total_s"] == fold_r.latency
    assert fold["baseline"]["fits_hbm"] is fold_r.fits
    gen = compute_bio_insight(_scn(GENOMICS), lengths=list(GEN_LEN_GRID),
                              tp_grid=list(TP_GRID), sp_grid=[1], batches=[1])
    gen_r = _eval(_scn(GENOMICS))
    gg = gen_r.domain_summary()
    assert gen["domain"] == "genomics" and gen["regime"] == "genomics_lm"
    assert gen["baseline"]["total_s"] == gen_r.latency
    assert gen["baseline"]["bp_per_s"] == gg["bp_per_s_card"]
    assert gen["baseline"]["fits_hbm"] is gen_r.fits
    glats = []
    ghbms = []
    for row in gen["length_sweep"]:
        r = _eval(_scn(GENOMICS), seq_len=row["seq_len"])
        assert row["total_s"] == r.latency
        assert row["bp_per_s"] == r.domain_summary()["bp_per_s_card"]
        glats.append(row["total_s"])
        ghbms.append(row["hbm_need_gib"])
    assert all(glats[i] < glats[i + 1] for i in range(len(glats) - 1)), glats
    assert all(ghbms[i] < ghbms[i + 1] for i in range(len(ghbms) - 1)), ghbms
    for row in gen["tp_sweep"]:
        r = _eval(_scn(GENOMICS), tp=row["tp"])
        assert row["total_s"] == r.latency
        assert row["fits_hbm"] is r.fits
        if row["tp"] == 1:
            assert row["speedup_vs_baseline"] == 1.0
        else:
            assert row["total_s"] < gen["baseline"]["total_s"]
    cmp = _insight(scn, compare_models=list(COMPARE))
    ids = [row["model_id"] for row in cmp["model_comparison"]]
    assert ids == list(COMPARE)
    for row in cmp["model_comparison"]:
        mid = row["model_id"]
        native = _scn(mid)
        r = _eval(native, batch=cmp["batch"], sp=cmp["sp"])
        assert row["total_s"] == r.latency
        assert row["fits_hbm"] is r.fits
    s = out["summary"]
    assert s["headline"] and s["recommendation"] and s["summary_zh"]
    assert out["summary_zh"] == s["summary_zh"]
    assert out["recommendations"]
    assert "HBM" in s["summary_zh"] or "序列" in s["summary_zh"] or "DAP" in s["summary_zh"]


def test_aliases_and_rejection():
    scn = _scn()
    alias = compute_bio_insight(scn, seq_lens=[128, 256], batch_sizes=[1],
                                tp_grid=[1], sp_grid=[1], length=256, batch_size=1)
    assert alias["seq_len"] == 256 and alias["batch"] == 1
    assert 128 in alias["lengths"] and 256 in alias["lengths"]
    bad = (
        {"lengths": []}, {"lengths": [0]}, {"lengths": [-1]},
        {"seq_lens": [0]}, {"tp_grid": []}, {"tp_grid": [0]},
        {"sp_grid": []}, {"sp_grid": [0]},
        {"batches": []}, {"batches": [0]}, {"batch_sizes": [-1]},
        {"seq_len": 0}, {"length": -1}, {"residues": 0}, {"bp": -1},
        {"batch_size": 0}, {"tp": 0}, {"sp": 0},
        {"recycles": 0}, {"diff_steps": 0}, {"msa": -1}, {"samples": 0},
        {"target_latency_s": 0}, {"fold_slo_s": -1},
        {"seq_len": 128, "length": 256},
        {"target_latency_s": 10.0, "fold_slo_s": 20.0},
        {"lengths": [True]}, {"compare_models": []},
        {"compare_models": ["not-a-model"]},
        {"compare_models": [1]},
        {"compare_models": ["qwen3-8b"]},
        {"dtype": "fp4"}, {"tp": 2},
    )
    for kw in bad:
        try:
            compute_bio_insight(scn, **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    try:
        compute_bio_insight(_scn("qwen3-8b"), lengths=[128], tp_grid=[1],
                            sp_grid=[1], batches=[1])
    except ValueError as exc:
        assert "protein" in str(exc) or "genomics" in str(exc)
    else:
        raise AssertionError("a pure LLM must be rejected")
    try:
        compute_bio_insight(_scn("qwen3-vl-8b"), lengths=[128], tp_grid=[1],
                            sp_grid=[1], batches=[1])
    except ValueError as exc:
        assert "protein" in str(exc) or "genomics" in str(exc)
    else:
        raise AssertionError("a VLM must be rejected")
    try:
        compute_bio_insight(_scn("wan2.1-14b"), lengths=[128], tp_grid=[1],
                            sp_grid=[1], batches=[1])
    except ValueError as exc:
        assert "protein" in str(exc) or "genomics" in str(exc)
    else:
        raise AssertionError("a gen model must be rejected")
    try:
        compute_bio_insight(_scn("omniasr-ctc-1b-v2"), lengths=[128], tp_grid=[1],
                            sp_grid=[1], batches=[1])
    except ValueError as exc:
        assert "protein" in str(exc) or "genomics" in str(exc)
    else:
        raise AssertionError("an ASR model must be rejected")
    try:
        compute_bio_insight(object())
    except ValueError as exc:
        assert "Scenario" in str(exc)
    else:
        raise AssertionError("a non-scenario must be rejected")
    try:
        compute_bio_insight(_scn("not-a-model"), lengths=[128], tp_grid=[1],
                            sp_grid=[1], batches=[1])
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("an unknown model must be rejected")
    try:
        compute_bio_insight(_scn(GENOMICS), lengths=[1024], tp_grid=[1],
                            sp_grid=[1], batches=[1], recycles=2)
    except ValueError as exc:
        assert "recycles" in str(exc)
    else:
        raise AssertionError("recycles on a genomics model must be rejected")


def test_api_cli_and_live_http():
    body = {"scenario": {"model": "boltz-1",
                         "serving": {"batch": 1, "ctx": 128, "prompt": 128, "out_len": 8}},
            "lengths": [128, 256, 512], "tp_grid": [1], "sp_grid": [1, 2],
            "batches": [1]}
    status, raw = serve.respond("POST", "/api/insight_bio", json.dumps(body).encode())
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["model_id"] == "boltz-1" and payload["hash"]
    ref = compute_bio_insight(_scn(), lengths=[128, 256, 512], tp_grid=[1],
                              sp_grid=[1, 2], batches=[1])
    assert payload["baseline"]["total_s"] == ref["baseline"]["total_s"]
    assert payload["baseline"]["residues_per_s"] == ref["baseline"]["residues_per_s"]
    omitted = serve.respond("POST", "/api/insight_bio",
                            json.dumps({"lengths": [256], "tp_grid": [1], "sp_grid": [1],
                                        "batches": [1]}).encode())
    assert omitted[0] == 200, omitted[1]
    omitted_payload = json.loads(omitted[1])
    assert omitted_payload["model_id"] == DEFAULT_MODEL
    assert omitted_payload["regime"] == "pairformer"
    gen_body = {"scenario": {"model": GENOMICS},
                "lengths": [8192, 16384], "tp_grid": [1, 2], "sp_grid": [1],
                "batches": [1]}
    status, raw = serve.respond("POST", "/api/insight_bio", json.dumps(gen_body).encode())
    assert status == 200, raw
    gen_payload = json.loads(raw)
    assert gen_payload["model_id"] == GENOMICS and gen_payload["baseline"]["bp_per_s"]
    cmp_status, cmp_raw = serve.respond(
        "POST", "/api/insight_bio",
        json.dumps({"scenario": {"model": "boltz-1"},
                    "lengths": [256], "tp_grid": [1], "sp_grid": [1],
                    "batches": [1], "compare": True}).encode())
    assert cmp_status == 200, cmp_raw
    cmp_payload = json.loads(cmp_raw)
    assert [row["model_id"] for row in cmp_payload["model_comparison"]] == list(DEFAULT_COMPARE_MODELS)
    bad = (
        b"[]", b"{", b"null", b'"x"', b"\xff\xfe",
        b'{"scenario": {"model": "not-a-model"}}',
        b'{"nope": 1}',
        b'{"lengths": []}',
        b'{"lengths": [0]}',
        b'{"lengths": [-1]}',
        b'{"tp_grid": [0]}',
        b'{"sp_grid": [0]}',
        b'{"batches": [0]}',
        b'{"batch_size": 0}',
        b'{"seq_len": 0}',
        b'{"tp": 2}',
        b'{"target_latency_s": 0}',
        b'{"compare_models": []}',
        b'{"compare_models": ["not-a-model"]}',
        b'{"compare_models": ["qwen3-8b"]}',
        b'{"scenario": {"model": "qwen3-8b"}}',
        b'{"scenario": {"model": "qwen3-vl-8b"}}',
        b'{"scenario": {"model": "wan2.1-14b"}}',
        b'{"scenario": {"model": "boltz-1", "serving": {"batch": -1}}}',
        b'{"scenario": {"model": "boltz-1", "layout": {"tp": "2"}}}',
        b'{"scenario": NaN}',
        b'{"lengths": [true]}',
        b'{"chip_preset": "not-a-chip"}',
    )
    for raw_body in bad:
        status, raw = serve.respond("POST", "/api/insight_bio", raw_body)
        assert status == 400, (raw_body, status, raw)
        assert b"500" not in raw[:20]
        json.loads(raw)
    proc = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-bio", "--model", "boltz-1",
         "--batch", "1", "--lengths", "128,256,512", "--tp-grid", "1", "--sp-grid", "1,2",
         "--batches", "1", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["model_id"] == "boltz-1"
    assert got["baseline"]["total_s"] == payload["baseline"]["total_s"]
    human = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-bio", "--model", "boltz-1",
         "--batch", "1", "--lengths", "128,256", "--tp-grid", "1", "--sp-grid", "1",
         "--batches", "1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert human.returncode == 0, human.stderr
    assert "boltz-1" in human.stdout and "建议" in human.stdout and "residues/s" in human.stdout
    missing = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-bio", "--model", "not-a-model",
         "--lengths", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert missing.returncode == 2 and "error:" in missing.stderr
    text = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-bio", "--model", "qwen3-8b",
         "--lengths", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert text.returncode == 2 and "error:" in text.stderr
    gen = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-bio", "--model", "wan2.1-14b",
         "--lengths", "128"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert gen.returncode == 2 and "error:" in gen.stderr
    zero = subprocess.run(
        [sys.executable, "-m", "accel_dse.cli", "insight-bio", "--model", "boltz-1",
         "--lengths=-1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert zero.returncode == 2 and "error:" in zero.stderr
    srv = serve.Server(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_bio", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                assert resp.status == 200
                live = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise AssertionError(exc.read().decode("utf-8", "replace")[:500]) from None
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_bio", data=b'{"lengths": [-1]}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad_req, timeout=30)
            raise AssertionError("bad live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        llm_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_bio",
            data=b'{"scenario": {"model": "qwen3-8b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(llm_req, timeout=30)
            raise AssertionError("pure-LLM live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        dit_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_bio",
            data=b'{"scenario": {"model": "wan2.1-14b"}}',
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(dit_req, timeout=30)
            raise AssertionError("gen live body must be 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            json.loads(exc.read().decode("utf-8"))
        default_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_bio",
            data=json.dumps({"lengths": [256], "tp_grid": [1], "sp_grid": [1],
                             "batches": [1]}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(default_req, timeout=180) as resp:
            live_default = json.loads(resp.read().decode("utf-8"))
        gen_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_bio", data=json.dumps(gen_body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(gen_req, timeout=180) as resp:
            live_gen = json.loads(resp.read().decode("utf-8"))
        cmp_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/insight_bio",
            data=json.dumps({"scenario": {"model": "boltz-1"},
                             "lengths": [256], "tp_grid": [1], "sp_grid": [1],
                             "batches": [1], "compare": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(cmp_req, timeout=180) as resp:
            live_cmp = json.loads(resp.read().decode("utf-8"))
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["model_id"] == "boltz-1"
    assert live["baseline"]["total_s"] == payload["baseline"]["total_s"]
    assert live_default["model_id"] == DEFAULT_MODEL
    assert live_gen["model_id"] == GENOMICS
    assert live_cmp["model_comparison"]


def test_z_fingerprints():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
