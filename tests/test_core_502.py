"""0.502: Qwen3-VL-30B-A3B silu(gate)*up uses routed_plain_silu_product.

The two VL rows are pure routed-expert SwiGLU MoE. vec_kind stays empty.
Both rows stay outside the front 60. qwen3-30b-a3b and qwen3-30b-a3b-fp8
are the same routed width and stay unbound: they sit inside the front 60
(indexes 22 and 41) and billing them moves the pipe fingerprints and the
test_full_models_unchanged KPI hashes. The three Qwen3-Omni-30B-A3B rows
are a separate class with the same routed width and stay unbound.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops, head_ops
from accel_dse.core.model import (
    _apply_unbound_product_rule, _qwen3_vl_30b_ignore, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


WIDTH = 48 * 8 * 768
TEXT = ("qwen3-30b-a3b", "qwen3-30b-a3b-fp8")
VL = ("qwen3-vl-30b-a3b", "qwen3-vl-30b-a3b-fp8")
OMNI = (
    "qwen3-omni-30b-a3b",
    "qwen3-omni-30b-a3b-thinking",
    "qwen3-omni-30b-a3b-captioner",
)


def _gemm_sig(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _ffn_names(ops):
    keep = {"act", "mlp_mul", "expert_act", "expert_b.act"}
    out = []
    for o in ops:
        if o.kind == "comm":
            continue
        if o.name in keep or o.name.startswith(("mlp.", "moe.", "expert")):
            out.append(o.name)
    return tuple(out)


def _bare(m):
    return replace(m, layers=tuple(replace(L, product_rule="") for L in m.layers))


def _fpx(top):
    h = hashlib.sha256()
    for e in entries()[:60]:
        if e["id"].startswith("deepseek-v4"):
            continue
        for extra in ({}, {"chip": {"slc_mib": 256}}, {"chip": {"slc_mib": 256, "slc_policy": "lru"}},
                      {"layout": {"tp": 2}}):
            try:
                from accel_dse.core.evaluate import evaluate
                from accel_dse.core.scenario import Scenario
                h.update(json.dumps(evaluate(Scenario.from_dict({"model": e["id"], **top, **extra})).summary(),
                                    sort_keys=True, default=str).encode())
            except Exception as ex:  # noqa: BLE001
                h.update(type(ex).__name__.encode())
    return h.hexdigest()[:16]


def test_version_and_catalog_stay():
    assert __version__ == "0.547.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index("qwen3-vl-30b-a3b") == 335
    assert ids.index("qwen3-vl-30b-a3b-fp8") == 336
    assert ids.index("qwen3-30b-a3b") == 22
    assert ids.index("qwen3-30b-a3b-fp8") == 41
    assert all(mid not in ids[:60] for mid in VL)
    assert all(mid in ids[:60] for mid in TEXT)
    assert all(ids.index(mid) > 59 for mid in OMNI)
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40


def test_vl_rows_use_the_existing_routed_rule():
    """Both VL rows bill silu(gate)*up. vec_kind stays empty."""
    assert len(_qwen3_vl_30b_ignore()) == 293
    assert "qwen3_vl_30b" not in vr.FROZEN_PRODUCT_KINDS
    assert "glm5_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert vr.RULE_ROUTED_PLAIN == "routed_plain_silu_product"
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    rows = (
        ("qwen3-vl-30b-a3b", "Qwen/Qwen3-VL-30B-A3B-Instruct", "bf16", "bf16"),
        ("qwen3-vl-30b-a3b-fp8", "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8", "fp8", "fp8"),
    )
    for mid, hf, af, ew in rows:
        assert vr.UNBOUND_PRODUCT_RULES[mid] == vr.RULE_ROUTED_PLAIN
        m = get_model(mid)
        assert m.hf_id == hf
        assert m.vec_kind == ""
        assert all(L.vec_kind == "" and L.product_rule == vr.RULE_ROUTED_PLAIN for L in m.layers)
        assert m.hidden == 2048 and m.n_layers == 48 and not m.mtp_layers
        f0 = m.layers[0].ffn
        assert f0.kind == "moe" and f0.gated and f0.d_expert == 768 and f0.top_k == 8
        assert f0.n_experts == 128 and f0.n_shared == 0 and f0.d_shared == 0 and f0.d_ff == 0
        assert m.n_layers * f0.top_k * f0.d_expert == WIDTH
        assert vr.expert_failure("", vr.RULE_ROUTED_PLAIN, f0) == ""
        assert m.layers[0].attn_linears[0].n == 32 * 128
        assert m.layers[0].attn_linears[0].n != m.hidden
        assert m.layers[0].misc_params == 2 * 2048 + 2 * 128
        assert m.params() == 30_532_122_624
        assert m.param_check()["rel_err"] == 0.0
        assert m.vision.params == 538_631_408
        assert any(n.startswith("0.502:") for n in m.notes)
        ops = build_rank_ops(m, 0, ph, Shard())
        assert _ffn_names(ops) == ("moe.router", "expert.gate_up", "expert_act", "mlp_mul", "expert.down")
        by = {o.name: o for o in ops}
        bare = _bare(m)
        bare_ops = build_rank_ops(bare, 0, ph, Shard())
        bare_by = {o.name: o for o in bare_ops}
        assert _ffn_names(bare_ops) == ("moe.router", "expert.gate_up", "expert.down", "expert_act")
        assert _gemm_sig(ops) == _gemm_sig(bare_ops)
        assert by["mlp_mul"].vec == float(4096 * 8 * 768) and by["mlp_mul"].sfu == 0.0
        assert by["mlp_mul"].flops == 0.0 and by["mlp_mul"].a_fmt == af
        assert by["expert_act"].a_fmt == "bf16"
        assert by["expert_act"].vec == bare_by["expert_act"].vec == 4096 * 8 * 768 * 4
        assert by["expert_act"].sfu == bare_by["expert_act"].sfu == float(4096 * 8 * 768 * 2)
        assert by["attn_norm"].a_fmt == "bf16" and by["ffn_norm"].a_fmt == "bf16"
        assert "q_rms" not in by and "k_rms" not in by and "gelu" not in by
        assert by["expert.gate_up"].k == 2048 and by["expert.gate_up"].n == 2 * 768
        assert by["expert.down"].k == 768 and by["expert.down"].n == 2048
        assert by["expert.gate_up"].w_fmt == ew and by["expert.down"].w_fmt == ew
        assert by["moe.router"].w_fmt == "bf16"
        assert by["rope"].vec == bare_by["rope"].vec
        got = sum(next(o for o in build_rank_ops(m, li, one, Shard()) if o.name == "mlp_mul").vec
                  for li in range(m.n_layers))
        assert got == WIDTH
        head = {o.name: o for o in head_ops(m, ph, Shard())}
        assert head["final_norm"].a_fmt == "bf16" and head["final_norm"].sfu == 0.0
    m = get_model("qwen3-vl-30b-a3b")
    split = build_rank_ops(m, 0, ph, Shard(tp=2, ep=2))
    assert next(o for o in split if o.name == "mlp_mul").vec * 2 == 4096 * 8 * 768
    assert next(o for o in split if o.name == "expert.down").k == 768
    narrow = build_rank_ops(m, 0, ph, Shard(tp=2, etp=2))
    assert next(o for o in narrow if o.name == "mlp_mul").vec * 2 == 4096 * 8 * 768
    assert next(o for o in narrow if o.name == "expert.down").k == 384
    try:
        build_rank_ops(m, 0, ph, Shard(tp=2))
        raise AssertionError("tp without ep accepted")
    except ValueError as exc:
        assert "ep" in str(exc) and "tp" in str(exc)
    asked = replace(m, act_fmt="fp8")
    got = {o.name: o for o in build_rank_ops(asked, 0, ph, Shard())}
    assert got["mlp_mul"].a_fmt == "fp8" and got["expert_act"].a_fmt == "bf16"
    assert got["expert.gate_up"].a_fmt == "fp8" and got["expert.gate_up"].w_fmt == "bf16"
    assert got["attn_norm"].a_fmt == "bf16" and got["ffn_norm"].a_fmt == "bf16"
    rel = load_release(m.hf_id)
    cfg = _tc(rel["config"])
    try:
        from_release(m.id, m.hf_id, rel, {**cfg, "hidden_act": "gelu"})
        raise AssertionError("gelu accepted")
    except ValueError as exc:
        assert str(exc) == "qwen3 vl 30b hidden_act is not silu"
    shared = replace(m.layers[0], ffn=replace(m.layers[0].ffn, n_shared=1, d_shared=768))
    try:
        build_rank_ops(replace(m, layers=(shared,) + m.layers[1:]), 0, ph, Shard())
        raise AssertionError("shared expert accepted")
    except ValueError as exc:
        assert str(exc) == "routed silu product is not swiglu"


def test_text_and_omni_rows_stay_unbound():
    """Text rows are inside the front 60. Omni rows are a different class.

    Billing qwen3-30b-a3b-fp8 moves the default pipe fingerprint and the
    pipe fingerprint with DeepSeek-V4 removed, and both text rows move
    test_full_models_unchanged. They stay off UNBOUND_PRODUCT_RULES.
    Omni thinker text has the same routed width. model_type is
    qwen3_omni_moe_text, so the VL gate does not accept them.
    """
    ph = Phase("prefill", 1, 16, 0)
    for mid in TEXT:
        other = get_model(mid)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert other.vec_kind == ""
        assert other.layers[0].product_rule == ""
        assert other.layers[0].vec_kind == ""
        assert other.n_layers * other.layers[0].ffn.top_k * other.layers[0].ffn.d_expert == WIDTH
        assert vr.expert_failure("", vr.RULE_ROUTED_PLAIN, other.layers[0].ffn) == ""
        skipped = _apply_unbound_product_rule(other, _tc(load_release(other.hf_id)["config"]))
        assert skipped is other
        assert "mlp_mul" not in _ffn_names(build_rank_ops(other, 0, ph, Shard()))
    for mid in OMNI:
        other = get_model(mid)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        cfg = _tc(load_release(other.hf_id)["config"])
        assert cfg.get("model_type") == "qwen3_omni_moe_text"
        assert cfg.get("hidden_act") == "silu"
        assert cfg.get("intermediate_size") == 768
        assert other.vec_kind == ""
        assert other.layers[0].product_rule == ""
        assert other.n_layers * other.layers[0].ffn.top_k * other.layers[0].ffn.d_expert == WIDTH
        assert vr.expert_failure("", vr.RULE_ROUTED_PLAIN, other.layers[0].ffn) == ""
        skipped = _apply_unbound_product_rule(other, cfg)
        assert skipped is other
        assert "mlp_mul" not in _ffn_names(build_rank_ops(other, 0, ph, Shard()))
    for mid in ("glm-4.5", "glm-4.6"):
        other = get_model(mid)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert other.vec_kind != "glm5_swiglu"
        assert other.layers[0].product_rule == ""
        skipped = _apply_unbound_product_rule(other, _tc(load_release(other.hf_id)["config"]))
        assert skipped is other


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

