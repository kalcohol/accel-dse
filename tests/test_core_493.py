"""0.493: Qwen3.5-9B silu(gate)*up uses dense_silu_product.

The row is dense, hidden_act silu, 32 * 12288. vec_kind stays empty.
The row is outside the front 60 and is not moved. The product is the
main-stack MLP width. The one MTP layer stays unbound. Block RMSNorm,
q/k RMSNorm, mRoPE, the attention output gate, and the vision tower
stay on the historical path. No new vec_kind. Same-width clones stay
unbound. glm-4.5 / glm-4.6 stay unbound. jais3_swiglu stays the 32B rows.
0.494 bills jais-3-3.7b and jais-3-3.7b-fp8, so this test no longer
treats those rows as unbound. 0.495 bills the three OLMo-3 7B rows,
so this test no longer treats them as unbound.
"""
from __future__ import annotations

from dataclasses import replace

from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops, head_ops
from accel_dse.core import vector_rules as vr


def _gemm_sig(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count)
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


def test_qwen35_9b_bills_dense_product_by_existing_rule():
    """0.493: Qwen3.5-9B silu(gate)*up uses the existing dense_silu_product."""
    from accel_dse.core.model import (
        _apply_unbound_product_rule, _bill_qwen35_9b_product, _tc, from_release, load_release)

    width = 32 * 12288
    assert width == 393_216
    assert vr.UNBOUND_PRODUCT_RULES["qwen3.5-9b"] == vr.RULE_DENSE
    assert "qwen35_9b" not in vr.FROZEN_PRODUCT_KINDS
    assert "jais3_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert "qwen3.5-9b" not in vr.JAIS3_IDS
    ids = [e["id"] for e in entries()]
    assert ids.index("qwen3.5-9b") == 184
    assert "qwen3.5-9b" not in ids[:60]
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    flops_expect = 32 * (2 * 4096 * 4096 * (2 * 12288) + 2 * 4096 * 12288 * 4096)
    assert flops_expect == 39.582418599936 * 1e12
    m = get_model("qwen3.5-9b")
    assert m.hf_id == "Qwen/Qwen3.5-9B"
    assert m.vec_kind == ""
    assert all(L.vec_kind == "" and L.product_rule == vr.RULE_DENSE for L in m.layers)
    assert len(m.mtp_layers) == 1
    assert m.mtp_layers[0].product_rule == "" and m.mtp_layers[0].vec_kind == ""
    assert m.hidden == 4096 and m.n_layers == 32 and m.max_ctx == 262144
    assert m.layers[0].ffn.d_ff == 12288 and m.layers[0].ffn.kind == "dense"
    assert m.layers[0].core.kind == "linear" and m.layers[3].core.kind == "gqa"
    assert m.layers[3].attn_linears[0].n == 16 * 256 * 2
    assert m.layers[3].attn_linears[0].n != m.hidden
    assert m.layers[3].misc_params == 2 * 4096 + 2 * 256
    assert m.layers[0].misc_params == 8192 * 4 + 2 * 32 + 128 + 2 * 4096
    assert m.act_fmt == "bf16" and m.quantized_release is False
    assert m.kv_fmt == "bf16"
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.fmt("lin_ba").fmt == "bf16"
    assert m.params() == 8_953_803_264
    assert m.param_check()["rel_err"] == 0.0
    assert m.release_bytes == 17_907_614_208
    assert any(n.startswith("0.493:") for n in m.notes)
    aliased = get_model("Qwen/Qwen3.5-9B")
    assert aliased.id == "qwen3.5-9b" and aliased.layers[0].product_rule == vr.RULE_DENSE
    ops = build_rank_ops(m, 0, ph, Shard())
    assert _ffn_names(ops) == ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
    by = {o.name: o for o in ops}
    assert by["mlp_mul"].vec == float(4096 * 12288) and by["mlp_mul"].sfu == 0.0
    assert by["mlp_mul"].a_fmt == "bf16" and by["mlp_mul"].flops == 0.0
    assert by["act"].a_fmt == "bf16"
    assert by["act"].vec == 4096 * 12288 * 4
    assert by["act"].sfu == float(4096 * 12288 * 2)
    assert by["attn_norm"].a_fmt == "bf16" and by["ffn_norm"].a_fmt == "bf16"
    assert by["attn_norm"].sfu == 4096 and by["ffn_norm"].sfu == 4096
    assert "q_rms" not in by and "k_rms" not in by and "gelu" not in by
    assert by["mlp.gate_up"].k == 4096 and by["mlp.gate_up"].n == 2 * 12288
    assert by["mlp.down"].k == 12288 and by["mlp.down"].n == 4096
    assert by["mlp.gate_up"].w_fmt == "bf16" and by["mlp.down"].w_fmt == "bf16"
    full = build_rank_ops(m, 3, ph, Shard())
    assert _ffn_names(full) == ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
    assert {o.name: o for o in full}["mlp_mul"].vec == float(4096 * 12288)
    bare = replace(m, layers=tuple(replace(L, product_rule="") for L in m.layers))
    bare_ops = build_rank_ops(bare, 0, ph, Shard())
    assert _gemm_sig(ops) == _gemm_sig(bare_ops)
    assert _ffn_names(bare_ops) == ("mlp.gate_up", "mlp.down", "act")
    full_by = {o.name: o for o in full}
    bare_full = {o.name: o for o in build_rank_ops(bare, 3, ph, Shard())}
    assert full_by["rope"].vec == bare_full["rope"].vec
    assert by["mlp.gate_up"].w_bits == {o.name: o for o in bare_ops}["mlp.gate_up"].w_bits
    got = sum(next(o for o in build_rank_ops(m, li, one, Shard()) if o.name == "mlp_mul").vec
              for li in range(m.n_layers))
    assert got == width
    flops = 0.0
    bare_flops = 0.0
    for li in range(m.n_layers):
        flops += sum(o.flops for o in build_rank_ops(m, li, ph, Shard())
                     if o.kind == "gemm" and o.name.startswith("mlp."))
        bare_flops += sum(o.flops for o in build_rank_ops(bare, li, ph, Shard())
                          if o.kind == "gemm" and o.name.startswith("mlp."))
    assert flops == bare_flops == flops_expect
    mtp_names = _ffn_names(build_rank_ops(m, 0, one, Shard(), layer=m.mtp_layers[0]))
    assert "mlp_mul" not in mtp_names
    assert mtp_names == ("mlp.gate_up", "mlp.down", "act")
    head = {o.name: o for o in head_ops(m, ph, Shard())}
    bare_head = {o.name: o for o in head_ops(bare, ph, Shard())}
    assert head["final_norm"].a_fmt == "bf16" and head["final_norm"].sfu == 0.0
    assert head["final_norm"].vec == bare_head["final_norm"].vec == 4096 * 4096 * 4
    for tp in (2, 4, 8):
        split = build_rank_ops(m, 0, ph, Shard(tp=tp))
        assert next(o for o in split if o.name == "mlp_mul").vec * tp == 4096 * 12288
        assert next(o for o in split if o.name == "mlp.down").k == 12288 // tp
    fp8 = replace(m, act_fmt="fp8")
    got_fp8 = {o.name: o for o in build_rank_ops(fp8, 0, ph, Shard())}
    assert got_fp8["act"].a_fmt == "fp8" and got_fp8["mlp_mul"].a_fmt == "fp8"
    assert got_fp8["mlp.gate_up"].a_fmt == "fp8" and got_fp8["mlp.gate_up"].w_fmt == "bf16"
    assert got_fp8["attn_norm"].a_fmt == "bf16" and got_fp8["ffn_norm"].a_fmt == "bf16"
    rel = load_release(m.hf_id)
    cfg = _tc(rel["config"])
    try:
        from_release(m.id, m.hf_id, rel, {**cfg, "hidden_act": "gelu"})
        raise AssertionError("gelu accepted")
    except ValueError as exc:
        assert str(exc) == "qwen35 9b hidden_act is not silu"
    try:
        from_release(m.id, m.hf_id, rel, {**cfg, "output_gate_type": "swish"})
        raise AssertionError("output gate type accepted")
    except ValueError as exc:
        assert str(exc) == "qwen35 9b output_gate_type is set"
    try:
        from_release(m.id, m.hf_id, rel, {**cfg, "num_experts": 8})
        raise AssertionError("experts accepted")
    except ValueError as exc:
        assert str(exc) == "qwen35 9b moe key is set"
    try:
        from_release(m.id, m.hf_id, rel, {**cfg, "mlp_only_layers": [0]})
        raise AssertionError("mlp_only accepted")
    except ValueError as exc:
        assert str(exc) == "qwen35 9b mlp_only_layers is not empty"
    try:
        from_release(m.id, m.hf_id, rel, {**cfg, "rope_parameters": None})
        raise AssertionError("null rope accepted")
    except ValueError as exc:
        assert str(exc) == "qwen35 9b rope_parameters is not mrope"
    try:
        from_release(m.id, m.hf_id, rel, {**cfg, "mtp_num_hidden_layers": 0})
        raise AssertionError("zero mtp accepted")
    except ValueError as exc:
        assert str(exc) == "qwen35 9b mtp is not one"
    try:
        from_release(m.id, m.hf_id, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}})
        raise AssertionError("quant accepted")
    except ValueError as exc:
        assert str(exc) == "qwen35 9b quantization_config is set"
    vis = dict(cfg["vision_config"])
    vis["hidden_act"] = "silu"
    try:
        from_release(m.id, m.hf_id, rel, {**cfg, "vision_config": vis})
        raise AssertionError("vision silu accepted")
    except ValueError as exc:
        assert str(exc) == "qwen35 vision hidden_act is not gelu_pytorch_tanh"
    ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
    try:
        build_rank_ops(replace(m, layers=(ungated,) + m.layers[1:]), 0, ph, Shard())
        raise AssertionError("ungated accepted")
    except ValueError as exc:
        assert str(exc) == "dense silu product is not gate_up then down"
    tagged = replace(m, vec_kind="jais3_swiglu")
    try:
        _bill_qwen35_9b_product(tagged, cfg)
        raise AssertionError("tagged kind accepted")
    except ValueError as exc:
        assert str(exc) == "qwen35 9b vec_kind is already set"
    for mid in ("glm-4.5", "glm-4.6", "qwen3-30b-a3b", "qwen3-vl-30b-a3b",
                "qwen3.8-27b-ready", "startlux-decision-v1-27b", "pplx-decider-v1-27b",
                "startlux-decision-v1-9b", "startlux-decision-v1.1-9b-instant",
                "startlux-decision-v1.1-9b-autothink", "microsoft-decision-1",
                "mai-gym-9b", "ornith-1.5-9b", "ornith-1.0-9b", "flux-3-image-klein-pup",
                "minimax-m3", "mimo-v2.6-pro", "llama-3.2-3b"):
        other = get_model(mid)
        assert other.vec_kind != "glm5_swiglu"
        assert other.layers[0].product_rule == ""
        assert "mlp_mul" not in _ffn_names(build_rank_ops(other, 0, Phase("prefill", 1, 16, 0), Shard()))
    assert get_model("jais-3-7b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("jais-3-7b-fp8").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("qwen3.8-27b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("qwen3.8-27b").mtp_layers[0].product_rule == ""
    assert get_model("llama-3.1-8b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("mistral-7b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("jais-3-32b").vec_kind == "jais3_swiglu"
    assert get_model("jais-3-32b").layers[0].product_rule == ""
    assert get_model("jais-3-32b-fp8").vec_kind == "jais3_swiglu"
    smaller = get_model("qwen3-30b-a3b")
    skipped = _apply_unbound_product_rule(smaller, _tc(load_release(smaller.hf_id)["config"]))
    assert skipped is smaller
    clone = get_model("startlux-decision-v1-9b")
    skipped_clone = _apply_unbound_product_rule(clone, _tc(load_release(clone.hf_id)["config"]))
    assert skipped_clone is clone
    glm = get_model("glm-4.5")
    skipped_glm = _apply_unbound_product_rule(glm, _tc(load_release(glm.hf_id)["config"]))
    assert skipped_glm is glm
