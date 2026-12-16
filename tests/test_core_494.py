"""0.494: Jais-3-3.7B and Jais-3-3.7B-FP8 silu(gate)*up use dense_silu_product.

Both rows are dense GQA, hidden_act silu, 36 * 10240. vec_kind stays
empty. Neither row is in the front 60. The product is the dense MLP
width. q width is heads * head_dim and is not hidden. Group RMSNorm,
full-head RoPE, and the four attention linears stay on the historical
path. No new vec_kind. jais3_swiglu stays the 32B rows. glm-4.5 /
glm-4.6 stay unbound. 0.495 bills the three official OLMo-3 7B
releases, so this test no longer treats those rows as unbound.
0.507 bills jais-3-0.9b, so this test no longer treats that row as unbound.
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


def test_jais3_37b_bills_dense_product_by_existing_rule():
    """0.494: Jais-3-3.7B silu(gate)*up uses the existing dense_silu_product."""
    from accel_dse.core.model import (
        _apply_unbound_product_rule, _bill_jais3_37b_product, _tc, from_release, load_release)

    width = 36 * 10240
    assert width == 368_640
    assert vr.UNBOUND_PRODUCT_RULES["jais-3-3.7b"] == vr.RULE_DENSE
    assert vr.UNBOUND_PRODUCT_RULES["jais-3-3.7b-fp8"] == vr.RULE_DENSE
    assert "jais-3-3.7b" not in vr.JAIS3_IDS
    assert "jais-3-3.7b-fp8" not in vr.JAIS3_IDS
    assert "jais3_37b" not in vr.FROZEN_PRODUCT_KINDS
    assert "jais3_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert vr.JAIS3_IDS == frozenset({"jais-3-32b", "jais-3-32b-fp8"})
    ids = [e["id"] for e in entries()]
    assert ids.index("jais-3-3.7b") == 305
    assert ids.index("jais-3-3.7b-fp8") == 310
    assert "jais-3-3.7b" not in ids[:60] and "jais-3-3.7b-fp8" not in ids[:60]
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    flops_expect = 36 * (2 * 4096 * 2560 * (2 * 10240) + 2 * 4096 * 10240 * 2560)
    assert flops_expect == 23.1928233984 * 1e12
    rows = (
        ("jais-3-3.7b", "inception42/Jais-3-3.7B", 10_116_510_720, False, "bf16", "bf16"),
        ("jais-3-3.7b-fp8", "IFM/Jais-3-3.7B-FP8", 6_342_097_920, True, "fp8", "fp8"),
    )
    for mid, hf, nbytes, quant, af, mw in rows:
        m = get_model(mid)
        assert m.hf_id == hf
        assert m.vec_kind == ""
        assert all(L.vec_kind == "" and L.product_rule == vr.RULE_DENSE for L in m.layers)
        assert m.mtp_layers == ()
        assert m.hidden == 2560 and m.n_layers == 36 and m.max_ctx == 524288
        assert m.layers[0].ffn.d_ff == 10240 and m.layers[0].ffn.kind == "dense"
        assert m.layers[0].core.kind == "gqa" and m.layers[0].core.window is None
        assert m.layers[0].core.out_gate_fn == ""
        assert m.layers[0].attn_linears[0].n == 32 * 128
        assert m.layers[0].attn_linears[0].n != m.hidden
        assert m.layers[0].attn_linears[1].n == 8 * 128
        assert m.layers[0].attn_linears[3].k == 32 * 128
        assert m.layers[0].misc_params == 2 * 2560
        assert m.act_fmt == af and m.quantized_release is quant
        assert m.kv_fmt == "bf16"
        assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
        assert m.params() == 5_058_255_360
        assert m.param_check()["rel_err"] == 0.0
        assert m.release_bytes == nbytes
        assert any(n.startswith("0.494:") for n in m.notes)
        aliased = get_model(hf)
        assert aliased.id == mid and aliased.layers[0].product_rule == vr.RULE_DENSE
        ops = build_rank_ops(m, 0, ph, Shard())
        assert _ffn_names(ops) == ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
        by = {o.name: o for o in ops}
        assert by["mlp_mul"].vec == float(4096 * 10240) and by["mlp_mul"].sfu == 0.0
        assert by["mlp_mul"].a_fmt == af and by["mlp_mul"].flops == 0.0
        assert by["act"].a_fmt == af
        assert by["act"].vec == 4096 * 10240 * 4
        assert by["act"].sfu == float(4096 * 10240 * 2)
        assert by["attn_norm"].a_fmt == "bf16" and by["ffn_norm"].a_fmt == "bf16"
        assert by["attn_norm"].sfu == 4096 and by["ffn_norm"].sfu == 4096
        assert "q_rms" not in by and "k_rms" not in by and "gelu" not in by
        assert by["mlp.gate_up"].k == 2560 and by["mlp.gate_up"].n == 2 * 10240
        assert by["mlp.down"].k == 10240 and by["mlp.down"].n == 2560
        assert by["mlp.gate_up"].w_fmt == mw and by["mlp.down"].w_fmt == mw
        bare = replace(m, layers=tuple(replace(L, product_rule="") for L in m.layers))
        bare_ops = build_rank_ops(bare, 0, ph, Shard())
        assert _gemm_sig(ops) == _gemm_sig(bare_ops)
        assert _ffn_names(bare_ops) == ("mlp.gate_up", "mlp.down", "act")
        assert by["rope"].vec == {o.name: o for o in bare_ops}["rope"].vec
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
        head = {o.name: o for o in head_ops(m, ph, Shard())}
        bare_head = {o.name: o for o in head_ops(bare, ph, Shard())}
        assert head["final_norm"].a_fmt == "bf16" and head["final_norm"].sfu == 0.0
        assert head["final_norm"].vec == bare_head["final_norm"].vec == 4096 * 2560 * 4
        for tp in (2, 4, 8):
            split = build_rank_ops(m, 0, ph, Shard(tp=tp))
            assert next(o for o in split if o.name == "mlp_mul").vec * tp == 4096 * 10240
            assert next(o for o in split if o.name == "mlp.down").k == 10240 // tp
    bf = get_model("jais-3-3.7b")
    fp8_req = replace(bf, act_fmt="fp8")
    got_fp8 = {o.name: o for o in build_rank_ops(fp8_req, 0, ph, Shard())}
    assert got_fp8["act"].a_fmt == "fp8" and got_fp8["mlp_mul"].a_fmt == "fp8"
    assert got_fp8["mlp.gate_up"].a_fmt == "fp8" and got_fp8["mlp.gate_up"].w_fmt == "bf16"
    assert got_fp8["attn_norm"].a_fmt == "bf16" and got_fp8["ffn_norm"].a_fmt == "bf16"
    published = get_model("jais-3-3.7b-fp8")
    pw = next(o for o in build_rank_ops(published, 0, ph, Shard()) if o.name == "mlp.gate_up")
    assert pw.w_fmt == "fp8" and round(pw.w_bits, 6) == 8.000977
    rel = load_release(bf.hf_id)
    cfg = _tc(rel["config"])
    assert cfg["layernorm_num_groups"] == 2
    assert cfg["hidden_act"] == "silu"
    assert cfg["mlp_only_layers"] == list(range(36))
    assert cfg["num_experts"] == 0
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "hidden_act": "gelu"})
        raise AssertionError("gelu accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b hidden_act is not silu"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "attention_gate_func": "softplus"})
        raise AssertionError("attention gate accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b attention_gate_func is set"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "query_key_norm": True})
        raise AssertionError("query key norm accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b query_key_norm is not false"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "layernorm_num_groups": 4})
        raise AssertionError("group count accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b layernorm_num_groups is not 2"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "num_experts": 8})
        raise AssertionError("experts accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b moe key is set"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "mlp_only_layers": [0]})
        raise AssertionError("partial mlp_only accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b mlp_only_layers is not every layer"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "hidden_size": 4096})
        raise AssertionError("hidden 4096 accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b geometry is not the published row"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}})
        raise AssertionError("rope theta accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b rope_parameters is not default"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "sliding_window": 4096})
        raise AssertionError("sliding window accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b sliding_window is set"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}})
        raise AssertionError("quant accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b quantization_config is set"
    ungated = replace(bf.layers[0], ffn=replace(bf.layers[0].ffn, gated=False))
    try:
        build_rank_ops(replace(bf, layers=(ungated,) + bf.layers[1:]), 0, ph, Shard())
        raise AssertionError("ungated accepted")
    except ValueError as exc:
        assert str(exc) == "dense silu product is not gate_up then down"
    tagged = replace(bf, vec_kind="jais3_swiglu")
    try:
        _bill_jais3_37b_product(tagged, cfg)
        raise AssertionError("tagged kind accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b vec_kind is already set"
    fp = get_model("jais-3-3.7b-fp8")
    frel = load_release(fp.hf_id)
    fcfg = _tc(frel["config"])
    bare_q = dict(fcfg)
    bare_q.pop("quantization_config", None)
    try:
        from_release(fp.id, fp.hf_id, frel, bare_q)
        raise AssertionError("missing quant accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b quant method is not compressed-tensors"
    bad_q = dict(fcfg["quantization_config"])
    bad_q["quant_method"] = "fp8"
    try:
        from_release(fp.id, fp.hf_id, frel, {**fcfg, "quantization_config": bad_q})
        raise AssertionError("fp8 method accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b quant method is not compressed-tensors"
    bad_ig = dict(fcfg["quantization_config"])
    bad_ig["ignore"] = []
    try:
        from_release(fp.id, fp.hf_id, frel, {**fcfg, "quantization_config": bad_ig})
        raise AssertionError("empty ignore accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 3.7b quant ignore is not lm_head"
    for mid in ("glm-4.5", "glm-4.6", "qwen3-30b-a3b", "qwen3-30b-a3b-fp8",
                "qwen3.8-27b-ready", "startlux-decision-v1-27b", "pplx-decider-v1-27b",
                "minimax-m3", "mimo-v2.6-pro", "llama-3.2-3b",
                "gemma-4-e4b", "gpt-oss-120b"):
        other = get_model(mid)
        assert other.vec_kind != "glm5_swiglu"
        assert other.layers[0].product_rule == ""
        assert "mlp_mul" not in _ffn_names(build_rank_ops(other, 0, Phase("prefill", 1, 16, 0), Shard()))
    for mid in ("olmo-3-7b-think", "olmo-3-7b-instruct", "olmo-3-1025-7b"):
        other = get_model(mid)
        assert other.vec_kind == ""
        assert other.vec_kind != "olmo3_swiglu"
        assert mid not in vr.OLMO3_IDS
        assert other.layers[0].product_rule == vr.RULE_DENSE
        assert other.n_layers * other.layers[0].ffn.d_ff == 352_256
    smaller = get_model("qwen3-30b-a3b")
    skipped = _apply_unbound_product_rule(smaller, _tc(load_release(smaller.hf_id)["config"]))
    assert skipped is smaller
    assert get_model("jais-3-7b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("jais-3-7b").vec_kind == ""
    assert get_model("jais-3-0.9b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("jais-3-0.9b").vec_kind == ""
    assert get_model("jais-3-7b-fp8").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("qwen3.5-9b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("qwen3.5-9b").mtp_layers[0].product_rule == ""
    assert get_model("llama-3.1-8b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("mistral-7b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("jais-3-32b").vec_kind == "jais3_swiglu"
    assert get_model("jais-3-32b").layers[0].product_rule == ""
    assert get_model("jais-3-32b-fp8").vec_kind == "jais3_swiglu"
    assert get_model("jais-3-32b-fp8").layers[0].product_rule == ""
    glm = get_model("glm-4.5")
    skipped_glm = _apply_unbound_product_rule(glm, _tc(load_release(glm.hf_id)["config"]))
    assert skipped_glm is glm
    esm = get_model("esm2-3b")
    assert esm.vec_kind == "esm2"
    assert esm.layers[0].product_rule == ""

