"""0.495: OLMo-3 7B silu(gate)*up uses dense_silu_product.

The three official rows are dense MHA, hidden_act silu, 32 * 11008.
vec_kind stays empty. None of the rows is in the front 60. The product
is the dense MLP width. Post-norm RMSNorm, full-projection q/k RMSNorm,
YaRN, and the sliding window stay on the historical path. No new
vec_kind. olmo3_swiglu stays the 32B rows. glm-4.5 / glm-4.6 stay
unbound. There is no official FP8 twin. The next smaller honest
single-rule row left unbound is qwen3-30b-a3b. 0.502 bills the VL rows.
0.504 bills intern-decision-4b, so this test no longer treats that row
as unbound. Same-width 4B clones stay unbound. 0.507 bills jais-3-0.9b,
so this test no longer treats that row as unbound.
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


def test_olmo3_7b_bills_dense_product_by_existing_rule():
    """0.495: OLMo-3 7B silu(gate)*up uses the existing dense_silu_product."""
    from accel_dse.core.model import (
        _apply_unbound_product_rule, _bill_olmo3_7b_product, _tc, from_release, load_release)

    width = 32 * 11008
    assert width == 352_256
    for mid in ("olmo-3-7b-think", "olmo-3-7b-instruct", "olmo-3-1025-7b"):
        assert vr.UNBOUND_PRODUCT_RULES[mid] == vr.RULE_DENSE
        assert mid not in vr.OLMO3_IDS
    assert "olmo3_7b" not in vr.FROZEN_PRODUCT_KINDS
    assert "olmo3_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert vr.OLMO3_IDS == frozenset({
        "olmo-3-32b-think", "olmo-3.1-32b-instruct", "olmo-3-1125-32b"})
    ids = [e["id"] for e in entries()]
    assert ids.index("olmo-3-7b-think") == 362
    assert ids.index("olmo-3-7b-instruct") == 363
    assert ids.index("olmo-3-1025-7b") == 364
    assert all(mid not in ids[:60] for mid in (
        "olmo-3-7b-think", "olmo-3-7b-instruct", "olmo-3-1025-7b"))
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert not any("olmo" in e["id"] and "fp8" in e["id"] for e in entries())
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    flops_expect = 32 * (2 * 4096 * 4096 * (2 * 11008) + 2 * 4096 * 11008 * 4096)
    assert flops_expect == 35.459249995776 * 1e12
    rows = (
        ("olmo-3-7b-think", "allenai/Olmo-3-7B-Think", False),
        ("olmo-3-7b-instruct", "allenai/Olmo-3-7B-Instruct", False),
        ("olmo-3-1025-7b", "allenai/Olmo-3-1025-7B", True),
    )
    for mid, hf, cache in rows:
        m = get_model(mid)
        assert m.hf_id == hf
        assert m.vec_kind == ""
        assert all(L.vec_kind == "" and L.product_rule == vr.RULE_DENSE for L in m.layers)
        assert m.mtp_layers == ()
        assert m.hidden == 4096 and m.n_layers == 32 and m.max_ctx == 65536
        assert m.layers[0].ffn.d_ff == 11008 and m.layers[0].ffn.kind == "dense"
        assert sum(L.core.window == 4096 for L in m.layers) == 24
        assert sum(L.core.window is None for L in m.layers) == 8
        assert m.layers[0].core.window == 4096 and m.layers[3].core.window is None
        assert m.layers[0].core.kind == "gqa" and m.layers[0].core.n_q == 32
        assert m.layers[0].core.n_kv == 32 and m.layers[0].core.out_gate_fn == ""
        assert m.layers[0].attn_linears[0].n == m.hidden
        assert m.layers[0].attn_linears[1].n == m.hidden
        assert m.layers[0].misc_params == 2 * 4096 + 4096 + 4096
        assert m.act_fmt == "bf16" and m.quantized_release is False
        assert m.kv_fmt == "bf16"
        assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
        assert m.params() == 7_298_011_136
        assert m.param_check()["rel_err"] == 0.0
        assert m.release_bytes == 14_596_022_272
        assert any(n.startswith("0.495:") for n in m.notes)
        aliased = get_model(hf)
        assert aliased.id == mid and aliased.layers[0].product_rule == vr.RULE_DENSE
        for li in (0, 3):
            ops = build_rank_ops(m, li, ph, Shard())
            assert _ffn_names(ops) == ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
            by = {o.name: o for o in ops}
            assert by["mlp_mul"].vec == float(4096 * 11008) and by["mlp_mul"].sfu == 0.0
            assert by["mlp_mul"].a_fmt == "bf16" and by["mlp_mul"].flops == 0.0
            assert by["act"].a_fmt == "bf16"
            assert by["act"].vec == 4096 * 11008 * 4
            assert by["act"].sfu == float(4096 * 11008 * 2)
            assert by["attn_norm"].a_fmt == "bf16" and by["ffn_norm"].a_fmt == "bf16"
            assert by["attn_norm"].sfu == 4096 and by["ffn_norm"].sfu == 4096
            assert "q_rms" not in by and "k_rms" not in by and "gelu" not in by
            assert by["mlp.gate_up"].k == 4096 and by["mlp.gate_up"].n == 2 * 11008
            assert by["mlp.down"].k == 11008 and by["mlp.down"].n == 4096
            assert by["mlp.gate_up"].w_fmt == "bf16" and by["mlp.down"].w_fmt == "bf16"
            bare = replace(m, layers=tuple(replace(L, product_rule="") for L in m.layers))
            bare_ops = build_rank_ops(bare, li, ph, Shard())
            assert _gemm_sig(ops) == _gemm_sig(bare_ops)
            assert _ffn_names(bare_ops) == ("mlp.gate_up", "mlp.down", "act")
            assert by["rope"].vec == {o.name: o for o in bare_ops}["rope"].vec
            assert by["mlp.gate_up"].w_bits == {o.name: o for o in bare_ops}["mlp.gate_up"].w_bits
        got = sum(next(o for o in build_rank_ops(m, li, one, Shard()) if o.name == "mlp_mul").vec
                  for li in range(m.n_layers))
        assert got == width
        flops = 0.0
        bare_flops = 0.0
        bare = replace(m, layers=tuple(replace(L, product_rule="") for L in m.layers))
        for li in range(m.n_layers):
            flops += sum(o.flops for o in build_rank_ops(m, li, ph, Shard())
                         if o.kind == "gemm" and o.name.startswith("mlp."))
            bare_flops += sum(o.flops for o in build_rank_ops(bare, li, ph, Shard())
                              if o.kind == "gemm" and o.name.startswith("mlp."))
        assert flops == bare_flops == flops_expect
        head = {o.name: o for o in head_ops(m, ph, Shard())}
        bare_head = {o.name: o for o in head_ops(bare, ph, Shard())}
        assert head["final_norm"].a_fmt == "bf16" and head["final_norm"].sfu == 0.0
        assert head["final_norm"].vec == bare_head["final_norm"].vec == 4096 * 4096 * 4
        for tp in (2, 4, 8):
            split = build_rank_ops(m, 0, ph, Shard(tp=tp))
            assert next(o for o in split if o.name == "mlp_mul").vec * tp == 4096 * 11008
            assert next(o for o in split if o.name == "mlp.down").k == 11008 // tp
        rel = load_release(m.hf_id)
        cfg = _tc(rel["config"])
        assert cfg["hidden_act"] == "silu"
        assert cfg["use_cache"] is cache
        assert cfg["model_type"] == "olmo3"
    bf = get_model("olmo-3-7b-think")
    fp8_req = replace(bf, act_fmt="fp8")
    got_fp8 = {o.name: o for o in build_rank_ops(fp8_req, 0, ph, Shard())}
    assert got_fp8["act"].a_fmt == "fp8" and got_fp8["mlp_mul"].a_fmt == "fp8"
    assert got_fp8["mlp.gate_up"].a_fmt == "fp8" and got_fp8["mlp.gate_up"].w_fmt == "bf16"
    assert got_fp8["attn_norm"].a_fmt == "bf16" and got_fp8["ffn_norm"].a_fmt == "bf16"
    rel = load_release(bf.hf_id)
    cfg = _tc(rel["config"])
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "hidden_act": "gelu"})
        raise AssertionError("gelu accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b hidden_act is not silu"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "use_cache": True})
        raise AssertionError("use_cache accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b use_cache is not the published row"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "dtype": "bfloat16"})
        raise AssertionError("dtype key accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b dtype is not bfloat16"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "num_experts": 8})
        raise AssertionError("experts accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b moe key is set"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "hidden_size": 5120})
        raise AssertionError("hidden 5120 accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b geometry is not the published row"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "head_dim": 64})
        raise AssertionError("head_dim accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b head_dim is not hidden over heads"
    rope = dict(cfg["rope_scaling"])
    rope["rope_type"] = "default"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "rope_scaling": rope})
        raise AssertionError("default rope accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b rope_scaling is not yarn"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "sliding_window": 2048})
        raise AssertionError("sliding window accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b sliding_window is not 4096"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "layer_types": ["full_attention"] * 32})
        raise AssertionError("all-full layers accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b layer_types is not 3 sliding then full"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}})
        raise AssertionError("quant accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b quantization_config is set"
    try:
        from_release(bf.id, bf.hf_id, rel, {**cfg, "bos_token_id": 0})
        raise AssertionError("bos accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b bos_token_id is set"
    ungated = replace(bf.layers[0], ffn=replace(bf.layers[0].ffn, gated=False))
    try:
        build_rank_ops(replace(bf, layers=(ungated,) + bf.layers[1:]), 0, ph, Shard())
        raise AssertionError("ungated accepted")
    except ValueError as exc:
        assert str(exc) == "dense silu product is not gate_up then down"
    tagged = replace(bf, vec_kind="olmo3_swiglu")
    try:
        _bill_olmo3_7b_product(tagged, cfg)
        raise AssertionError("tagged kind accepted")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b vec_kind is already set"
    ins = get_model("olmo-3-7b-instruct")
    irel = load_release(ins.hf_id)
    icfg = _tc(irel["config"])
    swapped = dict(icfg)
    swapped.pop("dtype")
    swapped["torch_dtype"] = "bfloat16"
    try:
        from_release(ins.id, ins.hf_id, irel, swapped)
        raise AssertionError("think dtype key accepted on instruct")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b dtype is not bfloat16"
    base = get_model("olmo-3-1025-7b")
    brel = load_release(base.hf_id)
    bcfg = _tc(brel["config"])
    assert bcfg["use_cache"] is True
    try:
        from_release(base.id, base.hf_id, brel, {**bcfg, "use_cache": False})
        raise AssertionError("think use_cache accepted on 1025")
    except ValueError as exc:
        assert str(exc) == "olmo3 7b use_cache is not the published row"
    for mid in ("glm-4.5", "glm-4.6", "qwen3-30b-a3b", "qwen3-30b-a3b-fp8",
                "qwen3-omni-30b-a3b", "startlux-decision-v1-4b",
                "pplx-decider-flash-v1.2", "qwen3.8-flash-next",
                "minimax-m3", "mimo-v2.6-pro", "llama-3.2-3b",
                "gemma-4-e4b", "gpt-oss-120b", "lfm2.5-2.6b"):
        other = get_model(mid)
        assert other.vec_kind != "glm5_swiglu"
        assert other.vec_kind != "olmo3_swiglu"
        names = _ffn_names(build_rank_ops(other, 0, Phase("prefill", 1, 16, 0), Shard()))
        # 0.510 bills lfm2.5-2.6b via dense_silu_product. vec_kind stays empty.
        if mid == "lfm2.5-2.6b":
            assert other.vec_kind == ""
            assert other.layers[0].product_rule == vr.RULE_DENSE
            assert "mlp_mul" in names
        else:
            assert other.layers[0].product_rule == ""
            assert "mlp_mul" not in names
    assert get_model("jais-3-3.7b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("jais-3-3.7b").vec_kind == ""
    assert get_model("jais-3-3.7b-fp8").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("qwen3.5-9b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("qwen3.5-9b").mtp_layers[0].product_rule == ""
    assert get_model("jais-3-7b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("jais-3-0.9b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("jais-3-0.9b").vec_kind == ""
    assert get_model("llama-3.1-8b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("mistral-7b").layers[0].product_rule == vr.RULE_DENSE
    wide = get_model("olmo-3-32b-think")
    assert wide.vec_kind == "olmo3_swiglu"
    assert wide.layers[0].product_rule == ""
    assert "olmo-3-32b-think" not in vr.UNBOUND_PRODUCT_RULES
    same = get_model("llama-2-7b")
    assert same.vec_kind == "carbon_llama"
    assert same.n_layers * same.layers[0].ffn.d_ff == 352_256
    assert same.layers[0].product_rule == ""
    smaller = get_model("qwen3-30b-a3b")
    skipped = _apply_unbound_product_rule(smaller, _tc(load_release(smaller.hf_id)["config"]))
    assert skipped is smaller
    assert smaller.n_layers * smaller.layers[0].ffn.top_k * smaller.layers[0].ffn.d_expert == 294_912
    glm = get_model("glm-4.5")
    skipped_glm = _apply_unbound_product_rule(glm, _tc(load_release(glm.hf_id)["config"]))
    assert skipped_glm is glm
