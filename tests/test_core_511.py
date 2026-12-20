"""0.511: LFM2.5-1.2B-Instruct silu(w1)*w3 uses dense_silu_product.

The published lfm2 row is dense SwiGLU via block_use_swiglu. block_auto_adjust_ff_dim
is true, so the GEMM width is int(2 * 12288 / 3) rounded up to 256, which stays 8192.
The product width is 16 * 8192. vec_kind stays empty. The row is outside the front 60
and is not moved. The same-width clones lfm2.5-1.2b-base and lfm2.5-vl-1.6b stay
unbound. llama-3.2-1b has the same numeric width, sits in the front 60, and stays
unbound. glm-4.5 / glm-4.6 stay unbound and off glm5_swiglu. No new vec_kind and
no new product_rule.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops, head_ops
from accel_dse.core.model import (
    _apply_unbound_product_rule, _bill_lfm2_1_2b_product, _lfm2_12_adjusted_ff,
    _lfm2_dense_ff, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "lfm2.5-1.2b"
_BASE = "lfm2.5-1.2b-base"
_VL = "lfm2.5-vl-1.6b"
_LLAMA = "llama-3.2-1b"
WIDTH = 16 * 8192
_TYPES = (
    "conv", "conv", "full_attention",
    "conv", "conv", "full_attention",
    "conv", "conv", "full_attention",
    "conv", "full_attention",
    "conv", "full_attention",
    "conv", "full_attention",
    "conv",
)
_KEYS = {
    "architectures", "block_auto_adjust_ff_dim", "block_dim", "block_ff_dim",
    "block_ffn_dim_multiplier", "block_mlp_init_scale", "block_multiple_of",
    "block_norm_eps", "block_out_init_scale", "block_use_swiglu",
    "block_use_xavier_init", "bos_token_id", "conv_L_cache", "conv_bias",
    "conv_dim", "conv_use_xavier_init", "dtype", "eos_token_id",
    "hidden_size", "initializer_range", "intermediate_size", "layer_types",
    "max_position_embeddings", "model_type", "norm_eps", "num_attention_heads",
    "num_heads", "num_hidden_layers", "num_key_value_heads", "pad_token_id",
    "rope_theta", "tie_embedding", "transformers_version",
    "use_cache", "use_pos_enc", "vocab_size",
}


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


def _vec(ops):
    return sum(o.vec for o in ops if o.kind == "vector"), sum(o.sfu for o in ops if o.kind == "vector")


def _product_width(m):
    total = 0
    for L in m.layers:
        f = L.ffn
        if f.kind == "dense" and f.gated:
            total += f.d_ff
        elif f.kind == "moe":
            total += f.top_k * f.d_expert
            if f.n_shared:
                total += f.d_shared
    return total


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


def _reject(mid, hf, rel, cfg, patched, message):
    try:
        from_release(mid, hf, rel, patched)
        raise AssertionError(message)
    except ValueError as exc:
        assert str(exc) == message, str(exc)


def test_version_catalog_and_rule():
    assert __version__ == "0.579.0"
    assert WIDTH == 131_072
    assert _lfm2_12_adjusted_ff(12288, 256, 1.0) == 8192
    assert int(2 * 12288 / 3) == 8192
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 129
    assert ids.index(_BASE) == 130
    assert ids.index(_VL) == 134
    assert ids.index(_LLAMA) == 54
    assert _MID not in ids[:60] and _BASE not in ids[:60] and _VL not in ids[:60]
    assert _LLAMA in ids[:60]
    assert "lfm2.5-1.2b-fp8" not in ids
    assert "lfm2_swiglu" not in vr.FROZEN_PRODUCT_KINDS
    assert "glm5_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert vr.RULE_DENSE == "dense_silu_product"
    assert set(vr.RULES) == {
        "dense_silu_product",
        "routed_gated_silu_product",
        "routed_plain_silu_product",
        "routed_latent_silu_product",
        "routed_vision_silu_product",
        "routed_shared_one_silu_product",
        "shared_positive_silu_product",
        "shared_one_silu_product",
    }
    assert vr.UNBOUND_PRODUCT_RULES[_MID] == vr.RULE_DENSE
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert _BASE not in vr.UNBOUND_PRODUCT_RULES
    assert _VL not in vr.UNBOUND_PRODUCT_RULES
    assert _LLAMA not in vr.UNBOUND_PRODUCT_RULES
    assert "glm-4.5" not in vr.GLM5_IDS and "glm-4.6" not in vr.GLM5_IDS
    assert "glm-4.5" not in vr.UNBOUND_PRODUCT_RULES
    assert "glm-4.6" not in vr.UNBOUND_PRODUCT_RULES
    raw = load_release("LiquidAI/LFM2.5-1.2B-Instruct")["config"]
    assert set(raw) == _KEYS
    assert raw["model_type"] == "lfm2"
    assert raw["architectures"] == ["Lfm2ForCausalLM"]
    assert raw["transformers_version"] == "4.57.2"
    assert raw["block_use_swiglu"] is True
    assert raw["block_auto_adjust_ff_dim"] is True
    assert raw["block_ff_dim"] == 12288 and raw["intermediate_size"] == 12288
    assert raw["block_multiple_of"] == 256
    assert raw["block_ffn_dim_multiplier"] == 1.0
    assert _lfm2_dense_ff(raw) == 8192
    assert "hidden_act" not in raw
    assert raw["dtype"] == "bfloat16"
    assert "torch_dtype" not in raw
    assert raw["hidden_size"] == 2048
    assert raw["num_hidden_layers"] == 16
    assert raw["num_attention_heads"] == 32
    assert raw["num_key_value_heads"] == 8
    assert raw["num_heads"] == 32
    assert "head_dim" not in raw
    assert raw["hidden_size"] // raw["num_attention_heads"] == 64
    assert raw["layer_types"] == list(_TYPES)
    assert raw["layer_types"].count("conv") == 10
    assert raw["layer_types"].count("full_attention") == 6
    assert raw["conv_bias"] is False and raw["conv_L_cache"] == 3
    assert raw["block_dim"] == 2048 and raw["conv_dim"] == 2048
    assert raw["norm_eps"] == 1e-5 and raw["block_norm_eps"] == 1e-5
    assert raw["rope_theta"] == 1000000.0
    assert "rope_parameters" not in raw and "rope_scaling" not in raw
    assert raw["tie_embedding"] is True
    assert "tie_word_embeddings" not in raw
    assert raw["vocab_size"] == 65536
    assert (raw["bos_token_id"], raw["eos_token_id"], raw["pad_token_id"]) == (1, 7, 0)
    assert raw["max_position_embeddings"] == 128000
    assert raw["use_cache"] is True and raw["use_pos_enc"] is True
    assert raw["initializer_range"] == 0.02
    assert "num_experts" not in raw and "num_dense_layers" not in raw
    assert "num_nextn_predict_layers" not in raw
    assert "vision_config" not in raw and "text_config" not in raw
    flat = _tc(raw)
    assert flat == raw
    base = load_release("LiquidAI/LFM2.5-1.2B-Base")["config"]
    assert base == raw
    vl = load_release("LiquidAI/LFM2.5-VL-1.6B")["config"]
    assert vl["model_type"] == "lfm2_vl"
    assert vl["architectures"] == ["Lfm2VlForConditionalGeneration"]
    text = vl["text_config"]
    assert text["model_type"] == "lfm2"
    assert text["block_auto_adjust_ff_dim"] is True
    assert text["block_ff_dim"] == 12288 and text["intermediate_size"] == 12288
    assert text["num_hidden_layers"] == 16
    assert text["layer_types"] == list(_TYPES)
    assert "rope_parameters" in text and "rope_theta" not in text
    assert "tie_embedding" not in text and "tie_word_embeddings" not in text
    assert vl["vision_config"]["model_type"] == "siglip2_vision_model"
    assert vl["vision_config"]["hidden_act"] == "gelu_pytorch_tanh"


def test_lfm2_1_2b_bills_dense_product():
    """SiLU stays act. The new vector work is mlp_mul and nothing else."""
    m = get_model(_MID)
    assert m.hf_id == "LiquidAI/LFM2.5-1.2B-Instruct"
    assert m.vec_kind == ""
    assert all(L.vec_kind == "" and L.product_rule == vr.RULE_DENSE for L in m.layers)
    assert m.mtp_layers == () and m.vision is None
    assert m.hidden == 2048 and m.n_layers == 16 and m.max_ctx == 128000
    assert m.vocab == 65536 and m.tie_embeddings is True and m.readout_rows == 0
    assert m.layers[0].ffn.d_ff == 8192 and m.layers[0].ffn.kind == "dense" and m.layers[0].ffn.gated
    assert m.n_layers * m.layers[0].ffn.d_ff == WIDTH
    conv_l = [L for L in m.layers if L.core.lin == "conv"]
    attn_l = [L for L in m.layers if L.core.kind == "gqa"]
    assert len(conv_l) == 10 and len(attn_l) == 6
    assert m.layers[0].core.lin == "conv" and m.layers[2].core.kind == "gqa"
    assert [(ln.name, ln.k, ln.n) for ln in m.layers[0].attn_linears] == [
        ("conv_in", 2048, 6144), ("conv_out", 2048, 2048)]
    assert m.layers[0].misc_params == 2048 * 3 + 2 * 2048
    L = attn_l[0]
    assert (L.core.n_q, L.core.n_kv, L.core.qk_dim, L.core.v_dim, L.core.window) == (32, 8, 64, 64, None)
    assert [(ln.name, ln.k, ln.n) for ln in L.attn_linears] == [
        ("q", 2048, 2048), ("k", 2048, 512), ("v", 2048, 512), ("o", 2048, 2048)]
    assert L.attn_linears[0].n == m.hidden
    assert L.misc_params == 2 * 64 + 2 * 2048
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and m.quantized_release is False
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.fmt("mlp").fmt == "bf16" and m.fmt("attn").fmt == "bf16"
    assert m.params() == 1_170_340_608
    assert m.param_check()["rel_err"] == 0.0
    assert m.release_bytes == 2_340_681_216
    assert any(n.startswith("0.511:") for n in m.notes)
    assert any("block_auto_adjust_ff_dim" in n for n in m.notes)
    aliased = get_model(m.hf_id)
    assert aliased.id == _MID and aliased.layers[0].product_rule == vr.RULE_DENSE
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    bare = _bare(m)
    flops_expect = 16 * (2 * 4096 * 2048 * (2 * 8192) + 2 * 4096 * 8192 * 2048)
    for li in (0, 2):
        ops = build_rank_ops(m, li, ph, Shard())
        bare_ops = build_rank_ops(bare, li, ph, Shard())
        assert _ffn_names(ops) == ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
        assert _ffn_names(bare_ops) == ("mlp.gate_up", "mlp.down", "act")
        by = {o.name: o for o in ops}
        bare_by = {o.name: o for o in bare_ops}
        assert _gemm_sig(ops) == _gemm_sig(bare_ops)
        assert by["mlp_mul"].vec == float(4096 * 8192) and by["mlp_mul"].sfu == 0.0
        assert by["mlp_mul"].flops == 0.0 and by["mlp_mul"].a_fmt == "bf16"
        assert by["act"].a_fmt == "bf16"
        assert by["act"].vec == bare_by["act"].vec == 4096 * 8192 * 4
        assert by["act"].sfu == bare_by["act"].sfu == float(4096 * 8192 * 2)
        assert _vec(ops)[0] - _vec(bare_ops)[0] == float(4096 * 8192)
        assert _vec(ops)[1] == _vec(bare_ops)[1]
        assert by["attn_norm"].a_fmt == "bf16" and by["ffn_norm"].a_fmt == "bf16"
        assert by["attn_norm"].sfu == 4096 and by["ffn_norm"].sfu == 4096
        assert by["attn_norm"].vec == bare_by["attn_norm"].vec
        assert by["ffn_norm"].vec == bare_by["ffn_norm"].vec
        assert "q_rms" not in by and "k_rms" not in by and "gelu" not in by
        assert by["mlp.gate_up"].k == 2048 and by["mlp.gate_up"].n == 2 * 8192
        assert by["mlp.down"].k == 8192 and by["mlp.down"].n == 2048
        assert by["mlp.gate_up"].w_fmt == "bf16" and by["mlp.down"].w_fmt == "bf16"
        assert by["mlp.gate_up"].w_bits == bare_by["mlp.gate_up"].w_bits
        if li == 0:
            assert by["state_update"].vec == bare_by["state_update"].vec
            assert "rope" not in by and "attn.qkv" not in by
            assert by["attn.conv_in"].k == 2048 and by["attn.conv_in"].n == 3 * 2048
        else:
            assert by["rope"].vec == bare_by["rope"].vec
            assert "attn.q" not in by and by["attn.qkv"].k == 2048
            assert bare_by["attn.qkv"].k == 2048 and "attn.q" not in bare_by
    got = sum(next(o for o in build_rank_ops(m, li, one, Shard()) if o.name == "mlp_mul").vec
              for li in range(m.n_layers))
    assert got == WIDTH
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
    assert head["final_norm"].vec == bare_head["final_norm"].vec == 4096 * 2048 * 4
    for tp in (2, 4, 8):
        split = build_rank_ops(m, 0, ph, Shard(tp=tp))
        assert next(o for o in split if o.name == "mlp_mul").vec * tp == 4096 * 8192
        assert next(o for o in split if o.name == "mlp.down").k == 8192 // tp
        split_a = build_rank_ops(m, 2, ph, Shard(tp=tp))
        assert next(o for o in split_a if o.name == "mlp_mul").vec * tp == 4096 * 8192
    asked = replace(m, act_fmt="fp8")
    got_fp8 = {o.name: o for o in build_rank_ops(asked, 2, ph, Shard())}
    assert got_fp8["act"].a_fmt == "fp8" and got_fp8["mlp_mul"].a_fmt == "fp8"
    assert got_fp8["mlp.gate_up"].a_fmt == "fp8" and got_fp8["mlp.gate_up"].w_fmt == "bf16"
    assert got_fp8["attn_norm"].a_fmt == "bf16" and got_fp8["ffn_norm"].a_fmt == "bf16"


def test_gate_rejects_perturbed_configs():
    m = get_model(_MID)
    rel = load_release(m.hf_id)
    cfg = _tc(rel["config"])
    ph = Phase("prefill", 1, 16, 0)
    try:
        from_release(m.id, m.hf_id, rel, cfg)
    except ValueError as exc:
        raise AssertionError(f"published config rejected: {exc}") from exc
    no_flag = {k: v for k, v in cfg.items() if k != "block_use_swiglu"}
    no_adjust = {k: v for k, v in cfg.items() if k != "block_auto_adjust_ff_dim"}
    both_narrow = {**cfg, "block_ff_dim": 8192, "intermediate_size": 8192}
    cases = (
        ({**cfg, "hidden_act": "gelu"}, "lfm2 1.2b hidden_act is set"),
        ({**cfg, "hidden_act": "silu"}, "lfm2 1.2b hidden_act is set"),
        ({**cfg, "block_use_swiglu": False}, "lfm2 1.2b block_use_swiglu is not true"),
        (no_flag, "lfm2 1.2b block_use_swiglu is not true"),
        ({**cfg, "block_auto_adjust_ff_dim": False}, "lfm2 1.2b block_auto_adjust_ff_dim is not true"),
        (no_adjust, "lfm2 1.2b block_auto_adjust_ff_dim is not true"),
        ({**cfg, "swiglu_limit": 7.0}, "lfm2 1.2b swiglu_limit is set"),
        ({**cfg, "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 1024},
         "lfm2 1.2b moe key is set"),
        ({**cfg, "num_dense_layers": 4}, "lfm2 1.2b moe key is set"),
        ({**cfg, "layer_types": ["full_attention"] * 16},
         "lfm2 1.2b layer_types is not the published pattern"),
        ({**cfg, "head_dim": 128}, "lfm2 1.2b head_dim is set"),
        ({**cfg, "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}},
         "lfm2 1.2b rope_parameters is set"),
        ({**cfg, "rope_scaling": {"rope_type": "yarn", "factor": 2.0}},
         "lfm2 1.2b rope_scaling is set"),
        ({**cfg, "rope_theta": 10000.0}, "lfm2 1.2b rope_theta is not 1000000"),
        ({**cfg, "hidden_size": 1024}, "lfm2 1.2b geometry is not the published row"),
        ({**cfg, "intermediate_size": 8192}, "lfm2 1.2b block_ff_dim is not intermediate_size"),
        ({**cfg, "block_ff_dim": 8192}, "lfm2 1.2b block_ff_dim is not intermediate_size"),
        (both_narrow, "lfm2 1.2b dense width inputs are not 12288"),
        ({**cfg, "num_attention_heads": 16}, "lfm2 1.2b geometry is not the published row"),
        ({**cfg, "num_hidden_layers": 30, "layer_types": list(_TYPES) + ["conv"] * 14},
         "lfm2 1.2b layer_types is not the published pattern"),
        ({**cfg, "model_type": "llama"}, "lfm2 1.2b model_type is not lfm2"),
        ({**cfg, "architectures": ["LlamaForCausalLM"]},
         "lfm2 1.2b architecture is not lfm2"),
        ({**cfg, "transformers_version": "5.2.0"},
         "lfm2 1.2b transformers_version is not 4.57.2"),
        ({**cfg, "dtype": "float16"}, "lfm2 1.2b dtype is not bfloat16"),
        ({**cfg, "torch_dtype": "float32"}, "lfm2 1.2b dtype is not bfloat16"),
        ({**cfg, "tie_embedding": False}, "lfm2 1.2b tie_embedding is not true"),
        ({**cfg, "tie_word_embeddings": True}, "lfm2 1.2b tie_word_embeddings is set"),
        ({**cfg, "vocab_size": 128000}, "lfm2 1.2b vocab_size is not 65536"),
        ({**cfg, "max_position_embeddings": 131072},
         "lfm2 1.2b max_position_embeddings is not 128000"),
        ({**cfg, "conv_bias": True}, "lfm2 1.2b conv_bias is not false"),
        ({**cfg, "conv_L_cache": 4}, "lfm2 1.2b conv_L_cache is not 3"),
        ({**cfg, "quantization_config": {"quant_method": "fp8"}},
         "lfm2 1.2b quantization_config is set"),
        ({**cfg, "use_pos_enc": False}, "lfm2 1.2b use_pos_enc is not true"),
        ({**cfg, "output_gate_type": "swish"}, "lfm2 1.2b output_gate_type is set"),
        ({**cfg, "partial_rotary_factor": 0.5}, "lfm2 1.2b partial_rotary_factor is set"),
        ({**cfg, "lfm2_mlp_fusion": "triton_swiglu"}, "lfm2 1.2b fusion flag is set"),
        ({**cfg, "text_config": {"model_type": "lfm2"}}, "lfm2 1.2b extra key is set"),
        ({**cfg, "vision_config": {"model_type": "siglip2_vision_model"}},
         "lfm2 1.2b extra key is set"),
        ({**cfg, "sliding_window": 4096}, "lfm2 1.2b sliding_window is set"),
        ({**cfg, "attention_bias": False}, "lfm2 1.2b bias key is set"),
        ({**cfg, "norm_eps": 1e-6}, "lfm2 1.2b norm_eps is not 1e-5"),
        ({**cfg, "block_norm_eps": 1e-6}, "lfm2 1.2b block_norm_eps is not 1e-5"),
        ({**cfg, "bos_token_id": 2}, "lfm2 1.2b token ids are not the published row"),
        ({**cfg, "use_cache": False}, "lfm2 1.2b use_cache is not true"),
        ({**cfg, "initializer_range": 0.01}, "lfm2 1.2b initializer_range is not 0.02"),
        ({**cfg, "num_heads": 16}, "lfm2 1.2b num_heads is not 32"),
        ({**cfg, "block_multiple_of": 128}, "lfm2 1.2b block_multiple_of is not 256"),
        ({**cfg, "block_ffn_dim_multiplier": 1.5}, "lfm2 1.2b block_ffn_dim_multiplier is not 1"),
        ({**cfg, "block_dim": 1024}, "lfm2 1.2b block width is not hidden"),
        ({**cfg, "output_softcap": 0.0}, "lfm2 1.2b output_softcap is set"),
        ({**cfg, "full_attn_idxs": [2, 5]}, "lfm2 1.2b full_attn_idxs is set"),
        ({**cfg, "sage_decision_attention": {
            "mode": "noncausal_full_attention",
            "gated_delta_net": "unchanged causal recurrence",
            "head": "marker",
            "full_attention_layers": 6,
            "gated_delta_net_layers": 10,
        }}, "lfm2 1.2b sage marker is set"),
        ({**cfg, "jev_prompt_attention": "bidirectional"},
         "lfm2 1.2b jev prompt attention is set"),
        ({**cfg, "block__name_mlp": "parallel_mlp_merged"},
         "lfm2 1.2b config keys are not the published row"),
    )
    for patched, message in cases:
        _reject(m.id, m.hf_id, rel, cfg, patched, message)
    ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
    try:
        build_rank_ops(replace(m, layers=(ungated,) + m.layers[1:]), 0, ph, Shard())
        raise AssertionError("ungated accepted")
    except ValueError as exc:
        assert str(exc) == "dense silu product is not gate_up then down"
    tagged = replace(m, vec_kind="glm5_swiglu")
    try:
        _bill_lfm2_1_2b_product(tagged, cfg)
        raise AssertionError("tagged kind accepted")
    except ValueError as exc:
        assert str(exc) == "lfm2 1.2b vec_kind is already set"
    readout = replace(m, readout_rows=255, layers=tuple(replace(L, product_rule="") for L in m.layers))
    try:
        _bill_lfm2_1_2b_product(readout, cfg)
        raise AssertionError("readout accepted")
    except ValueError as exc:
        assert str(exc) == "lfm2 1.2b readout is set"
    for mid in (_BASE, _VL, _LLAMA):
        other = get_model(mid)
        try:
            _bill_lfm2_1_2b_product(other, cfg)
            raise AssertionError(f"{mid} accepted")
        except ValueError as exc:
            assert str(exc) == "lfm2 1.2b id is not the published row"


def test_same_width_clone_and_glm_stay_unbound():
    ph = Phase("prefill", 1, 16, 0)
    ids = [e["id"] for e in entries()]
    hits = [mid for mid in ids if _product_width(get_model(mid)) == WIDTH]
    assert hits == [_LLAMA, _MID, _BASE, _VL]
    for mid, hf, vision in (
            (_BASE, "LiquidAI/LFM2.5-1.2B-Base", False),
            (_VL, "LiquidAI/LFM2.5-VL-1.6B", True),
            (_LLAMA, "unsloth/Llama-3.2-1B-Instruct", False)):
        other = get_model(mid)
        assert other.hf_id == hf
        assert other.vec_kind == ""
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert other.layers[0].product_rule == ""
        assert other.n_layers == 16
        assert other.layers[0].ffn.d_ff == 8192
        assert other.n_layers * other.layers[0].ffn.d_ff == WIDTH
        assert (other.vision is not None) is vision
        skipped = _apply_unbound_product_rule(other, _tc(load_release(other.hf_id)["config"]))
        assert skipped is other
        assert "mlp_mul" not in _ffn_names(build_rank_ops(other, 0, ph, Shard()))
    for mid in ("glm-4.5", "glm-4.6"):
        parked = get_model(mid)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert parked.vec_kind != "glm5_swiglu"
        assert parked.layers[0].product_rule == ""
        kept = _apply_unbound_product_rule(parked, _tc(load_release(parked.hf_id)["config"]))
        assert kept is parked
        assert "mlp_mul" not in _ffn_names(build_rank_ops(parked, 0, ph, Shard()))
    assert get_model("lfm2.5-2.6b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("ernie-4.5-0.3b-pt").layers[0].product_rule == vr.RULE_DENSE


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
