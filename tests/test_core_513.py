"""0.513: LFM2.5-230M silu(w1)*w3 uses dense_silu_product.

The published lfm2 row is dense SwiGLU via block_use_swiglu. block_auto_adjust_ff_dim
is false, so the GEMM width is intermediate_size 2560, not the auto-adjust round.
The product width is 14 * 2560. vec_kind stays empty. The row is outside the
front 60 and is not moved. No other catalog row has this product width.
glm-4.5 / glm-4.6 stay unbound and off glm5_swiglu. No new vec_kind and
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
    _apply_unbound_product_rule, _bill_lfm2_230m_product, _lfm2_dense_ff, _tc,
    from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "lfm2.5-230m"
WIDTH = 14 * 2560
_TYPES = (
    "conv", "conv", "full_attention",
    "conv", "full_attention",
    "conv", "full_attention",
    "conv", "full_attention",
    "conv", "full_attention",
    "conv", "full_attention",
    "conv",
)
_KEYS = {
    "architectures", "block__name_mlp", "block_auto_adjust_ff_dim", "block_dim",
    "block_ff_dim", "block_ffn_dim_multiplier", "block_ffn_te_autocast",
    "block_ffn_use_quantized_params", "block_mlp_init_scale", "block_multiple_of",
    "block_norm_eps", "block_out_init_scale", "block_sequence_parallel_norm_across_tp",
    "block_use_swiglu", "block_use_xavier_init", "bos_token_id", "conv_L_cache",
    "conv_bias", "conv_dim", "conv_use_xavier_init", "dtype", "eos_token_id",
    "ffn_te_autocast", "ffn_use_quantized_params", "hidden_size", "initializer_range",
    "intermediate_size", "layer_types", "max_position_embeddings", "model_type",
    "norm_eps", "num_attention_heads", "num_heads", "num_hidden_layers",
    "num_key_value_heads", "pad_token_id", "rope_parameters",
    "sequence_parallel_norm_across_tp", "tie_embedding", "tie_word_embeddings",
    "transformers_version", "use_cache", "use_pos_enc", "vocab_size",
}
_ROPE = {"rope_theta": 1000000.0, "rope_type": "default"}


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
    assert __version__ == "0.555.0"
    assert WIDTH == 35_840
    assert int(2 * 2560 / 3) == 1706
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 133
    assert _MID not in ids[:60]
    assert "lfm2.5-230m-base" not in ids
    assert "lfm2.5-230m-fp8" not in ids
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
    assert "glm-4.5" not in vr.GLM5_IDS and "glm-4.6" not in vr.GLM5_IDS
    assert "glm-4.5" not in vr.UNBOUND_PRODUCT_RULES
    assert "glm-4.6" not in vr.UNBOUND_PRODUCT_RULES
    raw = load_release("LiquidAI/LFM2.5-230M")["config"]
    assert set(raw) == _KEYS
    assert raw["model_type"] == "lfm2"
    assert raw["architectures"] == ["Lfm2ForCausalLM"]
    assert raw["transformers_version"] == "5.2.0"
    assert raw["block_use_swiglu"] is True
    assert raw["block_auto_adjust_ff_dim"] is False
    assert raw["block_ff_dim"] == 2560 and raw["intermediate_size"] == 2560
    assert raw["block_multiple_of"] == 256
    assert raw["block_ffn_dim_multiplier"] == 1.0
    assert _lfm2_dense_ff(raw) == 2560
    assert _lfm2_dense_ff({**raw, "block_auto_adjust_ff_dim": True}) == 1792
    assert "hidden_act" not in raw
    assert raw["block__name_mlp"] == "parallel_mlp_merged"
    assert raw["block_ffn_te_autocast"] is False
    assert raw["ffn_te_autocast"] is False
    assert raw["block_ffn_use_quantized_params"] is False
    assert raw["ffn_use_quantized_params"] is False
    assert raw["block_sequence_parallel_norm_across_tp"] is False
    assert raw["sequence_parallel_norm_across_tp"] is False
    assert raw["dtype"] == "bfloat16"
    assert "torch_dtype" not in raw
    assert raw["hidden_size"] == 1024
    assert raw["num_hidden_layers"] == 14
    assert raw["num_attention_heads"] == 16
    assert raw["num_key_value_heads"] == 8
    assert raw["num_heads"] == 16
    assert "head_dim" not in raw
    assert raw["hidden_size"] // raw["num_attention_heads"] == 64
    assert raw["layer_types"] == list(_TYPES)
    assert raw["layer_types"].count("conv") == 8
    assert raw["layer_types"].count("full_attention") == 6
    assert raw["conv_bias"] is False and raw["conv_L_cache"] == 3
    assert raw["block_dim"] == 1024 and raw["conv_dim"] == 1024
    assert raw["norm_eps"] == 1e-5 and raw["block_norm_eps"] == 1e-5
    assert raw["rope_parameters"] == _ROPE
    assert "rope_theta" not in raw and "rope_scaling" not in raw
    assert raw["tie_embedding"] is True and raw["tie_word_embeddings"] is True
    assert raw["vocab_size"] == 65536
    assert (raw["bos_token_id"], raw["eos_token_id"], raw["pad_token_id"]) == (1, 7, 0)
    assert raw["max_position_embeddings"] == 128000
    assert raw["use_cache"] is True and raw["use_pos_enc"] is True
    assert raw["initializer_range"] == 0.02
    assert "num_experts" not in raw and "num_dense_layers" not in raw
    assert "num_nextn_predict_layers" not in raw
    assert "vision_config" not in raw and "text_config" not in raw
    assert "quantization_config" not in raw
    flat = _tc(raw)
    assert flat == raw


def test_lfm2_230m_bills_dense_product():
    """SiLU stays act. The new vector work is mlp_mul and nothing else."""
    m = get_model(_MID)
    assert m.hf_id == "LiquidAI/LFM2.5-230M"
    assert m.vec_kind == ""
    assert all(L.vec_kind == "" and L.product_rule == vr.RULE_DENSE for L in m.layers)
    assert m.mtp_layers == () and m.vision is None
    assert m.hidden == 1024 and m.n_layers == 14 and m.max_ctx == 128000
    assert m.vocab == 65536 and m.tie_embeddings is True and m.readout_rows == 0
    assert m.layers[0].ffn.d_ff == 2560 and m.layers[0].ffn.kind == "dense" and m.layers[0].ffn.gated
    assert m.n_layers * m.layers[0].ffn.d_ff == WIDTH
    conv_l = [L for L in m.layers if L.core.lin == "conv"]
    attn_l = [L for L in m.layers if L.core.kind == "gqa"]
    assert len(conv_l) == 8 and len(attn_l) == 6
    assert m.layers[0].core.lin == "conv" and m.layers[2].core.kind == "gqa"
    assert [(ln.name, ln.k, ln.n) for ln in m.layers[0].attn_linears] == [
        ("conv_in", 1024, 3072), ("conv_out", 1024, 1024)]
    assert m.layers[0].misc_params == 1024 * 3 + 2 * 1024
    L = attn_l[0]
    assert (L.core.n_q, L.core.n_kv, L.core.qk_dim, L.core.v_dim, L.core.window) == (16, 8, 64, 64, None)
    assert [(ln.name, ln.k, ln.n) for ln in L.attn_linears] == [
        ("q", 1024, 1024), ("k", 1024, 512), ("v", 1024, 512), ("o", 1024, 1024)]
    assert L.attn_linears[0].n == m.hidden
    assert L.misc_params == 2 * 64 + 2 * 1024
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and m.quantized_release is False
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.fmt("mlp").fmt == "bf16" and m.fmt("attn").fmt == "bf16"
    assert m.params() == 229_693_184
    assert m.param_check()["rel_err"] == 0.0
    assert m.release_bytes == 459_386_368
    assert any(n.startswith("0.513:") for n in m.notes)
    assert "block_auto_adjust_ff_dim" not in " ".join(m.notes)
    aliased = get_model(m.hf_id)
    assert aliased.id == _MID and aliased.layers[0].product_rule == vr.RULE_DENSE
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    bare = _bare(m)
    flops_expect = 14 * (2 * 4096 * 1024 * (2 * 2560) + 2 * 4096 * 2560 * 1024)
    for li in (0, 2):
        ops = build_rank_ops(m, li, ph, Shard())
        bare_ops = build_rank_ops(bare, li, ph, Shard())
        assert _ffn_names(ops) == ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
        assert _ffn_names(bare_ops) == ("mlp.gate_up", "mlp.down", "act")
        by = {o.name: o for o in ops}
        bare_by = {o.name: o for o in bare_ops}
        assert _gemm_sig(ops) == _gemm_sig(bare_ops)
        assert by["mlp_mul"].vec == float(4096 * 2560) and by["mlp_mul"].sfu == 0.0
        assert by["mlp_mul"].flops == 0.0 and by["mlp_mul"].a_fmt == "bf16"
        assert by["act"].a_fmt == "bf16"
        assert by["act"].vec == bare_by["act"].vec == 4096 * 2560 * 4
        assert by["act"].sfu == bare_by["act"].sfu == float(4096 * 2560 * 2)
        assert _vec(ops)[0] - _vec(bare_ops)[0] == float(4096 * 2560)
        assert _vec(ops)[1] == _vec(bare_ops)[1]
        assert by["attn_norm"].a_fmt == "bf16" and by["ffn_norm"].a_fmt == "bf16"
        assert by["attn_norm"].sfu == 4096 and by["ffn_norm"].sfu == 4096
        assert by["attn_norm"].vec == bare_by["attn_norm"].vec
        assert by["ffn_norm"].vec == bare_by["ffn_norm"].vec
        assert "q_rms" not in by and "k_rms" not in by and "gelu" not in by
        assert by["mlp.gate_up"].k == 1024 and by["mlp.gate_up"].n == 2 * 2560
        assert by["mlp.down"].k == 2560 and by["mlp.down"].n == 1024
        assert by["mlp.gate_up"].w_fmt == "bf16" and by["mlp.down"].w_fmt == "bf16"
        assert by["mlp.gate_up"].w_bits == bare_by["mlp.gate_up"].w_bits
        if li == 0:
            assert by["state_update"].vec == bare_by["state_update"].vec
            assert "rope" not in by and "attn.qkv" not in by
            assert by["attn.conv_in"].k == 1024 and by["attn.conv_in"].n == 3 * 1024
        else:
            assert by["rope"].vec == bare_by["rope"].vec
            assert "attn.q" not in by and by["attn.qkv"].k == 1024
            assert bare_by["attn.qkv"].k == 1024 and "attn.q" not in bare_by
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
    assert head["final_norm"].vec == bare_head["final_norm"].vec == 4096 * 1024 * 4
    for tp in (2, 4, 8):
        split = build_rank_ops(m, 0, ph, Shard(tp=tp))
        assert next(o for o in split if o.name == "mlp_mul").vec * tp == 4096 * 2560
        assert next(o for o in split if o.name == "mlp.down").k == 2560 // tp
        split_a = build_rank_ops(m, 2, ph, Shard(tp=tp))
        assert next(o for o in split_a if o.name == "mlp_mul").vec * tp == 4096 * 2560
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
    no_rope = {k: v for k, v in cfg.items() if k != "rope_parameters"}
    no_name = {k: v for k, v in cfg.items() if k != "block__name_mlp"}
    no_auto = {k: v for k, v in cfg.items() if k != "ffn_te_autocast"}
    no_quant = {k: v for k, v in cfg.items() if k != "ffn_use_quantized_params"}
    both_narrow = {**cfg, "block_ff_dim": 1792, "intermediate_size": 1792}
    cases = (
        ({**cfg, "hidden_act": "gelu"}, "lfm2 230m hidden_act is set"),
        ({**cfg, "hidden_act": "silu"}, "lfm2 230m hidden_act is set"),
        ({**cfg, "block_use_swiglu": False}, "lfm2 230m block_use_swiglu is not true"),
        (no_flag, "lfm2 230m block_use_swiglu is not true"),
        ({**cfg, "block_auto_adjust_ff_dim": True}, "lfm2 230m block_auto_adjust_ff_dim is not false"),
        (no_adjust, "lfm2 230m block_auto_adjust_ff_dim is not false"),
        ({**cfg, "swiglu_limit": 7.0}, "lfm2 230m swiglu_limit is set"),
        ({**cfg, "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 1024},
         "lfm2 230m moe key is set"),
        ({**cfg, "num_dense_layers": 4}, "lfm2 230m moe key is set"),
        ({**cfg, "layer_types": ["full_attention"] * 14},
         "lfm2 230m layer_types is not the published pattern"),
        ({**cfg, "head_dim": 128}, "lfm2 230m head_dim is set"),
        ({**cfg, "rope_theta": 1000000.0}, "lfm2 230m rope_theta is set"),
        ({**cfg, "rope_scaling": {"rope_type": "yarn", "factor": 2.0}},
         "lfm2 230m rope_scaling is set"),
        ({**cfg, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}},
         "lfm2 230m rope_parameters is not the published row"),
        ({**cfg, "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "linear"}},
         "lfm2 230m rope_parameters is not the published row"),
        (no_rope, "lfm2 230m rope_parameters is not the published row"),
        ({**cfg, "hidden_size": 2048}, "lfm2 230m geometry is not the published row"),
        ({**cfg, "intermediate_size": 1792}, "lfm2 230m block_ff_dim is not intermediate_size"),
        ({**cfg, "block_ff_dim": 1792}, "lfm2 230m block_ff_dim is not intermediate_size"),
        (both_narrow, "lfm2 230m dense width inputs are not 2560"),
        ({**cfg, "num_attention_heads": 32}, "lfm2 230m geometry is not the published row"),
        ({**cfg, "num_key_value_heads": 4}, "lfm2 230m geometry is not the published row"),
        ({**cfg, "num_hidden_layers": 16, "layer_types": list(_TYPES) + ["conv", "full_attention"]},
         "lfm2 230m layer_types is not the published pattern"),
        ({**cfg, "model_type": "llama"}, "lfm2 230m model_type is not lfm2"),
        ({**cfg, "architectures": ["LlamaForCausalLM"]},
         "lfm2 230m architecture is not lfm2"),
        ({**cfg, "transformers_version": "5.0.0rc1"},
         "lfm2 230m transformers_version is not 5.2.0"),
        ({**cfg, "transformers_version": "4.57.2"},
         "lfm2 230m transformers_version is not 5.2.0"),
        ({**cfg, "dtype": "float16"}, "lfm2 230m dtype is not bfloat16"),
        ({**cfg, "torch_dtype": "float32"}, "lfm2 230m dtype is not bfloat16"),
        ({**cfg, "tie_embedding": False}, "lfm2 230m tie_embedding is not true"),
        ({**cfg, "tie_word_embeddings": False}, "lfm2 230m tie_word_embeddings is not true"),
        ({**cfg, "vocab_size": 128000}, "lfm2 230m vocab_size is not 65536"),
        ({**cfg, "max_position_embeddings": 131072},
         "lfm2 230m max_position_embeddings is not 128000"),
        ({**cfg, "conv_bias": True}, "lfm2 230m conv_bias is not false"),
        ({**cfg, "conv_L_cache": 4}, "lfm2 230m conv_L_cache is not 3"),
        ({**cfg, "quantization_config": {"quant_method": "fp8"}},
         "lfm2 230m quantization_config is set"),
        ({**cfg, "use_pos_enc": False}, "lfm2 230m use_pos_enc is not true"),
        ({**cfg, "output_gate_type": "swish"}, "lfm2 230m output_gate_type is set"),
        ({**cfg, "partial_rotary_factor": 0.5}, "lfm2 230m partial_rotary_factor is set"),
        ({**cfg, "lfm2_mlp_fusion": "triton_swiglu"}, "lfm2 230m fusion flag is set"),
        ({**cfg, "text_config": {"model_type": "lfm2"}}, "lfm2 230m extra key is set"),
        ({**cfg, "vision_config": {"model_type": "siglip2_vision_model"}},
         "lfm2 230m extra key is set"),
        ({**cfg, "sliding_window": 4096}, "lfm2 230m sliding_window is set"),
        ({**cfg, "attention_bias": False}, "lfm2 230m bias key is set"),
        ({**cfg, "norm_eps": 1e-6}, "lfm2 230m norm_eps is not 1e-5"),
        ({**cfg, "block_norm_eps": 1e-6}, "lfm2 230m block_norm_eps is not 1e-5"),
        ({**cfg, "bos_token_id": 2}, "lfm2 230m token ids are not the published row"),
        ({**cfg, "use_cache": False}, "lfm2 230m use_cache is not true"),
        ({**cfg, "initializer_range": 0.01}, "lfm2 230m initializer_range is not 0.02"),
        ({**cfg, "num_heads": 32}, "lfm2 230m num_heads is not 16"),
        ({**cfg, "block_multiple_of": 128}, "lfm2 230m block_multiple_of is not 256"),
        ({**cfg, "block_ffn_dim_multiplier": 1.5}, "lfm2 230m block_ffn_dim_multiplier is not 1"),
        ({**cfg, "block_dim": 2048}, "lfm2 230m block width is not hidden"),
        ({**cfg, "output_softcap": 0.0}, "lfm2 230m output_softcap is set"),
        ({**cfg, "full_attn_idxs": [2, 5]}, "lfm2 230m full_attn_idxs is set"),
        ({**cfg, "block__name_mlp": "dense_mlp"},
         "lfm2 230m block mlp name is not parallel_mlp_merged"),
        (no_name, "lfm2 230m block mlp name is not parallel_mlp_merged"),
        ({**cfg, "ffn_te_autocast": True}, "lfm2 230m ffn autocast is set"),
        ({**cfg, "block_ffn_te_autocast": True}, "lfm2 230m ffn autocast is set"),
        (no_auto, "lfm2 230m ffn autocast is set"),
        ({**cfg, "ffn_use_quantized_params": True}, "lfm2 230m ffn quantized params are set"),
        ({**cfg, "block_ffn_use_quantized_params": True},
         "lfm2 230m ffn quantized params are set"),
        (no_quant, "lfm2 230m ffn quantized params are set"),
        ({**cfg, "sequence_parallel_norm_across_tp": True},
         "lfm2 230m sequence parallel norm is set"),
        ({**cfg, "block_sequence_parallel_norm_across_tp": True},
         "lfm2 230m sequence parallel norm is set"),
        ({**cfg, "sage_decision_attention": {
            "mode": "noncausal_full_attention",
            "gated_delta_net": "unchanged causal recurrence",
            "head": "marker",
            "full_attention_layers": 6,
            "gated_delta_net_layers": 8,
        }}, "lfm2 230m sage marker is set"),
        ({**cfg, "jev_prompt_attention": "bidirectional"},
         "lfm2 230m jev prompt attention is set"),
        ({**cfg, "extra_marker": 1}, "lfm2 230m config keys are not the published row"),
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
        _bill_lfm2_230m_product(tagged, cfg)
        raise AssertionError("tagged kind accepted")
    except ValueError as exc:
        assert str(exc) == "lfm2 230m vec_kind is already set"
    readout = replace(m, readout_rows=255, layers=tuple(replace(L, product_rule="") for L in m.layers))
    try:
        _bill_lfm2_230m_product(readout, cfg)
        raise AssertionError("readout accepted")
    except ValueError as exc:
        assert str(exc) == "lfm2 230m readout is set"
    other = get_model("lfm2.5-350m")
    try:
        _bill_lfm2_230m_product(other, cfg)
        raise AssertionError("350m accepted")
    except ValueError as exc:
        assert str(exc) == "lfm2 230m id is not the published row"


def test_same_width_clone_and_glm_stay_unbound():
    ph = Phase("prefill", 1, 16, 0)
    ids = [e["id"] for e in entries()]
    hits = [mid for mid in ids if _product_width(get_model(mid)) == WIDTH]
    assert hits == [_MID]
    for mid in ("glm-4.5", "glm-4.6"):
        parked = get_model(mid)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert parked.vec_kind != "glm5_swiglu"
        assert parked.layers[0].product_rule == ""
        kept = _apply_unbound_product_rule(parked, _tc(load_release(parked.hf_id)["config"]))
        assert kept is parked
        assert "mlp_mul" not in _ffn_names(build_rank_ops(parked, 0, ph, Shard()))
    assert get_model("lfm2.5-350m").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("lfm2.5-350m").vec_kind == ""
    assert get_model("lfm2.5-350m-base").layers[0].product_rule == ""
    assert "lfm2.5-350m-base" not in vr.UNBOUND_PRODUCT_RULES
    assert get_model("lfm2.5-1.2b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("lfm2.5-2.6b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("lfm2.5-2.6b").vec_kind == ""


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
