"""0.516: Dory1.0-4B silu(gate)*up uses dense_silu_product.

Each physical sublayer is attention or a dense SwiGLU MLP. The published
loop expansion is 112 layers: 56 dense gated SiLU layers (d_ff=7168,
width 56 * 7168) and 56 attention layers whose ffn.kind is none.
dense_silu_product bills mlp_mul only on the dense layers. Loop copies of
a dense layer keep the rule. Attention copies stay unbound. vec_kind stays
empty. Same-width MXFP8 and NVFP4 clones stay out of the table.
glm-4.5 / glm-4.6 stay unbound. 0.518 bills glm-4.7 through
product_rules and leaves product_rule empty. qwen4-35b-a3b plus FP8 are
outside this table. 0.517 bills them through product_rules.
No new vec_kind and no new product_rule.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops, head_ops
from accel_dse.core.model import (
    _apply_unbound_product_rule, _bill_dory_4b_product, _tc, from_release,
    load_release, with_loops)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "dory1.0-4b"
_MX = "dory1.0-4b-mxfp8"
_NV = "dory1.0-4b-nvfp4"
WIDTH = 56 * 7168
_H = 2560
_FF = 7168
_BLOCK = (
    "sliding_attention", "mlp",
    "sliding_attention", "mlp",
    "sliding_attention", "mlp",
    "full_attention", "mlp",
)
_TYPES = _BLOCK * 9
_KEYS = {
    "architectures", "attention_bias", "attention_output_gate_logit_scale_init",
    "dtype", "head_dim", "hidden_act", "hidden_size", "initializer_range",
    "intermediate_size", "layer_types", "max_position_embeddings", "mlp_bias",
    "model_type", "n_input_layers", "n_output_layers", "n_recurrent_layers",
    "n_recurrent_loops", "ngpt_alpha_init", "num_attention_heads",
    "num_hidden_layers", "num_key_value_heads", "rope_parameters",
    "sliding_window", "tie_word_embeddings", "vocab_size",
}
_ROPE = {
    "full_attention": {
        "partial_rotary_factor": 1.0,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "sliding_attention": {
        "partial_rotary_factor": 1.0,
        "rope_theta": 10000,
        "rope_type": "default",
    },
}
_PARKED = (
    "glm-4.5", "glm-4.6", "glm-4.7", "glm-4.7-fp8",
)
_QWEN4_RULES = ("routed_gated_silu_product", "shared_positive_silu_product")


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
    return replace(
        m,
        layers=tuple(replace(L, product_rule="") for L in m.layers),
        loop_phys=tuple(replace(L, product_rule="") for L in m.loop_phys))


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
    assert __version__ == "0.567.0"
    assert WIDTH == 401_408
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 210
    assert ids.index(_MX) == 211
    assert ids.index(_NV) == 212
    assert _MID not in ids[:60]
    assert "dory_swiglu" not in vr.FROZEN_PRODUCT_KINDS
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
    assert _MX not in vr.UNBOUND_PRODUCT_RULES
    assert _NV not in vr.UNBOUND_PRODUCT_RULES
    for mid in _PARKED:
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    assert "glm-4.5" not in vr.GLM5_IDS and "glm-4.6" not in vr.GLM5_IDS
    assert "glm-4.7" not in vr.GLM5_IDS
    raw = load_release("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")["config"]
    assert set(raw) == _KEYS
    assert raw["model_type"] == "dory"
    assert raw["architectures"] == ["DoryForCausalLM"]
    assert raw["hidden_act"] == "silu"
    assert raw["dtype"] == "bfloat16"
    assert "torch_dtype" not in raw
    assert raw["hidden_size"] == _H
    assert raw["intermediate_size"] == _FF
    assert raw["head_dim"] == 256
    assert raw["num_hidden_layers"] == 72
    assert raw["num_attention_heads"] == 16
    assert raw["num_key_value_heads"] == 4
    assert raw["layer_types"] == list(_TYPES)
    assert raw["layer_types"].count("mlp") == 36
    assert raw["layer_types"].count("full_attention") == 9
    assert raw["layer_types"].count("sliding_attention") == 27
    assert (raw["n_input_layers"], raw["n_recurrent_layers"],
            raw["n_output_layers"], raw["n_recurrent_loops"]) == (16, 40, 16, 2)
    assert raw["rope_parameters"] == _ROPE
    assert "rope_theta" not in raw and "rope_scaling" not in raw
    assert raw["sliding_window"] == 1024
    assert raw["attention_bias"] is False and raw["mlp_bias"] is False
    assert raw["tie_word_embeddings"] is False
    assert raw["vocab_size"] == 131072
    assert raw["max_position_embeddings"] == 262144
    assert raw["ngpt_alpha_init"] == 0.05
    assert raw["initializer_range"] == 0.0177
    assert raw["attention_output_gate_logit_scale_init"] is None
    assert "quantization_config" not in raw
    assert "num_experts" not in raw
    flat = _tc(raw)
    assert flat == raw


def test_dory_bills_dense_product():
    """SiLU stays act. mlp_mul is only on the 56 dense FFN layers."""
    m = get_model(_MID)
    assert m.hf_id == "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
    assert m.vec_kind == ""
    assert m.loop_spec == (16, 40, 2, "per_loop")
    assert len(m.loop_phys) == 72 and len(m.layers) == 112 and m.n_layers == 112
    dense = [L for L in m.layers if L.ffn.kind == "dense"]
    none = [L for L in m.layers if L.ffn.kind == "none"]
    assert len(dense) == 56 and len(none) == 56
    assert all(L.vec_kind == "" and L.product_rule == vr.RULE_DENSE for L in dense)
    assert all(L.vec_kind == "" and L.product_rule == "" for L in none)
    assert all(L.ffn.gated and L.ffn.d_ff == _FF for L in dense)
    assert sum(L.ffn.d_ff for L in dense) == WIDTH
    phys_dense = [L for L in m.loop_phys if L.ffn.kind == "dense"]
    phys_none = [L for L in m.loop_phys if L.ffn.kind == "none"]
    assert len(phys_dense) == 36 and len(phys_none) == 36
    assert all(L.product_rule == vr.RULE_DENSE for L in phys_dense)
    assert all(L.product_rule == "" for L in phys_none)
    assert sum(1 for L in dense if L.loop) == 20
    assert sum(1 for L in none if L.loop) == 20
    assert m.mtp_layers == () and m.vision is None
    assert m.hidden == _H and m.max_ctx == 262144 and m.vocab == 131072
    assert m.tie_embeddings is False and m.readout_rows == 0
    assert m.final_norm_params == 0 and m.logit_scale is True
    assert m.io_misc_params == 131072
    assert dense[0].ffn_linears[0].n == 2 * _FF
    assert dense[0].misc_params == 2 * _FF + _H
    attn = none[0]
    assert attn.core.kind == "gqa" and attn.core.window == 1024
    assert attn.attn_linears[0].n == 2 * 16 * 256
    assert attn.attn_linears[0].n != m.hidden
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and m.quantized_release is False
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.fmt("mlp").fmt == "bf16" and m.fmt("attn").fmt == "bf16"
    assert m.params() == 3_975_229_440
    assert m.param_check()["rel_err"] == 0.0
    assert m.release_bytes == 7_950_458_880
    assert any(n.startswith("0.516:") for n in m.notes)
    aliased = get_model(m.hf_id)
    assert aliased.id == _MID
    assert aliased.layers[1].product_rule == vr.RULE_DENSE
    assert aliased.layers[0].product_rule == ""
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    bare = _bare(m)
    di = next(i for i, L in enumerate(m.layers) if L.ffn.kind == "dense" and L.loop == 0)
    ni = next(i for i, L in enumerate(m.layers) if L.ffn.kind == "none" and L.loop == 0)
    dj = next(i for i, L in enumerate(m.layers) if L.ffn.kind == "dense" and L.loop == 1)
    nj = next(i for i, L in enumerate(m.layers) if L.ffn.kind == "none" and L.loop == 1)
    flops_one = 2 * 4096 * _H * (2 * _FF) + 2 * 4096 * _FF * _H
    for li, billed_names, bare_names in (
            (di, ("mlp.gate_up", "act", "mlp_mul", "mlp.down"),
             ("mlp.gate_up", "mlp.down", "act")),
            (dj, ("mlp.gate_up", "act", "mlp_mul", "mlp.down"),
             ("mlp.gate_up", "mlp.down", "act"))):
        ops = build_rank_ops(m, li, ph, Shard())
        bare_ops = build_rank_ops(bare, li, ph, Shard())
        assert _ffn_names(ops) == billed_names
        assert _ffn_names(bare_ops) == bare_names
        by = {o.name: o for o in ops}
        bare_by = {o.name: o for o in bare_ops}
        assert _gemm_sig(ops) == _gemm_sig(bare_ops)
        assert by["mlp_mul"].vec == float(4096 * _FF) and by["mlp_mul"].sfu == 0.0
        assert by["mlp_mul"].flops == 0.0 and by["mlp_mul"].a_fmt == "bf16"
        assert by["act"].a_fmt == "bf16"
        assert by["act"].vec == bare_by["act"].vec == 4096 * _FF * 4
        assert by["act"].sfu == bare_by["act"].sfu == float(4096 * _FF * 2)
        assert _vec(ops)[0] - _vec(bare_ops)[0] == float(4096 * _FF)
        assert _vec(ops)[1] == _vec(bare_ops)[1]
        assert by["mlp.gate_up"].k == _H and by["mlp.gate_up"].n == 2 * _FF
        assert by["mlp.down"].k == _FF and by["mlp.down"].n == _H
        assert by["mlp.gate_up"].w_fmt == "bf16" and by["mlp.down"].w_fmt == "bf16"
        assert "gelu" not in by
    for li in (ni, nj):
        ops = build_rank_ops(m, li, ph, Shard())
        bare_ops = build_rank_ops(bare, li, ph, Shard())
        assert "mlp_mul" not in _ffn_names(ops)
        assert _ffn_names(ops) == _ffn_names(bare_ops) == ()
        assert _gemm_sig(ops) == _gemm_sig(bare_ops)
        assert _vec(ops) == _vec(bare_ops)
        by = {o.name: o for o in ops}
        assert "attn.q" not in by and by["attn.qkv"].k == _H
        assert "mlp.gate_up" not in by and "act" not in by
    forced = replace(m.layers[ni], product_rule=vr.RULE_DENSE)
    layers = list(m.layers)
    layers[ni] = forced
    forced_ops = build_rank_ops(replace(m, layers=tuple(layers)), ni, ph, Shard())
    assert "mlp_mul" not in [o.name for o in forced_ops]
    got = sum(next(o for o in build_rank_ops(m, li, one, Shard()) if o.name == "mlp_mul").vec
              for li, L in enumerate(m.layers) if L.ffn.kind == "dense")
    assert got == WIDTH
    none_mul = []
    for li, L in enumerate(m.layers):
        if L.ffn.kind != "none":
            continue
        none_mul.extend(o.name for o in build_rank_ops(m, li, one, Shard()) if o.name == "mlp_mul")
    assert none_mul == []
    flops = 0.0
    bare_flops = 0.0
    for li, L in enumerate(m.layers):
        if L.ffn.kind != "dense":
            continue
        flops += sum(o.flops for o in build_rank_ops(m, li, ph, Shard())
                     if o.kind == "gemm" and o.name.startswith("mlp."))
        bare_flops += sum(o.flops for o in build_rank_ops(bare, li, ph, Shard())
                          if o.kind == "gemm" and o.name.startswith("mlp."))
    assert flops == bare_flops == 56 * flops_one
    head = {o.name: o for o in head_ops(m, ph, Shard())}
    bare_head = {o.name: o for o in head_ops(bare, ph, Shard())}
    assert head.keys() == bare_head.keys()
    for tp in (2, 4, 8):
        split = build_rank_ops(m, di, ph, Shard(tp=tp))
        assert next(o for o in split if o.name == "mlp_mul").vec * tp == 4096 * _FF
        assert next(o for o in split if o.name == "mlp.down").k == _FF // tp
        split_n = build_rank_ops(m, ni, ph, Shard(tp=tp))
        assert "mlp_mul" not in [o.name for o in split_n]
    asked = replace(m, act_fmt="fp8")
    got_fp8 = {o.name: o for o in build_rank_ops(asked, di, ph, Shard())}
    assert got_fp8["act"].a_fmt == "fp8" and got_fp8["mlp_mul"].a_fmt == "fp8"
    assert got_fp8["mlp.gate_up"].a_fmt == "fp8" and got_fp8["mlp.gate_up"].w_fmt == "bf16"
    for loops, n_dense in ((1, 36), (2, 56), (4, 96)):
        expanded = with_loops(m, loops, "per_loop")
        ed = [L for L in expanded.layers if L.ffn.kind == "dense"]
        en = [L for L in expanded.layers if L.ffn.kind == "none"]
        assert len(ed) == n_dense and len(en) == len(expanded.layers) - n_dense
        assert all(L.product_rule == vr.RULE_DENSE for L in ed)
        assert all(L.product_rule == "" for L in en)
        assert sum(L.ffn.d_ff for L in ed) == n_dense * _FF
        sample_d = next(i for i, L in enumerate(expanded.layers) if L.ffn.kind == "dense")
        sample_n = next(i for i, L in enumerate(expanded.layers) if L.ffn.kind == "none")
        assert "mlp_mul" in _ffn_names(build_rank_ops(expanded, sample_d, one, Shard()))
        assert "mlp_mul" not in _ffn_names(build_rank_ops(expanded, sample_n, one, Shard()))
    last = with_loops(m, 2, "last_loop")
    assert any(L.kv_shared and L.ffn.kind == "none" and L.loop and L.product_rule == ""
               for L in last.layers)
    assert any(L.ffn.kind == "dense" and L.loop and not L.kv_shared
               and L.product_rule == vr.RULE_DENSE for L in last.layers)
    assert not any(L.ffn.kind == "dense" and L.kv_shared for L in last.layers)


def test_gate_rejects_perturbed_configs():
    m = get_model(_MID)
    rel = load_release(m.hf_id)
    cfg = _tc(rel["config"])
    ph = Phase("prefill", 1, 16, 0)
    try:
        from_release(m.id, m.hf_id, rel, cfg)
    except ValueError as exc:
        raise AssertionError(f"published config rejected: {exc}") from exc
    no_act = {k: v for k, v in cfg.items() if k != "hidden_act"}
    no_rope = {k: v for k, v in cfg.items() if k != "rope_parameters"}
    cases = (
        ({**cfg, "hidden_act": "gelu"}, "dory 4b hidden_act is not silu"),
        (no_act, "dory 4b hidden_act is not silu"),
        ({**cfg, "model_type": "llama"}, "dory 4b model_type is not dory"),
        ({**cfg, "architectures": ["LlamaForCausalLM"]},
         "dory 4b architecture is not dory"),
        ({**cfg, "dtype": "float16"}, "dory 4b dtype is not bfloat16"),
        ({**cfg, "torch_dtype": "float32"}, "dory 4b dtype is not bfloat16"),
        ({**cfg, "intermediate_size": 8192}, "dory 4b intermediate_size is not 7168"),
        ({**cfg, "head_dim": 128}, "dory 4b head_dim is not 256"),
        ({**cfg, "hidden_size": 2048}, "dory 4b geometry is not the published row"),
        ({**cfg, "num_attention_heads": 32}, "dory 4b geometry is not the published row"),
        ({**cfg, "num_key_value_heads": 8}, "dory 4b geometry is not the published row"),
        ({**cfg, "num_hidden_layers": 80,
          "layer_types": list(_TYPES) + ["sliding_attention", "mlp"] * 4},
         "dory 4b geometry is not the published row"),
        ({**cfg, "layer_types": ["full_attention"] * 72},
         "dory 4b layer_types is not the published pattern"),
        ({**cfg, "n_recurrent_loops": 1}, "dory 4b loop counts are not the published row"),
        ({**cfg, "n_input_layers": 8}, "dory 4b loop counts are not the published row"),
        ({**cfg, "rope_theta": 10000}, "dory 4b rope_theta is set"),
        ({**cfg, "rope_scaling": {"rope_type": "yarn", "factor": 2.0}},
         "dory 4b rope_scaling is set"),
        ({**cfg, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}},
         "dory 4b rope_parameters is not the published row"),
        (no_rope, "dory 4b rope_parameters is not the published row"),
        ({**cfg, "sliding_window": 2048}, "dory 4b sliding_window is not 1024"),
        ({**cfg, "attention_bias": True}, "dory 4b attention_bias is not false"),
        ({**cfg, "mlp_bias": True}, "dory 4b mlp_bias is not false"),
        ({**cfg, "tie_word_embeddings": True}, "dory 4b tie_word_embeddings is not false"),
        ({**cfg, "vocab_size": 32000}, "dory 4b vocab_size is not 131072"),
        ({**cfg, "max_position_embeddings": 131072},
         "dory 4b max_position_embeddings is not 262144"),
        ({**cfg, "ngpt_alpha_init": 0.1}, "dory 4b ngpt_alpha_init is not 0.05"),
        ({**cfg, "initializer_range": 0.02}, "dory 4b initializer_range is not 0.0177"),
        ({**cfg, "attention_output_gate_logit_scale_init": 1.0},
         "dory 4b attention output gate scale is set"),
        ({**cfg, "quantization_config": {"quant_method": "fp8"}},
         "dory 4b quantization_config is set"),
        ({**cfg, "num_experts": 8}, "dory 4b moe key is set"),
        ({**cfg, "swiglu_limit": 7.0}, "dory 4b swiglu_limit is set"),
        ({**cfg, "partial_rotary_factor": 0.5}, "dory 4b partial_rotary_factor is set"),
        ({**cfg, "output_gate_type": "swish"}, "dory 4b output_gate_type is set"),
        ({**cfg, "text_config": {"model_type": "dory"}}, "dory 4b extra key is set"),
        ({**cfg, "vision_config": {"model_type": "siglip"}}, "dory 4b extra key is set"),
        ({**cfg, "extra_marker": 1}, "dory 4b config keys are not the published row"),
    )
    for patched, message in cases:
        _reject(m.id, m.hf_id, rel, cfg, patched, message)
    ungated = replace(m.layers[1], ffn=replace(m.layers[1].ffn, gated=False))
    layers = list(m.layers)
    layers[1] = ungated
    try:
        build_rank_ops(replace(m, layers=tuple(layers)), 1, ph, Shard())
        raise AssertionError("ungated accepted")
    except ValueError as exc:
        assert str(exc) == "dense silu product is not gate_up then down"
    tagged = replace(m, vec_kind="glm5_swiglu")
    try:
        _bill_dory_4b_product(tagged, cfg)
        raise AssertionError("tagged kind accepted")
    except ValueError as exc:
        assert str(exc) == "dory 4b vec_kind is already set"
    readout = replace(m, readout_rows=255)
    try:
        _bill_dory_4b_product(readout, cfg)
        raise AssertionError("readout accepted")
    except ValueError as exc:
        assert str(exc) == "dory 4b readout is set"
    other = get_model(_MX)
    try:
        _bill_dory_4b_product(other, cfg)
        raise AssertionError("mxfp8 accepted")
    except ValueError as exc:
        assert str(exc) == "dory 4b id is not the published row"


def test_same_width_clone_and_glm_stay_unbound():
    ph = Phase("prefill", 1, 16, 0)
    ids = [e["id"] for e in entries()]
    hits = [mid for mid in ids if _product_width(get_model(mid)) == WIDTH]
    assert hits == [_MID, _MX, _NV]
    for mid in _PARKED:
        parked = get_model(mid)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert parked.vec_kind != "glm5_swiglu"
        assert mid not in vr.GLM5_IDS
        assert all(L.product_rule == "" for L in parked.layers)
        kept = _apply_unbound_product_rule(parked, _tc(load_release(parked.hf_id)["config"]))
        assert kept is parked
    for mid in (_MX, _NV):
        clone = get_model(mid)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert clone.vec_kind == ""
        assert all(L.product_rule == "" for L in clone.layers)
        assert all(L.product_rule == "" for L in clone.loop_phys)
        kept = _apply_unbound_product_rule(clone, _tc(load_release(clone.hf_id)["config"]))
        assert kept is clone
        assert "mlp_mul" not in _ffn_names(build_rank_ops(clone, 1, ph, Shard()))
        assert clone.layers[1].ffn.kind == "dense" and clone.layers[1].ffn.d_ff == _FF
    glm = get_model("glm-4.7")
    assert glm.vec_kind == ""
    assert "glm-4.7" not in vr.GLM5_IDS
    assert "glm-4.7" not in vr.UNBOUND_PRODUCT_RULES
    assert glm.layers[0].product_rule == ""
    assert glm.layers[0].product_rules == (
        "dense_silu_product",
        "routed_shared_one_silu_product",
        "shared_one_silu_product",
    )
    assert glm.mtp_layers[0].product_rules == ()
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["glm-4.7"] == glm.layers[0].product_rules
    qwen = get_model("qwen4-35b-a3b")
    assert qwen.layers[0].product_rule == ""
    assert qwen.layers[0].product_rules == _QWEN4_RULES
    assert qwen.mtp_layers[0].product_rules == ()
    assert "qwen4-35b-a3b" not in vr.UNBOUND_PRODUCT_RULES
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["qwen4-35b-a3b"] == _QWEN4_RULES
    assert get_model("lfm2.5-230m").layers[0].product_rule == vr.RULE_DENSE


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
