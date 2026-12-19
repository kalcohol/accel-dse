"""0.507: Jais-3-0.9B silu(gate)*up uses dense_silu_product.

The published k2_horizon row is dense SwiGLU, hidden_act silu,
28 * 5120. vec_kind stays empty. The row is outside the front 60 and is
not moved. The product is the main-stack MLP width. q width is heads
times head_dim and is not hidden. There is no same-width clone. 7B and
3.7B stay on dense_silu_product. 32B stays jais3_swiglu. 0.524 bills the
four MoE rows through product_rules. glm-4.5 / glm-4.6 stay unbound
and off glm5_swiglu. No new vec_kind and no new product_rule.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops, head_ops
from accel_dse.core.model import (
    _apply_unbound_product_rule, _bill_jais3_09b_product, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "jais-3-0.9b"
_K2_DENSE = ("jais-3-7b", "jais-3-7b-fp8", "jais-3-3.7b", "jais-3-3.7b-fp8")
_K2_KIND = ("jais-3-32b", "jais-3-32b-fp8")
_K2_UNBOUND = (
    "jais-3-375b-a23b",
    "jais-3-375b-a23b-fp8",
    "jais-3-mova-36b-a4b",
    "jais-3-mova-36b-a4b-fp8",
)
WIDTH = 28 * 5120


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
    assert __version__ == "0.541.0"
    assert WIDTH == 143_360
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 306
    assert _MID not in ids[:60]
    assert "jais-3-0.9b-fp8" not in ids
    assert "jais3_09b" not in vr.FROZEN_PRODUCT_KINDS
    assert "jais3_swiglu" in vr.FROZEN_PRODUCT_KINDS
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
    assert _MID not in vr.JAIS3_IDS
    assert vr.JAIS3_IDS == frozenset({"jais-3-32b", "jais-3-32b-fp8"})
    assert "glm-4.5" not in vr.GLM5_IDS and "glm-4.6" not in vr.GLM5_IDS
    raw = load_release("inception42/Jais-3-0.9B")["config"]
    assert raw["model_type"] == "k2_horizon"
    assert raw["architectures"] == ["K2HorizonForCausalLM"]
    assert raw["transformers_version"] == "4.57.1"
    assert raw["hidden_act"] == "silu"
    assert raw["dtype"] == "bfloat16"
    assert raw["hidden_size"] == 1536
    assert raw["intermediate_size"] == 5120
    assert raw["num_hidden_layers"] == 28
    assert raw["num_attention_heads"] == 32
    assert raw["num_key_value_heads"] == 8
    assert raw["head_dim"] == 64
    assert raw["mlp_only_layers"] == list(range(28))
    assert raw["num_experts"] == 0
    assert raw["num_shared_experts"] == 0
    assert raw["moe_intermediate_size"] == 0
    assert raw["layernorm_num_groups"] == 1
    assert raw["query_key_norm"] is False
    assert "attention_gate_func" not in raw
    assert raw["router_scaling_factor"] is None
    assert raw["rope_parameters"]["rope_type"] == "yarn"
    assert raw["rope_head_dim"] == 64
    flat = _tc(raw)
    assert flat["model_type"] == "k2_horizon"
    assert flat["architectures"] == ["K2HorizonForCausalLM"]
    assert flat["hidden_act"] == "silu"


def test_jais3_09b_bills_dense_product():
    """SiLU stays act. The new vector work is mlp_mul and nothing else."""
    m = get_model(_MID)
    assert m.hf_id == "inception42/Jais-3-0.9B"
    assert m.vec_kind == ""
    assert all(L.vec_kind == "" and L.product_rule == vr.RULE_DENSE for L in m.layers)
    assert m.mtp_layers == () and m.vision is None
    assert m.hidden == 1536 and m.n_layers == 28 and m.max_ctx == 131072
    assert m.vocab == 64256 and m.tie_embeddings is False and m.readout_rows == 0
    assert m.layers[0].ffn.d_ff == 5120 and m.layers[0].ffn.kind == "dense" and m.layers[0].ffn.gated
    assert m.n_layers * m.layers[0].ffn.d_ff == WIDTH
    assert m.layers[0].core.kind == "gqa" and m.layers[0].core.causal is True
    assert m.layers[0].core.window is None and m.layers[0].core.out_gate_fn == ""
    assert m.layers[0].attn_linears[0].n == 32 * 64
    assert m.layers[0].attn_linears[0].n != m.hidden
    assert m.layers[0].attn_linears[1].n == 8 * 64
    assert m.layers[0].attn_linears[3].k == 32 * 64
    assert m.layers[0].misc_params == 2 * 1536
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and m.quantized_release is False
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.fmt("mlp").fmt == "bf16" and m.fmt("attn").fmt == "bf16"
    assert m.params() == 1_078_285_824
    assert m.param_check()["rel_err"] == 0.0
    assert m.release_bytes == 2_156_571_648
    assert any(n.startswith("0.507:") for n in m.notes)
    aliased = get_model(m.hf_id)
    assert aliased.id == _MID and aliased.layers[0].product_rule == vr.RULE_DENSE
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    bare = _bare(m)
    flops_expect = 28 * (2 * 4096 * 1536 * (2 * 5120) + 2 * 4096 * 5120 * 1536)
    ops = build_rank_ops(m, 0, ph, Shard())
    bare_ops = build_rank_ops(bare, 0, ph, Shard())
    assert _ffn_names(ops) == ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
    assert _ffn_names(bare_ops) == ("mlp.gate_up", "mlp.down", "act")
    by = {o.name: o for o in ops}
    bare_by = {o.name: o for o in bare_ops}
    assert _gemm_sig(ops) == _gemm_sig(bare_ops)
    assert by["mlp_mul"].vec == float(4096 * 5120) and by["mlp_mul"].sfu == 0.0
    assert by["mlp_mul"].flops == 0.0 and by["mlp_mul"].a_fmt == "bf16"
    assert by["act"].a_fmt == "bf16"
    assert by["act"].vec == bare_by["act"].vec == 4096 * 5120 * 4
    assert by["act"].sfu == bare_by["act"].sfu == float(4096 * 5120 * 2)
    assert _vec(ops)[0] - _vec(bare_ops)[0] == float(4096 * 5120)
    assert _vec(ops)[1] == _vec(bare_ops)[1]
    assert by["attn_norm"].a_fmt == "bf16" and by["ffn_norm"].a_fmt == "bf16"
    assert by["attn_norm"].sfu == 4096 and by["ffn_norm"].sfu == 4096
    assert by["attn_norm"].vec == bare_by["attn_norm"].vec
    assert by["ffn_norm"].vec == bare_by["ffn_norm"].vec
    assert "q_rms" not in by and "k_rms" not in by and "gelu" not in by
    assert by["mlp.gate_up"].k == 1536 and by["mlp.gate_up"].n == 2 * 5120
    assert by["mlp.down"].k == 5120 and by["mlp.down"].n == 1536
    assert by["mlp.gate_up"].w_fmt == "bf16" and by["mlp.down"].w_fmt == "bf16"
    assert by["rope"].vec == bare_by["rope"].vec
    assert by["mlp.gate_up"].w_bits == bare_by["mlp.gate_up"].w_bits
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
    assert head["final_norm"].vec == bare_head["final_norm"].vec == 4096 * 1536 * 4
    for tp in (2, 4, 8):
        split = build_rank_ops(m, 0, ph, Shard(tp=tp))
        assert next(o for o in split if o.name == "mlp_mul").vec * tp == 4096 * 5120
        assert next(o for o in split if o.name == "mlp.down").k == 5120 // tp
    asked = replace(m, act_fmt="fp8")
    got_fp8 = {o.name: o for o in build_rank_ops(asked, 0, ph, Shard())}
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
    cases = (
        ({**cfg, "hidden_act": "gelu"}, "jais3 0.9b hidden_act is not silu"),
        ({**cfg, "swiglu_limit": 7.0}, "jais3 0.9b swiglu_limit is set"),
        ({**cfg, "partial_rotary_factor": 0.5}, "jais3 0.9b partial_rotary_factor is set"),
        ({**cfg, "output_gate_type": "swish"}, "jais3 0.9b output_gate_type is set"),
        ({**cfg, "num_experts": 8}, "jais3 0.9b moe key is set"),
        ({**cfg, "num_shared_experts": 1}, "jais3 0.9b moe key is set"),
        ({**cfg, "moe_intermediate_size": 512}, "jais3 0.9b moe key is set"),
        ({**cfg, "mlp_only_layers": [0]}, "jais3 0.9b mlp_only_layers is not every layer"),
        ({**cfg, "attention_gate_func": None}, "jais3 0.9b attention_gate_func is set"),
        ({**cfg, "attention_gate_func": "silu"}, "jais3 0.9b attention_gate_func is set"),
        ({**cfg, "query_key_norm": True}, "jais3 0.9b query_key_norm is not false"),
        ({**cfg, "layernorm_num_groups": 4}, "jais3 0.9b layernorm_num_groups is not 1"),
        ({**cfg, "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"}},
         "jais3 0.9b rope_parameters is not yarn"),
        ({**cfg, "rope_theta": 10000.0}, "jais3 0.9b rope_theta is not 1000000"),
        ({**cfg, "hidden_size": 4096}, "jais3 0.9b geometry is not the published row"),
        ({**cfg, "transformers_version": "5.13.0"},
         "jais3 0.9b transformers_version is not 4.57.1"),
        ({**cfg, "model_type": "qwen2"}, "jais3 0.9b model_type is not k2_horizon"),
        ({**cfg, "pad_token_id": None}, "jais3 0.9b pad_token_id is not 64255"),
        ({**cfg, "vocab_size": 250624}, "jais3 0.9b vocab_size is not 64256"),
        ({**cfg, "max_position_embeddings": 524288},
         "jais3 0.9b max_position_embeddings is not 131072"),
        ({**cfg, "router_scaling_factor": 1.0}, "jais3 0.9b router_scaling_factor is set"),
        ({**cfg, "mova_num_experts": 64}, "jais3 0.9b mova key is set"),
        ({**cfg, "tie_word_embeddings": True}, "jais3 0.9b tie_word_embeddings is not false"),
        ({**cfg, "dtype": "float16"}, "jais3 0.9b dtype is not bfloat16"),
        ({**cfg, "quantization_config": {"quant_method": "fp8"}},
         "jais3 0.9b quantization_config is set"),
        ({**cfg, "layer_types": ["full_attention"] * 28}, "jais3 0.9b layer_types is set"),
        ({**cfg, "jev_prompt_attention": "bidirectional"},
         "jais3 0.9b jev prompt attention is set"),
        ({**cfg, "sage_decision_attention": {
            "mode": "noncausal_full_attention",
            "gated_delta_net": "unchanged causal recurrence",
            "head": "marker",
            "full_attention_layers": 28,
            "gated_delta_net_layers": 0,
        }}, "jais3 0.9b sage marker is set"),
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
        _bill_jais3_09b_product(tagged, cfg)
        raise AssertionError("tagged kind accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 0.9b vec_kind is already set"
    readout = replace(m, readout_rows=255, layers=tuple(replace(L, product_rule="") for L in m.layers))
    try:
        _bill_jais3_09b_product(readout, cfg)
        raise AssertionError("readout accepted")
    except ValueError as exc:
        assert str(exc) == "jais3 0.9b readout is set"


def test_same_width_and_other_k2_stay():
    ph = Phase("prefill", 1, 16, 0)
    ids = [e["id"] for e in entries()]
    hits = [mid for mid in ids if _product_width(get_model(mid)) == WIDTH]
    assert hits == [_MID]
    k2 = []
    for mid in ids:
        other = get_model(mid)
        rel = load_release(other.hf_id)
        if not rel or not isinstance(rel.get("config"), dict):
            continue
        if rel["config"].get("model_type") == "k2_horizon":
            k2.append(mid)
    assert set(k2) == {_MID, *_K2_DENSE, *_K2_KIND, *_K2_UNBOUND}
    for mid in _K2_DENSE:
        other = get_model(mid)
        assert other.vec_kind == ""
        assert other.layers[0].product_rule == vr.RULE_DENSE
        assert mid in vr.UNBOUND_PRODUCT_RULES
        assert other.n_layers * other.layers[0].ffn.d_ff != WIDTH
    for mid in _K2_KIND:
        other = get_model(mid)
        assert other.vec_kind == "jais3_swiglu"
        assert mid in vr.JAIS3_IDS
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert all(L.product_rule == "" for L in other.layers)
        assert other.n_layers * other.layers[0].ffn.d_ff != WIDTH
    horizon = (
        "dense_silu_product",
        "routed_shared_one_silu_product",
        "shared_one_silu_product",
    )
    for mid in _K2_UNBOUND:
        other = get_model(mid)
        assert other.vec_kind == ""
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert mid in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert all(L.product_rule == "" and L.vec_kind == "" for L in other.layers)
        assert all(L.product_rules == horizon for L in other.layers)
        skipped = _apply_unbound_product_rule(other, _tc(load_release(other.hf_id)["config"]))
        assert skipped is other
        assert "mlp_mul" in _ffn_names(build_rank_ops(other, 0, ph, Shard()))
        assert _product_width(other) != WIDTH
    for mid in ("glm-4.5", "glm-4.6"):
        other = get_model(mid)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert other.vec_kind != "glm5_swiglu"
        assert other.layers[0].product_rule == ""
        skipped = _apply_unbound_product_rule(other, _tc(load_release(other.hf_id)["config"]))
        assert skipped is other
        assert "mlp_mul" not in _ffn_names(build_rank_ops(other, 0, ph, Shard()))
    assert get_model("intern-decision-2b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("granite-speech-5.0-2b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("jais-3-7b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("jais-3-3.7b").layers[0].product_rule == vr.RULE_DENSE


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
