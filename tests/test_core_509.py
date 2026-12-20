"""0.509: ERNIE-4.5-0.3B-PT silu(gate)*up uses dense_silu_product.

The published ernie4_5 row is dense SwiGLU, hidden_act silu, 18 * 3072.
vec_kind stays empty. The row is outside the front 60 and is not moved.
The product is the main-stack MLP width. q width is heads times head_dim
and is not hidden. The same-width clone ernie-4.5-0.3b-base-pt stays
unbound. glm-4.5 / glm-4.6 stay unbound and off glm5_swiglu. No new
vec_kind and no new product_rule.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops, head_ops
from accel_dse.core.model import (
    _apply_unbound_product_rule, _bill_ernie_0_3b_product, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "ernie-4.5-0.3b-pt"
_CLONE = "ernie-4.5-0.3b-base-pt"
WIDTH = 18 * 3072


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
    assert __version__ == "0.581.0"
    assert WIDTH == 55_296
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 124
    assert ids.index(_CLONE) == 125
    assert _MID not in ids[:60] and _CLONE not in ids[:60]
    assert "ernie-4.5-0.3b-pt-fp8" not in ids
    assert "ernie-4.5-0.3b-fp8" not in ids
    assert "ernie_0_3b" not in vr.FROZEN_PRODUCT_KINDS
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
    assert _CLONE not in vr.UNBOUND_PRODUCT_RULES
    assert "glm-4.5" not in vr.GLM5_IDS and "glm-4.6" not in vr.GLM5_IDS
    assert "glm-4.5" not in vr.UNBOUND_PRODUCT_RULES
    assert "glm-4.6" not in vr.UNBOUND_PRODUCT_RULES
    raw = load_release("baidu/ERNIE-4.5-0.3B-PT")["config"]
    assert raw["model_type"] == "ernie4_5"
    assert raw["architectures"] == ["Ernie4_5ForCausalLM"]
    assert raw["transformers_version"] == "4.54.0.dev0"
    assert raw["hidden_act"] == "silu"
    assert raw["torch_dtype"] == "bfloat16"
    assert "dtype" not in raw
    assert raw["hidden_size"] == 1024
    assert raw["intermediate_size"] == 3072
    assert raw["num_hidden_layers"] == 18
    assert raw["num_attention_heads"] == 16
    assert raw["num_key_value_heads"] == 2
    assert raw["head_dim"] == 128
    assert raw["hidden_size"] // raw["num_attention_heads"] == 64
    assert raw["head_dim"] != raw["hidden_size"] // raw["num_attention_heads"]
    assert raw["use_bias"] is False
    assert raw["tie_word_embeddings"] is True
    assert raw["rope_scaling"] is None
    assert raw["rope_theta"] == 500000.0
    assert raw["rms_norm_eps"] == 1e-5
    assert raw["vocab_size"] == 103424
    assert (raw["bos_token_id"], raw["eos_token_id"], raw["pad_token_id"]) == (1, 2, 0)
    assert raw["max_position_embeddings"] == 131072
    assert raw["use_cache"] is True
    assert "num_nextn_predict_layers" not in raw
    assert "layer_types" not in raw
    assert "vision_config" not in raw
    flat = _tc(raw)
    assert flat["model_type"] == "ernie4_5"
    assert flat["architectures"] == ["Ernie4_5ForCausalLM"]
    assert flat["hidden_act"] == "silu"
    assert flat["torch_dtype"] == "bfloat16"
    base = load_release("baidu/ERNIE-4.5-0.3B-Base-PT")["config"]
    assert base == raw


def test_ernie_0_3b_bills_dense_product():
    """SiLU stays act. The new vector work is mlp_mul and nothing else."""
    m = get_model(_MID)
    assert m.hf_id == "baidu/ERNIE-4.5-0.3B-PT"
    assert m.vec_kind == ""
    assert all(L.vec_kind == "" and L.product_rule == vr.RULE_DENSE for L in m.layers)
    assert m.mtp_layers == () and m.vision is None
    assert m.hidden == 1024 and m.n_layers == 18 and m.max_ctx == 131072
    assert m.vocab == 103424 and m.tie_embeddings is True and m.readout_rows == 0
    assert m.layers[0].ffn.d_ff == 3072 and m.layers[0].ffn.kind == "dense" and m.layers[0].ffn.gated
    assert m.n_layers * m.layers[0].ffn.d_ff == WIDTH
    assert m.layers[0].core.kind == "gqa" and m.layers[0].core.causal is True
    assert m.layers[0].core.window is None and m.layers[0].core.out_gate_fn == ""
    assert m.layers[0].attn_linears[0].n == 16 * 128
    assert m.layers[0].attn_linears[0].n != m.hidden
    assert m.layers[0].attn_linears[1].n == 2 * 128
    assert m.layers[0].attn_linears[3].k == 16 * 128
    assert m.layers[0].misc_params == 2 * 1024
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and m.quantized_release is False
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.fmt("mlp").fmt == "bf16" and m.fmt("attn").fmt == "bf16"
    assert m.params() == 360_748_032
    assert m.param_check()["rel_err"] == 0.0
    assert m.release_bytes == 721_496_064
    assert any(n.startswith("0.509:") for n in m.notes)
    aliased = get_model(m.hf_id)
    assert aliased.id == _MID and aliased.layers[0].product_rule == vr.RULE_DENSE
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    bare = _bare(m)
    flops_expect = 18 * (2 * 4096 * 1024 * (2 * 3072) + 2 * 4096 * 3072 * 1024)
    ops = build_rank_ops(m, 0, ph, Shard())
    bare_ops = build_rank_ops(bare, 0, ph, Shard())
    assert _ffn_names(ops) == ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
    assert _ffn_names(bare_ops) == ("mlp.gate_up", "mlp.down", "act")
    by = {o.name: o for o in ops}
    bare_by = {o.name: o for o in bare_ops}
    assert _gemm_sig(ops) == _gemm_sig(bare_ops)
    assert by["mlp_mul"].vec == float(4096 * 3072) and by["mlp_mul"].sfu == 0.0
    assert by["mlp_mul"].flops == 0.0 and by["mlp_mul"].a_fmt == "bf16"
    assert by["act"].a_fmt == "bf16"
    assert by["act"].vec == bare_by["act"].vec == 4096 * 3072 * 4
    assert by["act"].sfu == bare_by["act"].sfu == float(4096 * 3072 * 2)
    assert _vec(ops)[0] - _vec(bare_ops)[0] == float(4096 * 3072)
    assert _vec(ops)[1] == _vec(bare_ops)[1]
    assert by["attn_norm"].a_fmt == "bf16" and by["ffn_norm"].a_fmt == "bf16"
    assert by["attn_norm"].sfu == 4096 and by["ffn_norm"].sfu == 4096
    assert by["attn_norm"].vec == bare_by["attn_norm"].vec
    assert by["ffn_norm"].vec == bare_by["ffn_norm"].vec
    assert "q_rms" not in by and "k_rms" not in by and "gelu" not in by
    assert by["mlp.gate_up"].k == 1024 and by["mlp.gate_up"].n == 2 * 3072
    assert by["mlp.down"].k == 3072 and by["mlp.down"].n == 1024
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
    assert head["final_norm"].vec == bare_head["final_norm"].vec == 4096 * 1024 * 4
    for tp in (2, 4, 8):
        split = build_rank_ops(m, 0, ph, Shard(tp=tp))
        assert next(o for o in split if o.name == "mlp_mul").vec * tp == 4096 * 3072
        assert next(o for o in split if o.name == "mlp.down").k == 3072 // tp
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
        ({**cfg, "hidden_act": "gelu"}, "ernie 0.3b hidden_act is not silu"),
        ({**cfg, "swiglu_limit": 7.0}, "ernie 0.3b swiglu_limit is set"),
        ({**cfg, "partial_rotary_factor": 0.5}, "ernie 0.3b partial_rotary_factor is set"),
        ({**cfg, "output_gate_type": "swish"}, "ernie 0.3b output_gate_type is set"),
        ({**cfg, "num_experts": 8}, "ernie 0.3b moe key is set"),
        ({**cfg, "layer_types": ["full_attention"] * 18}, "ernie 0.3b layer_types is set"),
        ({**cfg, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}},
         "ernie 0.3b rope_parameters is set"),
        ({**cfg, "rope_scaling": {"rope_type": "yarn", "factor": 2.0}},
         "ernie 0.3b rope_scaling is not null"),
        ({**cfg, "rope_theta": 10000.0}, "ernie 0.3b rope_theta is not 500000"),
        ({**cfg, "hidden_size": 2048}, "ernie 0.3b geometry is not the published row"),
        ({**cfg, "head_dim": 64}, "ernie 0.3b geometry is not the published row"),
        ({**cfg, "transformers_version": "5.6.0"},
         "ernie 0.3b transformers_version is not 4.54.0.dev0"),
        ({**cfg, "model_type": "llama"}, "ernie 0.3b model_type is not ernie4_5"),
        ({**cfg, "architectures": ["LlamaForCausalLM"]},
         "ernie 0.3b architecture is not ernie4_5"),
        ({**cfg, "pad_token_id": None}, "ernie 0.3b token ids are not the published row"),
        ({**cfg, "vocab_size": 32000}, "ernie 0.3b vocab_size is not 103424"),
        ({**cfg, "max_position_embeddings": 8192},
         "ernie 0.3b max_position_embeddings is not 131072"),
        ({**cfg, "tie_word_embeddings": False}, "ernie 0.3b tie_word_embeddings is not true"),
        ({**cfg, "dtype": "float16"}, "ernie 0.3b dtype is not bfloat16"),
        ({**cfg, "torch_dtype": "float32"}, "ernie 0.3b dtype is not bfloat16"),
        ({**cfg, "quantization_config": {"quant_method": "fp8"}},
         "ernie 0.3b quantization_config is set"),
        ({**cfg, "jev_prompt_attention": "bidirectional"},
         "ernie 0.3b jev prompt attention is set"),
        ({**cfg, "sage_decision_attention": {
            "mode": "noncausal_full_attention",
            "gated_delta_net": "unchanged causal recurrence",
            "head": "marker",
            "full_attention_layers": 18,
            "gated_delta_net_layers": 0,
        }}, "ernie 0.3b sage marker is set"),
        ({**cfg, "use_bias": None}, "ernie 0.3b use_bias is not false"),
        ({**cfg, "rms_norm_eps": 1e-6}, "ernie 0.3b rms_norm_eps is not 1e-5"),
        ({**cfg, "initializer_range": 0.01}, "ernie 0.3b initializer_range is not 0.02"),
        ({**cfg, "sliding_window": 4096}, "ernie 0.3b sliding_window is set"),
        ({**cfg, "attention_bias": False}, "ernie 0.3b bias key is set"),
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
        _bill_ernie_0_3b_product(tagged, cfg)
        raise AssertionError("tagged kind accepted")
    except ValueError as exc:
        assert str(exc) == "ernie 0.3b vec_kind is already set"
    readout = replace(m, readout_rows=255, layers=tuple(replace(L, product_rule="") for L in m.layers))
    try:
        _bill_ernie_0_3b_product(readout, cfg)
        raise AssertionError("readout accepted")
    except ValueError as exc:
        assert str(exc) == "ernie 0.3b readout is set"
    base = get_model(_CLONE)
    try:
        _bill_ernie_0_3b_product(base, cfg)
        raise AssertionError("base clone accepted")
    except ValueError as exc:
        assert str(exc) == "ernie 0.3b id is not the published row"


def test_same_width_clone_and_glm_stay_unbound():
    ph = Phase("prefill", 1, 16, 0)
    ids = [e["id"] for e in entries()]
    hits = [mid for mid in ids if _product_width(get_model(mid)) == WIDTH]
    assert hits == [_MID, _CLONE]
    other = get_model(_CLONE)
    assert other.id == _CLONE
    assert other.hf_id == "baidu/ERNIE-4.5-0.3B-Base-PT"
    assert other.vec_kind == ""
    assert _CLONE not in vr.UNBOUND_PRODUCT_RULES
    assert other.layers[0].product_rule == ""
    assert other.hidden == 1024 and other.n_layers == 18
    assert other.layers[0].ffn.d_ff == 3072
    assert other.n_layers * other.layers[0].ffn.d_ff == WIDTH
    assert other.layers[0].attn_linears[0].n == 16 * 128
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
    assert get_model("intern-decision-0.8b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("jais-3-0.9b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("intern-decision-2b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("granite-speech-5.0-2b").layers[0].product_rule == vr.RULE_DENSE


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
