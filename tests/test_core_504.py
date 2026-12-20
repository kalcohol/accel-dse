"""0.504: Intern-Decision-4B silu(gate)*up uses dense_silu_product.

The canonical qwen3_5_text 4B row is dense SwiGLU, hidden_act silu,
32 * 9216. vec_kind stays empty. The row is outside the front 60 and is
not moved. The product is the main-stack MLP width. The config names one
MTP layer and the release has no MTP weights, so that layer stays
unbuilt. Same-width clones stay unbound. glm-4.5 / glm-4.6 stay unbound
and off glm5_swiglu. No new vec_kind.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops, head_ops
from accel_dse.core.model import (
    _apply_unbound_product_rule, _bill_intern_decision_4b_product, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "intern-decision-4b"
_CLONES = (
    "startlux-decision-v1-4b",
    "startlux-decision-v1.1-4b-instant",
    "startlux-decision-v1.1-4b-autothink",
    "userrepgen-4b",
    "pplx-decider-flash-v1.2",
    "sage-decision-1.5-4b",
)
WIDTH = 32 * 9216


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
    assert __version__ == "0.573.0"
    assert WIDTH == 294_912
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 144
    assert _MID not in ids[:60]
    assert "intern-decision-4b-fp8" not in ids
    assert "intern_decision_4b" not in vr.FROZEN_PRODUCT_KINDS
    assert "glm5_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert vr.RULE_DENSE == "dense_silu_product"
    assert vr.UNBOUND_PRODUCT_RULES[_MID] == vr.RULE_DENSE
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert "glm-4.5" not in vr.GLM5_IDS and "glm-4.6" not in vr.GLM5_IDS
    for mid in _CLONES:
        assert mid not in vr.UNBOUND_PRODUCT_RULES


def test_intern_decision_4b_bills_dense_product():
    """SiLU stays act. The new vector work is mlp_mul and nothing else."""
    m = get_model(_MID)
    assert m.hf_id == "internlm/Intern-Decision-4B"
    assert m.vec_kind == ""
    assert all(L.vec_kind == "" and L.product_rule == vr.RULE_DENSE for L in m.layers)
    assert m.mtp_layers == ()
    assert m.hidden == 2560 and m.n_layers == 32 and m.max_ctx == 262144
    assert m.layers[0].ffn.d_ff == 9216 and m.layers[0].ffn.kind == "dense" and m.layers[0].ffn.gated
    assert m.n_layers * m.layers[0].ffn.d_ff == WIDTH
    assert m.layers[0].core.kind == "linear" and m.layers[3].core.kind == "gqa"
    assert m.layers[0].core.causal is True and m.layers[3].core.causal is True
    assert m.layers[3].attn_linears[0].n == 16 * 256 * 2
    assert m.layers[3].attn_linears[0].n != m.hidden
    assert m.layers[3].misc_params == 2 * 2560 + 2 * 256
    assert m.layers[0].misc_params == 8192 * 4 + 2 * 32 + 128 + 2 * 2560
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and m.quantized_release is False
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.fmt("lin_ba").fmt == "bf16" and m.fmt("mlp").fmt == "bf16"
    assert m.tie_embeddings is True and m.readout_rows == 0
    assert m.params() == 4_205_751_296
    assert m.param_check()["rel_err"] == 0.0
    assert m.release_bytes == 8_411_510_272
    assert m.vision is not None and m.vision.params == 333_514_240
    assert any(n.startswith("0.504:") for n in m.notes)
    aliased = get_model(m.hf_id)
    assert aliased.id == _MID and aliased.layers[0].product_rule == vr.RULE_DENSE
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    bare = _bare(m)
    flops_expect = 32 * (2 * 4096 * 2560 * (2 * 9216) + 2 * 4096 * 9216 * 2560)
    for li in (0, 3):
        ops = build_rank_ops(m, li, ph, Shard())
        bare_ops = build_rank_ops(bare, li, ph, Shard())
        assert _ffn_names(ops) == ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
        assert _ffn_names(bare_ops) == ("mlp.gate_up", "mlp.down", "act")
        by = {o.name: o for o in ops}
        bare_by = {o.name: o for o in bare_ops}
        assert _gemm_sig(ops) == _gemm_sig(bare_ops)
        assert by["mlp_mul"].vec == float(4096 * 9216) and by["mlp_mul"].sfu == 0.0
        assert by["mlp_mul"].flops == 0.0 and by["mlp_mul"].a_fmt == "bf16"
        assert by["act"].a_fmt == "bf16"
        assert by["act"].vec == bare_by["act"].vec == 4096 * 9216 * 4
        assert by["act"].sfu == bare_by["act"].sfu == float(4096 * 9216 * 2)
        assert _vec(ops)[0] - _vec(bare_ops)[0] == float(4096 * 9216)
        assert _vec(ops)[1] == _vec(bare_ops)[1]
        assert by["attn_norm"].a_fmt == "bf16" and by["ffn_norm"].a_fmt == "bf16"
        assert by["attn_norm"].sfu == 4096 and by["ffn_norm"].sfu == 4096
        assert "q_rms" not in by and "k_rms" not in by and "gelu" not in by
        assert by["mlp.gate_up"].k == 2560 and by["mlp.gate_up"].n == 2 * 9216
        assert by["mlp.down"].k == 9216 and by["mlp.down"].n == 2560
        assert by["mlp.gate_up"].w_fmt == "bf16" and by["mlp.down"].w_fmt == "bf16"
        if li == 3:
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
    assert head["final_norm"].vec == bare_head["final_norm"].vec == 4096 * 2560 * 4
    for tp in (2, 4, 8):
        split = build_rank_ops(m, 0, ph, Shard(tp=tp))
        assert next(o for o in split if o.name == "mlp_mul").vec * tp == 4096 * 9216
        assert next(o for o in split if o.name == "mlp.down").k == 9216 // tp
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
        ({**cfg, "hidden_act": "gelu"}, "intern decision 4b hidden_act is not silu"),
        ({**cfg, "swiglu_limit": 7.0}, "intern decision 4b swiglu_limit is set"),
        ({**cfg, "output_gate_type": "swish"}, "intern decision 4b output_gate_type is set"),
        ({**cfg, "num_experts": 8}, "intern decision 4b moe key is set"),
        ({**cfg, "mlp_only_layers": [0]}, "intern decision 4b mlp_only_layers is not empty"),
        ({**cfg, "rope_parameters": None}, "intern decision 4b rope_parameters is not mrope"),
        ({**cfg, "mtp_num_hidden_layers": 0}, "intern decision 4b mtp is not one"),
        ({**cfg, "tie_word_embeddings": False}, "intern decision 4b tie_word_embeddings is not true"),
        ({**cfg, "hidden_size": 4096}, "intern decision 4b geometry is not the published row"),
        ({**cfg, "layer_types": ["full_attention"] * 32},
         "intern decision 4b layer_types is not 3 linear then 1 full"),
        ({**cfg, "jev_prompt_attention": "bidirectional"},
         "intern decision 4b jev prompt attention is set"),
        ({**cfg, "sage_decision_attention": {
            "mode": "noncausal_full_attention",
            "gated_delta_net": "unchanged causal recurrence",
            "head": "marker",
            "full_attention_layers": 8,
            "gated_delta_net_layers": 24,
        }}, "intern decision 4b sage marker is set"),
        ({**cfg, "quantization_config": {"quant_method": "fp8"}},
         "intern decision 4b quantization_config is set"),
    )
    for patched, message in cases:
        _reject(m.id, m.hf_id, rel, cfg, patched, message)
    vis = dict(cfg["vision_config"])
    vis["hidden_act"] = "silu"
    _reject(m.id, m.hf_id, rel, cfg, {**cfg, "vision_config": vis},
            "qwen35 vision hidden_act is not gelu_pytorch_tanh")
    vis = dict(cfg["vision_config"])
    vis["depth"] = 27
    _reject(m.id, m.hf_id, rel, cfg, {**cfg, "vision_config": vis},
            "intern decision 4b vision depth is not 24")
    ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
    try:
        build_rank_ops(replace(m, layers=(ungated,) + m.layers[1:]), 0, ph, Shard())
        raise AssertionError("ungated accepted")
    except ValueError as exc:
        assert str(exc) == "dense silu product is not gate_up then down"
    tagged = replace(m, vec_kind="glm5_swiglu")
    try:
        _bill_intern_decision_4b_product(tagged, cfg)
        raise AssertionError("tagged kind accepted")
    except ValueError as exc:
        assert str(exc) == "intern decision 4b vec_kind is already set"
    readout = replace(m, readout_rows=255, layers=tuple(replace(L, product_rule="") for L in m.layers))
    try:
        _bill_intern_decision_4b_product(readout, cfg)
        raise AssertionError("readout accepted")
    except ValueError as exc:
        assert str(exc) == "intern decision 4b readout is set"


def test_same_width_clones_and_glm_stay_unbound():
    ph = Phase("prefill", 1, 16, 0)
    for mid in _CLONES:
        other = get_model(mid)
        assert other.id == mid
        assert other.vec_kind == ""
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert other.layers[0].product_rule == ""
        assert other.n_layers * other.layers[0].ffn.d_ff == WIDTH
        skipped = _apply_unbound_product_rule(other, _tc(load_release(other.hf_id)["config"]))
        assert skipped is other
        assert "mlp_mul" not in _ffn_names(build_rank_ops(other, 0, ph, Shard()))
    # 0.508 bills intern-decision-0.8b. vec_kind stays empty.
    other = get_model("intern-decision-0.8b")
    assert vr.UNBOUND_PRODUCT_RULES["intern-decision-0.8b"] == vr.RULE_DENSE
    assert other.vec_kind == ""
    assert other.layers[0].product_rule == vr.RULE_DENSE
    assert other.n_layers * other.layers[0].ffn.d_ff == 24 * 3584
    assert other.n_layers * other.layers[0].ffn.d_ff != WIDTH
    for mid in ("glm-4.5", "glm-4.6"):
        other = get_model(mid)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert other.vec_kind != "glm5_swiglu"
        assert other.layers[0].product_rule == ""
        skipped = _apply_unbound_product_rule(other, _tc(load_release(other.hf_id)["config"]))
        assert skipped is other
        assert "mlp_mul" not in _ffn_names(build_rank_ops(other, 0, ph, Shard()))
    routed = get_model("qwen3-vl-30b-a3b")
    assert routed.layers[0].product_rule == vr.RULE_ROUTED_PLAIN
    assert routed.n_layers * routed.layers[0].ffn.top_k * routed.layers[0].ffn.d_expert == WIDTH
    assert get_model("qwen3.5-9b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("mellum2.1-12b-a2.5b-thinking").layers[0].product_rule == vr.RULE_ROUTED_PLAIN


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
