"""0.540: official Reflection BeamForCausalLM rows bill two silu products.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty. product_rule stays empty. When product_rules is set and
product_rule is empty, resolve uses the tuple for product sites and
returns no kind binding. ir.py bills dense_silu_product on the dense
prefix and routed_gated_silu_product on the MoE layers. Group routing
rejects routed_plain. There is no shared expert, so routed_shared_one
fails. latent is 0, so routed_latent is ineligible. No new vec_kind
and no new RULES id. UNBOUND_PRODUCT_RULES stays at 40.
UNBOUND_MULTI_PRODUCT_RULES grows from 28 to 30.

BF16 GEMMs match act_fmt bf16. FP8 ignore leaves dense and expert
projections quantized, so those GEMMs are fp8 and match act_fmt fp8.
NVFP4 keeps expert GEMMs at nvfp4 while mlp_mul would follow act_fmt
bf16. The DFlash2 pair has the same mismatch and an untagged draft.
Those two rows stay unbound.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.evaluate import evaluate
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.mapping import vector_seconds
from accel_dse.core.model import (
    _beam_release_config, _bill_beam_product, from_release, load_release)
from accel_dse.core.scenario import Scenario
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_ROWS = (
    ("beam-1.0-501b-a23b", "reflection/Beam-1.0-501B-A23B", 214, False),
    ("beam-1.0-501b-a23b-fp8", "reflection/Beam-1.0-501B-A23B-FP8", 215, True),
)
_EXCLUDED = (
    ("beam-1.0-501b-a23b-nvfp4", "reflection/Beam-1.0-501B-A23B-NVFP4", 216),
    ("beam-1.0-501b-a23b-nvfp4-dflash2",
     "reflection/Beam-1.0-501B-A23B-NVFP4+reflection/Beam-1.0-501B-A23B-DFlash2", 217),
)
_RULES = ("dense_silu_product", "routed_gated_silu_product")
_PRIOR = {
    "qwen4-35b-a3b", "qwen4-35b-a3b-fp8", "glm-4.7", "glm-4.7-fp8",
    "qwen3-coder-next-fp8", "glm-4.7-flash", "hunyuan-a13b-instruct",
    "jais-3-375b-a23b", "jais-3-375b-a23b-fp8",
    "jais-3-mova-36b-a4b", "jais-3-mova-36b-a4b-fp8",
    "lfm2.5-24b-a2b", "lfm2.5-24b-a2b-fp8", "lfm2.5-8b-a1b",
    "hy-memory-30b-a3b", "hy-memory-30b-a3b-fp8", "hy3",
    "ling-3.0-tiny", "ling-3.0-flash", "ling-3.1-flash",
    "ernie-4.5-21b-a3b-pt", "ernie-4.5-21b-a3b-base-pt",
    "ernie-4.5-21b-a3b-thinking",
    "longcat-flash-chat", "longcat-flash-thinking",
    "longcat-flash-thinking-2601", "longcat-flash-prover",
    "longcat-flash-thinking-2601-fp8",
}
_H = 5120
_INNER = 20480
_DE = 2560
_EXP = 256
_TOPK = 8
_DEPTH = 52
_DENSE_N = 3
_MOE_N = _DEPTH - _DENSE_N
_WIDTH = _DENSE_N * _INNER + _MOE_N * _TOPK * _DE
_HEADS = 48
_KV = 8
_HD = 128
_FULL = (5, 11, 17, 23, 29, 35, 41, 47, 51)
_VOCAB = 151936
_CTX = 1048576
_ATTN_MISC = 4 * _H + 2 * _HD + _HEADS
_FP8_IGNORE = ["lm_head", "model.embed_tokens", "re:.*mlp\\.gate$"]
_WRONG = "beam multi product rules are not dense and routed gated silu"


def _names(ops):
    return [o.name for o in ops]


def _gemms(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt, o.a_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _bare(m):
    return replace(m, layers=tuple(replace(L, product_rules=()) for L in m.layers))


def _reject(mid, hf, rel, patched, message):
    try:
        from_release(mid, hf, rel, patched)
        raise AssertionError(message)
    except ValueError as exc:
        assert str(exc) == message, (message, str(exc))


def _fpx(top):
    h = hashlib.sha256()
    for e in entries()[:60]:
        if e["id"].startswith("deepseek-v4"):
            continue
        for extra in ({}, {"chip": {"slc_mib": 256}}, {"chip": {"slc_mib": 256, "slc_policy": "lru"}},
                      {"layout": {"tp": 2}}):
            try:
                h.update(json.dumps(evaluate(Scenario.from_dict({"model": e["id"], **top, **extra})).summary(),
                                    sort_keys=True, default=str).encode())
            except Exception as ex:  # noqa: BLE001
                h.update(type(ex).__name__.encode())
    return h.hexdigest()[:16]


def test_version_catalog_and_tables():
    assert __version__ == "0.584.0"
    assert _WIDTH == 1064960
    assert _TOPK * _DE == _INNER
    assert len(_PRIOR) == 28
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    beam = []
    for e in entries():
        rel = load_release(e["hf_id"])
        if rel is not None and rel["config"].get("model_type") == "beam":
            beam.append(e["id"])
    assert beam == [mid for mid, *_rest in _ROWS] + [mid for mid, *_rest in _EXCLUDED]
    for mid, _hf, idx, *_rest in _ROWS:
        assert ids.index(mid) == idx
        assert mid not in ids[:60]
    for mid, _hf, idx in _EXCLUDED:
        assert ids.index(mid) == idx
        assert mid not in ids[:60]
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {mid for mid, *_rest in _ROWS} | {
        "step-3.5-flash", "ling-flash-2.0", "mimo-v2-flash", "flint", "longcat-flash-omni", "longcat-flash-lite", "longcat-flash-lite-fp8",
        "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
        "ming-3.0-asr-tiny", "ming-3.0-tts-tiny"}
    for mid, *_rest in _ROWS:
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    for mid, *_rest in _EXCLUDED:
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.UNBOUND_PRODUCT_RULES)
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
    assert len(vr.RULES) == 8
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert "beam" not in vr.FROZEN_PRODUCT_KINDS
    assert "beam_swiglu" not in vr.FROZEN_PRODUCT_KINDS
    rules, binding = vr.resolve("", "", _RULES)
    assert binding is None
    assert tuple(r.rule_id for r in rules) == _RULES
    assert vr.expert_fmt_key("", "", _RULES) == "act"


def test_official_beam_bills_dense_and_routed():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    bf16_cfg = None
    for mid, hf, _idx, fp8 in _ROWS:
        m = get_model(mid)
        rel = load_release(hf)
        cfg = rel["config"]
        built = from_release(mid, hf, rel, copy.deepcopy(cfg))
        assert cfg["model_type"] == "beam"
        assert cfg["architectures"] == ["BeamForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert "torch_dtype" not in cfg
        assert "dtype" not in cfg
        assert "first_k_dense_replace" not in cfg
        assert cfg["hidden_size"] == _H
        assert cfg["intermediate_size"] == _INNER
        assert cfg["moe_intermediate_size"] == _DE
        assert cfg["num_experts"] == _EXP
        assert cfg["num_experts_per_tok"] == _TOPK
        assert cfg["num_hidden_layers"] == _DEPTH
        assert cfg["vocab_size"] == _VOCAB
        assert cfg["max_position_embeddings"] == _CTX
        assert cfg["num_attention_heads"] == _HEADS
        assert cfg["num_key_value_heads"] == _KV
        assert cfg["head_dim"] == _HD
        assert cfg["sliding_window"] == 512
        assert cfg["n_group"] == 8 and cfg["topk_group"] == 4
        assert cfg["norm_topk_prob"] is True
        assert type(cfg["routed_scaling_factor"]) is float and cfg["routed_scaling_factor"] == 2.5
        assert cfg["output_router_logits"] is False
        assert cfg["attention_bias"] is False and cfg["tie_word_embeddings"] is False
        assert cfg["mlp_layer_types"] == ["dense"] * _DENSE_N + ["sparse"] * _MOE_N
        assert [i for i, kind in enumerate(cfg["layer_types"]) if kind == "full_attention"] == list(_FULL)
        rope = cfg["rope_parameters"]
        assert rope["full_attention"] is None
        assert type(rope["sliding_attention"]["rope_theta"]) is float
        assert rope["sliding_attention"]["rope_theta"] == 10000.0
        assert rope["sliding_attention"]["rope_type"] == "default"
        assert m.vec_kind == "" and built.vec_kind == ""
        assert any(n.startswith("0.540:") for n in m.notes)
        assert len(m.layers) == _DEPTH == len(built.layers)
        assert m.mtp_layers == () and built.mtp_layers == ()
        assert m.draft == "" and m.draft_dflash2 == ()
        assert m.hidden == _H and m.max_ctx == _CTX and m.vocab == _VOCAB
        assert m.vision is None and m.tie_embeddings is False
        assert m.kv_fmt == "bf16"
        assert m.quantized_release is fp8
        assert m.act_fmt == ("fp8" if fp8 else "bf16")
        assert m.fmt("router").fmt == "fp32"
        assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
        assert m.act_fmt_for("expert") == m.act_fmt
        assert m.act_fmt_for("mlp") == m.act_fmt
        assert m.param_check()["rel_err"] == 0.0
        assert m.release_params == 501267612352
        fm = dict(m.formats)
        assert "act_expert" not in fm and "act_mlp" not in fm and "act_attn" not in fm
        assert "expert_bf16" not in fm and "mlp_bf16" not in fm
        assert "act_expert_bf16" not in fm and "act_mlp_bf16" not in fm
        if fp8:
            assert set(cfg) - set(bf16_cfg) == {"quantization_config"}
            assert all(bf16_cfg[k] == cfg[k] for k in bf16_cfg)
            qc = cfg["quantization_config"]
            assert qc["quant_method"] == "compressed-tensors"
            assert qc["ignore"] == _FP8_IGNORE
            assert m.fmt("expert").fmt == "fp8" and m.fmt("mlp").fmt == "fp8"
            assert m.fmt("attn").fmt == "fp8"
            assert rel["roles"]["attn"]["bf16"]["params"] == _DEPTH * _HEADS
            assert set(rel["roles"]["expert"]) == {"fp8"}
            assert set(rel["roles"]["mlp"]) == {"fp8"}
        else:
            assert "quantization_config" not in cfg
            bf16_cfg = cfg
            assert m.fmt("expert").fmt == "bf16" and m.fmt("mlp").fmt == "bf16"
            assert m.fmt("attn").fmt == "bf16"
        total = dense_w = routed_w = 0
        n_dense = n_moe = 0
        for i, layer in enumerate(m.layers):
            assert layer.product_rules == _RULES and built.layers[i].product_rules == _RULES
            assert layer.product_rule == "" and layer.vec_kind == ""
            assert layer.ffn.expert_role == ""
            assert all(ln.role == "" for ln in (*layer.ffn_linears, *layer.attn_linears))
            assert layer.ffn.n_shared == 0 and layer.ffn.latent == 0
            window = None if i in _FULL else 512
            assert layer.core.window == window
            assert layer.attn_linears[0].n == 2 * _HEADS * _HD
            ops = build_rank_ops(m, i, one, Shard())
            bare = build_rank_ops(_bare(m), i, one, Shard())
            assert _gemms(ops) == _gemms(bare)
            qkv = next(o for o in ops if o.name == "attn.qkv")
            assert qkv.n == 2 * _HEADS * _HD + 2 * _KV * _HD and qkv.a_fmt == m.act_fmt
            muls = [o for o in ops if o.name == "mlp_mul"]
            names = _names(ops)
            assert len(muls) == 1 and muls[0].a_fmt == m.act_fmt
            if i < _DENSE_N:
                n_dense += 1
                assert layer.ffn.kind == "dense" and layer.ffn.gated
                assert layer.ffn.d_ff == _INNER and layer.ffn.n_experts == 0
                assert layer.ffn.groups == ()
                assert layer.misc_params == _ATTN_MISC
                assert [ln.name for ln in layer.ffn_linears] == ["gate_up", "down"]
                assert muls[0].vec == _INNER
                assert names.index("mlp.gate_up") < names.index("act")
                assert names.index("act") < names.index("mlp_mul") < names.index("mlp.down")
                assert next(o for o in ops if o.name == "act").a_fmt == m.act_fmt
                assert next(o for o in ops if o.name == "mlp.gate_up").a_fmt == m.act_fmt
                dense_w += muls[0].vec
            else:
                n_moe += 1
                assert layer.ffn.kind == "moe" and layer.ffn.gated
                assert layer.ffn.n_experts == _EXP and layer.ffn.top_k == _TOPK
                assert layer.ffn.d_expert == _DE and layer.ffn.groups == (8, 4)
                assert layer.misc_params == _ATTN_MISC + _EXP
                assert [ln.name for ln in layer.ffn_linears] == ["router"]
                assert muls[0].vec == _TOPK * _DE
                assert vr.expert_failure(
                    "", "", layer.ffn, ("dense_silu_product", "routed_plain_silu_product")) != ""
                assert vr.expert_failure(
                    "", "", layer.ffn, ("dense_silu_product", "routed_shared_one_silu_product")) != ""
                assert vr.expert_failure(
                    "", "", layer.ffn, ("dense_silu_product", "routed_latent_silu_product")) != ""
                assert vr.expert_failure("", "", layer.ffn, _RULES) == ""
                act_at = names.index("expert_act")
                mul_at = names.index("mlp_mul")
                assert names.index("expert.gate_up") < act_at < mul_at < names.index("expert.down")
                assert next(o for o in ops if o.name == "expert_act").a_fmt == "bf16"
                assert next(o for o in ops if o.name == "expert.gate_up").a_fmt == m.act_fmt
                router = next(o for o in ops if o.name == "moe.router")
                assert router.w_fmt == "fp32" and router.a_fmt == m.act_fmt
                routed_w += muls[0].vec
            total += muls[0].vec
        assert n_dense == _DENSE_N and n_moe == _MOE_N
        assert dense_w == _DENSE_N * _INNER
        assert routed_w == _MOE_N * _TOPK * _DE
        assert total == _WIDTH
        wide_dense = build_rank_ops(m, 0, ph, Shard())
        wide_moe = build_rank_ops(m, 3, ph, Shard())
        assert _gemms(wide_dense) == _gemms(build_rank_ops(_bare(m), 0, ph, Shard()))
        assert _gemms(wide_moe) == _gemms(build_rank_ops(_bare(m), 3, ph, Shard()))
        assert [o.vec for o in wide_dense if o.name == "mlp_mul"] == [16 * _INNER]
        assert [o.vec for o in wide_moe if o.name == "mlp_mul"] == [16 * _TOPK * _DE]
        sc = Scenario.from_dict({
            "model": mid,
            "serving": {"phase": "prefill", "batch": 1, "prompt": 1},
        })
        billed = evaluate(sc)
        bare_run = evaluate(sc, _bare(billed.model))
        assert all(layer.product_rules == _RULES for layer in billed.model.layers)
        delta = billed.stages[0].vec_w - bare_run.stages[0].vec_w
        assert math.isclose(delta, vector_seconds(sc.chip, _WIDTH), rel_tol=1e-9, abs_tol=0.0)
        assert billed.stages[0].time.t_vector > bare_run.stages[0].time.t_vector


def test_perturbed_configs_are_refused():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, fp8 in _ROWS:
        rel = load_release(hf)
        cfg = copy.deepcopy(rel["config"])
        _reject(mid, hf, rel, {**cfg, "model_type": "llama"}, "beam model_type is not beam")
        _reject(mid, hf, rel, {**cfg, "architectures": ["LlamaForCausalLM"]},
                "beam architecture is not BeamForCausalLM")
        _reject(mid, hf, rel, {**cfg, "hidden_act": "gelu"}, "beam hidden_act is not silu")
        _reject(mid, hf, rel, {**cfg, "swiglu_limit": 7.0}, "beam swiglu_limit is set")
        _reject(mid, hf, rel, {**cfg, "num_shared_experts": 1},
                "beam shared expert is not the published row")
        _reject(mid, hf, rel, {**cfg, "first_k_dense_replace": 3},
                "beam dense_replace is not the published row")
        mlps = list(cfg["mlp_layer_types"])
        mlps[3] = "dense"
        _reject(mid, hf, rel, {**cfg, "mlp_layer_types": mlps},
                "beam dense_replace is not the published row")
        _reject(mid, hf, rel, {**cfg, "torch_dtype": "float16"}, "beam dtype is not bfloat16")
        _reject(mid, hf, rel, {**cfg, "dtype": "float16"}, "beam dtype is not bfloat16")
        _reject(mid, hf, rel, {**cfg, "torch_dtype": "bfloat16"},
                "beam config is not the published row")
        _reject(mid, hf, rel, {**cfg, "hidden_size": cfg["hidden_size"] + 1},
                "beam geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
                "beam geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
                "beam geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_experts": cfg["num_experts"] + 1},
                "beam geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_experts_per_tok": cfg["num_experts_per_tok"] + 1},
                "beam geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_hidden_layers": cfg["num_hidden_layers"] - 1},
                "beam geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "max_position_embeddings": 4096},
                "beam geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_attention_heads": cfg["num_attention_heads"] + 1},
                "beam attention is not the published row")
        _reject(mid, hf, rel, {**cfg, "sliding_window": 1024},
                "beam attention is not the published row")
        types = list(cfg["layer_types"])
        types[0] = "full_attention"
        _reject(mid, hf, rel, {**cfg, "layer_types": types},
                "beam attention is not the published row")
        rope = copy.deepcopy(cfg["rope_parameters"])
        rope["sliding_attention"]["rope_theta"] = 10000
        _reject(mid, hf, rel, {**cfg, "rope_parameters": rope},
                "beam attention is not the published row")
        _reject(mid, hf, rel, {**cfg, "n_group": 1}, "beam router is not the published row")
        _reject(mid, hf, rel, {**cfg, "topk_group": 8}, "beam router is not the published row")
        _reject(mid, hf, rel, {**cfg, "norm_topk_prob": False},
                "beam router is not the published row")
        _reject(mid, hf, rel, {**cfg, "routed_scaling_factor": 1.0},
                "beam router is not the published row")
        _reject(mid, hf, rel, {**cfg, "routed_scaling_factor": 2},
                "beam router is not the published row")
        _reject(mid, hf, rel, {**cfg, "marker": 1}, "beam config is not the published row")
        _reject(mid, hf, rel, {**cfg, "attention_bias": True},
                "beam config is not the published row")
        _reject(mid, hf, rel, {**cfg, "rms_norm_eps": 1e-5},
                "beam config is not the published row")
        if fp8:
            qc = copy.deepcopy(cfg["quantization_config"])
            qc["ignore"] = list(qc["ignore"]) + ["model.layers.3.mlp.experts.0.gate_proj"]
            _reject(mid, hf, rel, {**cfg, "quantization_config": qc},
                    "beam ignored expert projections are not the published row")
            qc = copy.deepcopy(cfg["quantization_config"])
            qc["ignore"] = list(qc["ignore"]) + ["model.layers.0.mlp.down_proj"]
            _reject(mid, hf, rel, {**cfg, "quantization_config": qc},
                    "beam ignored dense projections are not the published row")
            qc = copy.deepcopy(cfg["quantization_config"])
            qc["ignore"] = list(qc["ignore"]) + ["model.norm"]
            _reject(mid, hf, rel, {**cfg, "quantization_config": qc},
                    "beam ignore is not the published row")
            qc = copy.deepcopy(cfg["quantization_config"])
            qc["quant_method"] = "fp8"
            _reject(mid, hf, rel, {**cfg, "quantization_config": qc},
                    "beam quantization_config is not fp8")
        else:
            _reject(mid, hf, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
                    "beam quantization_config is set")
        try:
            _beam_release_config("beam-1.0-501b-a23b-nvfp4", cfg)
            raise AssertionError("foreign id accepted")
        except ValueError as exc:
            assert str(exc) == "beam id is not the published row"
        m = get_model(mid)
        flipped = "bf16" if fp8 else "fp8"
        try:
            _bill_beam_product(replace(m, act_fmt=flipped), cfg)
            raise AssertionError("flipped act accepted")
        except ValueError as exc:
            assert str(exc) == "beam activation is not " + ("fp8" if fp8 else "bf16")
        moe = replace(m.layers[3], ffn=replace(m.layers[3].ffn, expert_role="expert_bf16"))
        try:
            _bill_beam_product(replace(m, layers=m.layers[:3] + (moe,) + m.layers[4:]), cfg)
            raise AssertionError("expert bf16 role accepted")
        except ValueError as exc:
            assert str(exc) == "beam gemm activation does not match act_fmt"
        dense = replace(
            m.layers[0],
            ffn_linears=tuple(replace(ln, role="mlp_bf16") if ln.name == "down" else ln
                              for ln in m.layers[0].ffn_linears))
        try:
            _bill_beam_product(replace(m, layers=(dense,) + m.layers[1:]), cfg)
            raise AssertionError("mlp bf16 role accepted")
        except ValueError as exc:
            assert str(exc) == "beam gemm activation does not match act_fmt"
        try:
            _bill_beam_product(m, cfg)
            raise AssertionError("second bill accepted")
        except ValueError as exc:
            assert str(exc) == "beam vec_kind is already set"
        bare = _bare(m)
        ungated_dense = replace(bare.layers[0], ffn=replace(bare.layers[0].ffn, gated=False))
        try:
            _bill_beam_product(replace(bare, layers=(ungated_dense,) + bare.layers[1:]), cfg)
            raise AssertionError("ungated dense bill accepted")
        except ValueError as exc:
            assert str(exc) == "beam dense mlp is not swiglu"
        cleared = replace(bare.layers[3], ffn=replace(bare.layers[3].ffn, groups=()))
        try:
            _bill_beam_product(replace(bare, layers=bare.layers[:3] + (cleared,) + bare.layers[4:]), cfg)
            raise AssertionError("ungrouped moe bill accepted")
        except ValueError as exc:
            assert str(exc) == "beam expert is not swiglu"
        try:
            _bill_beam_product(replace(bare, vec_kind="beam"), cfg)
            raise AssertionError("vec_kind accepted")
        except ValueError as exc:
            assert str(exc) == "beam id is not the published row"
        try:
            _bill_beam_product(replace(bare, mtp_layers=(bare.layers[0],)), cfg)
            raise AssertionError("mtp accepted")
        except ValueError as exc:
            assert str(exc) == "beam mtp is set"
        ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=(ungated,) + m.layers[1:]), 0, ph, Shard())
            raise AssertionError("ungated dense accepted")
        except ValueError as exc:
            assert str(exc) == "dense silu product is not gate_up then down"
        ungated_moe = replace(m.layers[3], ffn=replace(m.layers[3].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=m.layers[:3] + (ungated_moe,) + m.layers[4:]), 3, ph, Shard())
            raise AssertionError("ungated moe accepted")
        except ValueError as exc:
            assert str(exc) == "routed silu product is not swiglu"
        copied = copy.deepcopy(cfg)
        assert from_release(mid, hf, rel, copied).layers[0].product_rules == _RULES
    saved = vr.UNBOUND_MULTI_PRODUCT_RULES[_ROWS[0][0]]
    try:
        vr.UNBOUND_MULTI_PRODUCT_RULES[_ROWS[0][0]] = ("dense_silu_product",)
        rel = load_release(_ROWS[0][1])
        try:
            from_release(_ROWS[0][0], _ROWS[0][1], rel, copy.deepcopy(rel["config"]))
            raise AssertionError("wrong tuple accepted")
        except RuntimeError as exc:
            assert str(exc) == _WRONG
    finally:
        vr.UNBOUND_MULTI_PRODUCT_RULES[_ROWS[0][0]] = saved


def test_excluded_beam_rows_stay_unbound():
    one = Phase("prefill", 1, 1, 0)
    for mid, hf, idx in _EXCLUDED:
        assert [e["id"] for e in entries()].index(mid) == idx
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        m = get_model(mid)
        rel = load_release(hf)
        assert rel["config"]["model_type"] == "beam"
        assert rel["config"]["architectures"] == ["BeamForCausalLM"]
        assert rel["config"]["dtype"] == "bfloat16"
        assert rel["config"]["transformers_version"] == "5.16.0.dev0"
        qc = rel["config"]["quantization_config"]
        assert qc["quant_algo"] == "NVFP4" and qc["quant_method"] == "modelopt"
        assert len(qc["ignore"]) == 103
        assert qc["ignore"][:4] == [
            "lm_head", "model.embed_tokens", "model.layers.0*", "model.layers.1.*",
        ]
        assert "model.layers.2.*" in qc["ignore"]
        assert rel["roles"]["mlp"]["bf16"]["params"] == 943718400
        assert set(rel["roles"]["expert"]) == {"nvfp4"}
        assert m.vec_kind == ""
        assert m.act_fmt == "bf16" and m.kv_fmt == "bf16"
        assert m.act_fmt_for("expert") == "nvfp4"
        assert m.fmt("expert").fmt == "nvfp4"
        assert m.fmt("mlp").fmt == "bf16" and m.fmt("attn").fmt == "bf16"
        assert all(layer.product_rules == () and layer.product_rule == "" and layer.vec_kind == ""
                   for layer in m.layers)
        assert all(layer.product_rules == () for layer in m.mtp_layers)
        live = build_rank_ops(m, 3, one, Shard())
        assert "mlp_mul" not in _names(live)
        assert all(o.a_fmt == "nvfp4" for o in live if o.name == "expert.gate_up")
        stamped = replace(m, layers=tuple(replace(layer, product_rules=_RULES) for layer in m.layers))
        moe = build_rank_ops(stamped, 3, one, Shard())
        mul = next(o for o in moe if o.name == "mlp_mul")
        gate = next(o for o in moe if o.name == "expert.gate_up")
        assert mul.a_fmt == "bf16" and gate.a_fmt == "nvfp4" and mul.a_fmt != gate.a_fmt
        dense = build_rank_ops(stamped, 0, one, Shard())
        dmul = next(o for o in dense if o.name == "mlp_mul")
        dgate = next(o for o in dense if o.name == "mlp.gate_up")
        assert dmul.a_fmt == "bf16" and dgate.a_fmt == "bf16"
        assert m.layers[3].ffn.latent == 0
    nv = get_model(_EXCLUDED[0][0])
    assert nv.draft == "" and nv.draft_dflash2 == () and nv.mtp_layers == ()
    pair = get_model(_EXCLUDED[1][0])
    assert pair.draft == "dspark"
    assert pair.draft_dflash2 == (2, 16, 256, 16, 16)
    assert pair.draft_block == 8
    assert len(pair.mtp_layers) == 5
    assert all(layer.product_rules == () for layer in pair.mtp_layers)
    draft = load_release(pair.hf_id)["dspark"]["config"]
    assert draft["model_type"] == "qwen3"
    assert draft["architectures"] == ["DFlash2BeamDraftModel"]
    assert draft["hidden_act"] == "silu"
    assert draft["num_hidden_layers"] == 5
    assert draft["intermediate_size"] == 17408
    assert draft["hidden_size"] == _H


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

