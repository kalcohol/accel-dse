"""0.544: official InclusionAI BailingMoeV2ForCausalLM bills three silu products.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty. product_rule stays empty. When product_rules is set and
product_rule is empty, resolve uses the tuple for product sites and
returns no kind binding. ir.py bills dense_silu_product on the dense
prefix and routed_gated_silu_product plus shared_one_silu_product on
the MoE layers. The router is group-limited (n_group 8, topk_group 4),
so routed_plain and routed_shared_one fail. The shared expert has no
shared_expert_gate. hidden_act is silu. There is no MTP. No new
vec_kind and no new RULES id. UNBOUND_PRODUCT_RULES stays at 40.
UNBOUND_MULTI_PRODUCT_RULES grows from 31 to 32.

The catalog has one official bailing_moe row. There is no FP8 twin, no
mixed-dtype row, and no speculative draft. Nearby bailing_hybrid rows
keep their 0.530 binding. 0.566 bills the official VL wrappers and
Ming BailingMoeV3 rows. The UBTree draft pair and the dense Ming TTS
rows stay unbound.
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
    _bill_bailing_moe_product, _bailing_moe_release_config, from_release,
    load_release)
from accel_dse.core.scenario import Scenario
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "ling-flash-2.0"
_HF = "inclusionAI/Ling-flash-2.0"
_IDX = 103
_RULES = (
    "dense_silu_product",
    "routed_gated_silu_product",
    "shared_one_silu_product",
)
_HYBRID_RULES = _RULES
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
    "beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8",
    "step-3.5-flash",
}
_HYBRID = (
    ("ling-3.1-flash", 96, "bailing_hybrid", "BailingMoeV3ForCausalLM"),
    ("ling-3.0-tiny", 314, "bailing_hybrid", "BailingMoeV3ForCausalLM"),
    ("ling-3.0-flash", 315, "bailing_hybrid", "BailingMoeV3ForCausalLM"),
)
_NEAR = (
    ("ling-3.0-flash-vl", 172, "bailing_moe_v3_vl",
     "BailingMoeV3VLForConditionalGeneration"),
    ("ling-3.2-air", 374, "bailing_moe_v3_vl",
     "BailingMoeV3VLForConditionalGeneration"),
    ("ling-3.2-flash", 375, "bailing_moe_v3_vl",
     "BailingMoeV3VLForConditionalGeneration"),
    ("ming-3.0-asr-tiny", 219, "ming_v3_asr", None),
    ("ming-3.0-tts-tiny", 220, "lingv3_tts", None),
    ("ming-3.0-tts-0.5b", 221, "dense", "BailingMMNativeForConditionalGeneration"),
    ("ming-omni-tts-0.5b", 222, "dense", "BailingMMNativeForConditionalGeneration"),
)
_H = 4096
_INNER = 9216
_DE = 1024
_EXP = 256
_TOPK = 8
_DEPTH = 32
_DENSE_N = 1
_MOE_N = _DEPTH - _DENSE_N
_WIDTH = _DENSE_N * _INNER + _MOE_N * (_TOPK + 1) * _DE
_HEADS = 32
_KV = 4
_HD = 128
_VOCAB = 157184
_CTX = 32768
_WRONG = "bailing moe multi product rules are not dense routed gated and shared silu"
_TAG = "bailing moe"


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


def _walk_bailing_moe(obj, hits):
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        if mt == "bailing_moe" or (
                isinstance(arch, list) and any("BailingMoeV2" in str(a) for a in arch)):
            hits.append((mt, arch))
        for value in obj.values():
            _walk_bailing_moe(value, hits)
    elif isinstance(obj, list):
        for value in obj:
            _walk_bailing_moe(value, hits)


def test_version_catalog_and_tables():
    assert __version__ == "0.583.0"
    assert _WIDTH == 294912
    assert _TOPK * _DE == 8192
    assert (_TOPK + 1) * _DE == _INNER
    assert len(_PRIOR) == 31
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    found = []
    for i, e in enumerate(entries()):
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            _walk_bailing_moe(rel, hits)
        if hits:
            found.append((i, e["id"], e["hf_id"], hits))
    assert found == [(103, _MID, _HF, [("bailing_moe", ["BailingMoeV2ForCausalLM"])])]
    assert ids.index(_MID) == _IDX
    assert _MID not in ids[:60]
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {_MID, "mimo-v2-flash", "flint", "longcat-flash-omni", "longcat-flash-lite", "longcat-flash-lite-fp8", "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash", "ming-3.0-asr-tiny", "ming-3.0-tts-tiny"}
    assert vr.UNBOUND_MULTI_PRODUCT_RULES[_MID] == _RULES
    assert _MID not in vr.UNBOUND_PRODUCT_RULES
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
    assert "bailing_moe" not in vr.FROZEN_PRODUCT_KINDS
    assert "bailing_moe_swiglu" not in vr.FROZEN_PRODUCT_KINDS
    rules, binding = vr.resolve("", "", _RULES)
    assert binding is None
    assert tuple(r.rule_id for r in rules) == _RULES
    assert vr.expert_fmt_key("", "", _RULES) == "act"


def test_official_bailing_moe_bills_dense_routed_and_shared():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    m = get_model(_MID)
    rel = load_release(_HF)
    cfg = rel["config"]
    built = from_release(_MID, _HF, rel, copy.deepcopy(cfg))
    assert cfg["model_type"] == "bailing_moe"
    assert cfg["architectures"] == ["BailingMoeV2ForCausalLM"]
    assert cfg["hidden_act"] == "silu"
    assert cfg["torch_dtype"] == "bfloat16"
    assert "dtype" not in cfg
    assert cfg["first_k_dense_replace"] == _DENSE_N
    assert "mlp_only_layers" not in cfg
    assert "quantization_config" not in cfg
    assert rel["quantization_config"] is None
    assert cfg["hidden_size"] == _H
    assert cfg["intermediate_size"] == _INNER
    assert cfg["moe_intermediate_size"] == _DE
    assert cfg["num_experts"] == _EXP
    assert cfg["num_experts_per_tok"] == _TOPK
    assert cfg["num_shared_experts"] == 1
    assert cfg["moe_shared_expert_intermediate_size"] == _DE
    assert cfg["num_hidden_layers"] == _DEPTH
    assert "num_nextn_predict_layers" not in cfg
    assert cfg["vocab_size"] == _VOCAB
    assert cfg["max_position_embeddings"] == _CTX
    assert cfg["num_attention_heads"] == _HEADS
    assert cfg["num_key_value_heads"] == _KV
    assert cfg["head_dim"] == _HD
    assert cfg["n_group"] == 8 and cfg["topk_group"] == 4
    assert cfg["score_function"] == "sigmoid"
    assert cfg["moe_router_enable_expert_bias"] is True
    assert type(cfg["routed_scaling_factor"]) is float
    assert cfg["routed_scaling_factor"] == 2.5
    assert cfg["router_dtype"] == "fp32"
    assert cfg["use_qk_norm"] is True
    assert type(cfg["partial_rotary_factor"]) is float
    assert cfg["partial_rotary_factor"] == 0.5
    assert cfg["tie_word_embeddings"] is False
    assert "shared_expert_intermediate_size" not in cfg
    assert m.vec_kind == "" and built.vec_kind == ""
    assert any(n.startswith("0.544:") for n in m.notes)
    assert len(m.layers) == _DEPTH == len(built.layers)
    assert m.mtp_layers == () and built.mtp_layers == ()
    assert m.draft == "" and m.draft_dflash2 == ()
    assert m.hidden == _H and m.max_ctx == _CTX and m.vocab == _VOCAB
    assert m.vision is None and m.tie_embeddings is False
    assert m.kv_fmt == "bf16" and m.act_fmt == "bf16"
    assert m.quantized_release is False
    assert m.fmt("router").fmt == "bf16"
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.fmt("expert").fmt == "bf16" and m.fmt("mlp").fmt == "bf16"
    assert m.fmt("shared_expert").fmt == "bf16" and m.fmt("attn").fmt == "bf16"
    assert m.act_fmt_for("expert") == m.act_fmt
    assert m.act_fmt_for("mlp") == m.act_fmt
    assert m.act_fmt_for("shared_expert") == m.act_fmt
    assert m.param_check()["rel_err"] == 0.0
    assert m.release_params == 102889705216
    fm = dict(m.formats)
    assert "act_expert" not in fm and "act_mlp" not in fm and "act_attn" not in fm
    assert "expert_bf16" not in fm and "mlp_bf16" not in fm
    total = dense_w = routed_w = shared_w = 0
    n_dense = n_moe = 0
    for i, layer in enumerate(m.layers):
        assert layer.product_rules == _RULES and built.layers[i].product_rules == _RULES
        assert layer.product_rule == "" and layer.vec_kind == ""
        assert layer.ffn.expert_role == ""
        assert all(ln.role == "" for ln in (*layer.ffn_linears, *layer.attn_linears))
        assert layer.core.kind == "gqa" and layer.core.qk_norm
        assert layer.core.n_q == _HEADS and layer.core.n_kv == _KV
        assert layer.core.qk_dim == _HD and layer.core.rope_dim == 0
        assert layer.core.window is None
        ops = build_rank_ops(m, i, one, Shard())
        bare = build_rank_ops(_bare(m), i, one, Shard())
        assert _gemms(ops) == _gemms(bare)
        muls = [o for o in ops if o.name == "mlp_mul"]
        names = _names(ops)
        if i < _DENSE_N:
            n_dense += 1
            assert layer.ffn.kind == "dense" and layer.ffn.gated
            assert layer.ffn.d_ff == _INNER and layer.ffn.n_experts == 0
            assert layer.ffn.n_shared == 0 and layer.ffn.groups == ()
            assert [ln.name for ln in layer.ffn_linears] == ["gate_up", "down"]
            assert len(muls) == 1 and muls[0].vec == _INNER and muls[0].a_fmt == m.act_fmt
            assert names.index("mlp.gate_up") < names.index("act")
            assert names.index("act") < names.index("mlp_mul") < names.index("mlp.down")
            dense_w += muls[0].vec
        else:
            n_moe += 1
            assert layer.ffn.kind == "moe" and layer.ffn.gated
            assert layer.ffn.n_experts == _EXP and layer.ffn.top_k == _TOPK
            assert layer.ffn.d_expert == _DE
            assert layer.ffn.n_shared == 1 and layer.ffn.d_shared == _DE
            assert layer.ffn.groups == (8, 4) and layer.ffn.latent == 0
            assert [ln.name for ln in layer.ffn_linears] == [
                "router", "shared_gate_up", "shared_down"]
            assert "shared_expert_gate" not in [ln.name for ln in layer.ffn_linears]
            assert len(muls) == 2
            shared_mul, routed_mul = muls
            assert shared_mul.vec == _DE and routed_mul.vec == _TOPK * _DE
            assert shared_mul.a_fmt == routed_mul.a_fmt == m.act_fmt
            assert vr.expert_failure(
                "", "", layer.ffn, ("dense_silu_product", "routed_plain_silu_product")) != ""
            assert vr.expert_failure(
                "", "", layer.ffn,
                ("dense_silu_product", "routed_shared_one_silu_product",
                 "shared_one_silu_product")) != ""
            assert vr.expert_failure(
                "", "", layer.ffn, ("dense_silu_product", "routed_latent_silu_product")) != ""
            assert vr.expert_failure("", "", layer.ffn, _RULES) == ""
            emit, err = vr.shared_site("", "", "shared_gate_up", layer.ffn, _RULES)
            assert emit is True and err == ""
            assert names.index("moe.shared_gate_up") < names.index("mlp_mul")
            assert names.index("mlp_mul") < names.index("moe.shared_down")
            act_at = names.index("expert_act")
            routed_at = names.index("mlp_mul", act_at)
            assert names.index("expert.gate_up") < act_at < routed_at
            assert routed_at < names.index("expert.down")
            assert next(o for o in ops if o.name == "expert_act").a_fmt == "bf16"
            router = next(o for o in ops if o.name == "moe.router")
            assert router.w_fmt == "bf16" and router.a_fmt == m.act_fmt
            shared_w += shared_mul.vec
            routed_w += routed_mul.vec
        total += sum(o.vec for o in muls)
    assert n_dense == _DENSE_N and n_moe == _MOE_N
    assert dense_w == _DENSE_N * _INNER
    assert routed_w == _MOE_N * _TOPK * _DE
    assert shared_w == _MOE_N * _DE
    assert total == _WIDTH
    wide_dense = build_rank_ops(m, 0, ph, Shard())
    wide_moe = build_rank_ops(m, 1, ph, Shard())
    assert _gemms(wide_dense) == _gemms(build_rank_ops(_bare(m), 0, ph, Shard()))
    assert _gemms(wide_moe) == _gemms(build_rank_ops(_bare(m), 1, ph, Shard()))
    assert [o.vec for o in wide_dense if o.name == "mlp_mul"] == [16 * _INNER]
    shared_mul, routed_mul = [o for o in wide_moe if o.name == "mlp_mul"]
    assert shared_mul.vec == 16 * _DE and routed_mul.vec == 16 * _TOPK * _DE
    sc = Scenario.from_dict({
        "model": _MID,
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
    rel = load_release(_HF)
    cfg = copy.deepcopy(rel["config"])
    _reject(_MID, _HF, rel, {**cfg, "model_type": "llama"},
            f"{_TAG} model_type is not bailing_moe")
    _reject(_MID, _HF, rel, {**cfg, "architectures": ["LlamaForCausalLM"]},
            f"{_TAG} architecture is not BailingMoeV2ForCausalLM")
    _reject(_MID, _HF, rel, {**cfg, "hidden_act": "gelu"},
            f"{_TAG} hidden_act is not silu")
    _reject(_MID, _HF, rel, {**cfg, "first_k_dense_replace": 0},
            f"{_TAG} dense layer is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "first_k_dense_replace": 2},
            f"{_TAG} dense layer is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "mlp_only_layers": [0]},
            f"{_TAG} dense layer is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "torch_dtype": "float16"},
            f"{_TAG} dtype is not bfloat16")
    _reject(_MID, _HF, rel, {**cfg, "dtype": "float16"},
            f"{_TAG} dtype is not bfloat16")
    _reject(_MID, _HF, rel, {**cfg, "dtype": "bfloat16"},
            f"{_TAG} dtype is not bfloat16")
    missing = {k: v for k, v in cfg.items() if k != "torch_dtype"}
    _reject(_MID, _HF, rel, missing, f"{_TAG} dtype is not bfloat16")
    _reject(_MID, _HF, rel, {**cfg, "hidden_size": cfg["hidden_size"] + 1},
            f"{_TAG} geometry is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
            f"{_TAG} geometry is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
            f"{_TAG} geometry is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "num_experts": cfg["num_experts"] + 1},
            f"{_TAG} geometry is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "num_experts_per_tok": cfg["num_experts_per_tok"] + 1},
            f"{_TAG} geometry is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "num_hidden_layers": cfg["num_hidden_layers"] - 1},
            f"{_TAG} geometry is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "num_shared_experts": 2},
            f"{_TAG} shared expert is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "moe_shared_expert_intermediate_size": _DE + 1},
            f"{_TAG} shared expert is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "shared_expert_intermediate_size": _DE},
            f"{_TAG} shared expert is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "n_group": 1},
            f"{_TAG} router is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "topk_group": 8},
            f"{_TAG} router is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "routed_scaling_factor": 1.0},
            f"{_TAG} router is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "num_attention_heads": cfg["num_attention_heads"] + 1},
            f"{_TAG} attention is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "partial_rotary_factor": 1.0},
            f"{_TAG} attention is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "use_qk_norm": False},
            f"{_TAG} attention is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "rope_theta": 10000},
            f"{_TAG} attention is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
            f"{_TAG} quantization_config is set")
    _reject(_MID, _HF, rel, {**cfg, "quantization_config": {
        "quant_method": "fp8", "ignore": ["lm_head"]}},
            f"{_TAG} quantization_config is set")
    _reject(_MID, _HF, rel, {**cfg, "num_nextn_predict_layers": 1},
            f"{_TAG} mtp is set")
    _reject(_MID, _HF, rel, {**cfg, "marker": 1},
            f"{_TAG} config is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "tie_word_embeddings": True},
            f"{_TAG} config is not the published row")
    try:
        _bailing_moe_release_config("ling-3.0-flash", cfg)
        raise AssertionError("foreign id accepted")
    except ValueError as exc:
        assert str(exc) == "bailing moe id is not the published row"
    m = get_model(_MID)
    try:
        _bill_bailing_moe_product(replace(m, act_fmt="fp8"), cfg)
        raise AssertionError("flipped act accepted")
    except ValueError as exc:
        assert str(exc) == "bailing moe activation is not bf16"
    moe = replace(m.layers[1], ffn=replace(m.layers[1].ffn, expert_role="expert_bf16"))
    try:
        _bill_bailing_moe_product(replace(m, layers=m.layers[:1] + (moe,) + m.layers[2:]), cfg)
        raise AssertionError("expert bf16 role accepted")
    except ValueError as exc:
        assert str(exc) == "bailing moe gemm activation does not match act_fmt"
    dense = replace(
        m.layers[0],
        ffn_linears=tuple(replace(ln, role="mlp_bf16") if ln.name == "down" else ln
                          for ln in m.layers[0].ffn_linears))
    try:
        _bill_bailing_moe_product(replace(m, layers=(dense,) + m.layers[1:]), cfg)
        raise AssertionError("mlp bf16 role accepted")
    except ValueError as exc:
        assert str(exc) == "bailing moe gemm activation does not match act_fmt"
    try:
        _bill_bailing_moe_product(m, cfg)
        raise AssertionError("second bill accepted")
    except ValueError as exc:
        assert str(exc) == "bailing moe vec_kind is already set"
    bare = _bare(m)
    ungated_dense = replace(bare.layers[0], ffn=replace(bare.layers[0].ffn, gated=False))
    try:
        _bill_bailing_moe_product(replace(bare, layers=(ungated_dense,) + bare.layers[1:]), cfg)
        raise AssertionError("ungated dense bill accepted")
    except ValueError as exc:
        assert str(exc) == "bailing moe dense mlp is not swiglu"
    cleared = replace(bare.layers[1], ffn=replace(bare.layers[1].ffn, n_shared=0, d_shared=0))
    try:
        _bill_bailing_moe_product(replace(bare, layers=bare.layers[:1] + (cleared,) + bare.layers[2:]), cfg)
        raise AssertionError("plain moe bill accepted")
    except ValueError as exc:
        assert str(exc) == "bailing moe expert is not swiglu"
    ungrouped = replace(bare.layers[1], ffn=replace(bare.layers[1].ffn, groups=()))
    try:
        _bill_bailing_moe_product(
            replace(bare, layers=bare.layers[:1] + (ungrouped,) + bare.layers[2:]), cfg)
        raise AssertionError("ungrouped moe bill accepted")
    except ValueError as exc:
        assert str(exc) == "bailing moe expert is not swiglu"
    try:
        _bill_bailing_moe_product(replace(bare, vec_kind="bailing_moe"), cfg)
        raise AssertionError("vec_kind accepted")
    except ValueError as exc:
        assert str(exc) == "bailing moe id is not the published row"
    try:
        _bill_bailing_moe_product(replace(bare, mtp_layers=bare.layers[:1]), cfg)
        raise AssertionError("mtp accepted")
    except ValueError as exc:
        assert str(exc) == "bailing moe mtp is set"
    ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
    try:
        build_rank_ops(replace(m, layers=(ungated,) + m.layers[1:]), 0, ph, Shard())
        raise AssertionError("ungated dense accepted")
    except ValueError as exc:
        assert str(exc) == "dense silu product is not gate_up then down"
    ungated_moe = replace(m.layers[1], ffn=replace(m.layers[1].ffn, gated=False))
    try:
        build_rank_ops(replace(m, layers=m.layers[:1] + (ungated_moe,) + m.layers[2:]), 1, ph, Shard())
        raise AssertionError("ungated moe accepted")
    except ValueError as exc:
        assert str(exc) == "shared silu product is not swiglu"
    copied = copy.deepcopy(cfg)
    assert from_release(_MID, _HF, rel, copied).layers[0].product_rules == _RULES
    saved = vr.UNBOUND_MULTI_PRODUCT_RULES[_MID]
    try:
        vr.UNBOUND_MULTI_PRODUCT_RULES[_MID] = ("dense_silu_product",)
        try:
            from_release(_MID, _HF, rel, copy.deepcopy(rel["config"]))
            raise AssertionError("wrong tuple accepted")
        except RuntimeError as exc:
            assert str(exc) == _WRONG
    finally:
        vr.UNBOUND_MULTI_PRODUCT_RULES[_MID] = saved


def test_excluded_bailing_moe_rows_stay_unbound():
    ids = [e["id"] for e in entries()]
    found = []
    for e in entries():
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            _walk_bailing_moe(rel, hits)
        if hits:
            found.append(e["id"])
    assert found == [_MID]
    for mid, idx, model_type, arch in _HYBRID:
        assert ids.index(mid) == idx
        rel = load_release(get_model(mid).hf_id)
        assert rel["config"]["model_type"] == model_type
        assert rel["config"]["architectures"] == [arch]
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _HYBRID_RULES
        m = get_model(mid)
        assert all(layer.product_rules == _HYBRID_RULES for layer in m.layers)
        assert all(layer.product_rule == "" and layer.vec_kind == "" for layer in m.layers)
    ub = get_model("ling-3.0-tiny-ubtree")
    assert ids.index("ling-3.0-tiny-ubtree") == 316
    assert ub.draft == "dspark"
    assert "ling-3.0-tiny-ubtree" not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert "ling-3.0-tiny-ubtree" not in vr.UNBOUND_PRODUCT_RULES
    assert all(layer.product_rules == () and layer.product_rule == ""
               and layer.vec_kind == "" for layer in ub.layers)
    bound_wrap = {
        "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
        "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
    }
    for mid, idx, model_type, arch in _NEAR:
        assert ids.index(mid) == idx
        rel = load_release(get_model(mid).hf_id)
        assert rel["config"]["model_type"] == model_type
        if arch is not None:
            assert rel["config"]["architectures"] == [arch]
        m = get_model(mid)
        if mid in bound_wrap:
            assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _HYBRID_RULES
            assert all(layer.product_rules == _HYBRID_RULES for layer in m.layers)
            assert all(layer.product_rules == () for layer in m.mtp_layers)
            continue
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert all(layer.product_rules == () for layer in m.layers)
        assert all(layer.product_rules == () for layer in m.mtp_layers)
    tts = load_release(get_model("ming-3.0-tts-tiny").hf_id)
    assert tts["config"]["llm_config"]["model_type"] == "bailing_moe_v3"
    air = load_release(get_model("ling-3.2-air").hf_id)
    assert air["config"]["text_config"]["model_type"] == "bailing_hybrid"


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

