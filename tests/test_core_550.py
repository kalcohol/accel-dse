"""0.550: official RecursiveSI FlintForCausalLM bills three silu products.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty. product_rule stays empty. When product_rules is set and
product_rule is empty, resolve uses the tuple for product sites and
returns no kind binding. ir.py bills dense_silu_product on the dense
prefix and routed_shared_one_silu_product plus shared_one_silu_product
on the MoE layers. There is one ungated shared expert of width 1024
and no group routing, so routed_plain fails. hidden_act is silu.
There is no MTP. No new vec_kind and no new RULES id.
UNBOUND_PRODUCT_RULES stays at 40. UNBOUND_MULTI_PRODUCT_RULES grows
from 33 to 34.

The catalog has one official flint row. There is no FP8 twin, no
mixed-dtype row, no nested text_config flint, and no VLM wrapper.
Nearby catalog rows stay unbound.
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
    _bill_flint_product, _flint_release_config, from_release, load_release)
from accel_dse.core.scenario import Scenario
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "flint"
_HF = "RecursiveSI/flint"
_IDX = 318
_RULES = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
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
    "step-3.5-flash", "ling-flash-2.0", "mimo-v2-flash",
}
_NEAR = (
    ("ovisocr3", 317, "qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ("raon-1-mini-preview", 319, "raon1_mini", "Raon1MiniForCausalLM"),
)
_H = 2048
_INNER = 6144
_DE = 512
_DSH = 1024
_EXP = 256
_TOPK = 6
_DEPTH = 49
_DENSE_N = 2
_MOE_N = _DEPTH - _DENSE_N
_WIDTH = _DENSE_N * _INNER + _MOE_N * (_TOPK * _DE + _DSH)
_HEADS = 32
_KV = 4
_HD = 128
_WIN = 513
_VOCAB = 150144
_CTX = 262144
_MLP_ONLY = (0, 1)
_NO_ROPE = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48)
_WRONG = "flint multi product rules are not dense routed and shared silu"
_TAG = "flint"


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


def _walk_flint(obj, hits):
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        if mt == "flint" or (
                isinstance(arch, list) and any("Flint" in str(a) for a in arch)):
            hits.append((mt, arch))
        for value in obj.values():
            _walk_flint(value, hits)
    elif isinstance(obj, list):
        for value in obj:
            _walk_flint(value, hits)


def test_version_catalog_and_tables():
    assert __version__ == "0.568.0"
    assert _WIDTH == 204800
    assert _TOPK * _DE == 3072
    assert _TOPK * _DE + _DSH == 4096
    assert len(_PRIOR) == 33
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    found = []
    for i, e in enumerate(entries()):
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            _walk_flint(rel, hits)
        if hits:
            found.append((i, e["id"], e["hf_id"], hits))
    assert found == [(318, _MID, _HF, [("flint", ["FlintForCausalLM"])])]
    assert ids.index(_MID) == _IDX
    assert _MID not in ids[:60]
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {_MID, "longcat-flash-omni", "longcat-flash-lite", "longcat-flash-lite-fp8", "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash", "ming-3.0-asr-tiny", "ming-3.0-tts-tiny"}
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
    assert "flint" not in vr.FROZEN_PRODUCT_KINDS
    assert "flint_swiglu" not in vr.FROZEN_PRODUCT_KINDS
    rules, binding = vr.resolve("", "", _RULES)
    assert binding is None
    assert tuple(r.rule_id for r in rules) == _RULES
    assert vr.expert_fmt_key("", "", _RULES) == "act"


def test_official_flint_bills_dense_routed_and_shared():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    m = get_model(_MID)
    rel = load_release(_HF)
    cfg = rel["config"]
    built = from_release(_MID, _HF, rel, copy.deepcopy(cfg))
    assert cfg["model_type"] == "flint"
    assert cfg["architectures"] == ["FlintForCausalLM"]
    assert cfg["hidden_act"] == "silu"
    assert cfg["torch_dtype"] == "bfloat16"
    assert "dtype" not in cfg
    assert tuple(cfg["mlp_only_layers"]) == _MLP_ONLY
    assert cfg["decoder_sparse_step"] == 1
    assert "first_k_dense_replace" not in cfg
    assert "moe_layer_freq" not in cfg
    assert "quantization_config" not in cfg
    assert rel["quantization_config"] is None
    assert cfg["hidden_size"] == _H
    assert cfg["intermediate_size"] == _INNER
    assert cfg["moe_intermediate_size"] == _DE
    assert cfg["num_experts"] == _EXP
    assert cfg["num_experts_per_tok"] == _TOPK
    assert cfg["shared_expert_intermediate_size"] == _DSH
    assert cfg["num_hidden_layers"] == _DEPTH
    assert "num_nextn_predict_layers" not in cfg
    assert cfg["vocab_size"] == _VOCAB
    assert cfg["max_position_embeddings"] == _CTX
    assert cfg["num_attention_heads"] == _HEADS
    assert cfg["num_key_value_heads"] == _KV
    assert cfg["head_dim"] == _HD
    assert cfg["sliding_window"] == _WIN
    assert tuple(cfg["no_rope_layer_indices"]) == _NO_ROPE
    assert cfg["router_score_function"] == "sigmoid"
    assert cfg["norm_topk_prob"] is True
    assert cfg["softmax_type"] == "learnable"
    assert cfg["tie_word_embeddings"] is False
    assert "n_group" not in cfg and "topk_group" not in cfg
    assert m.vec_kind == "" and built.vec_kind == ""
    assert any(n.startswith("0.550:") for n in m.notes)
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
    assert m.release_params == 39785287456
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
        full = i in _NO_ROPE
        window = None if full else _WIN
        assert layer.core.kind == "gqa" and layer.core.qk_norm and layer.core.sink
        assert layer.core.n_q == _HEADS and layer.core.n_kv == _KV
        assert layer.core.qk_dim == _HD and layer.core.v_dim == _HD
        assert layer.core.window == window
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
            assert layer.ffn.n_shared == 1 and layer.ffn.d_shared == _DSH
            assert layer.ffn.groups == () and layer.ffn.latent == 0
            assert [ln.name for ln in layer.ffn_linears] == [
                "router", "shared_gate_up", "shared_down"]
            assert "shared_expert_gate" not in [ln.name for ln in layer.ffn_linears]
            assert len(muls) == 2
            shared_mul, routed_mul = muls
            assert shared_mul.vec == _DSH and routed_mul.vec == _TOPK * _DE
            assert shared_mul.a_fmt == routed_mul.a_fmt == m.act_fmt
            assert vr.expert_failure(
                "", "", layer.ffn, ("dense_silu_product", "routed_plain_silu_product")) != ""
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
    assert shared_w == _MOE_N * _DSH
    assert total == _WIDTH
    wide_dense = build_rank_ops(m, 0, ph, Shard())
    wide_moe = build_rank_ops(m, 2, ph, Shard())
    assert _gemms(wide_dense) == _gemms(build_rank_ops(_bare(m), 0, ph, Shard()))
    assert _gemms(wide_moe) == _gemms(build_rank_ops(_bare(m), 2, ph, Shard()))
    assert [o.vec for o in wide_dense if o.name == "mlp_mul"] == [16 * _INNER]
    shared_mul, routed_mul = [o for o in wide_moe if o.name == "mlp_mul"]
    assert shared_mul.vec == 16 * _DSH and routed_mul.vec == 16 * _TOPK * _DE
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
            f"{_TAG} model_type is not flint")
    _reject(_MID, _HF, rel, {**cfg, "architectures": ["LlamaForCausalLM"]},
            f"{_TAG} architecture is not FlintForCausalLM")
    _reject(_MID, _HF, rel, {**cfg, "hidden_act": "gelu"},
            f"{_TAG} hidden_act is not silu")
    _reject(_MID, _HF, rel, {**cfg, "mlp_only_layers": [0]},
            f"{_TAG} dense layer is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "mlp_only_layers": [0, 1, 2]},
            f"{_TAG} dense layer is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "decoder_sparse_step": 2},
            f"{_TAG} dense layer is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "first_k_dense_replace": 2},
            f"{_TAG} dense layer is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "moe_layer_freq": 1},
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
    _reject(_MID, _HF, rel, {**cfg, "shared_expert_intermediate_size": _DE},
            f"{_TAG} shared expert is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "num_shared_experts": 1},
            f"{_TAG} shared expert is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "n_group": 8},
            f"{_TAG} router is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "topk_group": 4},
            f"{_TAG} router is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "router_score_function": "softmax"},
            f"{_TAG} router is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "num_attention_heads": cfg["num_attention_heads"] + 1},
            f"{_TAG} attention is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "sliding_window": 512},
            f"{_TAG} attention is not the published row")
    types = list(cfg["layer_types"])
    types[0] = "sliding_attention"
    _reject(_MID, _HF, rel, {**cfg, "layer_types": types},
            f"{_TAG} attention is not the published row")
    nope = list(cfg["no_rope_layer_indices"])
    nope[0] = 2
    _reject(_MID, _HF, rel, {**cfg, "no_rope_layer_indices": nope},
            f"{_TAG} attention is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "softmax_type": "none"},
            f"{_TAG} attention is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
            f"{_TAG} quantization_config is set")
    _reject(_MID, _HF, rel, {**cfg, "quantization_config": {
        "quant_method": "fp8", "ignore": ["lm_head"]}},
            f"{_TAG} quantization_config is set")
    _reject(_MID, _HF, rel, {**cfg, "num_nextn_predict_layers": 1},
            f"{_TAG} mtp is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "marker": 1},
            f"{_TAG} config is not the published row")
    _reject(_MID, _HF, rel, {**cfg, "tie_word_embeddings": True},
            f"{_TAG} config is not the published row")
    try:
        _flint_release_config("raon-1-mini-preview", cfg)
        raise AssertionError("foreign id accepted")
    except ValueError as exc:
        assert str(exc) == "flint id is not the published row"
    m = get_model(_MID)
    try:
        _bill_flint_product(replace(m, act_fmt="fp8"), cfg)
        raise AssertionError("flipped act accepted")
    except ValueError as exc:
        assert str(exc) == "flint activation is not bf16"
    moe = replace(m.layers[2], ffn=replace(m.layers[2].ffn, expert_role="expert_bf16"))
    try:
        _bill_flint_product(replace(m, layers=m.layers[:2] + (moe,) + m.layers[3:]), cfg)
        raise AssertionError("expert bf16 role accepted")
    except ValueError as exc:
        assert str(exc) == "flint gemm activation does not match act_fmt"
    dense = replace(
        m.layers[0],
        ffn_linears=tuple(replace(ln, role="mlp_bf16") if ln.name == "down" else ln
                          for ln in m.layers[0].ffn_linears))
    try:
        _bill_flint_product(replace(m, layers=(dense,) + m.layers[1:]), cfg)
        raise AssertionError("mlp bf16 role accepted")
    except ValueError as exc:
        assert str(exc) == "flint gemm activation does not match act_fmt"
    try:
        _bill_flint_product(m, cfg)
        raise AssertionError("second bill accepted")
    except ValueError as exc:
        assert str(exc) == "flint vec_kind is already set"
    bare = _bare(m)
    ungated_dense = replace(bare.layers[0], ffn=replace(bare.layers[0].ffn, gated=False))
    try:
        _bill_flint_product(replace(bare, layers=(ungated_dense,) + bare.layers[1:]), cfg)
        raise AssertionError("ungated dense bill accepted")
    except ValueError as exc:
        assert str(exc) == "flint dense mlp is not swiglu"
    cleared = replace(bare.layers[2], ffn=replace(bare.layers[2].ffn, n_shared=0, d_shared=0))
    try:
        _bill_flint_product(replace(bare, layers=bare.layers[:2] + (cleared,) + bare.layers[3:]), cfg)
        raise AssertionError("plain moe bill accepted")
    except ValueError as exc:
        assert str(exc) == "flint expert is not swiglu"
    grouped = replace(bare.layers[2], ffn=replace(bare.layers[2].ffn, groups=(8, 4)))
    try:
        _bill_flint_product(replace(bare, layers=bare.layers[:2] + (grouped,) + bare.layers[3:]), cfg)
        raise AssertionError("grouped moe bill accepted")
    except ValueError as exc:
        assert str(exc) == "flint expert is not swiglu"
    try:
        _bill_flint_product(replace(bare, vec_kind="flint"), cfg)
        raise AssertionError("vec_kind accepted")
    except ValueError as exc:
        assert str(exc) == "flint id is not the published row"
    ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
    try:
        build_rank_ops(replace(m, layers=(ungated,) + m.layers[1:]), 0, ph, Shard())
        raise AssertionError("ungated dense accepted")
    except ValueError as exc:
        assert str(exc) == "dense silu product is not gate_up then down"
    ungated_moe = replace(m.layers[2], ffn=replace(m.layers[2].ffn, gated=False))
    try:
        build_rank_ops(
            replace(m, layers=m.layers[:2] + (ungated_moe,) + m.layers[3:]), 2, ph, Shard())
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


def test_excluded_flint_rows_stay_unbound():
    ids = [e["id"] for e in entries()]
    found = []
    for e in entries():
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            _walk_flint(rel, hits)
        if hits:
            found.append(e["id"])
    assert found == [_MID]
    recursive = [e["id"] for e in entries() if e["hf_id"].startswith("RecursiveSI/")]
    assert recursive == [_MID]
    for mid, idx, model_type, arch in _NEAR:
        assert ids.index(mid) == idx
        rel = load_release(get_model(mid).hf_id)
        assert rel["config"]["model_type"] == model_type
        assert rel["config"]["architectures"] == [arch]
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        m = get_model(mid)
        assert all(layer.product_rules == () and layer.product_rule == ""
                   and layer.vec_kind == "" for layer in m.layers)
        assert all(layer.product_rules == () for layer in m.mtp_layers)


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

