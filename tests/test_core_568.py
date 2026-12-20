"""0.568: audit Step-5, MiMo-V2.6, Jais-3-32B, GLM-5.1, and Kimi-K3.1.

Phase C would store one product_rules tuple on every main layer.
vec_kind stays empty. product_rule stays empty. product_rules needs
at least two rule ids. Every frozen product rule bills silu(gate)*up.

No official row in these five families enters
UNBOUND_MULTI_PRODUCT_RULES. Step-5 and MiMo-V2.6 keep mixed expert
or dense dtypes against act_fmt. Jais-3-32B stays on jais3_swiglu.
GLM-5.1 stays on glm5_swiglu beside the atria-dawn neighbors.
Kimi-K3.1 uses hidden_act situ. Allow-row ids cannot enter the
Phase C table. UNBOUND_PRODUCT_RULES stays at 40.
UNBOUND_MULTI_PRODUCT_RULES stays at 42.
"""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import replace
from pathlib import Path

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import (
    RELEASES, _tag_glm5_swiglu_vectors, _tag_jais3_swiglu_vectors, _tc,
    from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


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
    "step-3.5-flash", "ling-flash-2.0", "mimo-v2-flash", "flint",
    "longcat-flash-omni", "longcat-flash-lite", "longcat-flash-lite-fp8",
    "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
    "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
}
_STEP5 = (
    ("step-5-preview", "stepfun-ai/Step-5-Preview", 97, "fp8", "fp8", "bf16"),
    ("step-5-preview-nvfp4", "stepfun-ai/Step-5-Preview-NVFP4", 207, "bf16", "nvfp4", "bf16"),
)
_MIMO = (
    ("mimo-v2.6-flash", "XiaomiMiMo/MiMo-V2.6-Flash-RL", 98,
     4096, 48, 256, 786432),
    ("mimo-v2.6-pro", "XiaomiMiMo/MiMo-V2.6-Pro-RL", 101,
     6144, 70, 384, 1146880),
)
_JAIS32 = (
    ("jais-3-32b", "inception42/Jais-3-32B", 303, False),
    ("jais-3-32b-fp8", "IFM/Jais-3-32B-FP8", 308, True),
)
_GLM51 = (
    ("glm-5.1", "zai-org/GLM-5.1", 383, "bf16", False),
    ("glm-5.1-fp8", "zai-org/GLM-5.1-FP8", 384, "fp8", True),
)
_KIMI = ("kimi-k3.1-pro", "moonshotai/Kimi-K3.1-Pro", 376)
_PRED = (
    ("step-3.5-flash", 104, "step3p5", "Step3p5ForCausalLM"),
    ("mimo-v2-flash", 102, "mimo_v2_flash", "MiMoV2FlashForCausalLM"),
    ("atria-dawn", 170, "glm_moe_dsa", "GlmMoeDsaForCausalLM"),
    ("atria-dawn-fp8", 171, "glm_moe_dsa", "GlmMoeDsaForCausalLM"),
    ("kimi-k3", 4, "kimi_k3", "KimiK3ForConditionalGeneration"),
)
_K2 = (
    ("jais-3-375b-a23b", 302, "multi"),
    ("jais-3-32b", 303, "allow"),
    ("jais-3-7b", 304, "dense"),
    ("jais-3-3.7b", 305, "dense"),
    ("jais-3-0.9b", 306, "dense"),
    ("jais-3-375b-a23b-fp8", 307, "multi"),
    ("jais-3-32b-fp8", 308, "allow"),
    ("jais-3-7b-fp8", 309, "dense"),
    ("jais-3-3.7b-fp8", 310, "dense"),
    ("jais-3-mova-36b-a4b", 311, "multi"),
    ("jais-3-mova-36b-a4b-fp8", 312, "multi"),
)
_GLM = (
    ("glm-5.3", 0),
    ("glm-5", 14),
    ("glm-5.2", 15),
    ("atria-dawn", 170),
    ("atria-dawn-fp8", 171),
    ("glm-5.1", 383),
    ("glm-5.1-fp8", 384),
)
_FAMILY_IDS = (
    tuple(mid for mid, *_rest in _STEP5)
    + tuple(mid for mid, *_rest in _MIMO)
    + tuple(mid for mid, *_rest in _K2)
    + tuple(mid for mid, _idx in _GLM)
    + (_KIMI[0],)
)
_RELEASE_FILES = {
    "stepfun-ai__Step-5-Preview.json",
    "stepfun-ai__Step-5-Preview-NVFP4.json",
    "XiaomiMiMo__MiMo-V2.6-Flash-RL.json",
    "XiaomiMiMo__MiMo-V2.6-Pro-RL.json",
    "inception42__Jais-3-375B-A23B.json",
    "inception42__Jais-3-32B.json",
    "inception42__Jais-3-7B.json",
    "inception42__Jais-3-3.7B.json",
    "inception42__Jais-3-0.9B.json",
    "IFM__Jais-3-375B-A23B-FP8.json",
    "IFM__Jais-3-32B-FP8.json",
    "IFM__Jais-3-7B-FP8.json",
    "IFM__Jais-3-3.7B-FP8.json",
    "inception42__Jais-3-MoVA-36B-A4B.json",
    "IFM__Jais-3-MoVA-36B-A4B-FP8.json",
    "zai-org__GLM-5.3.json",
    "zai-org__GLM-5.json",
    "zai-org__GLM-5.2.json",
    "internlm__Atria-Dawn.json",
    "internlm__Atria-Dawn-FP8.json",
    "zai-org__GLM-5.1.json",
    "zai-org__GLM-5.1-FP8.json",
    "moonshotai__Kimi-K3.1-Pro.json",
}
_PRED_FILES = {
    "stepfun-ai__Step-3.5-Flash.json",
    "XiaomiMiMo__MiMo-V2-Flash.json",
    "moonshotai__Kimi-K3.json",
}
_MARKERS = (
    "Step5ForConditionalGeneration", "step5_vl",
    "MiMoV2ForCausalLM",
    "K2HorizonForCausalLM", "k2_horizon",
    "GlmMoeDsaForCausalLM", "glm_moe_dsa",
    "KimiK31ForConditionalGeneration", "kimi_k31",
)
_ARCHS = frozenset({
    "Step5ForConditionalGeneration",
    "MiMoV2ForCausalLM",
    "K2HorizonForCausalLM",
    "GlmMoeDsaForCausalLM",
    "KimiK31ForConditionalGeneration",
})
_STEP5_H = 4096
_STEP5_INNER = 13824
_STEP5_DE = 1536
_STEP5_EXP = 352
_STEP5_TOPK = 8
_STEP5_DEPTH = 92
_STEP5_DENSE = (0, 1, 2, 91)
_STEP5_WIDTH = 4 * _STEP5_INNER + 88 * (_STEP5_TOPK + 1) * _STEP5_DE
_JAIS_H = 5120
_JAIS_INNER = 26624
_JAIS_DEPTH = 64
_JAIS_WIDTH = _JAIS_DEPTH * _JAIS_INNER
_GLM_H = 6144
_GLM_INNER = 12288
_GLM_DE = 2048
_GLM_EXP = 256
_GLM_TOPK = 8
_GLM_DEPTH = 78
_GLM_DENSE = 3
_GLM_WIDTH = _GLM_DENSE * _GLM_INNER + (_GLM_DEPTH - _GLM_DENSE) * (_GLM_TOPK + 1) * _GLM_DE
_KIMI_WIDTH = 1 * 33792 + 92 * (16 * 3072 + 2 * 3072)
_GLM_RULES = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)


def _names(ops):
    return [o.name for o in ops]


def _gemms(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt, o.a_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _bare_kind(m):
    return replace(
        m,
        layers=tuple(replace(L, vec_kind="") for L in m.layers),
        vec_kind="")


def _walk(obj, hits):
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        if isinstance(mt, str) and mt in (
                "step5_vl", "step5", "mimo_v2", "k2_horizon",
                "glm_moe_dsa", "kimi_k31"):
            hits.append(mt)
        if isinstance(arch, list) and any(a in _ARCHS for a in arch):
            hits.append(tuple(arch))
        for v in obj.values():
            _walk(v, hits)
    elif isinstance(obj, list):
        for v in obj:
            _walk(v, hits)


def _unbound(built):
    assert built.layers[0].product_rules == ()
    assert all(L.product_rules == () and L.product_rule == "" for L in built.layers)
    assert all(L.product_rules == () for L in built.mtp_layers)


def test_version_catalog_and_tables():
    assert __version__ == "0.573.0"
    assert _STEP5_WIDTH == 1271808
    assert 1 * 16384 + 47 * 8 * 2048 == 786432
    assert 1 * 16384 + 69 * 8 * 2048 == 1146880
    assert _JAIS_WIDTH == 1703936
    assert _GLM_WIDTH == 1419264
    assert _KIMI_WIDTH == 5121024
    assert len(_PRIOR) == 42
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx, *_rest in _STEP5 + _MIMO + _JAIS32 + _GLM51:
        assert ids.index(mid) == idx
        assert idx >= 60
    assert ids.index(_KIMI[0]) == _KIMI[2]
    for mid, idx, *_rest in _PRED:
        assert ids.index(mid) == idx
    for mid, idx, _kind in _K2:
        assert ids.index(mid) == idx
        assert idx >= 60
    for mid, idx in _GLM:
        assert ids.index(mid) == idx
        if mid in ("glm-5.3", "glm-5", "glm-5.2"):
            assert idx < 60
        else:
            assert idx >= 60
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR
    kept_multi = {
        mid for mid, _idx, kind in _K2 if kind == "multi"
    }
    for mid in _FAMILY_IDS:
        if mid in kept_multi:
            assert mid in vr.UNBOUND_MULTI_PRODUCT_RULES
            assert mid in _PRIOR
        else:
            assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.UNBOUND_PRODUCT_RULES)
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.JAIS3_IDS)
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.GLM5_IDS)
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
    assert "jais3_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert "glm5_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert "kimi_situ" not in vr.FROZEN_PRODUCT_KINDS
    assert vr.BINDINGS["glm5_swiglu"].rule_ids == _GLM_RULES
    assert vr.BINDINGS["jais3_swiglu"].rule_ids == ("dense_silu_product",)
    files = {
        p.name for p in Path(RELEASES).glob("*.json")
        if any(marker in p.read_text(encoding="utf-8") for marker in _MARKERS)
    }
    assert files == _RELEASE_FILES
    pred_files = {
        p.name for p in Path(RELEASES).glob("*.json")
        if "Step3p5ForCausalLM" in p.read_text(encoding="utf-8")
        or "MiMoV2FlashForCausalLM" in p.read_text(encoding="utf-8")
        or "KimiK3ForConditionalGeneration" in p.read_text(encoding="utf-8")
    }
    assert pred_files == _PRED_FILES
    assert files.isdisjoint(pred_files)


def test_census_of_every_named_family_row():
    found = []
    for i, e in enumerate(entries()):
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            _walk(rel, hits)
        named = e["id"] in _FAMILY_IDS
        if hits or named:
            found.append((i, e["id"]))
    assert [mid for _i, mid in found] == [
        "glm-5.3", "glm-5", "glm-5.2",
        "step-5-preview", "mimo-v2.6-flash", "mimo-v2.6-pro",
        "atria-dawn", "atria-dawn-fp8", "step-5-preview-nvfp4",
        "jais-3-375b-a23b", "jais-3-32b", "jais-3-7b", "jais-3-3.7b",
        "jais-3-0.9b", "jais-3-375b-a23b-fp8", "jais-3-32b-fp8",
        "jais-3-7b-fp8", "jais-3-3.7b-fp8",
        "jais-3-mova-36b-a4b", "jais-3-mova-36b-a4b-fp8",
        "kimi-k3.1-pro", "glm-5.1", "glm-5.1-fp8",
    ]
    assert set(mid for _i, mid in found) == set(_FAMILY_IDS)
    assert "step-3.5-flash" not in {mid for _i, mid in found}
    assert "mimo-v2-flash" not in {mid for _i, mid in found}
    assert "kimi-k3" not in {mid for _i, mid in found}
    assert "glm-5.3-flash" not in {mid for _i, mid in found}

    for mid, hf, idx, act, expert, mlp in _STEP5:
        rel = load_release(hf)
        cfg = rel["config"]
        tc = _tc(cfg)
        m = get_model(mid)
        assert cfg["model_type"] == "step5_vl"
        assert cfg["architectures"] == ["Step5ForConditionalGeneration"]
        assert tc["model_type"] == "step5"
        assert tc["architectures"] == ["Step5ForCausalLM"]
        assert "hidden_act" not in tc
        assert tc["hidden_size"] == _STEP5_H
        assert tc["num_hidden_layers"] == _STEP5_DEPTH
        assert tc["intermediate_size"] == _STEP5_INNER
        assert tc["moe_intermediate_size"] == _STEP5_DE
        assert tc["moe_num_experts"] == _STEP5_EXP
        assert tc["moe_top_k"] == _STEP5_TOPK
        assert tc["share_expert_dim"] == _STEP5_DE
        assert tc["moe_layer_list"] == list(range(3, 91))
        assert tc["num_nextn_predict_layers"] == 3
        assert "first_k_dense_replace" not in tc
        vis = cfg["vision_config"]
        assert vis["model_type"] == "perception_encoder"
        assert vis["hidden_act"] == "quick_gelu"
        assert m.hf_id == hf and m.hidden == _STEP5_H and m.n_layers == _STEP5_DEPTH
        assert m.act_fmt == act and m.vec_kind == ""
        assert m.vision is not None and m.vision.family == "fixed"
        assert len(m.mtp_layers) == 3
        assert [i for i, L in enumerate(m.layers) if L.ffn.kind == "dense"] == list(_STEP5_DENSE)
        moe = m.layers[3]
        assert moe.ffn.n_experts == _STEP5_EXP and moe.ffn.top_k == _STEP5_TOPK
        assert moe.ffn.d_expert == _STEP5_DE and moe.ffn.n_shared == 1
        assert moe.ffn.d_shared == _STEP5_DE and moe.ffn.groups == ()
        assert [ln.name for ln in moe.ffn_linears] == [
            "router", "shared_gate_up", "shared_down"]
        assert m.fmt("expert").fmt == expert and m.fmt("mlp").fmt == mlp
        assert m.fmt("shared_expert").fmt == "bf16"
        _unbound(m)
        assert [e["id"] for e in entries()].index(mid) == idx
        if mid == "step-5-preview":
            q = cfg["quantization_config"]
            assert q["quant_method"] == "fp8"
            ign = q["modules_to_not_convert"]
            assert "model.layers.88.moe.experts.w13_weight" in ign
            assert "model.layers.0.mlp.down_proj" in ign
            assert m.act_fmt_for("mlp") == "fp8"
        else:
            q = cfg["quantization_config"]
            assert q["quant_method"] == "modelopt" and q["quant_algo"] == "NVFP4"
            assert m.act_fmt_for("expert") == "nvfp4"
            assert m.act_fmt_for("mlp") == "bf16"

    for mid, hf, idx, hidden, depth, n_exp, width in _MIMO:
        rel = load_release(hf)
        cfg = rel["config"]
        m = get_model(mid)
        assert cfg["model_type"] == "mimo_v2"
        assert cfg["architectures"] == ["MiMoV2ForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["hidden_size"] == hidden
        assert cfg["num_hidden_layers"] == depth
        assert cfg["intermediate_size"] == 16384
        assert cfg["moe_intermediate_size"] == 2048
        assert cfg["n_routed_experts"] == n_exp
        assert cfg["num_experts_per_tok"] == 8
        assert cfg["n_shared_experts"] is None
        assert cfg["n_group"] == 1 and cfg["topk_group"] == 1
        assert cfg["moe_layer_freq"][0] == 0
        assert sum(1 for x in cfg["moe_layer_freq"] if x == 0) == 1
        q = cfg["quantization_config"]
        assert q["quant_method"] == "fp8" and q["store_dtype"] == "mxfp4"
        assert q["mxfp4_block_size"] == 32
        assert cfg["vision_config"]["hidden_act"] == "silu"
        assert "audio_config" in cfg
        assert m.hf_id == hf and m.hidden == hidden and m.n_layers == depth
        assert m.act_fmt == "fp8" and m.vec_kind == ""
        assert m.vision is not None and m.vision.family == "qwen"
        assert m.vision.audio is None and m.vision.extra > 0
        assert len(m.mtp_layers) == 3
        assert m.layers[0].ffn.kind == "dense" and m.layers[0].ffn.d_ff == 16384
        moe = m.layers[1]
        assert moe.ffn.n_experts == n_exp and moe.ffn.top_k == 8
        assert moe.ffn.d_expert == 2048 and moe.ffn.n_shared == 0
        assert moe.ffn.groups == ()
        assert [ln.name for ln in moe.ffn_linears] == ["router"]
        assert m.fmt("expert").fmt == "mxfp4" and m.fmt("mlp").fmt == "fp8"
        assert m.act_fmt_for("expert") == "fp8"
        _unbound(m)
        assert width == (
            16384 + (depth - 1) * 8 * 2048)
        assert [e["id"] for e in entries()].index(mid) == idx

    for mid, hf, idx, quant in _JAIS32:
        rel = load_release(hf)
        cfg = rel["config"]
        m = get_model(mid)
        assert cfg["model_type"] == "k2_horizon"
        assert cfg["architectures"] == ["K2HorizonForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["hidden_size"] == _JAIS_H
        assert cfg["num_hidden_layers"] == _JAIS_DEPTH
        assert cfg["intermediate_size"] == _JAIS_INNER
        assert cfg["num_experts"] == 0
        assert cfg["mlp_only_layers"] == list(range(_JAIS_DEPTH))
        assert "vision_config" not in cfg
        assert m.vec_kind == "jais3_swiglu"
        assert mid in vr.JAIS3_IDS
        assert all(L.vec_kind == "jais3_swiglu" and L.product_rules == ()
                   and L.product_rule == "" for L in m.layers)
        assert all(L.ffn.kind == "dense" and L.ffn.gated and L.ffn.d_ff == _JAIS_INNER
                   for L in m.layers)
        assert m.quantized_release is quant
        assert [e["id"] for e in entries()].index(mid) == idx

    for mid, idx, kind in _K2:
        m = get_model(mid)
        rel = load_release(m.hf_id)
        cfg = rel["config"]
        assert cfg["architectures"] == ["K2HorizonForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert [e["id"] for e in entries()].index(mid) == idx
        if kind == "allow":
            assert m.vec_kind == "jais3_swiglu"
            assert mid in vr.JAIS3_IDS
        elif kind == "dense":
            assert mid in vr.UNBOUND_PRODUCT_RULES
            assert vr.UNBOUND_PRODUCT_RULES[mid] == "dense_silu_product"
            assert m.layers[0].product_rule == "dense_silu_product"
        else:
            assert mid in vr.UNBOUND_MULTI_PRODUCT_RULES
            assert m.layers[0].product_rules == _GLM_RULES

    for mid, idx in _GLM:
        m = get_model(mid)
        rel = load_release(m.hf_id)
        cfg = rel["config"]
        assert cfg["model_type"] == "glm_moe_dsa"
        assert cfg["architectures"] == ["GlmMoeDsaForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["first_k_dense_replace"] == _GLM_DENSE
        assert cfg["n_routed_experts"] == _GLM_EXP
        assert cfg["n_shared_experts"] == 1
        assert cfg["n_group"] == 1
        assert "vision_config" not in cfg
        assert mid in vr.GLM5_IDS
        assert m.vec_kind == "glm5_swiglu"
        assert all(L.vec_kind == "glm5_swiglu" and L.product_rules == ()
                   for L in m.layers)
        assert [e["id"] for e in entries()].index(mid) == idx

    mid, hf, idx = _KIMI
    rel = load_release(hf)
    cfg = rel["config"]
    tc = cfg["text_config"]
    m = get_model(mid)
    assert cfg["model_type"] == "kimi_k31"
    assert cfg["architectures"] == ["KimiK31ForConditionalGeneration"]
    assert tc["model_type"] == "kimi_linear"
    assert tc["hidden_act"] == "situ"
    assert tc["activation_situ_beta"] == 4.0
    assert tc["activation_situ_linear_beta"] == 25.0
    assert tc["num_experts"] == 896 and tc["num_experts_per_token"] == 16
    assert tc["num_shared_experts"] == 2
    assert tc["first_k_dense_replace"] == 1
    assert tc["routed_expert_hidden_size"] == 3584
    q = tc["quantization_config"]
    assert q["quant_method"] == "compressed-tensors"
    assert q["format"] == "mxfp4-pack-quantized"
    assert "quantization_config" not in cfg
    assert cfg["vision_config"]["activation_func"] == "gelu_pytorch_tanh"
    assert m.vec_kind == "" and m.act_fmt == "bf16"
    assert m.vision is not None and m.vision.family == "kimi"
    moe = m.layers[1]
    assert moe.ffn.n_experts == 896 and moe.ffn.top_k == 16
    assert moe.ffn.n_shared == 2 and moe.ffn.latent == 3584
    assert m.fmt("expert").fmt == "mxfp4" and m.fmt("mlp").fmt == "bf16"
    _unbound(m)
    assert [e["id"] for e in entries()].index(mid) == idx

    for mid, idx, model_type, arch in _PRED:
        m = get_model(mid)
        rel = load_release(m.hf_id)
        cfg = rel["config"]
        assert [e["id"] for e in entries()].index(mid) == idx
        if mid == "kimi-k3":
            assert cfg["model_type"] == model_type
            assert cfg["architectures"] == [arch]
            assert m.vec_kind == "kimi_situ"
        elif mid.startswith("atria"):
            assert cfg["architectures"] == [arch]
            assert m.vec_kind == "glm5_swiglu"
        else:
            assert cfg["model_type"] == model_type
            assert cfg["architectures"] == [arch]
            assert mid in vr.UNBOUND_MULTI_PRODUCT_RULES
            assert m.vec_kind == ""
            assert m.layers[0].product_rules == vr.UNBOUND_MULTI_PRODUCT_RULES[mid]


def test_kept_allow_rows_keep_existing_product_width():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    for mid, hf, _idx, quant in _JAIS32:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
        assert m.vec_kind == built.vec_kind == "jais3_swiglu"
        total = 0
        act = "fp8" if quant else "bf16"
        for i, L in enumerate(m.layers):
            ops = build_rank_ops(m, i, one, Shard())
            bare = build_rank_ops(_bare_kind(m), i, one, Shard())
            assert _gemms(ops) == _gemms(bare)
            muls = [o for o in ops if o.name == "mlp_mul"]
            names = _names(ops)
            assert L.ffn.kind == "dense" and L.ffn.d_ff == _JAIS_INNER
            assert len(muls) == 1 and muls[0].vec == _JAIS_INNER
            assert muls[0].a_fmt == act
            assert names.index("mlp.gate_up") < names.index("act")
            assert names.index("act") < names.index("mlp_mul") < names.index("mlp.down")
            total += muls[0].vec
        assert total == _JAIS_WIDTH
        wide = build_rank_ops(m, 0, ph, Shard())
        assert [o.vec for o in wide if o.name == "mlp_mul"] == [16 * _JAIS_INNER]
        assert m.mtp_layers == ()

    for mid, hf, _idx, act, quant in _GLM51:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
        assert m.vec_kind == built.vec_kind == "glm5_swiglu"
        total = dense_w = routed_w = shared_w = 0
        n_dense = n_moe = 0
        for i, L in enumerate(m.layers):
            ops = build_rank_ops(m, i, one, Shard())
            bare = build_rank_ops(_bare_kind(m), i, one, Shard())
            assert _gemms(ops) == _gemms(bare)
            muls = [o for o in ops if o.name == "mlp_mul"]
            names = _names(ops)
            if i < _GLM_DENSE:
                n_dense += 1
                assert L.ffn.kind == "dense" and L.ffn.d_ff == _GLM_INNER
                assert len(muls) == 1 and muls[0].vec == _GLM_INNER
                assert muls[0].a_fmt == act
                dense_w += muls[0].vec
            else:
                n_moe += 1
                assert L.ffn.kind == "moe" and L.ffn.n_shared == 1
                assert L.ffn.groups == ()
                assert len(muls) == 2
                shared, routed = muls
                assert shared.vec == _GLM_DE and routed.vec == _GLM_TOPK * _GLM_DE
                assert shared.a_fmt == routed.a_fmt == act
                act_at = names.index("expert_act")
                routed_at = names.index("mlp_mul", act_at)
                assert names.index("expert.gate_up") < act_at < routed_at
                shared_w += shared.vec
                routed_w += routed.vec
            total += sum(o.vec for o in muls)
        assert n_dense == _GLM_DENSE and n_moe == _GLM_DEPTH - _GLM_DENSE
        assert dense_w == _GLM_DENSE * _GLM_INNER
        assert shared_w == (_GLM_DEPTH - _GLM_DENSE) * _GLM_DE
        assert routed_w == (_GLM_DEPTH - _GLM_DENSE) * _GLM_TOPK * _GLM_DE
        assert total == _GLM_WIDTH
        assert m.mtp_layers[0].product_rules == ()
        if quant:
            names = rel["config"]["quantization_config"]["modules_to_not_convert"]
            assert len(names) == 712
            assert m.fmt("mlp").fmt == m.fmt("expert").fmt == "fp8"


def test_refused_rows_stay_unbound_and_unbilled():
    one = Phase("prefill", 1, 1, 0)
    for mid, hf, *_rest in _STEP5 + _MIMO:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
        _unbound(m)
        _unbound(built)
        assert m.vec_kind == built.vec_kind == ""
        for i in (0, 1, 3 if m.n_layers > 3 else 1):
            names = _names(build_rank_ops(m, i, one, Shard()))
            assert "mlp_mul" not in names
        assert all("mlp_mul" not in _names(
            build_rank_ops(m, 0, one, Shard(), layer=L)) for L in m.mtp_layers)
    mid, hf, _idx = _KIMI
    m = get_model(mid)
    rel = load_release(hf)
    built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
    _unbound(m)
    _unbound(built)
    assert m.vec_kind == ""
    assert "mlp_mul" not in _names(build_rank_ops(m, 0, one, Shard()))
    assert "mlp_mul" not in _names(build_rank_ops(m, 1, one, Shard()))
    k3 = get_model("kimi-k3")
    assert k3.vec_kind == "kimi_situ"
    assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES


def test_perturbed_configs_do_not_enter_phase_c():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, quant in _JAIS32:
        rel = load_release(hf)
        cfg = copy.deepcopy(rel["config"])
        published = from_release(mid, hf, rel, copy.deepcopy(cfg))
        assert published.vec_kind == "jais3_swiglu"
        identity = (
            ({**cfg, "hidden_act": "gelu"}, "jais3 swiglu hidden_act is not silu"),
            ({**cfg, "num_experts": 8}, "jais3 swiglu moe key is set"),
            ({**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
             "jais3 swiglu width is not the 32b release"),
            ({**cfg, "mlp_only_layers": [0, 1, 2]},
             "jais3 swiglu mlp_only_layers is not every layer"),
            ({**cfg, "num_hidden_layers": 63}, "jais3 swiglu depth is not 64"),
        )
        for patched, message in identity:
            try:
                from_release(mid, hf, rel, patched)
                raise AssertionError(message)
            except ValueError as exc:
                assert str(exc) == message, (message, str(exc))
        if quant:
            try:
                from_release(mid, hf, rel, {k: v for k, v in cfg.items()
                                            if k != "quantization_config"})
                raise AssertionError("missing jais quant accepted")
            except ValueError as exc:
                assert str(exc) == "jais3 swiglu quant method is not compressed-tensors"
        else:
            try:
                from_release(mid, hf, rel, {**cfg, "quantization_config": {
                    "quant_method": "fp8"}})
                raise AssertionError("jais bf16 quant accepted")
            except ValueError as exc:
                assert str(exc) == "jais3 swiglu quantization_config is set"
        m = get_model(mid)
        bare = _bare_kind(m)
        assert _tag_jais3_swiglu_vectors(bare, cfg).vec_kind == "jais3_swiglu"
        dense = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=(dense,) + m.layers[1:]), 0, ph, Shard())
            raise AssertionError("ungated jais dense accepted")
        except ValueError as exc:
            assert str(exc) == "jais3 swiglu mlp is not gate_up then down"
        rebuilt = from_release(mid, hf, rel, copy.deepcopy(cfg))
        assert rebuilt.vec_kind == "jais3_swiglu"
        assert rebuilt.layers[0].product_rules == ()
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES

    for mid, hf, _idx, _act, quant in _GLM51:
        rel = load_release(hf)
        cfg = copy.deepcopy(rel["config"])
        published = from_release(mid, hf, rel, copy.deepcopy(cfg))
        assert published.vec_kind == "glm5_swiglu"
        identity = (
            ({**cfg, "hidden_act": "gelu"}, "glm5 swiglu hidden_act is not silu"),
            ({**cfg, "n_group": 8}, "glm5 swiglu groups are not one"),
        )
        for patched, message in identity:
            try:
                from_release(mid, hf, rel, patched)
                raise AssertionError(message)
            except ValueError as exc:
                assert str(exc) == message, (message, str(exc))
        geometry = (
            {**cfg, "n_routed_experts": cfg["n_routed_experts"] + 1},
            {**cfg, "num_experts_per_tok": cfg["num_experts_per_tok"] + 1},
            {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
            {**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
            {**cfg, "first_k_dense_replace": 1},
            {**cfg, "n_shared_experts": 0},
            {**cfg, "num_hidden_layers": cfg["num_hidden_layers"] - 1},
        )
        for patched in geometry:
            try:
                built = from_release(mid, hf, rel, patched)
            except ValueError:
                continue
            assert built.vec_kind == ""
            _unbound(built)
            assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        if quant:
            qc = copy.deepcopy(cfg["quantization_config"])
            qc["modules_to_not_convert"] = list(qc["modules_to_not_convert"]) + [
                "model.layers.3.mlp.experts.0.gate_proj"]
            try:
                built = from_release(mid, hf, rel, {**cfg, "quantization_config": qc})
            except ValueError:
                built = None
            if built is not None:
                assert built.layers[0].product_rules == ()
                assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        else:
            try:
                from_release(mid, hf, rel, {**cfg, "quantization_config": {
                    "quant_method": "fp8"}})
                raise AssertionError("glm bf16 quant accepted")
            except ValueError as exc:
                assert str(exc) == "glm5 swiglu quantization_config is set"
        m = get_model(mid)
        assert _tag_glm5_swiglu_vectors(_bare_kind(m), cfg).vec_kind == "glm5_swiglu"
        dense = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=(dense,) + m.layers[1:]), 0, ph, Shard())
            raise AssertionError("ungated glm dense accepted")
        except ValueError as exc:
            assert str(exc) == "glm5 swiglu mlp is not gate_up then down"

    for mid, hf, *_rest in _STEP5:
        rel = load_release(hf)
        cfg = copy.deepcopy(rel["config"])
        published = from_release(mid, hf, rel, copy.deepcopy(cfg))
        _unbound(published)
        patches = []
        for key, val in (
                ("hidden_act", "gelu"),
                ("moe_num_experts", cfg["text_config"]["moe_num_experts"] + 1),
                ("moe_top_k", 4),
                ("moe_intermediate_size", cfg["text_config"]["moe_intermediate_size"] + 1),
                ("intermediate_size", cfg["text_config"]["intermediate_size"] + 1),
                ("share_expert_dim", cfg["text_config"]["share_expert_dim"] + 1),
                ("moe_layer_list", list(range(2, 91))),
                ("num_hidden_layers", cfg["text_config"]["num_hidden_layers"] - 1),
        ):
            item = copy.deepcopy(cfg)
            item["text_config"][key] = val
            patches.append(item)
        qbad = copy.deepcopy(cfg)
        qbad["quantization_config"] = {"quant_method": "fp8"}
        patches.append(qbad)
        for item in patches:
            try:
                built = from_release(mid, hf, rel, item)
            except (ValueError, KeyError, TypeError):
                continue
            assert built.vec_kind == ""
            _unbound(built)
            assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
            assert mid not in vr.UNBOUND_PRODUCT_RULES

    for mid, hf, *_rest in _MIMO:
        rel = load_release(hf)
        cfg = copy.deepcopy(rel["config"])
        published = from_release(mid, hf, rel, copy.deepcopy(cfg))
        _unbound(published)
        patches = []
        for key, val in (
                ("hidden_act", "gelu"),
                ("n_routed_experts", cfg["n_routed_experts"] + 1),
                ("num_experts_per_tok", 4),
                ("moe_intermediate_size", cfg["moe_intermediate_size"] + 1),
                ("intermediate_size", cfg["intermediate_size"] + 1),
                ("n_shared_experts", 1),
                ("num_hidden_layers", cfg["num_hidden_layers"] - 1),
        ):
            patches.append({**cfg, key: val})
        freq = list(cfg["moe_layer_freq"])
        freq[0] = 1
        patches.append({**cfg, "moe_layer_freq": freq})
        qbad = copy.deepcopy(cfg)
        qbad["quantization_config"] = dict(cfg["quantization_config"])
        qbad["quantization_config"]["store_dtype"] = "fp8"
        patches.append(qbad)
        for item in patches:
            try:
                built = from_release(mid, hf, rel, item)
            except (ValueError, KeyError, TypeError):
                continue
            assert built.vec_kind == ""
            _unbound(built)
            assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES

    mid, hf, _idx = _KIMI
    rel = load_release(hf)
    cfg = copy.deepcopy(rel["config"])
    published = from_release(mid, hf, rel, copy.deepcopy(cfg))
    _unbound(published)
    patches = []
    for key, val in (
            ("hidden_act", "silu"),
            ("hidden_act", "gelu"),
            ("num_experts", 895),
            ("num_experts_per_token", 8),
            ("moe_intermediate_size", 3071),
            ("intermediate_size", 33791),
            ("num_shared_experts", 1),
            ("first_k_dense_replace", 0),
            ("num_hidden_layers", 92),
    ):
        item = copy.deepcopy(cfg)
        item["text_config"][key] = val
        patches.append(item)
    qbad = copy.deepcopy(cfg)
    qbad["text_config"]["quantization_config"] = {"quant_method": "fp8"}
    patches.append(qbad)
    for item in patches:
        try:
            built = from_release(mid, hf, rel, item)
        except (ValueError, KeyError, TypeError):
            continue
        assert built.vec_kind == ""
        _unbound(built)
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

