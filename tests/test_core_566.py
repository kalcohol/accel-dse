"""0.566: audit Muse Spark and Ling-3.x / BailingMoeV3 / Ming-3.0 rows.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty. product_rule stays empty. product_rules needs at least two
rule ids. Every frozen product rule bills silu(gate)*up.

Official Ling-3.0-flash-VL, Ling-3.2-air, Ling-3.2-flash, Ming-3.0-asr-tiny,
and Ming-3.0-tts-tiny match dense_silu_product, routed_gated_silu_product,
and shared_one_silu_product. VL text configs omit hidden_act; the class
default is silu. Vision and audio towers stay off the main stack.

Muse Spark stays on the muse_swiglu allow row: latent experts only, one
rule. Allow-row ids cannot enter UNBOUND_MULTI_PRODUCT_RULES. AMD Quark
FP8 / MXFP4 are partner quants. NVFP4 keeps act_fmt bf16 while expert
GEMMs are nvfp4. DSpark and DFlash2 are speculative draft wrappers.

ling-3.0-tiny, ling-3.0-flash, and ling-3.1-flash keep the 0.530 binding.
ling-flash-2.0 keeps the 0.544 BailingMoeV2 binding. The UBTree draft
pair stays unbound. ming-3.0-tts-0.5b and ming-omni-tts-0.5b are dense
Qwen2 and match only dense_silu_product.

UNBOUND_PRODUCT_RULES stays at 40. UNBOUND_MULTI_PRODUCT_RULES grows
from 37 to 42.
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
    RELEASES, _MUSE_SWIGLU, _bill_bailing_wrap_product, _tag_muse_swiglu_vectors,
    _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


_RULES = (
    "dense_silu_product",
    "routed_gated_silu_product",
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
    "step-3.5-flash", "ling-flash-2.0", "mimo-v2-flash", "flint",
    "longcat-flash-omni", "longcat-flash-lite", "longcat-flash-lite-fp8",
}
_NEW = {
    "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
    "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
}
# mid, hf, idx, fp8, depth, inner, de, n_exp, n_moe, width, n_mtp, h, heads,
# group, dense_n, ctx, vision_family
_WRAP = (
    ("ling-3.0-flash-vl", "inclusionAI/Ling-3.0-flash-VL", 172, False,
     42, 6144, 768, 512, 40, 288768, 0, 2560, 32, 6, 2, 131072, "qwen"),
    ("ling-3.2-air", "inclusionAI/Ling-3.2-air", 374, True,
     42, 6144, 768, 512, 40, 288768, 1, 2560, 32, 6, 2, 262144, "qwen"),
    ("ling-3.2-flash", "inclusionAI/Ling-3.2-flash", 375, True,
     72, 10240, 1280, 512, 68, 824320, 1, 4096, 64, 8, 4, 262144, "qwen"),
    ("ming-3.0-asr-tiny", "inclusionAI/Ming-3.0-asr-tiny", 219, False,
     24, 4608, 512, 128, 23, 110592, 1, 1536, 16, 4, 1, 8192, "audio"),
    ("ming-3.0-tts-tiny", "inclusionAI/Ming-3.0-tts-tiny", 220, False,
     24, 4608, 512, 128, 23, 110592, 0, 1536, 16, 4, 1, 4096, None),
)
_MUSE = (
    ("muse-spark-open", "meta-models/Muse-Spark-Open-816B-A42B", 176, "bf16", "bf16", 0),
    ("muse-spark-open-fp8", "amd/Muse-Spark-Open-816B-A42B-Quark-PTPC-FP8", 177, "fp8", "fp8", 0),
    ("muse-spark-open-mxfp4", "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4", 178, "mxfp4", "mxfp4", 0),
    ("muse-spark-open-nvfp4", "meta-models/Muse-Spark-Open-816B-A42B-NVFP4", 179, "nvfp4", "nvfp4", 0),
    ("muse-spark-open-nvfp4-dspark",
     "meta-models/Muse-Spark-Open-816B-A42B-NVFP4+Inferact/Muse-Spark-Open-DSpark",
     180, "nvfp4", "nvfp4", 5),
    ("muse-spark-open-nvfp4-dflash2",
     "meta-models/Muse-Spark-Open-816B-A42B-NVFP4+nvidia/Muse-Spark-Open-816B-A42B-DFlash2",
     218, "nvfp4", "nvfp4", 5),
)
_KEPT = (
    ("ling-3.1-flash", 96, "0.530"),
    ("ling-flash-2.0", 103, "0.544"),
    ("ling-3.0-tiny", 314, "0.530"),
    ("ling-3.0-flash", 315, "0.530"),
)
_NEAR = (
    ("ling-3.0-tiny-ubtree", 316),
    ("ming-3.0-tts-0.5b", 221),
    ("ming-omni-tts-0.5b", 222),
)
_FAMILY_IDS = (
    tuple(mid for mid, *_rest in _MUSE)
    + tuple(mid for mid, *_rest in _WRAP)
    + tuple(mid for mid, *_rest in _KEPT)
    + tuple(mid for mid, _idx in _NEAR)
)
_RELEASE_FILES = {
    "amd__Muse-Spark-Open-816B-A42B-Quark-MXFP4.json",
    "amd__Muse-Spark-Open-816B-A42B-Quark-PTPC-FP8.json",
    "inclusionAI__Ling-3.0-flash-VL.json",
    "inclusionAI__Ling-3.0-flash.json",
    "inclusionAI__Ling-3.0-tiny.json",
    "inclusionAI__Ling-3.1-flash.json",
    "inclusionAI__Ling-3.2-air.json",
    "inclusionAI__Ling-3.2-flash.json",
    "inclusionAI__Ling-flash-2.0.json",
    "inclusionAI__Ming-3.0-asr-tiny.json",
    "inclusionAI__Ming-3.0-tts-0.5B.json",
    "inclusionAI__Ming-3.0-tts-tiny.json",
    "inclusionAI__Ming-omni-tts-0.5B.json",
    "meta-models__Muse-Spark-Open-816B-A42B-NVFP4.json",
    "meta-models__Muse-Spark-Open-816B-A42B.json",
}
_MARKERS = (
    "muse_spark", "MuseSparkForConditionalGeneration",
    "bailing_moe_v3", "bailing_hybrid", "BailingMoeV3",
    "ming_v3_asr", "lingv3_tts", "BailingMoeV2ForCausalLM",
    "BailingMMNativeForConditionalGeneration",
)
_TAG = "bailing wrap"
_MUSE_H = 8192
_MUSE_LAT = 4096
_MUSE_DE = 4096
_MUSE_DEPTH = 62
_MUSE_EXP = 256
_MUSE_TOPK = 8
_MUSE_WIDTH = 2_031_616


def _names(ops):
    return [o.name for o in ops]


def _gemms(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt, o.a_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _bare(m):
    return replace(m, layers=tuple(replace(L, product_rules=()) for L in m.layers))


def _bare_muse(m):
    return replace(
        m, vec_kind="",
        layers=tuple(replace(L, vec_kind="", product_rule="", product_rules=())
                     for L in m.layers),
        mtp_layers=tuple(replace(L, vec_kind="", product_rule="", product_rules=())
                         for L in m.mtp_layers),
    )


def _reject(mid, hf, rel, patched, message):
    try:
        from_release(mid, hf, rel, patched)
        raise AssertionError(message)
    except ValueError as exc:
        assert str(exc) == message, (message, str(exc))


def _walk_family(obj, hits):
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        if mt in (
                "muse_spark", "muse_spark_text", "bailing_moe_v3",
                "bailing_moe_v3_vl", "bailing_hybrid", "ming_v3_asr",
                "lingv3_tts", "bailing_moe"):
            hits.append(mt)
        if isinstance(arch, list) and any(
                a in (
                    "MuseSparkForConditionalGeneration",
                    "BailingMoeV3VLForConditionalGeneration",
                    "BailingMoeV3ForCausalLM",
                    "BailingMoeV2ForCausalLM",
                    "MingV3ASRForConditionalGeneration",
                    "LingV3TTSForConditionalGeneration")
                for a in arch):
            hits.append(tuple(arch))
        for v in obj.values():
            _walk_family(v, hits)
    elif isinstance(obj, list):
        for v in obj:
            _walk_family(v, hits)


def test_version_catalog_and_tables():
    assert __version__ == "0.577.0"
    assert 2 * 6144 + 40 * (8 + 1) * 768 == 288768
    assert 4 * 10240 + 68 * (8 + 1) * 1280 == 824320
    assert 1 * 4608 + 23 * (8 + 1) * 512 == 110592
    assert _MUSE_DEPTH * _MUSE_TOPK * _MUSE_DE == _MUSE_WIDTH
    assert len(_PRIOR) == 37
    assert len(_NEW) == 5
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx, *_rest in _MUSE + _WRAP:
        assert ids.index(mid) == idx
        assert idx >= 60
    for mid, idx, _note in _KEPT:
        assert ids.index(mid) == idx
        assert idx >= 60
    for mid, idx in _NEAR:
        assert ids.index(mid) == idx
        assert idx >= 60
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | _NEW
    for mid in _NEW:
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    for mid, *_rest in _MUSE:
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    for mid, _idx in _NEAR:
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
    assert "muse_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert "bailing_hybrid" not in vr.FROZEN_PRODUCT_KINDS
    row = vr.allow_row("muse_swiglu")
    assert row.rule_ids == ("routed_latent_silu_product",)
    rules, binding = vr.resolve("", "", _RULES)
    assert binding is None
    assert tuple(r.rule_id for r in rules) == _RULES
    files = {
        p.name for p in Path(RELEASES).glob("*.json")
        if any(marker in p.read_text(encoding="utf-8") for marker in _MARKERS)
    }
    assert files == _RELEASE_FILES
    assert "robbyant__lingbot-video-moe-dmd-30b-a3b.json" not in files


def test_census_of_every_muse_ling_ming_row():
    found = []
    for e in entries():
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            _walk_family(rel, hits)
        named = e["id"] in _FAMILY_IDS or e["id"].startswith("muse-spark")
        if hits or named:
            found.append(e["id"])
    assert found == [
        "ling-3.1-flash", "ling-flash-2.0", "ling-3.0-flash-vl",
        "muse-spark-open", "muse-spark-open-fp8", "muse-spark-open-mxfp4",
        "muse-spark-open-nvfp4", "muse-spark-open-nvfp4-dspark",
        "muse-spark-open-nvfp4-dflash2",
        "ming-3.0-asr-tiny", "ming-3.0-tts-tiny", "ming-3.0-tts-0.5b",
        "ming-omni-tts-0.5b",
        "ling-3.0-tiny", "ling-3.0-flash", "ling-3.0-tiny-ubtree",
        "ling-3.2-air", "ling-3.2-flash",
    ]
    assert "lingbot-video-moe-dmd" not in found
    assert set(found) == set(_FAMILY_IDS)

    for mid, hf, idx, af, wf, n_mtp in _MUSE:
        rel = load_release(hf)
        cfg = rel["config"]
        tc = _tc(cfg)
        assert cfg["model_type"] == "muse_spark"
        assert cfg["architectures"] == ["MuseSparkForConditionalGeneration"]
        assert tc["model_type"] == "muse_spark_text"
        assert tc["hidden_act"] == "silu"
        assert tc["num_shared_experts"] == 0
        assert tc["hidden_size"] == _MUSE_H
        assert tc["num_hidden_layers"] == _MUSE_DEPTH
        assert tc["num_local_experts"] == _MUSE_EXP
        assert tc["num_experts_per_tok"] == _MUSE_TOPK
        assert tc["moe_hidden_size"] == _MUSE_LAT
        assert tc["moe_intermediate_size"] == _MUSE_DE
        assert tc["mlp_layer_types"] == ["sparse"] * _MUSE_DEPTH
        assert "first_k_dense_replace" not in tc
        assert not any("swiglu" in k or "clamp" in k for k in tc)
        vis = cfg["vision_config"]
        audio = cfg["audio_config"]
        assert vis["hidden_act"] == "gelu" and vis["model_type"] == "muse_spark_vision"
        assert audio["hidden_act"] == "gelu" and audio["model_type"] == "muse_spark_audio"
        m = get_model(mid)
        assert m.hf_id == hf and m.hidden == _MUSE_H and m.n_layers == _MUSE_DEPTH
        assert m.act_fmt == "bf16" and m.vec_kind == "muse_swiglu"
        assert m.vision is not None and m.vision.family == "qwen"
        assert m.vision.audio is not None
        assert len(m.mtp_layers) == n_mtp
        assert all(L.vec_kind == "muse_swiglu" and L.product_rule == ""
                   and L.product_rules == () for L in m.layers)
        assert all(L.vec_kind == "" and L.product_rule == ""
                   and L.product_rules == () for L in m.mtp_layers)
        assert all(
            L.ffn.kind == "moe" and L.ffn.gated and L.ffn.n_experts == _MUSE_EXP
            and L.ffn.top_k == _MUSE_TOPK and L.ffn.d_expert == _MUSE_DE
            and L.ffn.latent == _MUSE_LAT and L.ffn.n_shared == 0
            for L in m.layers)
        assert [ln.name for ln in m.layers[0].ffn_linears] == [
            "router", "latent_up", "latent_down"]
        assert m.fmt("expert").fmt == wf
        assert m.act_fmt_for("expert") == af
        assert mid in _MUSE_SWIGLU
        assert [e["id"] for e in entries()].index(mid) == idx
        if mid == "muse-spark-open":
            assert not m.quantized_release
            assert "quantization_config" not in cfg
        elif mid == "muse-spark-open-fp8":
            assert m.quantized_release
            assert cfg["quantization_config"]["quant_method"] == "quark"
            assert m.fmt("mlp").fmt == "bf16"
        elif mid == "muse-spark-open-mxfp4":
            assert m.quantized_release
            assert cfg["quantization_config"]["quant_method"] == "quark"
            assert m.fmt("mlp").fmt == "bf16"
        else:
            assert m.quantized_release
            assert cfg["quantization_config"]["quant_method"] == "modelopt"
            assert m.fmt("mlp").fmt == "bf16"
            assert m.act_fmt == "bf16"
        if n_mtp:
            assert m.draft == "dspark"
            assert all(L.ffn.kind == "dense" and L.vec_kind == "" for L in m.mtp_layers)
        else:
            assert m.mtp_layers == ()

    for mid, hf, idx, fp8, depth, inner, de, n_exp, n_moe, _width, n_mtp, h, heads, group, dense_n, ctx, vision in _WRAP:
        rel = load_release(hf)
        cfg = rel["config"]
        tc = _tc(cfg)
        m = get_model(mid)
        built = from_release(mid, hf, rel, _tc(cfg))
        assert m.hf_id == hf and m.hidden == h and m.n_layers == depth
        assert m.max_ctx == ctx and m.vec_kind == "" and built.vec_kind == ""
        assert m.act_fmt == ("fp8" if fp8 else "bf16")
        assert len(m.mtp_layers) == n_mtp == len(built.mtp_layers)
        assert tc["hidden_size"] == h and tc["num_hidden_layers"] == depth
        assert tc["intermediate_size"] == inner
        assert tc["moe_intermediate_size"] == de
        assert tc["num_experts"] == n_exp and tc["num_experts_per_tok"] == 8
        assert tc["first_k_dense_replace"] == dense_n
        assert tc["n_group"] == 8 and tc["topk_group"] == 4
        assert tc["moe_shared_expert_intermediate_size"] == de
        if mid.startswith("ling-"):
            assert cfg["model_type"] == "bailing_moe_v3_vl"
            assert cfg["architectures"] == ["BailingMoeV3VLForConditionalGeneration"]
            assert "hidden_act" not in tc
            assert "num_shared_experts" not in tc
            assert cfg["vision_config"]["hidden_act"] == "gelu_pytorch_tanh"
            if mid == "ling-3.0-flash-vl":
                assert "model_type" not in cfg["text_config"]
                assert "num_nextn_predict_layers" not in tc
                assert "quantization_config" not in cfg
            elif mid == "ling-3.2-air":
                assert cfg["text_config"]["model_type"] == "bailing_hybrid"
                assert tc["num_nextn_predict_layers"] == 1
            else:
                assert cfg["text_config"]["model_type"] == "bailing_hybrid"
                assert "num_nextn_predict_layers" not in tc
        elif mid == "ming-3.0-asr-tiny":
            assert cfg["model_type"] == "ming_v3_asr"
            assert cfg["architectures"] == ["MingV3ASRForConditionalGeneration"]
            assert tc["hidden_act"] == "silu" and tc["num_shared_experts"] == 1
            assert tc["num_nextn_predict_layers"] == 1
            assert "norm_topk_prob" not in tc
        else:
            assert cfg["model_type"] == "lingv3_tts"
            assert cfg["llm_config"]["model_type"] == "bailing_moe_v3"
            assert cfg["llm_config"]["architectures"] == ["BailingMoeV3ForCausalLM"]
            assert tc["model_type"] == "bailing_moe_v3"
            assert tc["hidden_act"] == "silu" and tc["num_shared_experts"] == 1
            assert tc["num_nextn_predict_layers"] == 0
        if vision == "qwen":
            assert m.vision is not None and m.vision.family == "qwen"
            assert m.vision.audio is None
        elif vision == "audio":
            assert m.vision is not None and m.vision.family == "audio"
            assert m.vision.audio is not None and m.vision.audio.kind == "whisper"
        else:
            assert m.vision is None
        n_dense = sum(1 for L in m.layers if L.ffn.kind == "dense")
        n_moe_got = sum(1 for L in m.layers if L.ffn.kind == "moe")
        assert n_dense == dense_n and n_moe_got == n_moe
        assert m.layers[0].ffn.kind == "dense" and m.layers[0].ffn.gated
        assert m.layers[0].ffn.d_ff == inner
        moe = m.layers[dense_n]
        assert moe.ffn.n_experts == n_exp and moe.ffn.top_k == 8
        assert moe.ffn.d_expert == de and moe.ffn.n_shared == 1 and moe.ffn.d_shared == de
        assert moe.ffn.groups == (8, 4)
        assert [ln.name for ln in moe.ffn_linears] == [
            "router", "shared_gate_up", "shared_down"]
        assert all(L.product_rules == _RULES and L.product_rule == ""
                   and L.vec_kind == "" for L in m.layers)
        assert all(L.product_rules == () and L.product_rule == ""
                   and L.vec_kind == "" for L in m.mtp_layers)
        assert [e["id"] for e in entries()].index(mid) == idx
        if fp8:
            assert m.quantized_release and m.kv_fmt == "bf16"
            assert m.fmt("expert").fmt == "fp8" and m.fmt("mlp").fmt == "fp8"
            assert m.fmt("shared_expert").fmt == "fp8" and m.fmt("attn").fmt == "fp8"
            assert m.fmt("mtp").fmt == "fp8"
            assert m.fmt("router").fmt == "bf16"
            q = cfg["quantization_config"]
            assert q["quant_method"] == "fp8" and q["fmt"] == "e4m3"
            assert q["activation_scheme"] == "dynamic"
            assert q["weight_block_size"] == [128, 128]
        else:
            assert not m.quantized_release
            assert m.fmt("expert").fmt == "bf16" and m.fmt("mlp").fmt == "bf16"
            assert m.fmt("shared_expert").fmt == "bf16"

    for mid, idx, note in _KEPT:
        m = get_model(mid)
        rel = load_release(m.hf_id)
        cfg = rel["config"]
        assert [e["id"] for e in entries()].index(mid) == idx
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES
        assert all(L.product_rules == _RULES and L.product_rule == ""
                   and L.vec_kind == "" for L in m.layers)
        assert m.vec_kind == ""
        if mid == "ling-flash-2.0":
            assert cfg["model_type"] == "bailing_moe"
            assert cfg["architectures"] == ["BailingMoeV2ForCausalLM"]
            assert any(n.startswith("0.544") for n in m.notes)
        else:
            assert cfg["model_type"] == "bailing_hybrid"
            assert cfg["architectures"] == ["BailingMoeV3ForCausalLM"]
            assert any(n.startswith(note) for n in m.notes)
            assert m.vision is None

    ub = get_model("ling-3.0-tiny-ubtree")
    ub_rel = load_release(ub.hf_id)
    assert ub_rel["config"]["model_type"] == "bailing_hybrid"
    assert ub_rel["config"]["hidden_act"] == "silu"
    assert ub.draft == "dspark" and len(ub.mtp_layers) == 5
    assert ub.vec_kind == ""
    assert all(L.product_rules == () and L.product_rule == "" and L.vec_kind == ""
               for L in ub.layers)
    assert all(L.product_rules == () for L in ub.mtp_layers)
    built_ub = from_release(ub.id, ub.hf_id, ub_rel, _tc(ub_rel["config"]))
    assert built_ub.layers[0].product_rules == ()

    for mid in ("ming-3.0-tts-0.5b", "ming-omni-tts-0.5b"):
        m = get_model(mid)
        rel = load_release(m.hf_id)
        cfg = rel["config"]
        tc = _tc(cfg)
        assert cfg["model_type"] == "dense"
        assert cfg["architectures"] == ["BailingMMNativeForConditionalGeneration"]
        assert cfg["llm_config"]["model_type"] == "qwen2"
        assert tc["hidden_act"] == "silu"
        assert m.vec_kind == "qwen2_text"
        assert all(L.vec_kind == "qwen2_text" and L.product_rule == ""
                   and L.product_rules == () for L in m.layers)
        assert all(L.ffn.kind == "dense" and L.ffn.gated and L.ffn.d_ff == 4864
                   for L in m.layers)
        assert m.n_layers == 24 and m.hidden == 896


def test_official_wrap_rows_bill_dense_routed_and_shared():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    for (mid, hf, _idx, fp8, depth, inner, de, n_exp, n_moe, width, n_mtp, h, heads,
         group, dense_n, ctx, _vision) in _WRAP:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, _tc(rel["config"]))
        assert any(n.startswith("0.566") for n in m.notes)
        assert m.vec_kind == "" and built.vec_kind == ""
        total = dense_w = routed_w = shared_w = 0
        n_dense = n_routed = n_mla = n_kda = 0
        act = "fp8" if fp8 else "bf16"
        for i, L in enumerate(m.layers):
            assert L.product_rules == _RULES
            assert built.layers[i].product_rules == _RULES
            assert L.product_rule == "" and L.vec_kind == ""
            assert "shared_expert_gate" not in [ln.name for ln in L.ffn_linears]
            ops = build_rank_ops(m, i, one, Shard())
            bare = build_rank_ops(_bare(m), i, one, Shard())
            assert _gemms(ops) == _gemms(bare)
            muls = [o for o in ops if o.name == "mlp_mul"]
            names = _names(ops)
            mla = (i + 1) % group == 0
            if mla:
                n_mla += 1
                assert L.core.kind == "mla"
            else:
                n_kda += 1
                assert L.core.kind == "linear" and L.core.lin == "kda"
            if L.ffn.kind == "dense":
                assert i < dense_n and not mla
                n_dense += 1
                assert L.ffn.gated and L.ffn.d_ff == inner and L.ffn.n_shared == 0
                assert len(muls) == 1 and muls[0].vec == inner and muls[0].a_fmt == act
                assert names.index("mlp.gate_up") < names.index("act")
                assert names.index("act") < names.index("mlp_mul") < names.index("mlp.down")
                dense_w += muls[0].vec
            else:
                assert i >= dense_n
                n_routed += 1
                assert L.ffn.kind == "moe" and L.ffn.gated
                assert L.ffn.n_experts == n_exp and L.ffn.top_k == 8
                assert L.ffn.d_expert == de and L.ffn.n_shared == 1 and L.ffn.d_shared == de
                assert L.ffn.groups == (8, 4)
                assert [ln.name for ln in L.ffn_linears] == [
                    "router", "shared_gate_up", "shared_down"]
                assert len(muls) == 2
                shared_mul, routed_mul = muls
                assert shared_mul.vec == de and routed_mul.vec == 8 * de
                assert shared_mul.a_fmt == routed_mul.a_fmt == act
                assert names.index("moe.shared_gate_up") < names.index("mlp_mul")
                assert names.index("mlp_mul") < names.index("moe.shared_down")
                act_at = names.index("expert_act")
                routed_at = names.index("mlp_mul", act_at)
                assert names.index("expert.gate_up") < act_at < routed_at
                assert routed_at < names.index("expert.down")
                eact = next(o for o in ops if o.name == "expert_act")
                assert eact.a_fmt == "bf16"
                shared_w += shared_mul.vec
                routed_w += routed_mul.vec
            total += sum(o.vec for o in muls)
        assert n_dense == dense_n and n_routed == n_moe
        assert n_mla == depth // group and n_kda == depth - n_mla
        assert dense_w == dense_n * inner
        assert routed_w == n_moe * 8 * de and shared_w == n_moe * de
        assert total == dense_w + routed_w + shared_w == width
        assert m.hidden == h and m.max_ctx == ctx
        assert m.layers[0].core.n_state_heads == heads
        if n_mtp:
            assert len(m.mtp_layers) == 1
            assert m.mtp_layers[0].product_rules == ()
            assert m.mtp_layers[0].ffn.kind == "moe"
            side = build_rank_ops(m, 0, ph, Shard(), layer=m.mtp_layers[0])
            assert "mlp_mul" not in _names(side)
        else:
            assert m.mtp_layers == ()
        wide = build_rank_ops(m, dense_n, ph, Shard())
        shared_mul, routed_mul = [o for o in wide if o.name == "mlp_mul"]
        assert shared_mul.vec == 16 * de and routed_mul.vec == 16 * 8 * de


def test_perturbed_wrap_and_muse_rows_are_refused():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, fp8, *_rest in _WRAP:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        _reject(mid, hf, rel, {**cfg, "hidden_act": "gelu"},
                f"{_TAG} hidden_act is not silu")
        _reject(mid, hf, rel, {**cfg, "hidden_act": "silu_pytorch"},
                f"{_TAG} hidden_act is not silu")
        _reject(mid, hf, rel, {**cfg, "num_experts": cfg["num_experts"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_experts_per_tok": 4},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "first_k_dense_replace": 0},
                f"{_TAG} dense layer is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_shared_expert_intermediate_size":
                               cfg["moe_shared_expert_intermediate_size"] + 1},
                f"{_TAG} shared expert is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_hidden_layers": cfg["num_hidden_layers"] - 1},
                f"{_TAG} geometry is not the published row")
        if fp8:
            _reject(mid, hf, rel, {k: v for k, v in cfg.items() if k != "quantization_config"},
                    f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["activation_scheme"] = "static"
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["quant_method"] = "compressed-tensors"
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
        else:
            _reject(mid, hf, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
                    f"{_TAG} quantization_config is set")
        m = get_model(mid)
        if fp8:
            try:
                _bill_bailing_wrap_product(replace(m, act_fmt="bf16"), cfg)
                raise AssertionError("bf16 act on fp8 accepted")
            except ValueError as exc:
                assert str(exc) == f"{_TAG} quantization_config is not fp8"
        else:
            try:
                _bill_bailing_wrap_product(replace(m, act_fmt="fp8"), cfg)
                raise AssertionError("fp8 act on bf16 accepted")
            except ValueError as exc:
                assert str(exc) == f"{_TAG} activation is not bf16"
        dense = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=(dense,) + m.layers[1:]), 0, ph, Shard())
            raise AssertionError("ungated dense accepted")
        except ValueError as exc:
            assert str(exc) == "dense silu product is not gate_up then down"
        moe_i = cfg["first_k_dense_replace"]
        moe = replace(m.layers[moe_i], ffn=replace(m.layers[moe_i].ffn, gated=False))
        layers = m.layers[:moe_i] + (moe,) + m.layers[moe_i + 1:]
        try:
            build_rank_ops(replace(m, layers=layers), moe_i, ph, Shard())
            raise AssertionError("ungated moe accepted")
        except ValueError as exc:
            assert str(exc) == "shared silu product is not swiglu"
        assert from_release(mid, hf, rel, copy.deepcopy(cfg)).layers[0].product_rules == _RULES
        saved = vr.UNBOUND_MULTI_PRODUCT_RULES[mid]
        try:
            vr.UNBOUND_MULTI_PRODUCT_RULES[mid] = ("dense_silu_product",)
            try:
                from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
                raise AssertionError("wrong wrap tuple accepted")
            except RuntimeError as exc:
                assert str(exc) == (
                    "bailing wrap multi product rules are not dense routed gated and shared silu")
        finally:
            vr.UNBOUND_MULTI_PRODUCT_RULES[mid] = saved

    mid, hf, _idx, _af, _wf, _mtp = _MUSE[0]
    rel = load_release(hf)
    cfg = _tc(rel["config"])
    wide = get_model(mid)
    bare = _bare_muse(wide)
    assert _tag_muse_swiglu_vectors(bare, cfg).vec_kind == "muse_swiglu"
    _reject(mid, hf, rel, {**cfg, "hidden_act": "gelu"},
            "muse swiglu hidden_act is not silu")
    for patch, message in (
            ({"hidden_act": "gelu"}, "muse swiglu hidden_act is not silu"),
            ({"num_local_experts": cfg["num_local_experts"] + 1},
             "muse swiglu expert is not latent swiglu"),
            ({"num_experts_per_tok": 4}, "muse swiglu expert is not latent swiglu"),
            ({"moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
             "muse swiglu expert is not latent swiglu"),
            ({"moe_hidden_size": cfg["moe_hidden_size"] + 1},
             "muse swiglu expert is not latent swiglu"),
            ({"num_shared_experts": 1}, "muse swiglu shared experts are not zero"),
            ({"mlp_layer_types": ["dense"] * _MUSE_DEPTH},
             "muse swiglu mlp layers are not all sparse"),
    ):
        bad = dict(cfg)
        bad.update(patch)
        try:
            _tag_muse_swiglu_vectors(bare, bad)
            raise AssertionError(message)
        except ValueError as exc:
            assert str(exc) == message, (message, str(exc))
    rebuilt = from_release(mid, hf, rel, copy.deepcopy(cfg))
    assert rebuilt.vec_kind == "muse_swiglu"
    assert rebuilt.layers[0].product_rules == ()
    assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES

    dense = get_model("ming-3.0-tts-0.5b")
    drel = load_release(dense.hf_id)
    dcfg = _tc(drel["config"])
    _reject(dense.id, dense.hf_id, drel, {**dcfg, "hidden_act": "gelu"},
            "qwen2 text hidden_act is not silu")
    rebuilt_d = from_release(dense.id, dense.hf_id, drel, copy.deepcopy(dcfg))
    assert rebuilt_d.vec_kind == "qwen2_text"
    assert rebuilt_d.layers[0].product_rules == ()


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"


