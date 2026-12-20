"""0.562: audit MiniMax and LongCat rows and bill matching Phase C tuples.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty. product_rule stays empty. product_rules needs at least two
rule ids. Every frozen product rule bills silu(gate)*up.

MiniMax-M3.1-Flash and MiniMax-M3 use hidden_act swigluoai, so they stay
off. MiniMax-M2 rows stay on the single rule routed_plain_silu_product.
Text-01 and M1-80K stay on the minimax_swiglu allow row. MiniMax-H3 is
a video domain row.

LongCat-Flash-Omni BF16 and both Lite rows match dense_silu_product and
routed_gated_silu_product. Omni-FP8, Chat-FP8, and Thinking-FP8 keep
ignored bf16 expert and dense blocks while act_fmt is fp8, so they stay
off. UNBOUND_PRODUCT_RULES stays at 40. UNBOUND_MULTI_PRODUCT_RULES
grows from 34 to 37.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import (
    _bill_longcat_lite_product, _bill_longcat_omni_product, _tc,
    from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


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
    "beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8",
    "step-3.5-flash", "ling-flash-2.0", "mimo-v2-flash", "flint",
}
_NEW = {
    "longcat-flash-omni", "longcat-flash-lite", "longcat-flash-lite-fp8",
}
_MINIMAX = (
    ("minimax-text-01", 27),
    ("minimax-m1-80k", 28),
    ("minimax-h3", 67),
    ("minimax-m3.1-flash", 91),
    ("minimax-m3", 92),
    ("minimax-m2.7", 93),
    ("minimax-m2", 141),
    ("minimax-m2.1", 142),
    ("minimax-m2.5", 143),
)
_LONGCAT = (
    ("longcat-flash-chat", 105),
    ("longcat-flash-thinking", 106),
    ("longcat-flash-chat-fp8", 107),
    ("longcat-flash-thinking-fp8", 108),
    ("longcat-flash-lite", 109),
    ("longcat-flash-lite-fp8", 110),
    ("longcat-flash-thinking-2601", 111),
    ("longcat-flash-prover", 112),
    ("longcat-flash-thinking-2601-fp8", 113),
    ("longcat-flash-omni", 114),
    ("longcat-flash-omni-fp8", 115),
)
_M2 = (
    "minimax-m2.7", "minimax-m2", "minimax-m2.1", "minimax-m2.5",
)
_BOUND_LONGCAT = (
    "longcat-flash-chat", "longcat-flash-thinking",
    "longcat-flash-lite", "longcat-flash-lite-fp8",
    "longcat-flash-thinking-2601", "longcat-flash-prover",
    "longcat-flash-thinking-2601-fp8", "longcat-flash-omni",
)
_OMNI = ("longcat-flash-omni", "meituan-longcat/LongCat-Flash-Omni", 114)
_LITE = (
    ("longcat-flash-lite", "meituan-longcat/LongCat-Flash-Lite", 109, False),
    ("longcat-flash-lite-fp8", "meituan-longcat/LongCat-Flash-Lite-FP8", 110, True),
)
_OMNI_WIDTH = 28 * 12288 + 28 * 8 * 2048
_LITE_WIDTH = 14 * 6144 + 14 * 8 * 1024
_M3_WIDTH = 3 * 12288 + 57 * (4 * 3072 + 3072)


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
                from accel_dse.core.evaluate import evaluate
                from accel_dse.core.scenario import Scenario
                h.update(json.dumps(evaluate(Scenario.from_dict({"model": e["id"], **top, **extra})).summary(),
                                    sort_keys=True, default=str).encode())
            except Exception as ex:  # noqa: BLE001
                h.update(type(ex).__name__.encode())
    return h.hexdigest()[:16]


def _walk_family(obj, hits, needles):
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        blob = " ".join(
            str(x) for x in (mt, arch, obj.get("hidden_act"), obj.get("hidden_activation"))
            if x is not None)
        if any(n in blob.lower() for n in needles):
            hits.append(blob)
        for v in obj.values():
            _walk_family(v, hits, needles)
    elif isinstance(obj, list):
        for v in obj:
            _walk_family(v, hits, needles)


def test_version_catalog_and_tables():
    assert __version__ == "0.578.0"
    assert _OMNI_WIDTH == 802816
    assert _LITE_WIDTH == 200704
    assert _M3_WIDTH == 912384
    assert len(_PRIOR) == 34
    assert len(_NEW) == 3
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    minimax = [e["id"] for e in entries() if e["id"].startswith("minimax-")]
    longcat = [e["id"] for e in entries() if e["id"].startswith("longcat-")]
    assert minimax == [mid for mid, _idx in _MINIMAX]
    assert longcat == [mid for mid, _idx in _LONGCAT]
    for mid, idx in _MINIMAX + _LONGCAT:
        assert ids.index(mid) == idx
        if mid in ("minimax-text-01", "minimax-m1-80k"):
            assert idx < 60
        else:
            assert idx >= 60
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | _NEW | {
        "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
        "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
        }
    for mid in _NEW:
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES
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
    assert "minimax_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert "longcat_flash" not in vr.FROZEN_PRODUCT_KINDS
    rules, binding = vr.resolve("", "", _RULES)
    assert binding is None
    assert tuple(r.rule_id for r in rules) == _RULES


def test_minimax_and_longcat_census():
    found_mm = []
    found_lc = []
    for e in entries():
        rel = load_release(e["hf_id"])
        if rel is None:
            continue
        mm, lc = [], []
        _walk_family(rel, mm, ("minimax",))
        _walk_family(rel, lc, ("longcat",))
        if mm or e["id"].startswith("minimax-") or "minimax" in e["hf_id"].lower():
            found_mm.append(e["id"])
        if lc or e["id"].startswith("longcat-") or "longcat" in e["hf_id"].lower():
            found_lc.append(e["id"])
    assert found_mm == [mid for mid, _idx in _MINIMAX]
    assert found_lc == [mid for mid, _idx in _LONGCAT]

    for mid in ("minimax-text-01", "minimax-m1-80k"):
        m = get_model(mid)
        assert m.vec_kind == "minimax_swiglu"
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert all(L.product_rules == () and L.product_rule == "" for L in m.layers)

    h3 = get_model("minimax-h3")
    assert h3.layers
    assert "minimax-h3" not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert "minimax-h3" not in vr.UNBOUND_PRODUCT_RULES
    assert all(L.product_rules == () and L.product_rule == "" and L.vec_kind == ""
               for L in h3.layers)

    for mid in ("minimax-m3.1-flash", "minimax-m3"):
        m = get_model(mid)
        rel = load_release(m.hf_id)
        tc = rel["config"].get("text_config") or rel["config"]
        assert tc["hidden_act"] == "swigluoai"
        assert rel["config"]["architectures"] == ["MiniMaxM3SparseForConditionalGeneration"]
        assert m.hidden == 6144 and len(m.layers) == 60
        assert m.layers[0].ffn.kind == "dense" and m.layers[0].ffn.d_ff == 12288
        assert m.layers[3].ffn.kind == "moe" and m.layers[3].ffn.n_experts == 128
        assert m.layers[3].ffn.top_k == 4 and m.layers[3].ffn.d_expert == 3072
        assert m.layers[3].ffn.n_shared == 1 and m.layers[3].ffn.d_shared == 3072
        assert m.mtp_layers == ()
        assert m.vision is not None
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert m.vec_kind == ""
        assert all(L.product_rules == () and L.product_rule == "" and L.vec_kind == ""
                   for L in m.layers)
        ops = build_rank_ops(m, 0, Phase("prefill", 1, 1, 0), Shard())
        assert "mlp_mul" not in _names(ops)
    flash = get_model("minimax-m3.1-flash")
    assert flash.act_fmt == "bf16"
    assert flash.fmt("expert").fmt == "nvfp4"

    for mid in _M2:
        m = get_model(mid)
        assert vr.UNBOUND_PRODUCT_RULES[mid] == "routed_plain_silu_product"
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert m.layers[0].product_rule == "routed_plain_silu_product"
        assert m.layers[0].product_rules == ()
        assert len(m.layers) == 62
        assert m.layers[0].ffn.n_experts == 256 and m.layers[0].ffn.top_k == 8
        assert m.layers[0].ffn.d_expert == 1536 and m.layers[0].ffn.n_shared == 0

    for mid in _BOUND_LONGCAT:
        m = get_model(mid)
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES
        assert all(L.product_rules == _RULES and L.product_rule == "" and L.vec_kind == ""
                   for L in m.layers)
        assert all(L.product_rules == () for L in m.mtp_layers)

    for mid in ("longcat-flash-chat-fp8", "longcat-flash-thinking-fp8",
                "longcat-flash-omni-fp8"):
        m = get_model(mid)
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert m.act_fmt == "fp8"
        assert any(L.ffn.expert_role == "expert_bf16" for L in m.layers)
        assert any(ln.role == "mlp_bf16" for L in m.layers for ln in L.ffn_linears)
        assert all(L.product_rules == () and L.product_rule == "" and L.vec_kind == ""
                   for L in m.layers)
    omni_fp8 = get_model("longcat-flash-omni-fp8")
    assert omni_fp8.vision is not None and omni_fp8.mtp_layers == ()
    mixed = [i for i, L in enumerate(omni_fp8.layers) if L.ffn.expert_role == "expert_bf16"
             or any(ln.role == "mlp_bf16" for ln in L.ffn_linears)]
    assert mixed == list(range(46, 56))


def _check_width(m, blocks, dff, hits, de, act):
    one = Phase("prefill", 1, 1, 0)
    total = dense_w = routed_w = 0
    n_dense = n_moe = 0
    for i, L in enumerate(m.layers):
        assert L.product_rules == _RULES
        assert L.product_rule == "" and L.vec_kind == ""
        ops = build_rank_ops(m, i, one, Shard())
        bare = build_rank_ops(_bare(m), i, one, Shard())
        assert _gemms(ops) == _gemms(bare)
        muls = [o for o in ops if o.name == "mlp_mul"]
        names = _names(ops)
        assert len(muls) == 1 and muls[0].a_fmt == act
        if i % 2 == 0:
            n_moe += 1
            assert L.ffn.kind == "moe" and L.ffn.gated
            assert muls[0].vec == hits * de
            assert names.index("moe.down") < names.index("act") < names.index("expert.gate_up")
            act_at = names.index("expert_act")
            mul_at = names.index("mlp_mul")
            assert names.index("expert.gate_up") < act_at < mul_at < names.index("expert.down")
            routed_w += muls[0].vec
        else:
            n_dense += 1
            assert L.ffn.kind == "dense" and L.ffn.gated and L.ffn.d_ff == dff
            assert muls[0].vec == dff
            assert names.index("mlp.gate_up") < names.index("act")
            assert names.index("act") < names.index("mlp_mul") < names.index("mlp.down")
            dense_w += muls[0].vec
        total += muls[0].vec
    assert n_moe == blocks and n_dense == blocks
    assert dense_w == blocks * dff and routed_w == blocks * hits * de
    assert total == dense_w + routed_w


def test_official_omni_bills_dense_and_routed():
    mid, hf, idx = _OMNI
    m = get_model(mid)
    rel = load_release(hf)
    cfg = rel["config"]
    built = from_release(mid, hf, rel, _tc(cfg))
    assert "model_type" not in cfg and "hidden_act" not in cfg
    assert cfg["architectures"] == ["LongcatFlashOmniForCausalLM"]
    assert cfg["hidden_size"] == 6144 and cfg["num_layers"] == 28
    assert cfg["ffn_hidden_size"] == 12288 and cfg["expert_ffn_hidden_size"] == 2048
    assert cfg["n_routed_experts"] == 512 and cfg["zero_expert_num"] == 256
    assert cfg["zero_expert_type"] == "identity" and cfg["moe_topk"] == 12
    assert m.vec_kind == "" and built.vec_kind == ""
    assert any(n.startswith("0.562") for n in m.notes)
    assert len(m.layers) == 56 == len(built.layers)
    assert m.mtp_layers == () and built.mtp_layers == ()
    assert m.hidden == 6144 and m.max_ctx == 131072 and m.vocab == 131072
    assert m.vision is not None and m.vision.family == "longcatvit"
    assert m.vision.audio is not None and m.vision.audio.kind == "lcafsmn"
    assert m.lookup_params == 353697792 and m.ngram_dim == 0
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and not m.quantized_release
    assert m.param_check()["rel_err"] == 0.0
    assert [e["id"] for e in entries()].index(mid) == idx
    _check_width(m, 28, 12288, 8, 2048, "bf16")
    assert sum(
        next(o.vec for o in build_rank_ops(m, i, Phase("prefill", 1, 1, 0), Shard())
             if o.name == "mlp_mul")
        for i in range(len(m.layers))) == _OMNI_WIDTH
    assert m.vision.inter == 3456


def test_official_lite_bills_dense_and_routed():
    for mid, hf, idx, fp8 in _LITE:
        m = get_model(mid)
        rel = load_release(hf)
        cfg = rel["config"]
        built = from_release(mid, hf, rel, _tc(cfg))
        assert "model_type" not in cfg and "hidden_act" not in cfg
        assert cfg["architectures"] == ["LongcatFlashNgramForCausalLM"]
        assert cfg["hidden_size"] == 3072 and cfg["num_layers"] == 14
        assert cfg["ffn_hidden_size"] == 6144 and cfg["expert_ffn_hidden_size"] == 1024
        assert cfg["n_routed_experts"] == 256 and cfg["zero_expert_num"] == 128
        assert cfg["zero_expert_type"] == "identity" and cfg["moe_topk"] == 12
        assert m.vec_kind == "" and built.vec_kind == ""
        assert any(n.startswith("0.562") for n in m.notes)
        assert len(m.layers) == 28 == len(built.layers)
        assert m.mtp_layers == () and m.vision is None
        assert m.hidden == 3072 and m.max_ctx == 327680 and m.vocab == 131072
        assert m.lookup_params == 31406985216 and m.ngram_dim == 256
        assert m.ngram_order == 4 and m.ngram_splits == 4
        assert m.param_check()["rel_err"] == 0.0
        assert [e["id"] for e in entries()].index(mid) == idx
        act = "fp8" if fp8 else "bf16"
        assert m.act_fmt == act
        if fp8:
            assert m.quantized_release and m.fmt("expert").fmt == "fp8"
            assert m.fmt("mlp").fmt == "fp8" and m.fmt("attn").fmt == "fp8"
            assert m.fmt("ngram").fmt == "bf16"
            ignored = cfg["quantization_config"]["ignored_layers"]
            assert not any(".experts." in n or ".mlps." in n for n in ignored)
        else:
            assert not m.quantized_release and m.fmt("expert").fmt == "bf16"
        _check_width(m, 14, 6144, 8, 1024, act)
        total = sum(
            next(o.vec for o in build_rank_ops(m, i, Phase("prefill", 1, 1, 0), Shard())
                 if o.name == "mlp_mul")
            for i in range(len(m.layers)))
        assert total == _LITE_WIDTH


def test_perturbed_omni_and_lite_are_refused():
    ph = Phase("prefill", 1, 1, 0)
    mid, hf, _idx = _OMNI
    rel = load_release(hf)
    cfg = _tc(rel["config"])
    tag = "longcat omni"
    _reject(mid, hf, rel, {**cfg, "model_type": "llama"}, f"{tag} model_type is not longcat_flash")
    _reject(mid, hf, rel, {**cfg, "architectures": ["LongcatFlashForCausalLM"]},
            f"{tag} architecture is not LongcatFlashOmniForCausalLM")
    _reject(mid, hf, rel, {**cfg, "hidden_act": "gelu"}, f"{tag} hidden_act is not silu")
    _reject(mid, hf, rel, {**cfg, "hidden_act": "swigluoai"}, f"{tag} hidden_act is not silu")
    _reject(mid, hf, rel, {**cfg, "swiglu_limit": 7.0}, f"{tag} swiglu_limit is set")
    _reject(mid, hf, rel, {**cfg, "hidden_size": cfg["hidden_size"] + 1},
            f"{tag} geometry is not the published row")
    _reject(mid, hf, rel, {**cfg, "n_routed_experts": cfg["n_routed_experts"] + 1},
            f"{tag} geometry is not the published row")
    _reject(mid, hf, rel, {**cfg, "zero_expert_type": "copy"}, f"{tag} zero expert is not identity")
    _reject(mid, hf, rel, {**cfg, "attention_method": "MHA"},
            f"{tag} attention is not the published row")
    _reject(mid, hf, rel, {**cfg, "marker": 1}, f"{tag} config is not the published row")
    _reject(mid, hf, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
            f"{tag} quantization_config is set")
    m = get_model(mid)
    try:
        _bill_longcat_omni_product(replace(m, act_fmt="fp8"), cfg)
        raise AssertionError("fp8 act on omni accepted")
    except ValueError as exc:
        assert str(exc) == f"{tag} activation is not bf16"
    dense = replace(m.layers[1], ffn=replace(m.layers[1].ffn, gated=False))
    try:
        build_rank_ops(replace(m, layers=m.layers[:1] + (dense,) + m.layers[2:]), 1, ph, Shard())
        raise AssertionError("ungated dense accepted")
    except ValueError as exc:
        assert str(exc) == "dense silu product is not gate_up then down"
    moe = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
    try:
        build_rank_ops(replace(m, layers=(moe,) + m.layers[1:]), 0, ph, Shard())
        raise AssertionError("ungated moe accepted")
    except ValueError as exc:
        assert str(exc) == "routed silu product is not swiglu"
    assert from_release(mid, hf, rel, copy.deepcopy(cfg)).layers[0].product_rules == _RULES
    saved = vr.UNBOUND_MULTI_PRODUCT_RULES[mid]
    try:
        vr.UNBOUND_MULTI_PRODUCT_RULES[mid] = ("dense_silu_product",)
        try:
            from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
            raise AssertionError("wrong omni tuple accepted")
        except RuntimeError as exc:
            assert str(exc) == (
                "longcat omni multi product rules are not dense and routed gated silu")
    finally:
        vr.UNBOUND_MULTI_PRODUCT_RULES[mid] = saved

    for mid, hf, _idx, fp8 in _LITE:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        tag = "longcat lite"
        _reject(mid, hf, rel, {**cfg, "model_type": "longcat_flash_ngram"},
                f"{tag} model_type is set")
        _reject(mid, hf, rel, {**cfg, "architectures": ["LongcatFlashForCausalLM"]},
                f"{tag} architecture is not LongcatFlashNgramForCausalLM")
        _reject(mid, hf, rel, {**cfg, "hidden_act": "gelu"}, f"{tag} hidden_act is not silu")
        _reject(mid, hf, rel, {**cfg, "hidden_size": cfg["hidden_size"] + 1},
                f"{tag} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_topk": cfg["moe_topk"] + 1},
                f"{tag} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "zero_expert_num": cfg["zero_expert_num"] + 1},
                f"{tag} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "zero_expert_type": None},
                f"{tag} zero expert is not identity")
        _reject(mid, hf, rel, {**cfg, "emb_neighbor_num": 3},
                f"{tag} geometry is not the published row")
        bad_rope = dict(cfg["rope_scaling"])
        bad_rope["factor"] = 11
        _reject(mid, hf, rel, {**cfg, "rope_scaling": bad_rope},
                f"{tag} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "marker": 1}, f"{tag} config is not the published row")
        if fp8:
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["ignored_layers"] = list(
                bad["quantization_config"]["ignored_layers"]) + [
                    "model.layers.0.mlp.experts.0.gate_proj"]
            _reject(mid, hf, rel, bad, f"{tag} ignored_layers names a main-stack GEMM")
            bad = copy.deepcopy(cfg)
            bad["disable_quant_module"] = ["self_attn"]
            _reject(mid, hf, rel, bad, f"{tag} disable_quant_module is not empty")
        else:
            _reject(mid, hf, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
                    f"{tag} quantization_config is set")
        m = get_model(mid)
        if not fp8:
            try:
                _bill_longcat_lite_product(replace(m, act_fmt="fp8"), cfg)
                raise AssertionError("fp8 act on lite accepted")
            except ValueError as exc:
                assert str(exc) == f"{tag} activation is not bf16"
        dense = replace(m.layers[1], ffn=replace(m.layers[1].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=m.layers[:1] + (dense,) + m.layers[2:]), 1, ph, Shard())
            raise AssertionError("ungated lite dense accepted")
        except ValueError as exc:
            assert str(exc) == "dense silu product is not gate_up then down"
        assert from_release(mid, hf, rel, copy.deepcopy(cfg)).layers[0].product_rules == _RULES
        saved = vr.UNBOUND_MULTI_PRODUCT_RULES[mid]
        try:
            vr.UNBOUND_MULTI_PRODUCT_RULES[mid] = ("dense_silu_product",)
            try:
                from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
                raise AssertionError("wrong lite tuple accepted")
            except RuntimeError as exc:
                assert str(exc) == (
                    "longcat lite multi product rules are not dense and routed gated silu")
        finally:
            vr.UNBOUND_MULTI_PRODUCT_RULES[mid] = saved


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

