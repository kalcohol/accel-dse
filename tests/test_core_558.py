"""0.558: audit official ERNIE-4.5 / ERNIE-4.5-VL rows and bind none.

Phase C would store one product_rules tuple on every main layer.
vec_kind stays empty except where an earlier allow row already set it.
product_rule stays empty on a multi-rule bill. product_rules needs at
least two rule ids. The four 28B VL rows are dual-pool MoE with one
shared expert, so routed_vision_silu_product fails on n_shared and
routed_shared_one_silu_product fails on n_experts_b. No frozen 2+ rule
tuple covers that pair.

The catalog has fourteen official ERNIE-4.5 rows. 21B stays on the
0.532 tuple. 300B stays on ernie300_swiglu. 424B VL stays on
ernievl_swiglu. 0.3B-PT stays on dense_silu_product. The 0.3B clone
and the 28B VL rows stay unbound. Vision towers are quick_gelu and
are not catalog layers. UNBOUND_PRODUCT_RULES stays at 40.
UNBOUND_MULTI_PRODUCT_RULES stays at 34.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import RELEASES, from_release, load_release
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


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
_TEXT_21B = (
    ("ernie-4.5-21b-a3b-pt", "baidu/ERNIE-4.5-21B-A3B-PT", 117, 1),
    ("ernie-4.5-21b-a3b-base-pt", "baidu/ERNIE-4.5-21B-A3B-Base-PT", 118, 0),
    ("ernie-4.5-21b-a3b-thinking", "baidu/ERNIE-4.5-21B-A3B-Thinking", 119, 0),
)
_TEXT_300B = (
    ("ernie-4.5-300b-a47b-pt", "baidu/ERNIE-4.5-300B-A47B-PT", 120, 1),
    ("ernie-4.5-300b-a47b-base-pt", "baidu/ERNIE-4.5-300B-A47B-Base-PT", 121, 0),
    ("ernie-4.5-300b-a47b-base", "baidu/ERNIE-4.5-300B-A47B-Base", 122, 0),
)
_DENSE = (
    ("ernie-4.5-0.3b-pt", "baidu/ERNIE-4.5-0.3B-PT", 124, True),
    ("ernie-4.5-0.3b-base-pt", "baidu/ERNIE-4.5-0.3B-Base-PT", 125, False),
)
_VL28 = (
    ("ernie-4.5-vl-28b-a3b-pt", "baidu/ERNIE-4.5-VL-28B-A3B-PT", 162),
    ("ernie-4.5-vl-28b-a3b-thinking", "baidu/ERNIE-4.5-VL-28B-A3B-Thinking", 164),
    ("ernie-4.5-vl-28b-a3b", "baidu/ERNIE-4.5-VL-28B-A3B", 165),
    ("ernie-4.5-vl-28b-a3b-base", "baidu/ERNIE-4.5-VL-28B-A3B-Base", 166),
)
_VL424 = (
    ("ernie-4.5-vl-424b-a47b-pt", "baidu/ERNIE-4.5-VL-424B-A47B-PT", 163),
    ("ernie-4.5-vl-424b-a47b", "baidu/ERNIE-4.5-VL-424B-A47B", 167),
)
_FAMILY = (
    "ernie-4.5-21b-a3b-pt",
    "ernie-4.5-21b-a3b-base-pt",
    "ernie-4.5-21b-a3b-thinking",
    "ernie-4.5-300b-a47b-pt",
    "ernie-4.5-300b-a47b-base-pt",
    "ernie-4.5-300b-a47b-base",
    "ernie-4.5-0.3b-pt",
    "ernie-4.5-0.3b-base-pt",
    "ernie-4.5-vl-28b-a3b-pt",
    "ernie-4.5-vl-424b-a47b-pt",
    "ernie-4.5-vl-28b-a3b-thinking",
    "ernie-4.5-vl-28b-a3b",
    "ernie-4.5-vl-28b-a3b-base",
    "ernie-4.5-vl-424b-a47b",
)
_NEAR = (
    ("hunyuan-a13b-instruct", 116, "hunyuan_v1_moe", "HunYuanMoEV1ForCausalLM"),
    ("mistral-small-3.2-24b-instruct-2506", 123, "mistral3",
     "Mistral3ForConditionalGeneration"),
    ("lfm2.5-2.6b", 126, "lfm2", "Lfm2ForCausalLM"),
    ("granite-4.2-30b-nvfp4", 161, "granite",
     "GraniteForCausalLM"),
    ("wevisone-vl-4b", 168, "qwen3_vl", "Qwen3VLForConditionalGeneration"),
)
_RELEASE_FILES = {
    "baidu__ERNIE-4.5-0.3B-Base-PT.json",
    "baidu__ERNIE-4.5-0.3B-PT.json",
    "baidu__ERNIE-4.5-21B-A3B-Base-PT.json",
    "baidu__ERNIE-4.5-21B-A3B-PT.json",
    "baidu__ERNIE-4.5-21B-A3B-Thinking.json",
    "baidu__ERNIE-4.5-300B-A47B-Base-PT.json",
    "baidu__ERNIE-4.5-300B-A47B-Base.json",
    "baidu__ERNIE-4.5-300B-A47B-PT.json",
    "baidu__ERNIE-4.5-VL-28B-A3B-Base.json",
    "baidu__ERNIE-4.5-VL-28B-A3B-PT.json",
    "baidu__ERNIE-4.5-VL-28B-A3B-Thinking.json",
    "baidu__ERNIE-4.5-VL-28B-A3B.json",
    "baidu__ERNIE-4.5-VL-424B-A47B-PT.json",
    "baidu__ERNIE-4.5-VL-424B-A47B.json",
}
_RULES_21B = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_RULES_VISION = (
    "dense_silu_product",
    "routed_vision_silu_product",
)
_RULES_GATED_SHARED = (
    "dense_silu_product",
    "routed_gated_silu_product",
    "shared_one_silu_product",
)
_H28 = 2560
_INNER28 = 12288
_DE28 = 1536
_DEB28 = 512
_DSH28 = 3072
_EXP28 = 64
_TOPK28 = 6
_DEPTH28 = 28
_DENSE28 = 1
_MOE28 = _DEPTH28 - _DENSE28
_WIDTH28 = _DENSE28 * _INNER28 + _MOE28 * (_TOPK28 * _DE28 + _DSH28)
_HEADS28 = 20
_KV28 = 4
_HD28 = 128
_VISION28 = 774658560
_H424 = 8192
_INNER424 = 28672
_DE424 = 3584
_DEB424 = 1536
_TOPK424 = 8
_DEPTH424 = 54
_DENSE424 = 3
_MOE424 = _DEPTH424 - _DENSE424
_WIDTH424 = _DENSE424 * _INNER424 + _MOE424 * _TOPK424 * _DE424
_VISION424 = 803505664
_WIDTH21 = 1 * 12288 + 27 * (6 * 1536 + 3072)
_WIDTH300 = 3 * 28672 + 51 * 8 * 3584
_WIDTH03 = 18 * 3072
_VOCAB = 103424


def _names(ops):
    return [o.name for o in ops]


def _gemms(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt, o.a_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _walk(obj, path=""):
    hits = []
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        if isinstance(mt, str) and "ernie" in mt.lower():
            hits.append((path or "<root>", "model_type", mt))
        if isinstance(arch, list) and any(
                isinstance(a, str) and "ernie" in a.lower() for a in arch):
            hits.append((path or "<root>", "architectures", tuple(arch)))
        for key, val in obj.items():
            if key in ("model_type", "architectures"):
                continue
            child = f"{path}.{key}" if path else key
            hits.extend(_walk(val, child))
    elif isinstance(obj, list):
        for i, val in enumerate(obj):
            if isinstance(val, (dict, list)):
                hits.extend(_walk(val, f"{path}[{i}]"))
    return hits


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


def _unbound(m):
    assert m.vec_kind == ""
    assert all(L.product_rules == () and L.product_rule == ""
               and L.vec_kind == "" for L in m.layers)
    assert all(L.product_rules == () and L.product_rule == ""
               and L.vec_kind == "" for L in m.mtp_layers)


def _width(m, phase):
    total = 0.0
    for i in range(len(m.layers)):
        ops = build_rank_ops(m, i, phase, Shard())
        total += sum(o.vec for o in ops if o.name == "mlp_mul")
    return total


def test_version_catalog_and_tables():
    assert __version__ == "0.575.0"
    assert _WIDTH28 == 344064
    assert _WIDTH28 == _WIDTH21
    assert _WIDTH424 == 1548288
    assert _WIDTH300 == 1548288
    assert _WIDTH03 == 55296
    assert len(_PRIOR) == 37
    assert len(_FAMILY) == 14
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid in _FAMILY:
        assert mid not in ids[:60]
    for mid, _hf, idx, *_rest in _TEXT_21B + _TEXT_300B + _VL28 + _VL424:
        assert ids.index(mid) == idx
    for mid, _hf, idx, _bound in _DENSE:
        assert ids.index(mid) == idx
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert vr.UNBOUND_PRODUCT_RULES["ernie-4.5-0.3b-pt"] == "dense_silu_product"
    assert "ernie-4.5-0.3b-base-pt" not in vr.UNBOUND_PRODUCT_RULES
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {
        "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
        "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
        }
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.UNBOUND_PRODUCT_RULES)
    for mid, *_rest in _TEXT_21B:
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES_21B
    for mid in tuple(mid for mid, *_r in _VL28 + _VL424 + _TEXT_300B):
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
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
    assert "ernievl_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert "ernie300_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert vr.ERNIEVL_IDS == {
        "ernie-4.5-vl-424b-a47b-pt", "ernie-4.5-vl-424b-a47b"}
    assert vr.ERNIE300_IDS == {
        "ernie-4.5-300b-a47b-pt", "ernie-4.5-300b-a47b-base-pt",
        "ernie-4.5-300b-a47b-base"}
    try:
        vr.resolve("", "", ("routed_vision_silu_product",))
        raise AssertionError("product_rules accepted a single rule")
    except ValueError as exc:
        assert str(exc) == "product_rules needs at least two rules"
    files = {
        p.name for p in Path(RELEASES).glob("*.json")
        if "ernie" in p.name.lower()
        or "ernie" in p.read_text(encoding="utf-8").lower()
    }
    assert files == _RELEASE_FILES


def test_census_of_every_ernie_row():
    found = []
    for i, e in enumerate(entries()):
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            hits = _walk(rel)
        named = "ernie" in e["id"].lower() or "ernie" in e["hf_id"].lower()
        if not hits and not named:
            continue
        if not hits:
            raise AssertionError((e["id"], "named ernie without config hit"))
        root = [h for h in hits if h[0] in ("<root>", "config")]
        if not root:
            raise AssertionError((e["id"], hits))
        found.append((i, e["id"], e["hf_id"], hits))
    assert [mid for _i, mid, *_rest in found] == list(_FAMILY)
    assert [(i, mid) for i, mid, *_rest in found] == [
        (117, "ernie-4.5-21b-a3b-pt"),
        (118, "ernie-4.5-21b-a3b-base-pt"),
        (119, "ernie-4.5-21b-a3b-thinking"),
        (120, "ernie-4.5-300b-a47b-pt"),
        (121, "ernie-4.5-300b-a47b-base-pt"),
        (122, "ernie-4.5-300b-a47b-base"),
        (124, "ernie-4.5-0.3b-pt"),
        (125, "ernie-4.5-0.3b-base-pt"),
        (162, "ernie-4.5-vl-28b-a3b-pt"),
        (163, "ernie-4.5-vl-424b-a47b-pt"),
        (164, "ernie-4.5-vl-28b-a3b-thinking"),
        (165, "ernie-4.5-vl-28b-a3b"),
        (166, "ernie-4.5-vl-28b-a3b-base"),
        (167, "ernie-4.5-vl-424b-a47b"),
    ]
    for mid, hf, _idx, n_mtp in _TEXT_21B:
        cfg = load_release(hf)["config"]
        assert cfg["model_type"] == "ernie4_5_moe"
        assert cfg["architectures"] == ["Ernie4_5_MoeForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["hidden_size"] == _H28
        assert cfg["num_hidden_layers"] == _DEPTH28
        assert cfg["intermediate_size"] == _INNER28
        assert cfg["moe_intermediate_size"] == _DE28
        assert cfg["moe_num_experts"] == _EXP28
        assert cfg["moe_k"] == _TOPK28
        assert cfg["moe_num_shared_experts"] == 2
        assert cfg["moe_layer_start_index"] == 1
        assert cfg["moe_layer_interval"] == 1
        assert "quantization_config" not in cfg or cfg["quantization_config"] is None
        assert "vision_config" not in cfg
        if n_mtp:
            assert cfg["num_nextn_predict_layers"] == 1
        else:
            assert "num_nextn_predict_layers" not in cfg
    for mid, hf, _idx, n_mtp in _TEXT_300B:
        cfg = load_release(hf)["config"]
        assert cfg["model_type"] == "ernie4_5_moe"
        assert cfg["architectures"] == ["Ernie4_5_MoeForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["hidden_size"] == _H424
        assert cfg["num_hidden_layers"] == _DEPTH424
        assert cfg["intermediate_size"] == _INNER424
        assert cfg["moe_intermediate_size"] == _DE424
        assert cfg["moe_num_experts"] == _EXP28
        assert cfg["moe_k"] == _TOPK424
        assert cfg.get("moe_num_shared_experts") in (0, None)
        assert cfg["moe_layer_start_index"] == 3
        assert cfg["moe_layer_interval"] == 1
        assert "quantization_config" not in cfg or cfg["quantization_config"] is None
        assert "vision_config" not in cfg
        if n_mtp:
            assert cfg["num_nextn_predict_layers"] == 1
        else:
            assert "num_nextn_predict_layers" not in cfg
    for mid, hf, _idx, _bound in _DENSE:
        cfg = load_release(hf)["config"]
        assert cfg["model_type"] == "ernie4_5"
        assert cfg["architectures"] == ["Ernie4_5ForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["hidden_size"] == 1024
        assert cfg["num_hidden_layers"] == 18
        assert cfg["intermediate_size"] == 3072
        assert cfg["head_dim"] == 128
        assert cfg["num_attention_heads"] == 16
        assert "moe_num_experts" not in cfg
        assert "vision_config" not in cfg
        assert "quantization_config" not in cfg or cfg["quantization_config"] is None
    for mid, hf, _idx in _VL28:
        cfg = load_release(hf)["config"]
        vision = cfg["vision_config"]
        assert cfg["model_type"] == "ernie4_5_moe_vl"
        assert cfg["architectures"] == ["Ernie4_5_VLMoeForConditionalGeneration"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["hidden_size"] == _H28
        assert cfg["num_hidden_layers"] == _DEPTH28
        assert cfg["intermediate_size"] == _INNER28
        assert cfg["moe_intermediate_size"] == [_DE28, _DEB28]
        assert cfg["moe_num_experts"] == [_EXP28, _EXP28]
        assert cfg["moe_k"] == _TOPK28
        assert cfg["moe_num_shared_experts"] == 2
        assert cfg["moe_layer_start_index"] == [1, 1]
        assert cfg["moe_layer_end_index"] == [29, 28]
        assert cfg["moe_layer_interval"] == 1
        assert cfg["moe_gate"] == "topk"
        assert cfg["num_attention_heads"] == _HEADS28
        assert cfg["num_key_value_heads"] == _KV28
        assert cfg["tie_word_embeddings"] is True
        assert "quantization_config" not in cfg or cfg["quantization_config"] is None
        assert "num_nextn_predict_layers" not in cfg
        assert vision["hidden_act"] == "quick_gelu"
        assert vision["depth"] == 32
        assert vision["embed_dim"] == 1280
        assert vision["mlp_ratio"] == 4
        assert vision["num_heads"] == 16
    for mid, hf, _idx in _VL424:
        cfg = load_release(hf)["config"]
        vision = cfg["vision_config"]
        assert cfg["model_type"] == "ernie4_5_moe_vl"
        assert cfg["architectures"] == ["Ernie4_5_VLMoeForConditionalGeneration"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["hidden_size"] == _H424
        assert cfg["num_hidden_layers"] == _DEPTH424
        assert cfg["intermediate_size"] == _INNER424
        assert cfg["moe_intermediate_size"] == [_DE424, _DEB424]
        assert cfg["moe_num_experts"] == [_EXP28, _EXP28]
        assert cfg["moe_k"] == _TOPK424
        assert "moe_num_shared_experts" not in cfg
        assert cfg["moe_layer_start_index"] == [3, 3]
        assert cfg["moe_layer_end_index"] == [53, 53]
        assert cfg["moe_layer_interval"] == 1
        assert cfg["moe_gate"] == "topk"
        assert cfg["tie_word_embeddings"] is False
        assert "quantization_config" not in cfg or cfg["quantization_config"] is None
        assert vision["hidden_act"] == "quick_gelu"
        assert vision["depth"] == 32
        assert vision["embed_dim"] == 1280


def test_already_bound_ernie_rows_stay_put():
    one = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, n_mtp in _TEXT_21B:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
        assert m.vec_kind == "carbon_llama" and built.vec_kind == "carbon_llama"
        assert m.vision is None
        assert len(m.layers) == _DEPTH28
        assert len(m.mtp_layers) == n_mtp
        assert all(L.product_rules == _RULES_21B and L.product_rule == ""
                   for L in m.layers)
        assert all(L.product_rules == () for L in m.mtp_layers)
        moe = next(L for L in m.layers if L.ffn.kind == "moe")
        assert moe.ffn.n_experts_b == 0 and moe.ffn.n_shared == 1
        assert moe.ffn.d_shared == _DSH28
        assert vr.expert_failure("", "", moe.ffn, _RULES_21B) == ""
        assert _width(m, one) == _WIDTH21
    for mid, hf, _idx, n_mtp in _TEXT_300B:
        m = get_model(mid)
        assert m.vec_kind == "ernie300_swiglu"
        assert m.vision is None
        assert len(m.layers) == _DEPTH424
        assert len(m.mtp_layers) == n_mtp
        assert all(L.product_rules == () and L.product_rule == ""
                   for L in m.layers)
        assert all(L.vec_kind == "carbon_llama" for L in m.layers
                   if L.ffn.kind == "dense")
        assert all(L.vec_kind == "ernie300_swiglu" for L in m.layers
                   if L.ffn.kind == "moe")
        moe = next(L for L in m.layers if L.ffn.kind == "moe")
        assert moe.ffn.n_shared == 0 and moe.ffn.n_experts_b == 0
        assert vr.expert_failure("ernie300_swiglu", "", moe.ffn) == ""
        assert _width(m, one) == _WIDTH300
        if n_mtp:
            assert m.mtp_layers[0].product_rules == ()
            assert m.mtp_layers[0].vec_kind == ""
    pt = get_model("ernie-4.5-0.3b-pt")
    clone = get_model("ernie-4.5-0.3b-base-pt")
    assert pt.vec_kind == "" and clone.vec_kind == ""
    assert all(L.product_rule == "dense_silu_product" and L.product_rules == ()
               for L in pt.layers)
    assert all(L.product_rule == "" and L.product_rules == ()
               for L in clone.layers)
    assert all(L.ffn.kind == "dense" and L.ffn.d_ff == 3072 for L in pt.layers)
    assert _width(pt, one) == _WIDTH03
    assert _width(clone, one) == 0.0
    ops = build_rank_ops(clone, 0, one, Shard())
    assert "mlp_mul" not in _names(ops)
    assert "act" in _names(ops)
    for mid, hf, _idx in _VL424:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
        assert m.vec_kind == "ernievl_swiglu" and built.vec_kind == "ernievl_swiglu"
        assert m.vision is not None and m.vision.params == _VISION424
        assert m.vision.family == "ernievl"
        assert len(m.layers) == _DEPTH424
        assert m.mtp_layers == ()
        assert all(L.product_rules == () and L.product_rule == ""
                   and L.vec_kind == "ernievl_swiglu" for L in m.layers)
        moe = next(L for L in m.layers if L.ffn.kind == "moe")
        assert moe.ffn.n_experts_b == _EXP28 and moe.ffn.d_expert_b == _DEB424
        assert moe.ffn.n_shared == 0 and moe.ffn.d_shared == 0
        assert [ln.name for ln in moe.ffn_linears] == ["router", "router_b"]
        assert vr.expert_failure("ernievl_swiglu", "", moe.ffn) == ""
        assert vr.expert_failure("", "routed_vision_silu_product", moe.ffn) == ""
        ops = build_rank_ops(m, 3, one, Shard())
        names = _names(ops)
        assert names.index("expert.gate_up") < names.index("expert_act")
        assert names.index("expert_act") < names.index("mlp_mul")
        assert names.index("mlp_mul") < names.index("expert.down")
        mul = next(o for o in ops if o.name == "mlp_mul")
        assert mul.vec == _TOPK424 * _DE424
        assert mul.a_fmt == m.act_fmt == "bf16"
        assert _width(m, one) == _WIDTH424
        mm = Phase("prefill", 1, 16, 0, mm=4)
        wide = build_rank_ops(m, 3, mm, Shard())
        muls = [o.vec for o in wide if o.name == "mlp_mul"]
        assert muls == [12 * _TOPK424 * _DE424, 4 * _TOPK424 * _DEB424]


def test_vl28_rows_stay_unbound():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    mm = Phase("prefill", 1, 16, 0, mm=4)
    for mid, hf, _idx in _VL28:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
        _unbound(m)
        _unbound(built)
        assert m.hf_id == hf
        assert m.hidden == _H28
        assert m.vocab == _VOCAB
        assert m.tie_embeddings is True
        assert len(m.layers) == _DEPTH28 == len(built.layers)
        assert m.mtp_layers == () and built.mtp_layers == ()
        assert m.draft == ""
        assert m.act_fmt == "bf16" and m.kv_fmt == "bf16"
        assert m.quantized_release is False
        assert m.fmt("expert").fmt == "bf16" and m.fmt("mlp").fmt == "bf16"
        assert m.fmt("shared_expert").fmt == "bf16"
        assert m.fmt("router").fmt == "fp32" and m.fmt("attn").fmt == "bf16"
        assert m.vision is not None
        assert m.vision.family == "ernievl"
        assert m.vision.params == _VISION28
        assert m.vision.depth == 32
        assert m.vision.hidden == 1280
        assert rel["params_vision"] == _VISION28
        assert m.params() == 28624635776
        assert m.param_check()["rel_err"] == 0.0
        n_dense = n_moe = 0
        for i, layer in enumerate(m.layers):
            assert layer.product_rules == () and built.layers[i].product_rules == ()
            assert layer.product_rule == "" and layer.vec_kind == ""
            ops = build_rank_ops(m, i, one, Shard())
            names = _names(ops)
            assert "mlp_mul" not in names
            if layer.ffn.kind == "dense":
                n_dense += 1
                assert i == 0
                assert layer.ffn.gated and layer.ffn.d_ff == _INNER28
                assert [ln.name for ln in layer.ffn_linears] == ["gate_up", "down"]
                assert names.index("mlp.gate_up") < names.index("mlp.down")
                assert names.index("mlp.down") < names.index("act")
            else:
                n_moe += 1
                assert layer.ffn.kind == "moe" and layer.ffn.gated
                assert layer.ffn.n_experts == _EXP28 and layer.ffn.top_k == _TOPK28
                assert layer.ffn.d_expert == _DE28
                assert layer.ffn.n_experts_b == _EXP28
                assert layer.ffn.d_expert_b == _DEB28
                assert layer.ffn.n_shared == 1 and layer.ffn.d_shared == _DSH28
                assert layer.ffn.d_ff == 0 and layer.ffn.latent == 0
                assert layer.ffn.groups == () and layer.ffn.expert_role == ""
                assert [ln.name for ln in layer.ffn_linears] == [
                    "router", "router_b", "shared_gate_up", "shared_down"]
                assert vr.expert_failure("", "routed_vision_silu_product",
                                         layer.ffn) != ""
                assert vr.expert_failure("", "routed_shared_one_silu_product",
                                         layer.ffn) != ""
                assert vr.expert_failure("", "routed_plain_silu_product",
                                         layer.ffn) != ""
                assert vr.expert_failure("", "", layer.ffn, _RULES_VISION) != ""
                assert vr.expert_failure("", "", layer.ffn, _RULES_21B) != ""
                assert vr.expert_failure("", "routed_gated_silu_product",
                                         layer.ffn) == ""
                emit, err = vr.shared_site(
                    "", "", "shared_gate_up", layer.ffn,
                    ("routed_gated_silu_product", "shared_one_silu_product"))
                assert emit is True and err == ""
                assert names.index("expert.gate_up") < names.index("expert.down")
                assert names.index("expert.down") < names.index("expert_act")
                expert = next(o for o in ops if o.name == "expert.gate_up")
                down = next(o for o in ops if o.name == "expert.down")
                shared = next(o for o in ops if o.name == "moe.shared_gate_up")
                router = next(o for o in ops if o.name == "moe.router")
                assert expert.n == 2 * _DE28
                assert shared.n == 2 * _DSH28
                assert expert.w_fmt == down.w_fmt == shared.w_fmt == "bf16"
                assert expert.a_fmt == down.a_fmt == m.act_fmt
                assert router.w_fmt == "fp32" and router.a_fmt == m.act_fmt
            assert layer.core.kind == "gqa"
            assert layer.core.n_q == _HEADS28 and layer.core.n_kv == _KV28
            assert layer.core.qk_dim == _HD28
            assert [ln.name for ln in layer.attn_linears] == ["q", "k", "v", "o"]
        assert n_dense == _DENSE28 and n_moe == _MOE28
        wide = build_rank_ops(m, 1, ph, Shard())
        assert "mlp_mul" not in _names(wide)
        assert _gemms(wide) == _gemms(build_rank_ops(m, 1, ph, Shard()))
        mixed = build_rank_ops(m, 1, mm, Shard())
        mnames = _names(mixed)
        assert "mlp_mul" not in mnames
        assert "expert_b.act" in mnames
        assert mnames.index("expert_b.down") < mnames.index("expert_b.act")
        hyp = (_DENSE28 * _INNER28
               + _MOE28 * (_TOPK28 * _DE28 + _DSH28))
        assert hyp == _WIDTH28


def test_perturbed_configs_do_not_enter_phase_c():
    mid = "ernie-4.5-vl-28b-a3b-pt"
    hf = "baidu/ERNIE-4.5-VL-28B-A3B-PT"
    rel = load_release(hf)
    cfg = copy.deepcopy(rel["config"])
    published = from_release(mid, hf, rel, copy.deepcopy(cfg))
    _unbound(published)
    patched = []
    for key, val in (
            ("hidden_act", "gelu"),
            ("hidden_act", "situ"),
            ("hidden_size", cfg["hidden_size"] + 1),
            ("intermediate_size", cfg["intermediate_size"] + 1),
            ("moe_intermediate_size", [1536, 513]),
            ("moe_intermediate_size", [1537, 512]),
            ("moe_num_experts", [64, 63]),
            ("moe_k", cfg["moe_k"] + 1),
            ("moe_num_shared_experts", 0),
            ("moe_num_shared_experts", 1),
            ("moe_layer_start_index", [0, 0]),
            ("moe_layer_interval", 2),
            ("num_hidden_layers", cfg["num_hidden_layers"] - 1),
            ("torch_dtype", "float16"),
            ("moe_gate", "top2"),
    ):
        item = copy.deepcopy(cfg)
        item[key] = val
        patched.append(item)
    patched.extend((
        {**cfg, "model_type": "llama"},
        {**cfg, "architectures": ["LlamaForCausalLM"]},
        {**cfg, "dtype": "float16"},
        {**cfg, "quantization_config": {"quant_method": "fp8"}},
        {**cfg, "use_bias": True},
    ))
    for item in patched:
        try:
            built = from_release(mid, hf, rel, item)
        except (ValueError, KeyError, TypeError):
            continue
        assert built.vec_kind == ""
        assert all(L.product_rules == () and L.product_rule == ""
                   and L.vec_kind == "" for L in built.layers)
        assert all(L.product_rules == () for L in built.mtp_layers)
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    tagged = replace(published.layers[1], product_rules=_RULES_VISION)
    try:
        build_rank_ops(replace(published, layers=published.layers[:1] + (tagged,)
                               + published.layers[2:]),
                       1, Phase("prefill", 1, 1, 0), Shard())
        raise AssertionError("28b vl with a shared expert billed routed vision")
    except ValueError as exc:
        assert str(exc) == "routed silu product is not swiglu"
    tagged = replace(published.layers[1], product_rules=_RULES_21B)
    try:
        build_rank_ops(replace(published, layers=published.layers[:1] + (tagged,)
                               + published.layers[2:]),
                       1, Phase("prefill", 1, 1, 0), Shard())
        raise AssertionError("28b vl dual pool billed shared-one routing")
    except ValueError as exc:
        assert str(exc) == "routed silu product is not swiglu"
    tagged = replace(published.layers[0], product_rules=_RULES_GATED_SHARED)
    dense_ops = build_rank_ops(
        replace(published, layers=(tagged,) + published.layers[1:]),
        0, Phase("prefill", 1, 1, 0), Shard())
    assert "mlp_mul" in _names(dense_ops)
    assert published.layers[0].product_rules == ()
    for vmid, vhf, _idx in _VL28:
        vrel = load_release(vhf)
        vcfg = copy.deepcopy(vrel["config"])
        built = from_release(vmid, vhf, vrel, vcfg)
        _unbound(built)
        vcfg["hidden_act"] = "gelu"
        try:
            rebuilt = from_release(vmid, vhf, vrel, vcfg)
        except (ValueError, KeyError, TypeError):
            continue
        _unbound(rebuilt)
    clone_hf = "baidu/ERNIE-4.5-0.3B-Base-PT"
    clone_rel = load_release(clone_hf)
    clone_cfg = copy.deepcopy(clone_rel["config"])
    clone = from_release("ernie-4.5-0.3b-base-pt", clone_hf, clone_rel, clone_cfg)
    _unbound(clone)
    clone_cfg["hidden_act"] = "gelu"
    try:
        rebuilt = from_release(
            "ernie-4.5-0.3b-base-pt", clone_hf, clone_rel, clone_cfg)
    except (ValueError, KeyError, TypeError):
        rebuilt = None
    if rebuilt is not None:
        _unbound(rebuilt)


def test_excluded_ernie_neighbors_stay_off_this_table():
    ids = [e["id"] for e in entries()]
    found = []
    for e in entries():
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            hits = _walk(rel)
        if hits or "ernie" in e["id"].lower():
            found.append(e["id"])
    assert found == list(_FAMILY)
    baidu = [e["id"] for e in entries() if e["hf_id"].startswith("baidu/ERNIE-4.5")]
    assert baidu == list(_FAMILY)
    for mid, idx, model_type, arch in _NEAR:
        assert ids.index(mid) == idx
        rel = load_release(get_model(mid).hf_id)
        assert rel["config"]["model_type"] == model_type
        assert rel["config"]["architectures"] == [arch]
        other = get_model(mid)
        if mid == "hunyuan-a13b-instruct":
            assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == (
                "routed_shared_one_silu_product", "shared_one_silu_product")
            assert other.layers[0].product_rules == (
                "routed_shared_one_silu_product", "shared_one_silu_product")
        elif mid == "lfm2.5-2.6b":
            assert vr.UNBOUND_PRODUCT_RULES[mid] == "dense_silu_product"
            assert other.layers[0].product_rule == "dense_silu_product"
        else:
            assert mid not in vr.UNBOUND_PRODUCT_RULES
            assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        if mid not in ("hunyuan-a13b-instruct", "lfm2.5-2.6b"):
            assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
    for mid, _hf, _idx in _VL28:
        _unbound(get_model(mid))
    _unbound(get_model("ernie-4.5-0.3b-base-pt"))


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

