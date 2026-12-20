"""0.560: audit official Gemma-4 / Gemma-4-26B-A4B rows and bind none.

Phase C would store one product_rules tuple on every main layer.
vec_kind stays empty. product_rule stays empty. product_rules needs
at least two rule ids. Every frozen product rule bills silu(gate)*up.
Gemma-4 language hidden_activation is gelu_pytorch_tanh, so the FFN
is gated GeGLU. GeGLU is not SwiGLU.

The catalog has eleven gemma4 / Gemma-4 rows. 26B-A4B is the only
MoE: every layer runs a dense GeGLU of width 2112 beside 128 experts,
top-8, width 704. The builder stores that dense MLP as n_shared 1.
Geometry would match routed_shared_one_silu_product plus
shared_one_silu_product. The activation formula still fails.
Dense 31B / 12B / E4B / E2B / Bolt-E4B stacks have only
dense_silu_product. UNBOUND_PRODUCT_RULES stays at 40.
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
_MOE = (
    ("gemma-4-26b-a4b-it", "google/gemma-4-26B-A4B-it", 345),
    ("gemma-4-26b-a4b", "google/gemma-4-26B-A4B", 346),
)
_DENSE_31 = (
    ("gemma-4-31b-it", "google/gemma-4-31B-it", 343),
    ("gemma-4-31b", "google/gemma-4-31B", 344),
)
_DENSE_12 = (
    ("gemma-4-12b-it", "google/gemma-4-12B-it", 347),
    ("gemma-4-12b", "google/gemma-4-12B", 348),
)
_DENSE_E4 = (
    ("gemma-4-e4b-it", "google/gemma-4-E4B-it", 349, 131072),
    ("gemma-4-e4b", "google/gemma-4-E4B", 350, 131072),
    ("nemotron-3.5-bolt-e4b-bf16",
     "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16", 294, 65536),
)
_DENSE_E2 = (
    ("gemma-4-e2b-it", "google/gemma-4-E2B-it", 351),
    ("gemma-4-e2b", "google/gemma-4-E2B", 352),
)
_FAMILY = (
    "nemotron-3.5-bolt-e4b-bf16",
    "gemma-4-31b-it",
    "gemma-4-31b",
    "gemma-4-26b-a4b-it",
    "gemma-4-26b-a4b",
    "gemma-4-12b-it",
    "gemma-4-12b",
    "gemma-4-e4b-it",
    "gemma-4-e4b",
    "gemma-4-e2b-it",
    "gemma-4-e2b",
)
_NEAR = (
    ("nemotron-3.5-bolt-74b-a9b-bf16", 293, "nemotron_h_omni",
     "NemotronH_Omni_Reasoning_V3"),
    ("nemotron-3.5-lightning-30b-a3b-nvfp4", 295, "nemotron_h",
     "NemotronHForCausalLM"),
    ("qwen3-vl-2b-fp8", 342, "qwen3_vl", "Qwen3VLForConditionalGeneration"),
    ("granite-4.1-30b-fp8", 353, "granite", "GraniteForCausalLM"),
)
_RELEASE_FILES = {
    "google__gemma-4-12B-it.json",
    "google__gemma-4-12B.json",
    "google__gemma-4-26B-A4B-it.json",
    "google__gemma-4-26B-A4B.json",
    "google__gemma-4-31B-it.json",
    "google__gemma-4-31B.json",
    "google__gemma-4-E2B-it.json",
    "google__gemma-4-E2B.json",
    "google__gemma-4-E4B-it.json",
    "google__gemma-4-E4B.json",
    "nvidia__NVIDIA-Nemotron-3.5-Bolt-E4B-BF16.json",
}
_RULES_26 = (
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_PLAIN = "routed_plain_silu_product"
_H26 = 2816
_INNER26 = 2112
_DE26 = 704
_EXP26 = 128
_TOPK26 = 8
_DEPTH26 = 30
_WIDTH26 = _DEPTH26 * (_TOPK26 * _DE26 + _INNER26)
_HEADS26 = 16
_KV26 = 8
_HD26 = 256
_GHD26 = 512
_VISION26 = 572794416
_H31 = 5376
_INNER31 = 21504
_DEPTH31 = 60
_WIDTH31 = _DEPTH31 * _INNER31
_VISION31 = 575743536
_H12 = 3840
_INNER12 = 15360
_DEPTH12 = 48
_WIDTH12 = _DEPTH12 * _INNER12
_VISION12 = 52379904
_H4 = 2560
_INNER4 = 10240
_DEPTH4 = 42
_WIDTH4 = _DEPTH4 * _INNER4
_VISION4 = 478088384
_AUDIO4 = 308757248
_H2 = 1536
_INNER2 = 6144
_WIDE2 = 12288
_DEPTH2 = 35
_SHARE2 = 20
_DENSE2 = _DEPTH2 - _SHARE2
_WIDTH2 = _DENSE2 * _INNER2 + _SHARE2 * _WIDE2
_VISION2 = 475729088
_AUDIO2 = 307184384
_VOCAB = 262144
_ACT = "gelu_pytorch_tanh"


def _names(ops):
    return [o.name for o in ops]


def _gemms(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt, o.a_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _text(cfg):
    return cfg["text_config"]


def _walk(obj, path=""):
    hits = []
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        if isinstance(mt, str) and "gemma4" in mt.lower():
            hits.append((path or "<root>", "model_type", mt))
        if isinstance(arch, list) and any(
                isinstance(a, str) and "Gemma4" in a for a in arch):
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


def test_version_catalog_and_tables():
    assert __version__ == "0.570.0"
    assert _WIDTH26 == 232320
    assert _TOPK26 * _DE26 == 5632
    assert _TOPK26 * _DE26 + _INNER26 == 7744
    assert _WIDTH31 == 1290240
    assert _WIDTH12 == 737280
    assert _WIDTH4 == 430080
    assert _WIDTH2 == 337920
    assert len(_PRIOR) == 37
    assert len(_FAMILY) == 11
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid in _FAMILY:
        assert mid not in ids[:60]
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    for mid, _hf, idx, *_rest in _MOE + _DENSE_31 + _DENSE_12 + _DENSE_E2:
        assert ids.index(mid) == idx
    for mid, _hf, idx, _ctx in _DENSE_E4:
        assert ids.index(mid) == idx
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {
        "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
        "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
        }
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
    assert "gemma4" not in vr.FROZEN_PRODUCT_KINDS
    assert "gemma4_geglu" not in vr.FROZEN_PRODUCT_KINDS
    rules, binding = vr.resolve("", "", _RULES_26)
    assert binding is None
    assert tuple(r.rule_id for r in rules) == _RULES_26
    try:
        vr.resolve("", "", (_PLAIN,))
        raise AssertionError("product_rules accepted a single rule")
    except ValueError as exc:
        assert str(exc) == "product_rules needs at least two rules"
    files = {
        p.name for p in Path(RELEASES).glob("*.json")
        if "gemma4" in p.read_text(encoding="utf-8").lower()
        or "Gemma4" in p.read_text(encoding="utf-8")
        or "gemma-4" in p.name.lower()
    }
    assert files == _RELEASE_FILES


def test_census_of_every_gemma4_row():
    found = []
    nested_only = []
    for i, e in enumerate(entries()):
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            hits = _walk(rel)
        named = "gemma-4" in e["id"].lower() or "gemma4" in e["id"].lower()
        named = named or "gemma-4" in e["hf_id"].lower() or "gemma4" in e["hf_id"].lower()
        if not hits and not named:
            continue
        if not hits:
            raise AssertionError((e["id"], "named gemma4 without config hit"))
        root = [h for h in hits if h[0] in ("<root>", "config")]
        if not root:
            nested_only.append((i, e["id"], hits))
            continue
        found.append((i, e["id"], e["hf_id"], hits))
    assert nested_only == []
    assert [mid for _i, mid, *_rest in found] == list(_FAMILY)
    assert [(i, mid) for i, mid, *_rest in found] == [
        (294, "nemotron-3.5-bolt-e4b-bf16"),
        (343, "gemma-4-31b-it"),
        (344, "gemma-4-31b"),
        (345, "gemma-4-26b-a4b-it"),
        (346, "gemma-4-26b-a4b"),
        (347, "gemma-4-12b-it"),
        (348, "gemma-4-12b"),
        (349, "gemma-4-e4b-it"),
        (350, "gemma-4-e4b"),
        (351, "gemma-4-e2b-it"),
        (352, "gemma-4-e2b"),
    ]
    for mid, hf, _idx in _MOE:
        cfg = load_release(hf)["config"]
        text = _text(cfg)
        vision = cfg["vision_config"]
        assert cfg["model_type"] == "gemma4"
        assert cfg["architectures"] == ["Gemma4ForConditionalGeneration"]
        assert cfg["dtype"] == "bfloat16"
        assert cfg.get("audio_config") is None
        assert "quantization_config" not in cfg or cfg["quantization_config"] is None
        assert text["model_type"] == "gemma4_text"
        assert "hidden_act" not in text
        assert text["hidden_activation"] == _ACT
        assert text["hidden_size"] == _H26
        assert text["num_hidden_layers"] == _DEPTH26
        assert text["intermediate_size"] == _INNER26
        assert text["enable_moe_block"] is True
        assert text["num_experts"] == _EXP26
        assert text["top_k_experts"] == _TOPK26
        assert text["moe_intermediate_size"] == _DE26
        assert text["use_double_wide_mlp"] is False
        assert text["hidden_size_per_layer_input"] == 0
        assert text["num_kv_shared_layers"] == 0
        assert text["num_attention_heads"] == _HEADS26
        assert text["num_key_value_heads"] == _KV26
        assert text["head_dim"] == _HD26
        assert text["global_head_dim"] == _GHD26
        assert text["attention_k_eq_v"] is True
        assert "n_group" not in text and "topk_group" not in text
        assert "num_nextn_predict_layers" not in text
        assert vision["model_type"] == "gemma4_vision"
        assert vision["hidden_activation"] == _ACT
        assert vision["hidden_size"] == 1152
        assert vision["intermediate_size"] == 4304
        assert vision["num_hidden_layers"] == 27
    for mid, hf, _idx in _DENSE_31:
        cfg = load_release(hf)["config"]
        text = _text(cfg)
        vision = cfg["vision_config"]
        assert cfg["model_type"] == "gemma4"
        assert cfg["architectures"] == ["Gemma4ForConditionalGeneration"]
        assert cfg.get("audio_config") is None
        assert text["hidden_activation"] == _ACT
        assert "hidden_act" not in text
        assert text["hidden_size"] == _H31
        assert text["num_hidden_layers"] == _DEPTH31
        assert text["intermediate_size"] == _INNER31
        assert text["enable_moe_block"] is False
        assert text["num_experts"] is None
        assert vision["hidden_activation"] == _ACT
        assert vision["num_hidden_layers"] == 27
        assert vision["hidden_size"] == 1152
    for mid, hf, _idx in _DENSE_12:
        cfg = load_release(hf)["config"]
        text = _text(cfg)
        vision = cfg["vision_config"]
        audio = cfg["audio_config"]
        assert cfg["model_type"] == "gemma4_unified"
        assert cfg["architectures"] == ["Gemma4UnifiedForConditionalGeneration"]
        assert text["model_type"] == "gemma4_unified_text"
        assert text["hidden_activation"] == _ACT
        assert text["hidden_size"] == _H12
        assert text["num_hidden_layers"] == _DEPTH12
        assert text["intermediate_size"] == _INNER12
        assert text["enable_moe_block"] is False
        assert vision["model_type"] == "gemma4_unified_vision"
        assert audio["model_type"] == "gemma4_unified_audio"
        assert audio["hidden_size"] == 640
    for mid, hf, _idx, ctx in _DENSE_E4:
        cfg = load_release(hf)["config"]
        text = _text(cfg)
        vision = cfg["vision_config"]
        audio = cfg["audio_config"]
        assert cfg["model_type"] == "gemma4"
        assert cfg["architectures"] == ["Gemma4ForConditionalGeneration"]
        assert text["hidden_activation"] == _ACT
        assert text["hidden_size"] == _H4
        assert text["num_hidden_layers"] == _DEPTH4
        assert text["intermediate_size"] == _INNER4
        assert text["enable_moe_block"] is False
        assert text["hidden_size_per_layer_input"] == 256
        assert text["num_kv_shared_layers"] == 18
        assert text["max_position_embeddings"] == ctx
        assert vision["model_type"] == "gemma4_vision"
        assert vision["hidden_activation"] == _ACT
        assert vision["hidden_size"] == 768
        assert vision["num_hidden_layers"] == 16
        assert audio["model_type"] == "gemma4_audio"
        assert audio["hidden_act"] == "silu"
        assert audio["residual_weight"] == 0.5
        assert audio["num_hidden_layers"] == 12
    for mid, hf, _idx in _DENSE_E2:
        cfg = load_release(hf)["config"]
        text = _text(cfg)
        vision = cfg["vision_config"]
        audio = cfg["audio_config"]
        assert cfg["model_type"] == "gemma4"
        assert text["hidden_activation"] == _ACT
        assert text["hidden_size"] == _H2
        assert text["num_hidden_layers"] == _DEPTH2
        assert text["intermediate_size"] == _INNER2
        assert text["enable_moe_block"] is False
        assert text["use_double_wide_mlp"] is True
        assert text["hidden_size_per_layer_input"] == 256
        assert text["num_kv_shared_layers"] == _SHARE2
        assert vision["hidden_activation"] == _ACT
        assert audio["hidden_act"] == "silu"


def test_moe_26b_rows_stay_unbound():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    for mid, hf, _idx in _MOE:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
        _unbound(m)
        _unbound(built)
        assert m.hf_id == hf
        assert m.hidden == _H26
        assert m.vocab == _VOCAB
        assert m.tie_embeddings is True
        assert len(m.layers) == _DEPTH26 == len(built.layers)
        assert m.mtp_layers == () and built.mtp_layers == ()
        assert m.draft == ""
        assert m.act_fmt == "bf16" and m.kv_fmt == "bf16"
        assert m.quantized_release is False
        assert m.fmt("expert").fmt == "bf16" and m.fmt("mlp").fmt == "bf16"
        assert m.fmt("shared_expert").fmt == "bf16"
        assert m.fmt("router").fmt == "bf16" and m.fmt("attn").fmt == "bf16"
        assert m.vision is not None
        assert m.vision.family == "gemma4"
        assert m.vision.params == _VISION26
        assert m.vision.depth == 27
        assert m.vision.hidden == 1152
        assert m.vision.audio is None
        assert rel["params_vision"] == _VISION26
        assert rel["params_llm"] == 25233141790
        assert m.params() == 25233141790
        assert m.param_check()["rel_err"] == 0.0
        n_moe = 0
        for i, layer in enumerate(m.layers):
            assert layer.product_rules == () and built.layers[i].product_rules == ()
            assert layer.product_rule == "" and layer.vec_kind == ""
            ops = build_rank_ops(m, i, one, Shard())
            names = _names(ops)
            assert "mlp_mul" not in names
            n_moe += 1
            assert layer.ffn.kind == "moe" and layer.ffn.gated
            assert layer.ffn.n_experts == _EXP26 and layer.ffn.top_k == _TOPK26
            assert layer.ffn.d_expert == _DE26
            assert layer.ffn.n_shared == 1 and layer.ffn.d_shared == _INNER26
            assert layer.ffn.d_ff == 0 and layer.ffn.latent == 0
            assert layer.ffn.groups == () and layer.ffn.expert_role == ""
            assert [ln.name for ln in layer.ffn_linears] == [
                "router", "shared_gate_up", "shared_down"]
            assert vr.expert_failure("", _PLAIN, layer.ffn) != ""
            assert vr.expert_failure("", "routed_shared_one_silu_product",
                                     layer.ffn) == ""
            assert vr.expert_failure("", "", layer.ffn, _RULES_26) == ""
            emit, err = vr.shared_site("", "", "shared_gate_up", layer.ffn, _RULES_26)
            assert emit is True and err == ""
            assert names.index("moe.shared_gate_up") < names.index("moe.shared_down")
            assert names.index("expert.gate_up") < names.index("expert.down")
            assert names.index("expert.down") < names.index("expert_act")
            shared = next(o for o in ops if o.name == "moe.shared_gate_up")
            down = next(o for o in ops if o.name == "moe.shared_down")
            expert = next(o for o in ops if o.name == "expert.gate_up")
            expert_down = next(o for o in ops if o.name == "expert.down")
            router = next(o for o in ops if o.name == "moe.router")
            assert shared.n == 2 * _INNER26
            assert down.k == _INNER26
            assert expert.n == 2 * _DE26
            assert expert.w_fmt == expert_down.w_fmt == shared.w_fmt == "bf16"
            assert expert.a_fmt == expert_down.a_fmt == m.act_fmt
            assert shared.a_fmt == down.a_fmt == m.act_fmt
            assert router.w_fmt == "bf16" and router.a_fmt == m.act_fmt
            assert layer.core.kind == "gqa"
            assert layer.core.n_q == _HEADS26 and layer.core.n_kv in (_KV26, 2)
        assert n_moe == _DEPTH26
        wide = build_rank_ops(m, 0, ph, Shard())
        assert "mlp_mul" not in _names(wide)
        assert _gemms(wide) == _gemms(build_rank_ops(m, 0, ph, Shard()))
        hyp = sum(
            layer.ffn.top_k * layer.ffn.d_expert + layer.ffn.d_shared
            for layer in m.layers)
        assert hyp == _WIDTH26


def test_dense_gemma4_rows_stay_unbound():
    one = Phase("prefill", 1, 1, 0)
    rows = [
        ("gemma-4-31b-it", "google/gemma-4-31B-it", _H31, _DEPTH31, {_INNER31},
         _VISION31, None, "gemma4", 30697345340, 0, 0),
        ("gemma-4-31b", "google/gemma-4-31B", _H31, _DEPTH31, {_INNER31},
         _VISION31, None, "gemma4", 30697345340, 0, 0),
        ("gemma-4-12b-it", "google/gemma-4-12B-it", _H12, _DEPTH12, {_INNER12},
         _VISION12, ("g4lin", 2457600), "gemma4u", 11907350320, 0, 0),
        ("gemma-4-12b", "google/gemma-4-12B", _H12, _DEPTH12, {_INNER12},
         _VISION12, ("g4lin", 2457600), "gemma4u", 11907350320, 0, 0),
        ("gemma-4-e4b-it", "google/gemma-4-E4B-it", _H4, _DEPTH4, {_INNER4},
         _VISION4, ("g4conf", _AUDIO4), "gemma4", 7518069034, 18, 256),
        ("gemma-4-e4b", "google/gemma-4-E4B", _H4, _DEPTH4, {_INNER4},
         _VISION4, ("g4conf", _AUDIO4), "gemma4", 7518069034, 18, 256),
        ("nemotron-3.5-bolt-e4b-bf16",
         "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16", _H4, _DEPTH4, {_INNER4},
         _VISION4, ("g4conf", _AUDIO4), "gemma4", 7518069034, 18, 256),
        ("gemma-4-e2b-it", "google/gemma-4-E2B-it", _H2, _DEPTH2,
         {_INNER2, _WIDE2}, _VISION2, ("g4conf", _AUDIO2), "gemma4",
         4647449891, _SHARE2, 256),
        ("gemma-4-e2b", "google/gemma-4-E2B", _H2, _DEPTH2,
         {_INNER2, _WIDE2}, _VISION2, ("g4conf", _AUDIO2), "gemma4",
         4647449891, _SHARE2, 256),
    ]
    for mid, hf, hidden, depth, widths, vision, audio, family, params, n_share, ple in rows:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
        _unbound(m)
        _unbound(built)
        assert m.hidden == hidden
        assert m.vocab == _VOCAB
        assert len(m.layers) == depth == len(built.layers)
        assert m.mtp_layers == () and m.draft == ""
        assert m.act_fmt == "bf16" and m.quantized_release is False
        assert m.fmt("mlp").fmt == "bf16" and m.fmt("attn").fmt == "bf16"
        assert m.vision is not None
        assert m.vision.family == family
        assert m.vision.params == vision
        if audio is None:
            assert m.vision.audio is None
        else:
            assert m.vision.audio is not None
            assert m.vision.audio.kind == audio[0]
            assert m.vision.audio.params == audio[1]
        assert m.params() == params
        assert m.param_check()["rel_err"] == 0.0
        n_dense = 0
        got_widths = set()
        n_alias = 0
        for i, layer in enumerate(m.layers):
            ops = build_rank_ops(m, i, one, Shard())
            names = _names(ops)
            assert "mlp_mul" not in names
            n_dense += 1
            assert layer.ffn.kind == "dense" and layer.ffn.gated
            assert layer.ffn.n_shared == 0 and layer.ffn.d_shared == 0
            got_widths.add(layer.ffn.d_ff)
            need = ["gate_up", "down"]
            if ple:
                need += ["ple_gate", "ple_up"]
            assert [ln.name for ln in layer.ffn_linears] == need
            assert names.index("mlp.gate_up") < names.index("mlp.down")
            assert names.index("mlp.down") < names.index("act")
            gate_up = next(o for o in ops if o.name == "mlp.gate_up")
            down = next(o for o in ops if o.name == "mlp.down")
            assert gate_up.n == 2 * layer.ffn.d_ff
            assert gate_up.w_fmt == down.w_fmt == "bf16"
            assert gate_up.a_fmt == down.a_fmt == m.act_fmt
            if layer.kv_alias:
                n_alias += 1
        assert n_dense == depth
        assert got_widths == widths
        assert n_alias == n_share
        tagged = replace(m.layers[0], product_rule="dense_silu_product")
        try:
            tagged_ops = build_rank_ops(
                replace(m, layers=(tagged,) + m.layers[1:]), 0, one, Shard())
        except ValueError as exc:
            tagged_ops = None
            assert ple
            assert str(exc) == "dense silu product is not gate_up then down"
        if tagged_ops is not None:
            assert not ple
            assert "mlp_mul" in _names(tagged_ops)
        assert m.layers[0].product_rule == ""
        assert vr.dense_message("", "dense_silu_product") == (
            "dense silu product is not gate_up then down")


def test_perturbed_configs_do_not_enter_phase_c():
    mid = "gemma-4-26b-a4b-it"
    hf = "google/gemma-4-26B-A4B-it"
    rel = load_release(hf)
    cfg = copy.deepcopy(rel["config"])
    published = from_release(mid, hf, rel, copy.deepcopy(cfg))
    _unbound(published)
    text = copy.deepcopy(_text(cfg))
    patched = []
    for key, val in (
            ("hidden_activation", "silu"),
            ("hidden_activation", "gelu"),
            ("hidden_act", "silu"),
            ("hidden_size", text["hidden_size"] + 1),
            ("intermediate_size", text["intermediate_size"] + 1),
            ("moe_intermediate_size", text["moe_intermediate_size"] + 1),
            ("num_experts", text["num_experts"] + 1),
            ("top_k_experts", text["top_k_experts"] + 1),
            ("enable_moe_block", False),
            ("num_hidden_layers", text["num_hidden_layers"] - 1),
            ("dtype", "float16"),
    ):
        item = copy.deepcopy(cfg)
        item["text_config"][key] = val
        patched.append(item)
    patched.extend((
        {**cfg, "model_type": "llama"},
        {**cfg, "architectures": ["LlamaForCausalLM"]},
        {**cfg, "dtype": "float16"},
        {**cfg, "quantization_config": {"quant_method": "fp8"}},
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
    tagged = replace(published.layers[0], product_rules=_RULES_26)
    ops = build_rank_ops(
        replace(published, layers=(tagged,) + published.layers[1:]),
        0, Phase("prefill", 1, 1, 0), Shard())
    muls = [o.vec for o in ops if o.name == "mlp_mul"]
    assert muls == [_INNER26, _TOPK26 * _DE26]
    assert published.layers[0].product_rules == ()
    tagged = replace(published.layers[0], product_rules=(
        "dense_silu_product", "routed_plain_silu_product"))
    try:
        build_rank_ops(replace(published, layers=(tagged,) + published.layers[1:]),
                       0, Phase("prefill", 1, 1, 0), Shard())
        raise AssertionError("26b with a shared dense mlp billed plain routing")
    except ValueError as exc:
        assert str(exc) == "routed silu product is not swiglu"
    for vmid, vhf, _idx in _MOE:
        vrel = load_release(vhf)
        vcfg = copy.deepcopy(vrel["config"])
        built = from_release(vmid, vhf, vrel, vcfg)
        _unbound(built)
        vcfg["text_config"]["hidden_activation"] = "silu"
        try:
            rebuilt = from_release(vmid, vhf, vrel, vcfg)
        except (ValueError, KeyError, TypeError):
            continue
        _unbound(rebuilt)
    dense_hf = "google/gemma-4-31B-it"
    dense_rel = load_release(dense_hf)
    dense_cfg = copy.deepcopy(dense_rel["config"])
    dense = from_release("gemma-4-31b-it", dense_hf, dense_rel, dense_cfg)
    _unbound(dense)
    dense_cfg["text_config"]["hidden_activation"] = "silu"
    try:
        rebuilt = from_release("gemma-4-31b-it", dense_hf, dense_rel, dense_cfg)
    except (ValueError, KeyError, TypeError):
        rebuilt = None
    if rebuilt is not None:
        _unbound(rebuilt)


def test_excluded_gemma4_neighbors_stay_off_this_table():
    ids = [e["id"] for e in entries()]
    found = []
    for e in entries():
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            hits = _walk(rel)
        named = "gemma-4" in e["id"].lower() or "gemma4" in e["id"].lower()
        if hits or named:
            found.append(e["id"])
    assert found == list(_FAMILY)
    google = [e["id"] for e in entries() if e["hf_id"].startswith("google/gemma-4")]
    assert google == [mid for mid in _FAMILY if mid.startswith("gemma-4")]
    for mid, idx, model_type, arch in _NEAR:
        assert ids.index(mid) == idx
        rel = load_release(get_model(mid).hf_id)
        assert rel["config"]["model_type"] == model_type
        assert rel["config"]["architectures"] == [arch]
        other = get_model(mid)
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        if mid == "qwen3-vl-2b-fp8":
            assert mid not in vr.UNBOUND_PRODUCT_RULES
        if mid.startswith("nemotron"):
            _unbound(other)
    bolt = get_model("nemotron-3.5-bolt-e4b-bf16")
    _unbound(bolt)
    assert bolt.vision is not None
    for mid in _FAMILY:
        _unbound(get_model(mid))


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

