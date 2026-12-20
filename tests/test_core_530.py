"""0.530: official InclusionAI bailing_hybrid rows bill dense, gated, and shared silu products.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty and product_rule stays empty. ir.py bills
dense_silu_product on dense layers and routed_gated_silu_product plus
shared_one_silu_product on MoE layers. The router is group-limited
(n_group 8, topk_group 4), so the routed rule is not
routed_shared_one_silu_product. The shared expert has no
shared_expert_gate. Flash and 3.1-flash MTP stay untagged. Tiny ships
no MTP. No new vec_kind and no new RULES id. UNBOUND_PRODUCT_RULES
stays at 40. UNBOUND_MULTI_PRODUCT_RULES grows from 17 to 20.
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
    _bill_bailing_hybrid_product, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_ROWS = (
    ("ling-3.0-tiny", "inclusionAI/Ling-3.0-tiny", 314, False,
     24, 4608, 512, 128, 23, 110592, 0, 1536, 16, 4, 1, 131072, 256),
    ("ling-3.0-flash", "inclusionAI/Ling-3.0-flash", 315, False,
     42, 6144, 768, 512, 40, 288768, 1, 2560, 32, 6, 2, 262144, None),
    ("ling-3.1-flash", "inclusionAI/Ling-3.1-flash", 96, True,
     72, 10240, 1280, 512, 68, 824320, 1, 4096, 64, 8, 4, 262144, 1536),
)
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
}
_TAG = "bailing hybrid"
_FP8_Q = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "modules_to_not_convert": [
        "lm_head", "model.word_embeddings", "b_proj", "mlp.gate",
        "model.layers.7.attention.g_proj", "model.layers.15.attention.g_proj",
        "model.layers.23.attention.g_proj", "model.layers.31.attention.g_proj",
        "model.layers.39.attention.g_proj", "model.layers.47.attention.g_proj",
        "model.layers.55.attention.g_proj", "model.layers.63.attention.g_proj",
        "model.layers.71.attention.g_proj", "model.layers.72.eh_proj",
    ],
    "quant_method": "fp8",
    "weight_block_size": [128, 128],
}
_EXCLUDED = (
    ("ling-3.2-air", "bailing_moe_v3_vl", "bailing_hybrid"),
    ("ling-3.2-flash", "bailing_moe_v3_vl", "bailing_hybrid"),
    ("ling-3.0-flash-vl", "bailing_moe_v3_vl", None),
    ("ming-3.0-asr-tiny", "ming_v3_asr", None),
    ("ming-3.0-tts-tiny", "lingv3_tts", None),
    ("ming-3.0-tts-0.5b", "dense", None),
    ("ming-omni-tts-0.5b", "dense", None),
)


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


def _role_params(rel, role, fmt):
    bucket = rel["roles"][role].get(fmt)
    return 0 if bucket is None else bucket["params"]


def test_version_catalog_and_tables():
    assert __version__ == "0.577.0"
    assert 1 * 4608 + 23 * (8 + 1) * 512 == 110592
    assert 2 * 6144 + 40 * (8 + 1) * 768 == 288768
    assert 4 * 10240 + 68 * (8 + 1) * 1280 == 824320
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx, *_rest in _ROWS:
        assert ids.index(mid) == idx
        assert mid not in ids[:60]
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {mid for mid, *_rest in _ROWS} | {
        "ernie-4.5-21b-a3b-pt", "ernie-4.5-21b-a3b-base-pt", "ernie-4.5-21b-a3b-thinking",
        "longcat-flash-chat", "longcat-flash-thinking",
        "longcat-flash-thinking-2601", "longcat-flash-prover",
        "longcat-flash-thinking-2601-fp8",
        "beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8",
        "step-3.5-flash", "ling-flash-2.0", "mimo-v2-flash", "flint",
        "longcat-flash-omni", "longcat-flash-lite", "longcat-flash-lite-fp8",
    "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
    "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
        }
    for mid, *_rest in _ROWS:
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["hy3"] == (
        "dense_silu_product", "routed_shared_one_silu_product", "shared_one_silu_product")
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["hunyuan-a13b-instruct"] == (
        "routed_shared_one_silu_product", "shared_one_silu_product")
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
    assert "bailing_hybrid" not in vr.FROZEN_PRODUCT_KINDS


def test_official_bailing_hybrid_bills_dense_routed_and_shared():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    for (mid, hf, _idx, fp8, depth, inner, de, n_exp, n_moe, width, n_mtp, h, heads,
         group, dense_n, ctx, q_lora) in _ROWS:
        m = get_model(mid)
        rel = load_release(hf)
        cfg = rel["config"]
        built = from_release(mid, hf, rel, _tc(cfg))
        assert cfg["model_type"] == "bailing_hybrid"
        assert cfg["architectures"] == ["BailingMoeV3ForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["torch_dtype"] == "bfloat16"
        assert "dtype" not in cfg
        assert cfg["moe_intermediate_size"] == de
        assert cfg["moe_shared_expert_intermediate_size"] == de
        assert cfg["num_experts"] == n_exp
        assert cfg["num_experts_per_tok"] == 8
        assert cfg["num_shared_experts"] == 1
        assert cfg["n_group"] == 8 and cfg["topk_group"] == 4
        assert cfg["intermediate_size"] == inner
        assert cfg["first_k_dense_replace"] == dense_n
        assert cfg["layer_group_size"] == group
        assert cfg["num_nextn_predict_layers"] == n_mtp
        assert cfg["q_lora_rank"] == q_lora
        assert "shared_expert_intermediate_size" not in cfg
        assert "shared_expert_gate" not in json.dumps(rel["roles"])
        weight = "fp8" if fp8 else "bf16"
        assert _role_params(rel, "expert", weight) == 3 * n_exp * de * h * n_moe
        assert _role_params(rel, "shared_expert", weight) == 3 * de * h * n_moe
        assert _role_params(rel, "mlp", weight) == 3 * inner * h * dense_n
        assert _role_params(rel, "mlp", "fp32") == n_exp * n_moe
        assert _role_params(rel, "router", "bf16") == h * n_exp * n_moe
        assert m.vec_kind == "" and built.vec_kind == ""
        assert any(n.startswith("0.530") for n in m.notes)
        assert len(m.layers) == depth == len(built.layers)
        assert len(m.mtp_layers) == n_mtp == len(built.mtp_layers)
        assert m.hidden == h and m.max_ctx == ctx and m.vision is None
        total = dense_w = routed_w = shared_w = 0
        n_dense = n_routed = n_mla = n_kda = 0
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
            act = "fp8" if fp8 else "bf16"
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
                assert L.ffn.groups == ()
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
                assert L.ffn_linears[1].n == 2 * de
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
        assert m.act_fmt == ("fp8" if fp8 else "bf16")
        assert m.layers[0].core.n_state_heads == heads
        if fp8:
            assert m.quantized_release and m.kv_fmt == "bf16"
            assert cfg["quantization_config"] == _FP8_Q
            assert m.fmt("expert").fmt == "fp8" and m.fmt("mlp").fmt == "fp8"
            assert m.fmt("shared_expert").fmt == "fp8" and m.fmt("attn").fmt == "fp8"
            assert m.fmt("mtp").fmt == "fp8" and m.fmt("router").fmt == "bf16"
            assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
            assert type(cfg["kda_lower_bound"]) is float and cfg["kda_lower_bound"] == -5.0
        else:
            assert not m.quantized_release and m.kv_fmt == "bf16"
            assert "quantization_config" not in cfg
            assert {m.fmt(r).fmt for r in ("mlp", "expert", "shared_expert", "attn", "router", "embed")} == {"bf16"}
            if mid == "ling-3.0-tiny":
                assert type(cfg["kda_lower_bound"]) is int and cfg["kda_lower_bound"] == -5
                assert cfg["expert_swiglu_limit_list"] is None
                assert "mtp" not in dict(m.formats)
            else:
                assert type(cfg["kda_lower_bound"]) is float and cfg["kda_lower_bound"] == -5.0
                assert m.fmt("mtp").fmt == "bf16"
        if n_mtp:
            assert len(m.mtp_layers) == 1
            assert m.mtp_layers[0].product_rule == "" and m.mtp_layers[0].product_rules == ()
            assert built.mtp_layers[0].product_rules == ()
            assert m.mtp_layers[0].ffn.kind == "moe" and m.mtp_layers[0].ffn.groups == (8, 4)
            assert m.mtp_layers[0].core.kind == "mla"
            side = build_rank_ops(m, 0, ph, Shard(), layer=m.mtp_layers[0])
            assert "mlp_mul" not in _names(side)
            assert _names(side).index("expert.down") < _names(side).index("expert_act")
        else:
            assert m.mtp_layers == () and built.mtp_layers == ()
        wide = build_rank_ops(m, dense_n, ph, Shard())
        bare = build_rank_ops(_bare(m), dense_n, ph, Shard())
        assert _gemms(wide) == _gemms(bare)
        shared_mul, routed_mul = [o for o in wide if o.name == "mlp_mul"]
        assert shared_mul.vec == 16 * de and routed_mul.vec == 16 * 8 * de


def test_perturbed_configs_are_refused():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, fp8, *_rest in _ROWS:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        tiny = mid == "ling-3.0-tiny"
        _reject(mid, hf, rel, {**cfg, "model_type": "llama"}, f"{_TAG} model_type is not bailing_hybrid")
        _reject(mid, hf, rel, {**cfg, "architectures": ["LlamaForCausalLM"]},
                f"{_TAG} architecture is not BailingMoeV3ForCausalLM")
        _reject(mid, hf, rel, {**cfg, "hidden_act": "gelu"}, f"{_TAG} hidden_act is not silu")
        _reject(mid, hf, rel, {**cfg, "swiglu_limit": 7.0}, f"{_TAG} swiglu_limit is set")
        _reject(mid, hf, rel, {**cfg, "num_experts": cfg["num_experts"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_experts_per_tok": 4},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "hidden_size": cfg["hidden_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_hidden_layers": cfg["num_hidden_layers"] - 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_shared_experts": 2},
                f"{_TAG} shared expert is not the published row")
        _reject(mid, hf, rel, {**cfg, "shared_expert_intermediate_size": cfg["moe_intermediate_size"]},
                f"{_TAG} shared expert is not the published row")
        _reject(mid, hf, rel, {**cfg, "first_k_dense_replace": 0},
                f"{_TAG} dense layer is not the published row")
        _reject(mid, hf, rel, {**cfg, "mlp_only_layers": [0]},
                f"{_TAG} dense layer is not the published row")
        _reject(mid, hf, rel, {**cfg, "n_group": 1}, f"{_TAG} router is not the published row")
        _reject(mid, hf, rel, {**cfg, "routed_scaling_factor": 1.0},
                f"{_TAG} router is not the published row")
        _reject(mid, hf, rel, {**cfg, "linear_silu": False},
                f"{_TAG} attention is not the published row")
        _reject(mid, hf, rel, {**cfg, "no_kda_lora": False},
                f"{_TAG} attention is not the published row")
        _reject(mid, hf, rel, {**cfg, "layer_group_size": cfg["layer_group_size"] + 1},
                f"{_TAG} attention is not the published row")
        _reject(mid, hf, rel, {**cfg, "marker": 1}, f"{_TAG} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "torch_dtype": "float16"}, f"{_TAG} dtype is not bfloat16")
        _reject(mid, hf, rel, {**cfg, "dtype": "bfloat16"}, f"{_TAG} dtype is not bfloat16")
        bad = copy.deepcopy(cfg)
        if bad["expert_swiglu_limit_list"] is None:
            bad["expert_swiglu_limit_list"] = [0] * bad["num_hidden_layers"]
        else:
            bad["expert_swiglu_limit_list"] = list(bad["expert_swiglu_limit_list"])
            bad["expert_swiglu_limit_list"][-1] = 99
        _reject(mid, hf, rel, bad, f"{_TAG} swiglu limit is not the published row")
        if tiny:
            _reject(mid, hf, rel, {**cfg, "kda_lower_bound": -5.0},
                    f"{_TAG} attention is not the published row")
            _reject(mid, hf, rel, {**cfg, "num_nextn_predict_layers": 1}, f"{_TAG} mtp is set")
        else:
            _reject(mid, hf, rel, {**cfg, "kda_lower_bound": -5},
                    f"{_TAG} attention is not the published row")
            _reject(mid, hf, rel, {**cfg, "num_nextn_predict_layers": 0},
                    f"{_TAG} mtp is not one layer")
            _reject(mid, hf, rel, {**cfg, "num_nextn_predict_layers": 2},
                    f"{_TAG} mtp is not one layer")
        if fp8:
            _reject(mid, hf, rel, {k: v for k, v in cfg.items() if k != "quantization_config"},
                    f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["activation_scheme"] = "static"
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["quant_method"] = "compressed-tensors"
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["fmt"] = "e5m2"
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["modules_to_not_convert"] = ["lm_head"]
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
        else:
            _reject(mid, hf, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
                    f"{_TAG} quantization_config is set")
        m = get_model(mid)
        if fp8:
            try:
                _bill_bailing_hybrid_product(replace(m, act_fmt="bf16"), cfg)
                raise AssertionError("bf16 act on fp8 accepted")
            except ValueError as exc:
                assert str(exc) == f"{_TAG} quantization_config is not fp8"
        else:
            try:
                _bill_bailing_hybrid_product(replace(m, act_fmt="fp8"), cfg)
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


def test_non_hybrid_ling_rows_stay_untagged():
    bound = {mid for mid, *_rest in _ROWS}
    top = []
    nested = []
    missing = []
    for e in entries():
        rel = load_release(e["hf_id"])
        if rel is None:
            missing.append(e["id"])
            continue
        cfg = rel["config"]
        text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
        llm = cfg.get("llm_config") if isinstance(cfg.get("llm_config"), dict) else {}
        if cfg.get("model_type") == "bailing_hybrid":
            top.append(e["id"])
        if text.get("model_type") == "bailing_hybrid":
            nested.append(e["id"])
        if llm.get("model_type") == "bailing_hybrid":
            raise AssertionError(e["id"])
    assert missing == ["rwkv8-pile", "rwkv8-pile-hybrid"]
    assert set(top) == bound | {"ling-3.0-tiny-ubtree"}
    assert set(nested) == {"ling-3.2-air", "ling-3.2-flash"}
    ub = get_model("ling-3.0-tiny-ubtree")
    assert ub.draft == "dspark"
    assert "ling-3.0-tiny-ubtree" not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert "ling-3.0-tiny-ubtree" not in vr.UNBOUND_PRODUCT_RULES
    assert all(L.product_rules == () and L.product_rule == "" and L.vec_kind == "" for L in ub.layers)
    bound_wrap = {
        "ling-3.2-air", "ling-3.2-flash", "ling-3.0-flash-vl",
        "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
    }
    for mid, top_mt, text_mt in _EXCLUDED:
        rel = load_release(next(e["hf_id"] for e in entries() if e["id"] == mid))
        cfg = rel["config"]
        assert cfg.get("model_type") == top_mt
        text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
        assert text.get("model_type") == text_mt
        m = get_model(mid)
        if mid in bound_wrap:
            assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES
            assert mid not in vr.UNBOUND_PRODUCT_RULES
            assert all(L.product_rules == _RULES and L.product_rule == "" for L in m.layers)
            assert all(L.product_rules == () and L.product_rule == "" for L in m.mtp_layers)
            assert m.vec_kind == ""
            assert all(L.vec_kind == "" for L in m.layers)
            continue
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert all(L.product_rules == () and L.product_rule == "" for L in m.layers)
        assert all(L.product_rules == () and L.product_rule == "" for L in m.mtp_layers)
        if mid in ("ming-3.0-tts-0.5b", "ming-omni-tts-0.5b"):
            assert m.vec_kind == "qwen2_text"
            assert all(L.vec_kind == "qwen2_text" for L in m.layers)
        else:
            assert m.vec_kind == ""
            assert all(L.vec_kind == "" for L in m.layers)


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
