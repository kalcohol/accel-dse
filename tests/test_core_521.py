"""0.521: GLM-4.7-Flash bills dense and MoE silu products together.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty and product_rule stays empty. ir.py bills dense_silu_product
on the one dense layer and routed_shared_one_silu_product plus
shared_one_silu_product on the 46 MoE layers. The shared expert has no
shared_expert_gate. MTP stays untagged. No new vec_kind and no new RULES
id. UNBOUND_PRODUCT_RULES stays at 40. UNBOUND_MULTI_PRODUCT_RULES grows
from 5 to 6. glm-4.5 / glm-4.6 stay inside the front 60 and stay unbound.
GLM5_IDS stays on glm5_swiglu.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import _tc, from_release, load_release
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "glm-4.7-flash"
_HF = "zai-org/GLM-4.7-Flash"
_RULES = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_QWEN4 = ("routed_gated_silu_product", "shared_positive_silu_product")
_CODER = ("routed_gated_silu_product", "shared_positive_silu_product")
_INNER = 10240
_DE = 1536
_TOPK = 4
_DENSE_N = 1
_MOE_N = 46
_DEPTH = 47
WIDTH = _DENSE_N * _INNER + _MOE_N * (_TOPK + 1) * _DE
_T = 16
_DENSE_TEXT = ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
_MOE_TEXT = (
    "moe.router", "moe.shared_gate_up", "mlp_mul", "moe.shared_down",
    "expert.gate_up", "expert_act", "mlp_mul", "expert.down",
)
_GLM5 = frozenset({
    "glm-5", "glm-5.2", "glm-5.3", "atria-dawn", "atria-dawn-fp8",
    "glm-5.1", "glm-5.1-fp8",
})
_PRIOR = {
    "qwen4-35b-a3b", "qwen4-35b-a3b-fp8", "glm-4.7", "glm-4.7-fp8",
    "qwen3-coder-next-fp8",
}


def _names(ops):
    return [o.name for o in ops]


def _text(ops):
    keep = {"act", "mlp_mul", "expert_act"}
    return [n for n in _names(ops) if n in keep or n.startswith(("mlp.", "moe.", "expert"))]


def _gemms(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt, o.a_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _bare(m):
    return replace(m, layers=tuple(replace(L, product_rules=()) for L in m.layers))


def _reject(rel, patched, message):
    try:
        from_release(_MID, _HF, rel, patched)
        raise AssertionError(message)
    except ValueError as exc:
        assert str(exc) == message, str(exc)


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


def test_version_catalog_and_tables():
    assert __version__ == "0.582.0"
    assert WIDTH == 363_520
    assert WIDTH == 10_240 + 353_280
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 330
    assert _MID not in ids[:60]
    assert ids.index("glm-4.5") == 16 and ids.index("glm-4.5") < 60
    assert ids.index("glm-4.6") == 18 and ids.index("glm-4.6") < 60
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {
        _MID, "hunyuan-a13b-instruct",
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
    assert vr.UNBOUND_MULTI_PRODUCT_RULES[_MID] == _RULES
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["glm-4.7"] == _RULES
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["glm-4.7-fp8"] == _RULES
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["qwen4-35b-a3b"] == _QWEN4
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["qwen3-coder-next-fp8"] == _CODER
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
    assert "glm4_moe_lite" not in vr.FROZEN_PRODUCT_KINDS
    assert "glm4_swiglu" not in vr.FROZEN_PRODUCT_KINDS
    assert "glm5_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert vr.GLM5_IDS == _GLM5
    assert len(vr.GLM5_IDS) == 7
    assert _MID not in vr.GLM5_IDS
    assert "glm-4.5" not in vr.GLM5_IDS and "glm-4.6" not in vr.GLM5_IDS
    assert "glm-4.7" not in vr.GLM5_IDS and "glm-4.7-fp8" not in vr.GLM5_IDS


def test_flash_bills_dense_routed_and_shared_products():
    ph = Phase("prefill", 1, _T, 0)
    one = Phase("prefill", 1, 1, 0)
    m = get_model(_MID)
    rel = load_release(_HF)
    built = from_release(_MID, _HF, rel, _tc(rel["config"]))
    assert built.layers[0].product_rules == _RULES
    assert built.layers[1].product_rules == _RULES
    assert built.layers[46].product_rules == _RULES
    assert built.mtp_layers[0].product_rules == ()
    assert m.hf_id == _HF and m.vec_kind == "" and m.hidden == 2048
    assert len(m.layers) == _DEPTH and m.n_layers == _DEPTH
    assert len(m.mtp_layers) == 1
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and not m.quantized_release
    assert all(L.product_rule == "" and L.vec_kind == "" for L in m.layers)
    assert all(L.product_rules == _RULES for L in m.layers)
    assert sum(L.ffn.kind == "dense" for L in m.layers) == _DENSE_N
    assert sum(L.ffn.kind == "moe" for L in m.layers) == _MOE_N
    assert m.mtp_layers[0].product_rule == "" and m.mtp_layers[0].product_rules == ()
    assert m.mtp_layers[0].vec_kind == ""
    dense_w = routed_w = shared_w = 0.0
    for li, L in enumerate(m.layers):
        ops = build_rank_ops(m, li, one, Shard())
        muls = [o for o in ops if o.name == "mlp_mul"]
        f = L.ffn
        if li < _DENSE_N:
            assert f.kind == "dense" and f.gated and f.d_ff == _INNER
            assert [ln.name for ln in L.ffn_linears] == ["gate_up", "down"]
            assert len(muls) == 1
            assert muls[0].vec == float(_INNER) and muls[0].a_fmt == "bf16"
            assert muls[0].sfu == 0.0 and muls[0].flops == 0
            dense_w += muls[0].vec
        else:
            assert (f.kind == "moe" and f.gated and f.top_k == _TOPK
                    and f.d_expert == _DE and f.n_shared == 1 and f.d_shared == _DE
                    and f.n_experts == 64 and not f.d_ff)
            assert [ln.name for ln in L.ffn_linears] == [
                "router", "shared_gate_up", "shared_down"]
            assert L.ffn_linears[1].n == 2 * _DE
            assert len(muls) == 2
            shared, routed = muls
            assert shared.vec == float(_DE) and routed.vec == float(_TOPK * _DE)
            assert shared.a_fmt == routed.a_fmt == "bf16"
            assert shared.sfu == routed.sfu == 0.0
            assert shared.flops == routed.flops == 0
            shared_w += shared.vec
            routed_w += routed.vec
    assert dense_w == float(_DENSE_N * _INNER)
    assert routed_w == float(_MOE_N * _TOPK * _DE)
    assert shared_w == float(_MOE_N * _DE)
    assert dense_w + routed_w + shared_w == float(WIDTH)
    for li in (0, 1, 46):
        ops = build_rank_ops(m, li, ph, Shard())
        bare = build_rank_ops(_bare(m), li, ph, Shard())
        assert _gemms(ops) == _gemms(bare)
        if li < _DENSE_N:
            assert _text(ops) == list(_DENSE_TEXT)
            assert "mlp_mul" not in _text(bare)
            assert _text(bare) == ["mlp.gate_up", "mlp.down", "act"]
            mul = next(o for o in ops if o.name == "mlp_mul")
            assert mul.vec == float(_T * _INNER) and mul.a_fmt == "bf16"
            by = {o.name: o for o in ops}
            assert by["mlp.gate_up"].a_fmt == "bf16" and by["mlp.gate_up"].w_fmt == "bf16"
            assert by["mlp.down"].a_fmt == "bf16" and by["mlp.down"].w_fmt == "bf16"
        else:
            assert _text(ops) == list(_MOE_TEXT)
            assert "mlp_mul" not in _text(bare)
            assert "shared_expert_gate" not in _names(ops)
            assert _names(bare).index("expert.down") < _names(bare).index("expert_act")
            shared, routed = [o for o in ops if o.name == "mlp_mul"]
            assert shared.vec == float(_T * _DE) and routed.vec == float(_T * _TOPK * _DE)
            act_op = next(o for o in ops if o.name == "expert_act")
            assert act_op.a_fmt == "bf16"
            assert act_op.vec == _T * _TOPK * _DE * 4
            by = {o.name: o for o in ops}
            assert by["expert.gate_up"].a_fmt == "bf16" and by["expert.gate_up"].w_fmt == "bf16"
            assert by["moe.shared_gate_up"].a_fmt == "bf16" and by["moe.shared_gate_up"].w_fmt == "bf16"
            assert by["moe.shared_down"].a_fmt == "bf16"
            assert by["moe.router"].w_fmt == "bf16" and by["moe.router"].a_fmt == "bf16"
            assert by["expert.down"].a_fmt == "bf16"
    side = build_rank_ops(m, 0, ph, Shard(), layer=m.mtp_layers[0])
    assert "mlp_mul" not in _names(side)
    assert _names(side).index("expert.down") < _names(side).index("expert_act")
    ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
    layers = list(m.layers)
    layers[0] = ungated
    try:
        build_rank_ops(replace(m, layers=tuple(layers)), 0, ph, Shard())
        raise AssertionError("ungated dense accepted")
    except ValueError as exc:
        assert str(exc) == "dense silu product is not gate_up then down", str(exc)
    ungated_moe = replace(m.layers[1], ffn=replace(m.layers[1].ffn, gated=False))
    layers = list(m.layers)
    layers[1] = ungated_moe
    try:
        build_rank_ops(replace(m, layers=tuple(layers)), 1, ph, Shard())
        raise AssertionError("ungated moe accepted")
    except ValueError as exc:
        assert str(exc) == "shared silu product is not swiglu", str(exc)


def test_perturbed_configs_are_refused():
    rel = load_release(_HF)
    cfg = _tc(rel["config"])
    built = from_release(_MID, _HF, rel, cfg)
    assert built.layers[0].product_rules == _RULES
    assert built.layers[1].product_rules == _RULES
    assert built.mtp_layers[0].product_rules == ()
    cases = (
        ({**cfg, "model_type": "llama"}, "glm 4.7 flash model_type is not glm4_moe_lite"),
        ({**cfg, "model_type": "glm4_moe"}, "glm 4.7 flash model_type is not glm4_moe_lite"),
        ({**cfg, "model_type": "glm_moe_dsa"}, "glm 4.7 flash model_type is not glm4_moe_lite"),
        ({**cfg, "architectures": ["LlamaForCausalLM"]},
         "glm 4.7 flash architecture is not Glm4MoeLiteForCausalLM"),
        ({**cfg, "architectures": ["Glm4MoeForCausalLM"]},
         "glm 4.7 flash architecture is not Glm4MoeLiteForCausalLM"),
        ({**cfg, "hidden_act": "gelu"}, "glm 4.7 flash hidden_act is not silu"),
        ({**cfg, "dtype": "float16"}, "glm 4.7 flash dtype is not bfloat16"),
        ({**cfg, "dtype": "float32"}, "glm 4.7 flash dtype is not bfloat16"),
        ({**cfg, "torch_dtype": "bfloat16"}, "glm 4.7 flash dtype is not bfloat16"),
        ({**cfg, "torch_dtype": "float16"}, "glm 4.7 flash dtype is not bfloat16"),
        ({k: v for k, v in cfg.items() if k != "dtype"}, "glm 4.7 flash dtype is not bfloat16"),
        ({**cfg, "first_k_dense_replace": 0}, "glm 4.7 flash first_k_dense_replace is not 1"),
        ({**cfg, "first_k_dense_replace": 3}, "glm 4.7 flash first_k_dense_replace is not 1"),
        ({k: v for k, v in cfg.items() if k != "first_k_dense_replace"},
         "glm 4.7 flash first_k_dense_replace is not 1"),
        ({**cfg, "num_nextn_predict_layers": 0},
         "glm 4.7 flash num_nextn_predict_layers is not 1"),
        ({**cfg, "num_nextn_predict_layers": 2},
         "glm 4.7 flash num_nextn_predict_layers is not 1"),
        ({**cfg, "num_experts_per_tok": 8},
         "glm 4.7 flash moe geometry is not the published row"),
        ({**cfg, "num_hidden_layers": 48},
         "glm 4.7 flash moe geometry is not the published row"),
        ({**cfg, "hidden_size": 4096},
         "glm 4.7 flash moe geometry is not the published row"),
        ({**cfg, "intermediate_size": 4096},
         "glm 4.7 flash moe geometry is not the published row"),
        ({**cfg, "moe_intermediate_size": 1024},
         "glm 4.7 flash moe geometry is not the published row"),
        ({**cfg, "n_routed_experts": 128},
         "glm 4.7 flash moe geometry is not the published row"),
        ({**cfg, "n_shared_experts": 0},
         "glm 4.7 flash moe geometry is not the published row"),
        ({**cfg, "n_shared_experts": 2},
         "glm 4.7 flash moe geometry is not the published row"),
        ({**cfg, "n_group": 8, "topk_group": 4},
         "glm 4.7 flash moe geometry is not the published row"),
        ({**cfg, "num_attention_heads": 32},
         "glm 4.7 flash attention is not the published row"),
        ({**cfg, "kv_lora_rank": 256},
         "glm 4.7 flash attention is not the published row"),
        ({**cfg, "q_lora_rank": 512},
         "glm 4.7 flash attention is not the published row"),
        ({**cfg, "qk_nope_head_dim": 128},
         "glm 4.7 flash attention is not the published row"),
        ({**cfg, "v_head_dim": 128},
         "glm 4.7 flash attention is not the published row"),
        ({**cfg, "swiglu_limit": 7.0}, "glm 4.7 flash swiglu_limit is set"),
        ({**cfg, "clamp_limit": 1.0}, "glm 4.7 flash swiglu_limit is set"),
        ({**cfg, "mlp_only_layers": [0]}, "glm 4.7 flash mlp_only_layers is not empty"),
        ({**cfg, "mlp_only_layers": [1]}, "glm 4.7 flash mlp_only_layers is not empty"),
        ({**cfg, "quantization_config": {"quant_method": "fp8"}},
         "glm 4.7 flash quantization_config is set"),
        ({**cfg, "scoring_func": "softmax"},
         "glm 4.7 flash router is not the published row"),
        ({**cfg, "moe_router_dtype": "float32"},
         "glm 4.7 flash router is not the published row"),
        ({**cfg, "topk_method": "greedy"},
         "glm 4.7 flash router is not the published row"),
        ({**cfg, "norm_topk_prob": False},
         "glm 4.7 flash router is not the published row"),
        ({**cfg, "routed_scaling_factor": 2.5},
         "glm 4.7 flash router is not the published row"),
    )
    for patched, message in cases:
        _reject(rel, patched, message)


def test_glm45_glm46_and_glm5_stay_unchanged():
    ph = Phase("prefill", 1, _T, 0)
    for mid, idx in (("glm-4.5", 16), ("glm-4.6", 18)):
        m = get_model(mid)
        assert [e["id"] for e in entries()].index(mid) == idx
        assert idx < 60
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert mid not in vr.GLM5_IDS
        assert m.vec_kind == ""
        assert all(L.product_rule == "" and L.product_rules == () and L.vec_kind == ""
                   for L in m.layers)
        assert all(L.product_rule == "" and L.product_rules == () and L.vec_kind == ""
                   for L in m.mtp_layers)
        for li in (0, next(i for i, L in enumerate(m.layers) if L.ffn.kind == "moe")):
            assert "mlp_mul" not in _names(build_rank_ops(m, li, ph, Shard()))
    assert vr.GLM5_IDS == _GLM5
    assert vr.GLM5_BF16_IDS == frozenset({"glm-5", "glm-5.2", "atria-dawn", "glm-5.1"})
    assert vr.GLM5_FP8_IDS == frozenset({"glm-5.3", "atria-dawn-fp8", "glm-5.1-fp8"})
    for mid in sorted(vr.GLM5_IDS):
        m = get_model(mid)
        assert m.vec_kind == "glm5_swiglu"
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert all(L.vec_kind == "glm5_swiglu" and L.product_rule == "" and L.product_rules == ()
                   for L in m.layers)
        assert m.mtp_layers[0].vec_kind == "" and m.mtp_layers[0].product_rules == ()
    assert get_model("glm-4.7").layers[0].product_rules == _RULES
    assert get_model("glm-4.7-fp8").layers[0].product_rules == _RULES
    assert get_model("qwen4-35b-a3b").layers[0].product_rules == _QWEN4


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
