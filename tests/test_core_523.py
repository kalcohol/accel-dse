"""0.523: Hunyuan-A13B-Instruct bills routed and shared silu products.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty and product_rule stays empty. ir.py bills
routed_shared_one_silu_product and shared_one_silu_product on all 32
MoE layers. The shared expert has no shared_expert_gate. There is no
dense layer and no MTP. No new vec_kind and no new RULES id.
UNBOUND_PRODUCT_RULES stays at 40. UNBOUND_MULTI_PRODUCT_RULES grows
from 6 to 7. hunyuanvideo stays unbound.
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


_MID = "hunyuan-a13b-instruct"
_HF = "tencent/Hunyuan-A13B-Instruct"
_VIDEO = "hunyuanvideo"
_RULES = ("routed_shared_one_silu_product", "shared_one_silu_product")
_GLM = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_QWEN4 = ("routed_gated_silu_product", "shared_positive_silu_product")
_CODER = ("routed_gated_silu_product", "shared_positive_silu_product")
_INNER = 3072
_TOPK = 8
_DEPTH = 32
_EXP = 64
WIDTH = _DEPTH * (_TOPK + 1) * _INNER
_T = 16
_MOE_TEXT = (
    "moe.router", "moe.shared_gate_up", "mlp_mul", "moe.shared_down",
    "expert.gate_up", "expert_act", "mlp_mul", "expert.down",
)
_PRIOR = {
    "qwen4-35b-a3b", "qwen4-35b-a3b-fp8", "glm-4.7", "glm-4.7-fp8",
    "qwen3-coder-next-fp8", "glm-4.7-flash",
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
    assert __version__ == "0.580.0"
    assert WIDTH == 884_736
    assert WIDTH == 32 * 27_648
    assert WIDTH == 32 * (8 + 1) * 3072
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 116
    assert _MID not in ids[:60]
    assert ids.index(_VIDEO) == 63
    assert _VIDEO not in ids[:60]
    hun = [i for i in ids if "hunyuan" in i]
    assert hun == [_VIDEO, _MID]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {
        _MID,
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
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["glm-4.7"] == _GLM
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["glm-4.7-fp8"] == _GLM
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["glm-4.7-flash"] == _GLM
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["qwen4-35b-a3b"] == _QWEN4
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["qwen3-coder-next-fp8"] == _CODER
    assert _MID not in vr.UNBOUND_PRODUCT_RULES
    assert _VIDEO not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert _VIDEO not in vr.UNBOUND_PRODUCT_RULES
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
    assert "hunyuan_v1_moe" not in vr.FROZEN_PRODUCT_KINDS
    assert "hunyuan_swiglu" not in vr.FROZEN_PRODUCT_KINDS
    assert "glm5_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert len(vr.GLM5_IDS) == 7
    assert _MID not in vr.GLM5_IDS


def test_hunyuan_bills_routed_and_shared_products():
    ph = Phase("prefill", 1, _T, 0)
    one = Phase("prefill", 1, 1, 0)
    m = get_model(_MID)
    rel = load_release(_HF)
    built = from_release(_MID, _HF, rel, _tc(rel["config"]))
    assert built.layers[0].product_rules == _RULES
    assert built.layers[31].product_rules == _RULES
    assert built.mtp_layers == ()
    assert m.hf_id == _HF and m.vec_kind == "" and m.hidden == 4096
    assert len(m.layers) == _DEPTH and m.n_layers == _DEPTH
    assert m.mtp_layers == ()
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and not m.quantized_release
    assert m.fmt("router").fmt == "fp32"
    assert all(L.product_rule == "" and L.vec_kind == "" for L in m.layers)
    assert all(L.product_rules == _RULES for L in m.layers)
    assert all(L.ffn.kind == "moe" for L in m.layers)
    routed_w = shared_w = 0.0
    for li, L in enumerate(m.layers):
        ops = build_rank_ops(m, li, one, Shard())
        muls = [o for o in ops if o.name == "mlp_mul"]
        f = L.ffn
        assert (f.kind == "moe" and f.gated and f.top_k == _TOPK
                and f.d_expert == _INNER and f.n_shared == 1 and f.d_shared == _INNER
                and f.n_experts == _EXP and not f.d_ff)
        assert [ln.name for ln in L.ffn_linears] == ["router", "shared_gate_up", "shared_down"]
        assert L.ffn_linears[1].n == 2 * _INNER
        assert len(muls) == 2
        shared, routed = muls
        assert shared.vec == float(_INNER) and routed.vec == float(_TOPK * _INNER)
        assert shared.a_fmt == routed.a_fmt == "bf16"
        assert shared.sfu == routed.sfu == 0.0
        assert shared.flops == routed.flops == 0
        shared_w += shared.vec
        routed_w += routed.vec
        assert li < _DEPTH
    assert routed_w == float(_DEPTH * _TOPK * _INNER)
    assert shared_w == float(_DEPTH * _INNER)
    assert routed_w + shared_w == float(WIDTH)
    for li in (0, 15, 31):
        ops = build_rank_ops(m, li, ph, Shard())
        bare = build_rank_ops(_bare(m), li, ph, Shard())
        assert _gemms(ops) == _gemms(bare)
        assert _text(ops) == list(_MOE_TEXT)
        assert "mlp_mul" not in _text(bare)
        assert "shared_expert_gate" not in _names(ops)
        assert _names(bare).index("expert.down") < _names(bare).index("expert_act")
        shared, routed = [o for o in ops if o.name == "mlp_mul"]
        assert shared.vec == float(_T * _INNER) and routed.vec == float(_T * _TOPK * _INNER)
        act_op = next(o for o in ops if o.name == "expert_act")
        assert act_op.a_fmt == "bf16"
        assert act_op.vec == _T * _TOPK * _INNER * 4
        by = {o.name: o for o in ops}
        assert by["expert.gate_up"].a_fmt == "bf16" and by["expert.gate_up"].w_fmt == "bf16"
        assert by["moe.shared_gate_up"].a_fmt == "bf16" and by["moe.shared_gate_up"].w_fmt == "bf16"
        assert by["moe.shared_down"].a_fmt == "bf16" and by["moe.shared_down"].w_fmt == "bf16"
        assert by["moe.router"].w_fmt == "fp32" and by["moe.router"].a_fmt == "bf16"
        assert by["moe.router"].w_bits == 32.0
        assert by["expert.down"].a_fmt == "bf16" and by["expert.down"].w_fmt == "bf16"
    ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
    layers = list(m.layers)
    layers[0] = ungated
    try:
        build_rank_ops(replace(m, layers=tuple(layers)), 0, ph, Shard())
        raise AssertionError("ungated moe accepted")
    except ValueError as exc:
        assert str(exc) == "shared silu product is not swiglu", str(exc)


def test_perturbed_configs_are_refused():
    rel = load_release(_HF)
    cfg = _tc(rel["config"])
    built = from_release(_MID, _HF, rel, cfg)
    assert built.layers[0].product_rules == _RULES
    assert built.layers[31].product_rules == _RULES
    assert built.mtp_layers == ()
    topk = list(cfg["moe_topk"])
    topk[-1] = 4
    widths = list(cfg["moe_intermediate_size"])
    widths[-1] = 4096
    shared_n = list(cfg["num_shared_expert"])
    shared_n[-1] = 0
    geom = "hunyuan a13b moe geometry is not the published row"
    dense = "hunyuan a13b dense layer is set"
    attn = "hunyuan a13b attention is not the published row"
    cases = (
        ({**cfg, "model_type": "llama"}, "hunyuan a13b model_type is not hunyuan_v1_moe"),
        ({**cfg, "model_type": "glm4_moe"}, "hunyuan a13b model_type is not hunyuan_v1_moe"),
        ({**cfg, "model_type": ""}, "hunyuan a13b model_type is not hunyuan_v1_moe"),
        ({**cfg, "architectures": ["LlamaForCausalLM"]},
         "hunyuan a13b architecture is not HunYuanMoEV1ForCausalLM"),
        ({**cfg, "architectures": ["HunYuanForCausalLM"]},
         "hunyuan a13b architecture is not HunYuanMoEV1ForCausalLM"),
        ({**cfg, "hidden_act": "gelu"}, "hunyuan a13b hidden_act is not silu"),
        ({k: v for k, v in cfg.items() if k != "hidden_act"}, "hunyuan a13b hidden_act is not silu"),
        ({**cfg, "torch_dtype": "float16"}, "hunyuan a13b dtype is not bfloat16"),
        ({**cfg, "torch_dtype": "float32"}, "hunyuan a13b dtype is not bfloat16"),
        ({**cfg, "dtype": "bfloat16"}, "hunyuan a13b dtype is not bfloat16"),
        ({**cfg, "dtype": "float16"}, "hunyuan a13b dtype is not bfloat16"),
        ({k: v for k, v in cfg.items() if k != "torch_dtype"}, "hunyuan a13b dtype is not bfloat16"),
        ({**cfg, "num_hidden_layers": 31}, geom),
        ({**cfg, "num_hidden_layers": 33}, geom),
        ({**cfg, "intermediate_size": 4096}, geom),
        ({**cfg, "num_experts": 32}, geom),
        ({**cfg, "num_experts": 1}, geom),
        ({**cfg, "hidden_size": 2048}, geom),
        ({**cfg, "moe_topk": topk}, geom),
        ({**cfg, "moe_topk": 8}, geom),
        ({**cfg, "moe_topk": [8] * 31}, geom),
        ({**cfg, "moe_intermediate_size": widths}, geom),
        ({**cfg, "moe_intermediate_size": 3072}, geom),
        ({**cfg, "num_shared_expert": shared_n}, geom),
        ({**cfg, "num_shared_expert": 1}, geom),
        ({**cfg, "num_shared_expert": [0] * 32}, geom),
        ({**cfg, "swiglu_limit": 7.0}, "hunyuan a13b swiglu_limit is set"),
        ({**cfg, "clamp_limit": 1.0}, "hunyuan a13b swiglu_limit is set"),
        ({**cfg, "moe_layer_num_skipped": 1}, dense),
        ({**cfg, "dense_list": [4096, 1]}, dense),
        ({k: v for k, v in cfg.items() if k != "dense_list"}, dense),
        ({**cfg, "first_k_dense_replace": 1}, dense),
        ({**cfg, "first_k_dense_replace": 3}, dense),
        ({**cfg, "mlp_only_layers": [0]}, dense),
        ({**cfg, "use_mixed_mlp_moe": False}, "hunyuan a13b shared expert is not the published row"),
        ({**cfg, "num_attention_heads": 16}, attn),
        ({**cfg, "num_key_value_heads": 4}, attn),
        ({**cfg, "head_dim": 64}, attn),
        ({**cfg, "attention_head_dim": 64}, attn),
        ({**cfg, "use_qk_norm": False}, attn),
        ({**cfg, "use_cla": True}, attn),
        ({**cfg, "use_mla": True}, attn),
        ({**cfg, "norm_topk_prob": False}, "hunyuan a13b router is not the published row"),
        ({**cfg, "routed_scaling_factor": 2.5}, "hunyuan a13b router is not the published row"),
        ({**cfg, "group_limited_greedy": True}, "hunyuan a13b router is not the published row"),
        ({**cfg, "n_group": 8}, "hunyuan a13b router is not the published row"),
        ({**cfg, "quantization_config": {"quant_method": "fp8"}},
         "hunyuan a13b quantization_config is set"),
    )
    for patched, message in cases:
        _reject(rel, patched, message)


def test_other_hunyuan_rows_stay_unbound():
    ids = [e["id"] for e in entries()]
    assert [i for i in ids if "hunyuan" in i] == [_VIDEO, _MID]
    video = get_model(_VIDEO)
    assert ids.index(_VIDEO) == 63 and ids.index(_VIDEO) > 59
    assert _VIDEO not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert _VIDEO not in vr.UNBOUND_PRODUCT_RULES
    assert video.vec_kind == ""
    assert all(L.product_rule == "" and L.product_rules == () and L.vec_kind == ""
               for L in video.layers)
    assert get_model("glm-4.7").layers[0].product_rules == _GLM
    assert get_model("qwen4-35b-a3b").layers[0].product_rules == _QWEN4


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
