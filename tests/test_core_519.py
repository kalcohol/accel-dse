"""0.519: Qwen3-Coder-Next-FP8 bills routed and shared silu products together.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty and product_rule stays empty. ir.py bills
routed_gated_silu_product and shared_positive_silu_product on all 48
MoE layers. There is no MTP. No new vec_kind and no new RULES id.
UNBOUND_PRODUCT_RULES stays at 40. UNBOUND_MULTI_PRODUCT_RULES grows
from 4 to 5. qwen3-next-80b-a3b, qwen3.8-flash-next, and
qwen3.8-flash-next-fp4-local stay unbound.
0.521 adds glm-4.7-flash, so the live table is 6.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import _tc, from_release, load_release
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "qwen3-coder-next-fp8"
_HF = "Qwen/Qwen3-Coder-Next-FP8"
_RULES = ("routed_gated_silu_product", "shared_positive_silu_product")
_DE = 512
_TOPK = 10
_DSH = 512
_DEPTH = 48
_LIN = 36
_GQA = 12
WIDTH = _DEPTH * (_TOPK * _DE + _DSH)
_T = 16
_TEXT = (
    "moe.router", "moe.shared_gate_up", "mlp_mul", "moe.shared_down",
    "moe.shared_expert_gate", "expert.gate_up", "expert_act", "mlp_mul",
    "expert.down",
)
_PARKED = (
    ("qwen3-next-80b-a3b", 26),
    ("qwen3.8-flash-next", 8),
    ("qwen3.8-flash-next-fp4-local", 279),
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
    assert __version__ == "0.584.0"
    assert WIDTH == 270_336
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 324
    assert _MID not in ids[:60]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == {
        _MID, "qwen4-35b-a3b", "qwen4-35b-a3b-fp8", "glm-4.7", "glm-4.7-fp8",
        "glm-4.7-flash", "hunyuan-a13b-instruct",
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
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["qwen4-35b-a3b"] == _RULES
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
    assert "qwen3_next" not in vr.FROZEN_PRODUCT_KINDS
    assert "qwen3_next_swiglu" not in vr.FROZEN_PRODUCT_KINDS
    assert _MID not in vr.QWEN35_IDS and _MID not in vr.GLM5_IDS
    for mid, idx in _PARKED:
        assert ids.index(mid) == idx
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    assert ids.index("qwen3-next-80b-a3b") < 60
    assert ids.index("qwen3.8-flash-next") < 60


def test_coder_next_bills_routed_and_shared_products():
    ph = Phase("prefill", 1, _T, 0)
    one = Phase("prefill", 1, 1, 0)
    m = get_model(_MID)
    rel = load_release(_HF)
    built = from_release(_MID, _HF, rel, _tc(rel["config"]))
    assert built.layers[0].product_rules == _RULES
    assert m.hf_id == _HF and m.vec_kind == "" and m.hidden == 2048
    assert len(m.layers) == _DEPTH and m.n_layers == _DEPTH and not m.mtp_layers
    assert m.act_fmt == "fp8" and m.kv_fmt == "bf16" and m.quantized_release
    assert sum(L.core.kind == "linear" and L.core.lin == "gdn" for L in m.layers) == _LIN
    assert sum(L.core.kind == "gqa" for L in m.layers) == _GQA
    assert all(L.product_rule == "" and L.vec_kind == "" for L in m.layers)
    assert all(L.product_rules == _RULES for L in m.layers)
    assert all(L.ffn.kind == "moe" and L.ffn.gated and L.ffn.top_k == _TOPK
               and L.ffn.d_expert == _DE and L.ffn.n_shared == 1
               and L.ffn.d_shared == _DSH and L.ffn.n_experts == 512
               for L in m.layers)
    total = 0.0
    for li in (0, 3, 47):
        ops = build_rank_ops(m, li, ph, Shard())
        bare = build_rank_ops(_bare(m), li, ph, Shard())
        assert [n for n in _names(ops) if n in _TEXT] == list(_TEXT)
        assert _gemms(ops) == _gemms(bare)
        assert "mlp_mul" not in _names(bare)
        assert _names(bare).index("expert.down") < _names(bare).index("expert_act")
        muls = [o for o in ops if o.name == "mlp_mul"]
        assert len(muls) == 2
        shared, routed = muls
        assert shared.vec == float(_T * _DSH) and routed.vec == float(_T * _TOPK * _DE)
        assert shared.a_fmt == routed.a_fmt == "fp8"
        assert shared.sfu == routed.sfu == 0.0
        assert shared.flops == routed.flops == 0
        act = next(o for o in ops if o.name == "expert_act")
        assert act.a_fmt == "bf16" and act.vec == _T * _TOPK * _DE * 4
        by = {o.name: o for o in ops}
        assert by["expert.gate_up"].a_fmt == "fp8" and by["expert.gate_up"].w_fmt == "fp8"
        assert by["expert.down"].a_fmt == "fp8" and by["expert.down"].w_fmt == "fp8"
        assert by["moe.shared_gate_up"].a_fmt == "fp8" and by["moe.shared_gate_up"].w_fmt == "fp8"
        assert by["moe.shared_down"].a_fmt == "fp8" and by["moe.shared_down"].w_fmt == "fp8"
        assert by["moe.router"].w_fmt == "bf16" and by["moe.router"].a_fmt == "fp8"
        assert by["moe.shared_expert_gate"].w_fmt == "bf16"
        assert by["moe.shared_expert_gate"].a_fmt == "fp8"
        if li == 0:
            assert m.layers[li].core.kind == "linear"
        else:
            assert m.layers[li].core.kind == "gqa"
    for li in range(_DEPTH):
        total += sum(o.vec for o in build_rank_ops(m, li, one, Shard()) if o.name == "mlp_mul")
    assert total == float(WIDTH)
    ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
    layers = list(m.layers)
    layers[0] = ungated
    try:
        build_rank_ops(replace(m, layers=tuple(layers)), 0, ph, Shard())
        raise AssertionError("ungated accepted")
    except ValueError as exc:
        assert str(exc) == "shared silu product is not swiglu", str(exc)


def test_perturbed_configs_are_refused():
    rel = load_release(_HF)
    cfg = _tc(rel["config"])
    built = from_release(_MID, _HF, rel, cfg)
    assert built.layers[0].product_rules == _RULES
    assert built.layers[3].product_rules == _RULES
    assert built.layers[47].product_rules == _RULES
    assert not built.mtp_layers
    cases = (
        ({**cfg, "model_type": "llama"}, "qwen3 coder next model_type is not qwen3_next"),
        ({**cfg, "model_type": "qwen3_5_moe_text"},
         "qwen3 coder next model_type is not qwen3_next"),
        ({**cfg, "architectures": ["LlamaForCausalLM"]},
         "qwen3 coder next architecture is not Qwen3NextForCausalLM"),
        ({**cfg, "hidden_act": "gelu"}, "qwen3 coder next hidden_act is not silu"),
        ({**cfg, "torch_dtype": "float16"}, "qwen3 coder next dtype is not bfloat16"),
        ({**cfg, "dtype": "bfloat16"}, "qwen3 coder next dtype is not bfloat16"),
        ({**cfg, "decoder_sparse_step": 2},
         "qwen3 coder next decoder_sparse_step is not 1"),
        ({**cfg, "mlp_only_layers": [0]}, "qwen3 coder next mlp_only_layers is not empty"),
        ({**cfg, "mlp_layer_types": ["dense"] + ["moe"] * 47},
         "qwen3 coder next mlp_layer_types is set"),
        ({**cfg, "first_k_dense_replace": 1},
         "qwen3 coder next first_k_dense_replace is set"),
        ({**cfg, "full_attention_interval": 2},
         "qwen3 coder next attention is not the published mix"),
        ({**cfg, "layer_types": ["full_attention"] * 48},
         "qwen3 coder next attention is not the published mix"),
        ({**cfg, "num_experts_per_tok": 8},
         "qwen3 coder next moe geometry is not the published row"),
        ({**cfg, "num_hidden_layers": 40},
         "qwen3 coder next moe geometry is not the published row"),
        ({**cfg, "hidden_size": 4096},
         "qwen3 coder next moe geometry is not the published row"),
        ({**cfg, "intermediate_size": 4096},
         "qwen3 coder next moe geometry is not the published row"),
        ({**cfg, "num_experts": 256},
         "qwen3 coder next moe geometry is not the published row"),
        ({**cfg, "moe_intermediate_size": 256},
         "qwen3 coder next moe geometry is not the published row"),
        ({**cfg, "shared_expert_intermediate_size": 1024},
         "qwen3 coder next moe geometry is not the published row"),
        ({**cfg, "num_attention_heads": 32},
         "qwen3 coder next attention is not the published mix"),
        ({**cfg, "linear_num_value_heads": 16},
         "qwen3 coder next attention is not the published mix"),
        ({**cfg, "head_dim": 128},
         "qwen3 coder next attention is not the published mix"),
        ({**cfg, "swiglu_limit": 7.0}, "qwen3 coder next swiglu_limit is set"),
        ({**cfg, "clamp_limit": 1.0}, "qwen3 coder next swiglu_limit is set"),
    )
    for patched, message in cases:
        _reject(_MID, _HF, rel, patched, message)
    dropped = {k: v for k, v in cfg.items() if k != "quantization_config"}
    _reject(_MID, _HF, rel, dropped, "qwen3 coder next quantization_config is not fp8")
    bad = copy.deepcopy(cfg)
    bad["quantization_config"]["quant_method"] = "int8"
    _reject(_MID, _HF, rel, bad, "qwen3 coder next quantization_config is not fp8")
    bad = copy.deepcopy(cfg)
    bad["quantization_config"]["activation_scheme"] = "static"
    _reject(_MID, _HF, rel, bad, "qwen3 coder next quantization_config is not fp8")
    bad = copy.deepcopy(cfg)
    bad["quantization_config"]["weight_block_size"] = [64, 64]
    _reject(_MID, _HF, rel, bad, "qwen3 coder next quantization_config is not fp8")
    bad = copy.deepcopy(cfg)
    bad["quantization_config"]["act_per_tensor"] = True
    _reject(_MID, _HF, rel, bad, "qwen3 coder next quantization_config is not fp8")
    bad = copy.deepcopy(cfg)
    bad["quantization_config"]["weight_per_tensor"] = True
    _reject(_MID, _HF, rel, bad, "qwen3 coder next quantization_config is not fp8")
    bad = copy.deepcopy(cfg)
    bad["quantization_config"]["modules_to_convert"] = ["experts"]
    _reject(_MID, _HF, rel, bad, "qwen3 coder next quantization_config is not fp8")
    bad = copy.deepcopy(cfg)
    bad["quantization_config"]["modules_to_not_convert"] = list(
        bad["quantization_config"]["modules_to_not_convert"]) + ["extra.experts.0"]
    _reject(_MID, _HF, rel, bad, "qwen3 coder next quantization_config is not fp8")


def test_next_and_flash_stay_unbound():
    ph = Phase("prefill", 1, _T, 0)
    for mid, idx in _PARKED:
        m = get_model(mid)
        assert [e["id"] for e in entries()].index(mid) == idx
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert mid not in vr.QWEN35_IDS
        assert m.vec_kind == ""
        assert all(L.product_rule == "" and L.product_rules == () and L.vec_kind == ""
                   for L in m.layers)
        assert all(L.product_rule == "" and L.product_rules == () for L in m.mtp_layers)
        assert "mlp_mul" not in _names(build_rank_ops(m, 0, ph, Shard()))
        assert "mlp_mul" not in _names(build_rank_ops(m, 3, ph, Shard()))
    nxt = get_model("qwen3-next-80b-a3b")
    coder = get_model(_MID)
    assert nxt.n_layers == coder.n_layers == _DEPTH
    assert nxt.layers[0].ffn.top_k == coder.layers[0].ffn.top_k == _TOPK
    assert nxt.layers[0].ffn.d_expert == _DE and nxt.act_fmt == "bf16"
    flash = get_model("qwen3.8-flash-next")
    assert flash.layers[0].ffn.d_expert == 640 and flash.layers[0].ffn.d_shared == 640
    assert get_model("qwen4-35b-a3b").layers[0].product_rules == _RULES
    assert get_model("glm-4.7").layers[0].product_rules == (
        "dense_silu_product",
        "routed_shared_one_silu_product",
        "shared_one_silu_product",
    )


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
