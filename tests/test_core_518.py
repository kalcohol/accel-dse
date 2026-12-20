"""0.518: GLM-4.7 bills dense and MoE silu products together.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty and product_rule stays empty. ir.py bills dense_silu_product
on the 3 dense layers and routed_shared_one_silu_product plus
shared_one_silu_product on the 89 MoE layers. MTP stays untagged.
No new vec_kind and no new RULES id. UNBOUND_PRODUCT_RULES stays at 40.
UNBOUND_MULTI_PRODUCT_RULES grows from 2 to 4. glm-4.5 / glm-4.6 and
GLM5_IDS stay unbound from this table.
0.519 adds qwen3-coder-next-fp8. 0.521 adds glm-4.7-flash, so the live
table is 6. glm-4.5 / glm-4.6 and GLM5_IDS stay unbound.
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


_BF = "glm-4.7"
_FP = "glm-4.7-fp8"
_HF = "zai-org/GLM-4.7"
_HF_FP = "zai-org/GLM-4.7-FP8"
_RULES = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_QWEN4 = ("routed_gated_silu_product", "shared_positive_silu_product")
_INNER = 12288
_DE = 1536
_TOPK = 8
_DENSE_N = 3
_MOE_N = 89
_DEPTH = 92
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
_ROWS = ((_BF, _HF, "bf16"), (_FP, _HF_FP, "fp8"))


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
    assert __version__ == "0.570.0"
    assert WIDTH == 1_267_200
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_BF) == 385
    assert ids.index(_FP) == 386
    assert _BF not in ids[:60] and _FP not in ids[:60]
    assert ids.index("glm-4.5") < 60 and ids.index("glm-4.6") < 60
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == {
        _BF, _FP, "qwen4-35b-a3b", "qwen4-35b-a3b-fp8", "qwen3-coder-next-fp8",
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
    assert vr.UNBOUND_MULTI_PRODUCT_RULES[_BF] == _RULES
    assert vr.UNBOUND_MULTI_PRODUCT_RULES[_FP] == _RULES
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["qwen4-35b-a3b"] == _QWEN4
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["qwen4-35b-a3b-fp8"] == _QWEN4
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["glm-4.7-flash"] == _RULES
    assert _BF not in vr.UNBOUND_PRODUCT_RULES
    assert _FP not in vr.UNBOUND_PRODUCT_RULES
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
    assert "glm4_moe" not in vr.FROZEN_PRODUCT_KINDS
    assert "glm4_swiglu" not in vr.FROZEN_PRODUCT_KINDS
    assert "glm5_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert vr.GLM5_IDS == _GLM5
    assert len(vr.GLM5_IDS) == 7
    assert _BF not in vr.GLM5_IDS and _FP not in vr.GLM5_IDS
    for mid in ("glm-4.5", "glm-4.6"):
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert mid not in vr.GLM5_IDS


def test_glm47_bills_dense_routed_and_shared_products():
    ph = Phase("prefill", 1, _T, 0)
    one = Phase("prefill", 1, 1, 0)
    for mid, hf, act in _ROWS:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, _tc(rel["config"]))
        assert built.layers[0].product_rules == _RULES
        assert m.hf_id == hf and m.vec_kind == "" and m.hidden == 5120
        assert len(m.layers) == _DEPTH and len(m.mtp_layers) == 1
        assert m.act_fmt == act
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
                assert len(muls) == 1
                assert muls[0].vec == float(_INNER) and muls[0].a_fmt == act
                assert muls[0].sfu == 0.0 and muls[0].flops == 0
                dense_w += muls[0].vec
            else:
                assert (f.kind == "moe" and f.gated and f.top_k == _TOPK
                        and f.d_expert == _DE and f.n_shared == 1 and f.d_shared == _DE
                        and f.n_experts == 160)
                assert len(muls) == 2
                shared, routed = muls
                assert shared.vec == float(_DE) and routed.vec == float(_TOPK * _DE)
                assert shared.a_fmt == routed.a_fmt == act
                assert shared.sfu == routed.sfu == 0.0
                assert shared.flops == routed.flops == 0
                shared_w += shared.vec
                routed_w += routed.vec
        assert dense_w == float(_DENSE_N * _INNER)
        assert routed_w == float(_MOE_N * _TOPK * _DE)
        assert shared_w == float(_MOE_N * _DE)
        assert dense_w + routed_w + shared_w == float(WIDTH)
        for li in (0, 2, 3, 91):
            ops = build_rank_ops(m, li, ph, Shard())
            bare = build_rank_ops(_bare(m), li, ph, Shard())
            assert _gemms(ops) == _gemms(bare)
            if li < _DENSE_N:
                assert _text(ops) == list(_DENSE_TEXT)
                assert "mlp_mul" not in _text(bare)
                assert _text(bare) == ["mlp.gate_up", "mlp.down", "act"]
                mul = next(o for o in ops if o.name == "mlp_mul")
                assert mul.vec == float(_T * _INNER) and mul.a_fmt == act
            else:
                assert _text(ops) == list(_MOE_TEXT)
                assert "mlp_mul" not in _text(bare)
                assert _names(bare).index("expert.down") < _names(bare).index("expert_act")
                shared, routed = [o for o in ops if o.name == "mlp_mul"]
                assert shared.vec == float(_T * _DE) and routed.vec == float(_T * _TOPK * _DE)
                act_op = next(o for o in ops if o.name == "expert_act")
                assert act_op.a_fmt == "bf16"
        side = build_rank_ops(m, 0, ph, Shard(), layer=m.mtp_layers[0])
        assert "mlp_mul" not in _names(side)
        assert _names(side).index("expert.down") < _names(side).index("expert_act")
        if mid == _FP:
            ops = build_rank_ops(m, 0, ph, Shard())
            by = {o.name: o for o in ops}
            assert by["mlp.gate_up"].a_fmt == "fp8" and by["mlp.gate_up"].w_fmt == "fp8"
            assert by["mlp.down"].a_fmt == "fp8"
            moe = {o.name: o for o in build_rank_ops(m, 3, ph, Shard())}
            assert moe["expert.gate_up"].a_fmt == "fp8" and moe["expert.gate_up"].w_fmt == "fp8"
            assert moe["moe.shared_gate_up"].a_fmt == "fp8" and moe["moe.shared_gate_up"].w_fmt == "fp8"
            assert moe["moe.router"].w_fmt == "bf16" and moe["moe.router"].a_fmt == "fp8"
            assert moe["expert.down"].a_fmt == "fp8"
        else:
            ops = build_rank_ops(m, 3, ph, Shard())
            by = {o.name: o for o in ops}
            assert by["expert.gate_up"].a_fmt == "bf16" and by["moe.shared_gate_up"].a_fmt == "bf16"
            assert by["moe.router"].w_fmt == "bf16"
        ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        layers = list(m.layers)
        layers[0] = ungated
        try:
            build_rank_ops(replace(m, layers=tuple(layers)), 0, ph, Shard())
            raise AssertionError("ungated dense accepted")
        except ValueError as exc:
            assert str(exc) == "dense silu product is not gate_up then down", str(exc)
        ungated_moe = replace(m.layers[3], ffn=replace(m.layers[3].ffn, gated=False))
        layers = list(m.layers)
        layers[3] = ungated_moe
        try:
            build_rank_ops(replace(m, layers=tuple(layers)), 3, ph, Shard())
            raise AssertionError("ungated moe accepted")
        except ValueError as exc:
            assert str(exc) == "shared silu product is not swiglu", str(exc)


def test_perturbed_configs_are_refused():
    for mid, hf, _act in _ROWS:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        built = from_release(mid, hf, rel, cfg)
        assert built.layers[0].product_rules == _RULES
        assert built.layers[3].product_rules == _RULES
        assert built.mtp_layers[0].product_rules == ()
        cases = (
            ({**cfg, "model_type": "llama"}, "glm 4.7 model_type is not glm4_moe"),
            ({**cfg, "model_type": "glm_moe_dsa"}, "glm 4.7 model_type is not glm4_moe"),
            ({**cfg, "model_type": "glm4_moe_lite"}, "glm 4.7 model_type is not glm4_moe"),
            ({**cfg, "architectures": ["LlamaForCausalLM"]},
             "glm 4.7 architecture is not Glm4MoeForCausalLM"),
            ({**cfg, "hidden_act": "gelu"}, "glm 4.7 hidden_act is not silu"),
            ({**cfg, "torch_dtype": "float16"}, "glm 4.7 dtype is not bfloat16"),
            ({**cfg, "dtype": "float32"}, "glm 4.7 dtype is not bfloat16"),
            ({**cfg, "dtype": "bfloat16"}, "glm 4.7 dtype is not bfloat16"),
            ({**cfg, "first_k_dense_replace": 1}, "glm 4.7 first_k_dense_replace is not 3"),
            ({**cfg, "first_k_dense_replace": 0}, "glm 4.7 first_k_dense_replace is not 3"),
            ({**cfg, "num_experts_per_tok": 4}, "glm 4.7 moe geometry is not the published row"),
            ({**cfg, "num_hidden_layers": 48}, "glm 4.7 moe geometry is not the published row"),
            ({**cfg, "hidden_size": 4096}, "glm 4.7 moe geometry is not the published row"),
            ({**cfg, "intermediate_size": 4096}, "glm 4.7 moe geometry is not the published row"),
            ({**cfg, "moe_intermediate_size": 1024},
             "glm 4.7 moe geometry is not the published row"),
            ({**cfg, "n_routed_experts": 128}, "glm 4.7 moe geometry is not the published row"),
            ({**cfg, "n_shared_experts": 0}, "glm 4.7 moe geometry is not the published row"),
            ({**cfg, "n_group": 8, "topk_group": 4},
             "glm 4.7 moe geometry is not the published row"),
            ({**cfg, "swiglu_limit": 7.0}, "glm 4.7 swiglu_limit is set"),
            ({**cfg, "clamp_limit": 1.0}, "glm 4.7 swiglu_limit is set"),
            ({**cfg, "mlp_only_layers": [0]}, "glm 4.7 mlp_only_layers is not empty"),
        )
        for patched, message in cases:
            _reject(mid, hf, rel, patched, message)
        if mid == _BF:
            _reject(mid, hf, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
                    "glm 4.7 quantization_config is set")
            _reject(mid, hf, rel, {**cfg, "scoring_func": "softmax"},
                    "glm 4.7 router is not the published row")
        else:
            dropped = {k: v for k, v in cfg.items() if k != "quantization_config"}
            _reject(mid, hf, rel, dropped, "glm 4.7 quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["quant_method"] = "fp8"
            _reject(mid, hf, rel, bad, "glm 4.7 quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["format"] = "int-quantized"
            _reject(mid, hf, rel, bad, "glm 4.7 quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["config_groups"]["group_0"]["input_activations"]["dynamic"] = False
            _reject(mid, hf, rel, bad, "glm 4.7 quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["config_groups"]["group_0"]["weights"]["num_bits"] = 4
            _reject(mid, hf, rel, bad, "glm 4.7 quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["ignore"] = list(bad["quantization_config"]["ignore"]) + ["extra"]
            _reject(mid, hf, rel, bad, "glm 4.7 quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["weight_block_size"] = [128, 128]
            _reject(mid, hf, rel, bad, "glm 4.7 quantization_config is not fp8")
            _reject(mid, hf, rel, {**cfg, "scoring_func": "softmax"},
                    "glm 4.7 router is not the published row")
            _reject(mid, hf, rel, {**cfg, "moe_router_dtype": "bfloat16"},
                    "glm 4.7 moe_router_dtype is not float32")
            _reject(mid, hf, rel, {**cfg, "topk_method": "greedy"},
                    "glm 4.7 router is not the published row")


def test_glm45_glm46_and_glm5_stay_unbound():
    ph = Phase("prefill", 1, _T, 0)
    for mid in ("glm-4.5", "glm-4.6"):
        m = get_model(mid)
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
    for mid in sorted(vr.GLM5_IDS):
        m = get_model(mid)
        assert m.vec_kind == "glm5_swiglu"
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert all(L.vec_kind == "glm5_swiglu" and L.product_rule == "" and L.product_rules == ()
                   for L in m.layers)
        assert m.mtp_layers[0].vec_kind == "" and m.mtp_layers[0].product_rules == ()
    assert get_model("qwen4-35b-a3b").layers[0].product_rules == _QWEN4
    assert get_model("glm-4.7-flash").hf_id == "zai-org/GLM-4.7-Flash"


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
