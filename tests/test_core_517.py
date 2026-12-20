"""0.517: Qwen4-35B-A3B bills routed and shared silu products together.

Phase C leaves Layer.product_rule alone and adds product_rules. vec_kind
still wins. The two Qwen4 rows stay outside UNBOUND_PRODUCT_RULES and
outside every frozen kind. No new vec_kind and no new RULES id.
glm-4.5 / glm-4.6 and qwen3.6-27b plus FP8 stay unbound.
0.518 bills glm-4.7 through the same table.
0.519 bills qwen3-coder-next-fp8 through the same two rules.
0.521 bills glm-4.7-flash through the same three rules as glm-4.7,
so the live table is 6.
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


_BF = "qwen4-35b-a3b"
_FP = "qwen4-35b-a3b-fp8"
_HF = "Qwen/Qwen4-35B-A3B"
_HF_FP = "Qwen/Qwen4-35B-A3B-FP8"
_RULES = ("routed_gated_silu_product", "shared_positive_silu_product")
_DE = 512
_TOPK = 8
_DSH = 512
_DEPTH = 40
WIDTH = _DEPTH * (_TOPK + 1) * _DE
_T = 16
_TEXT = (
    "moe.router", "moe.shared_gate_up", "mlp_mul", "moe.shared_down",
    "moe.shared_expert_gate", "expert.gate_up", "expert_act", "mlp_mul",
    "expert.down",
)
_PARKED = (
    "glm-4.5", "glm-4.6",
    "qwen3.6-27b", "qwen3.6-27b-fp8",
)
_ROWS = ((_BF, _HF), (_FP, _HF_FP))


def _names(ops):
    return [o.name for o in ops]


def _gemms(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt, o.a_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _bare(m):
    return replace(m, layers=tuple(replace(L, product_rules=()) for L in m.layers))


def _reject(mid, hf, rel, cfg, patched, message):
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
    assert __version__ == "0.571.0"
    assert WIDTH == 184_320
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_BF) == 377
    assert ids.index(_FP) == 378
    assert _BF not in ids[:60] and _FP not in ids[:60]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == {
        _BF, _FP, "glm-4.7", "glm-4.7-fp8", "qwen3-coder-next-fp8",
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
    assert "qwen4_moe" not in vr.FROZEN_PRODUCT_KINDS
    assert "qwen4_swiglu" not in vr.FROZEN_PRODUCT_KINDS
    assert _BF not in vr.QWEN35_IDS and _FP not in vr.QWEN35_IDS
    assert _BF not in vr.GLM5_IDS and _FP not in vr.GLM5_IDS
    for mid in _PARKED:
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES


def test_resolve_multi_rule_validation():
    rules, binding = vr.resolve("", "", _RULES)
    assert binding is None
    assert tuple(r.rule_id for r in rules) == _RULES
    rules, binding = vr.resolve("qwen35_moe", "dense_silu_product", _RULES)
    assert binding is not None and binding.vec_kind == "qwen35_moe"
    assert tuple(r.rule_id for r in rules) == (
        "routed_gated_silu_product", "shared_positive_silu_product")
    one, none = vr.resolve("", "dense_silu_product", ())
    assert none is None and tuple(r.rule_id for r in one) == ("dense_silu_product",)
    assert vr.resolve("") == ((), None)
    both = ("dense_silu_product", _RULES)
    dup = ("dense_silu_product", "dense_silu_product")
    unknown = ("dense_silu_product", "not_a_rule")
    short = ("dense_silu_product",)
    cases = (
        (lambda: vr.resolve("", *both), "product_rule and product_rules are both set"),
        (lambda: vr.resolve("", "", dup), "product_rules has a duplicate"),
        (lambda: vr.resolve("", "", unknown), "unknown product rule not_a_rule"),
        (lambda: vr.resolve("", "", short), "product_rules needs at least two rules"),
        (lambda: vr.resolve("", "not_a_rule"), "unknown product rule not_a_rule"),
    )
    for fn, message in cases:
        try:
            fn()
            raise AssertionError(message)
        except ValueError as exc:
            assert str(exc) == message, str(exc)


def test_qwen4_bills_routed_and_shared_products():
    ph = Phase("prefill", 1, _T, 0)
    one = Phase("prefill", 1, 1, 0)
    for mid, hf in _ROWS:
        m = get_model(mid)
        rel = load_release(hf)
        assert from_release(mid, hf, rel, _tc(rel["config"])).layers[0].product_rules == _RULES
        assert m.hf_id == hf and m.vec_kind == "" and m.hidden == 2048
        assert len(m.layers) == _DEPTH and len(m.mtp_layers) == 1
        assert m.act_fmt == "bf16"
        assert all(L.product_rule == "" and L.vec_kind == "" for L in m.layers)
        assert all(L.product_rules == _RULES for L in m.layers)
        assert all(L.ffn.kind == "moe" and L.ffn.gated and L.ffn.top_k == _TOPK
                   and L.ffn.d_expert == _DE and L.ffn.n_shared == 1
                   and L.ffn.d_shared == _DSH and L.ffn.n_experts == 256
                   for L in m.layers)
        assert m.mtp_layers[0].product_rule == "" and m.mtp_layers[0].product_rules == ()
        assert m.mtp_layers[0].vec_kind == ""
        total = 0.0
        for li in (0, 3, 39):
            ops = build_rank_ops(m, li, ph, Shard())
            bare = build_rank_ops(_bare(m), li, ph, Shard())
            assert _names(ops) != _names(bare)
            assert [n for n in _names(ops) if n in _TEXT] == list(_TEXT)
            assert _gemms(ops) == _gemms(bare)
            muls = [o for o in ops if o.name == "mlp_mul"]
            assert len(muls) == 2
            shared, routed = muls
            assert shared.vec == float(_T * _DSH) and routed.vec == float(_T * _TOPK * _DE)
            assert shared.a_fmt == m.act_fmt == "bf16"
            assert routed.a_fmt == m.act_fmt
            assert shared.sfu == routed.sfu == 0.0
            assert shared.flops == routed.flops == 0
            act = next(o for o in ops if o.name == "expert_act")
            assert act.a_fmt == "bf16" and act.vec == _T * _TOPK * _DE * 4
            assert "mlp_mul" not in _names(bare)
        for li, L in enumerate(m.layers):
            assert L.product_rules == _RULES
            total += sum(o.vec for o in build_rank_ops(m, li, one, Shard()) if o.name == "mlp_mul")
        assert total == float(WIDTH)
        side = build_rank_ops(m, 0, ph, Shard(), layer=m.mtp_layers[0])
        assert "mlp_mul" not in _names(side)
        assert _names(side).index("expert.down") < _names(side).index("expert_act")
        if mid == _FP:
            ops = build_rank_ops(m, 0, ph, Shard())
            by = {o.name: o for o in ops}
            assert by["expert.gate_up"].a_fmt == "fp8" and by["expert.gate_up"].w_fmt == "fp8"
            assert by["moe.shared_gate_up"].a_fmt == "bf16" and by["moe.shared_gate_up"].w_fmt == "bf16"
            assert by["expert.down"].a_fmt == "fp8"
        else:
            ops = build_rank_ops(m, 0, ph, Shard())
            by = {o.name: o for o in ops}
            assert by["expert.gate_up"].a_fmt == "bf16" and by["moe.shared_gate_up"].a_fmt == "bf16"
        ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        layers = list(m.layers)
        layers[0] = ungated
        try:
            build_rank_ops(replace(m, layers=tuple(layers)), 0, ph, Shard())
            raise AssertionError("ungated accepted")
        except ValueError as exc:
            assert str(exc) == "shared silu product is not swiglu", str(exc)


def test_perturbed_configs_are_refused():
    for mid, hf in _ROWS:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        built = from_release(mid, hf, rel, cfg)
        assert built.layers[0].product_rules == _RULES
        cases = (
            ({**cfg, "model_type": "llama"}, "qwen4 35b model_type is not qwen4_moe_text"),
            ({**cfg, "model_type": "qwen3_5_moe_text"},
             "qwen4 35b model_type is not qwen4_moe_text"),
            ({**cfg, "architectures": ["LlamaForCausalLM"]},
             "qwen4 35b architecture is not Qwen4MoeForConditionalGeneration"),
            ({**cfg, "hidden_act": "gelu"}, "qwen4 35b hidden_act is not silu"),
            ({**cfg, "dtype": "float16"}, "qwen4 35b dtype is not bfloat16"),
            ({**cfg, "torch_dtype": "float32"}, "qwen4 35b dtype is not bfloat16"),
            ({**cfg, "num_experts_per_tok": 4}, "qwen4 35b moe geometry is not the published row"),
            ({**cfg, "num_hidden_layers": 48}, "qwen4 35b moe geometry is not the published row"),
            ({**cfg, "mlp_only_layers": [0]}, "qwen4 35b mlp_only_layers is not empty"),
            ({**cfg, "first_k_dense_replace": 1}, "qwen4 35b first_k_dense_replace is set"),
            ({**cfg, "swiglu_limit": 7.0}, "qwen4 35b swiglu_limit is set"),
            ({**cfg, "clamp_limit": 1.0}, "qwen4 35b swiglu_limit is set"),
        )
        for patched, message in cases:
            _reject(mid, hf, rel, cfg, patched, message)
        if mid == _BF:
            geom = (
                ({**cfg, "num_experts": 128}, "qwen4 35b moe geometry is not the published row"),
                ({**cfg, "moe_intermediate_size": 256},
                 "qwen4 35b moe geometry is not the published row"),
                ({**cfg, "shared_expert_intermediate_size": 1024},
                 "qwen4 35b moe geometry is not the published row"),
            )
        else:
            # Expert width is checked against the release role table before the product gate.
            geom = (
                ({**cfg, "num_experts": 128},
                 "qwen4 fp8 mtp experts are not the routed expert GEMMs"),
                ({**cfg, "moe_intermediate_size": 256},
                 "qwen4 fp8 mtp experts are not the routed expert GEMMs"),
                ({**cfg, "shared_expert_intermediate_size": 1024},
                 "qwen4 mtp fc weights are not 2 * hidden * hidden"),
            )
        for patched, message in geom:
            _reject(mid, hf, rel, cfg, patched, message)
        if mid == _BF:
            _reject(mid, hf, rel, cfg, {**cfg, "quantization_config": {"quant_method": "fp8"}},
                    "qwen4 35b quantization_config is set")
        else:
            dropped = {k: v for k, v in cfg.items() if k != "quantization_config"}
            _reject(mid, hf, rel, cfg, dropped, "qwen4 35b quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["quant_method"] = "int8"
            _reject(mid, hf, rel, cfg, bad, "qwen4 35b quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["activation_scheme"] = "static"
            _reject(mid, hf, rel, cfg, bad, "qwen4 35b quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["weight_block_size"] = [64, 64]
            _reject(mid, hf, rel, cfg, bad, "qwen4 35b quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["modules_to_not_convert"] = list(
                bad["quantization_config"]["modules_to_not_convert"]) + ["extra.experts.0"]
            _reject(mid, hf, rel, cfg, bad, "qwen4 35b quantization_config is not fp8")


def test_glm_and_qwen36_27b_stay_unbound():
    for mid in _PARKED:
        m = get_model(mid)
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.GLM5_IDS
        assert m.vec_kind == ""
        assert all(L.product_rule == "" and L.product_rules == () and L.vec_kind == ""
                   for L in m.layers)
        assert all(L.product_rule == "" and L.product_rules == () for L in m.mtp_layers)
        li = next((i for i, L in enumerate(m.layers) if L.ffn.kind == "moe"), 0)
        assert "mlp_mul" not in _names(build_rank_ops(m, li, Phase("prefill", 1, 16, 0), Shard()))
    assert get_model("qwen3.6-35b-a3b").vec_kind == "qwen35_moe"
    assert get_model("glm-5").vec_kind == "glm5_swiglu"
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["qwen3-coder-next-fp8"] == _RULES


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
