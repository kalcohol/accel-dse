"""0.526: official LFM2 MoE rows bill dense and plain routed silu products.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty and product_rule stays empty. ir.py bills
dense_silu_product on the first two dense layers and
routed_plain_silu_product on the plain routed MoE layers. There is no
shared expert and no MTP. A one-element product_rules tuple is not
legal, so dense layers store the same two ids. No new vec_kind and no
new RULES id. UNBOUND_PRODUCT_RULES stays at 40.
UNBOUND_MULTI_PRODUCT_RULES grows from 11 to 14. Dense LFM2 rows stay
on their existing binding. The DSpark wrapper stays unbound.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import (
    _bill_lfm2_moe_product, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_ROWS = (
    ("lfm2.5-24b-a2b", "LiquidAI/LFM2.5-24B-A2B", 94, False, 40, 11776, 1536, 64, 38, 257024),
    ("lfm2.5-24b-a2b-fp8", "LiquidAI/LFM2.5-24B-A2B-FP8", 95, True, 40, 11776, 1536, 64, 38, 257024),
    ("lfm2.5-8b-a1b", "LiquidAI/LFM2.5-8B-A1B", 128, False, 24, 7168, 1792, 32, 22, 172032),
)
_RULES = ("dense_silu_product", "routed_plain_silu_product")
_PRIOR = {
    "qwen4-35b-a3b", "qwen4-35b-a3b-fp8", "glm-4.7", "glm-4.7-fp8",
    "qwen3-coder-next-fp8", "glm-4.7-flash", "hunyuan-a13b-instruct",
    "jais-3-375b-a23b", "jais-3-375b-a23b-fp8",
    "jais-3-mova-36b-a4b", "jais-3-mova-36b-a4b-fp8",
}
_DENSE = {
    "lfm2.5-2.6b": 126,
    "lfm2.5-1.2b": 129,
    "lfm2.5-350m": 131,
    "lfm2.5-230m": 133,
}
_UNBOUND = {
    "lfm2.5-2.6b-base": 127,
    "lfm2.5-1.2b-base": 130,
    "lfm2.5-350m-base": 132,
    "lfm2.5-vl-1.6b": 134,
    "lfm2.5-vl-3b": 135,
    "lfm2.5-vl-450m": 136,
    "lfm2.5-24b-a2b-fp8-dspark": 182,
}
_TAG = "lfm2 moe"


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


def test_version_catalog_and_tables():
    assert __version__ == "0.569.0"
    assert 2 * 11776 + 38 * 4 * 1536 == 257024
    assert 2 * 7168 + 22 * 4 * 1792 == 172032
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx, *_rest in _ROWS:
        assert ids.index(mid) == idx
        assert mid not in ids[:60]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {mid for mid, *_rest in _ROWS} | {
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
    for mid, *_rest in _ROWS:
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
    assert "lfm2_moe" not in vr.FROZEN_PRODUCT_KINDS


def test_official_lfm2_moe_bills_dense_and_routed_plain():
    one = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, fp8, depth, inner, de, n_exp, n_moe, width in _ROWS:
        m = get_model(mid)
        rel = load_release(hf)
        cfg = rel["config"]
        built = from_release(mid, hf, rel, _tc(cfg))
        assert cfg["model_type"] == "lfm2_moe"
        assert cfg["architectures"] == ["Lfm2MoeForCausalLM"]
        assert "hidden_act" not in cfg
        assert cfg["num_dense_layers"] == 2
        assert cfg["num_experts"] == n_exp
        assert cfg["num_experts_per_tok"] == 4
        assert cfg["intermediate_size"] == inner
        assert cfg["moe_intermediate_size"] == de
        assert cfg["num_hidden_layers"] == depth
        assert "num_shared_experts" not in cfg and "n_shared_experts" not in cfg
        assert m.vec_kind == "" and built.vec_kind == ""
        assert m.mtp_layers == () and built.mtp_layers == ()
        assert any(n.startswith("0.526") for n in m.notes)
        assert len(m.layers) == depth == len(built.layers)
        total = 0
        dense_w = routed_w = 0
        n_dense = n_routed = 0
        for i, L in enumerate(m.layers):
            assert L.product_rules == _RULES
            assert built.layers[i].product_rules == _RULES
            assert L.product_rule == "" and L.vec_kind == ""
            assert "shared_gate_up" not in [ln.name for ln in L.ffn_linears]
            ops = build_rank_ops(m, i, one, Shard())
            bare = build_rank_ops(_bare(m), i, one, Shard())
            assert _gemms(ops) == _gemms(bare)
            muls = [o for o in ops if o.name == "mlp_mul"]
            names = _names(ops)
            assert len(muls) == 1
            if L.ffn.kind == "dense":
                assert i < 2
                n_dense += 1
                assert L.ffn.gated and L.ffn.d_ff == inner and L.ffn.n_shared == 0
                assert muls[0].vec == L.ffn.d_ff == inner
                assert names.index("mlp.gate_up") < names.index("act")
                assert names.index("act") < names.index("mlp_mul") < names.index("mlp.down")
                dense_w += muls[0].vec
            else:
                assert i >= 2
                n_routed += 1
                assert L.ffn.kind == "moe" and L.ffn.gated
                assert L.ffn.n_experts == n_exp and L.ffn.top_k == 4
                assert L.ffn.d_expert == de and L.ffn.n_shared == 0 and L.ffn.d_shared == 0
                assert muls[0].vec == L.ffn.top_k * L.ffn.d_expert
                assert names.index("expert.gate_up") < names.index("expert_act")
                assert names.index("expert_act") < names.index("mlp_mul") < names.index("expert.down")
                eact = next(o for o in ops if o.name == "expert_act")
                assert eact.a_fmt == "bf16"
                routed_w += muls[0].vec
            assert muls[0].a_fmt == ("fp8" if fp8 else "bf16")
            total += muls[0].vec
        assert n_dense == 2 and n_routed == n_moe
        assert total == dense_w + routed_w == width
        assert dense_w == 2 * inner and routed_w == n_moe * 4 * de
        assert m.act_fmt == ("fp8" if fp8 else "bf16")
        assert m.kv_fmt == "bf16"
        if fp8:
            assert m.quantized_release
            assert m.fmt("expert").fmt == "fp8" and m.fmt("mlp").fmt == "fp8"
            assert m.fmt("attn").fmt == "bf16" and m.fmt("router").fmt == "bf16"
            assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
            q = cfg["quantization_config"]
            assert q["quant_method"] == "compressed-tensors"
            assert q["config_groups"]["FP8_BLOCK"]["input_activations"]["type"] == "float"
            assert q["config_groups"]["FP8_BLOCK"]["input_activations"]["num_bits"] == 8
            assert q["config_groups"]["FP8_BLOCK"]["weights"]["strategy"] == "block"
        else:
            assert not m.quantized_release and "quantization_config" not in cfg
            assert {m.fmt(r).fmt for r in ("mlp", "expert", "attn", "router", "embed")} == {"bf16"}


def test_perturbed_configs_are_refused():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, fp8, *_rest in _ROWS:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        _reject(mid, hf, rel, {**cfg, "model_type": "llama"}, f"{_TAG} model_type is not lfm2_moe")
        _reject(mid, hf, rel, {**cfg, "architectures": ["LlamaForCausalLM"]},
                f"{_TAG} architecture is not Lfm2MoeForCausalLM")
        _reject(mid, hf, rel, {**cfg, "hidden_act": "gelu"}, f"{_TAG} hidden_act is not silu")
        _reject(mid, hf, rel, {**cfg, "hidden_act": "silu"}, f"{_TAG} hidden_act is set")
        _reject(mid, hf, rel, {**cfg, "dtype": "float16"}, f"{_TAG} dtype is not bfloat16")
        _reject(mid, hf, rel, {**cfg, "torch_dtype": "bfloat16"}, f"{_TAG} dtype is not bfloat16")
        _reject(mid, hf, rel, {**cfg, "num_dense_layers": 1}, f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_experts": cfg["num_experts"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_experts_per_tok": 2},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "hidden_size": cfg["hidden_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_hidden_layers": cfg["num_hidden_layers"] - 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "n_shared_experts": 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "head_dim": 64}, f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "block_auto_adjust_ff_dim": True},
                f"{_TAG} geometry is not the published row")
        short = list(cfg["layer_types"])
        short[-1] = "full_attention" if short[-1] == "conv" else "conv"
        _reject(mid, hf, rel, {**cfg, "layer_types": short},
                f"{_TAG} layer_types is not the published pattern")
        _reject(mid, hf, rel, {**cfg, "swiglu_limit": 7.0}, f"{_TAG} swiglu_limit is set")
        _reject(mid, hf, rel, {**cfg, "use_expert_bias": False}, f"{_TAG} router is not the published row")
        _reject(mid, hf, rel, {**cfg, "norm_topk_prob": False}, f"{_TAG} router is not the published row")
        _reject(mid, hf, rel, {**cfg, "routed_scaling_factor": 2.0},
                f"{_TAG} router is not the published row")
        _reject(mid, hf, rel, {**cfg, "marker": 1}, f"{_TAG} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "conv_bias": True}, f"{_TAG} config is not the published row")
        bad = copy.deepcopy(cfg)
        theta = bad["rope_parameters"]["rope_theta"]
        bad["rope_parameters"]["rope_theta"] = int(theta) if isinstance(theta, float) else float(theta)
        _reject(mid, hf, rel, bad, f"{_TAG} config is not the published row")
        if fp8:
            _reject(mid, hf, rel, {k: v for k, v in cfg.items() if k != "quantization_config"},
                    f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["quant_method"] = "fp8"
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            act = bad["quantization_config"]["config_groups"]["FP8_BLOCK"]["input_activations"]
            act["strategy"] = "token"
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["ignore"] = list(bad["quantization_config"]["ignore"]) + ["extra"]
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["config_groups"]["FP8_BLOCK"]["weights"]["block_structure"] = [64, 64]
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["config_groups"]["FP8_BLOCK"]["input_activations"]["num_bits"] = 4
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
        else:
            _reject(mid, hf, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
                    f"{_TAG} quantization_config is set")
        m = get_model(mid)
        if fp8:
            try:
                _bill_lfm2_moe_product(replace(m, act_fmt="bf16"), cfg)
                raise AssertionError("bf16 act on fp8 accepted")
            except ValueError as exc:
                assert str(exc) == f"{_TAG} quantization_config is not fp8"
        else:
            try:
                _bill_lfm2_moe_product(replace(m, act_fmt="fp8"), cfg)
                raise AssertionError("fp8 act on bf16 accepted")
            except ValueError as exc:
                assert str(exc) == f"{_TAG} activation is not bf16"
        dense = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=(dense,) + m.layers[1:]), 0, ph, Shard())
            raise AssertionError("ungated dense accepted")
        except ValueError as exc:
            assert str(exc) == "dense silu product is not gate_up then down"
        moe = replace(m.layers[2], ffn=replace(m.layers[2].ffn, gated=False))
        layers = m.layers[:2] + (moe,) + m.layers[3:]
        try:
            build_rank_ops(replace(m, layers=layers), 2, ph, Shard())
            raise AssertionError("ungated moe accepted")
        except ValueError as exc:
            assert str(exc) == "routed silu product is not swiglu"
        de = m.layers[2].ffn.d_expert
        shared = replace(m.layers[2], ffn=replace(m.layers[2].ffn, n_shared=1, d_shared=de))
        layers = m.layers[:2] + (shared,) + m.layers[3:]
        try:
            build_rank_ops(replace(m, layers=layers), 2, ph, Shard())
            raise AssertionError("shared expert accepted")
        except ValueError as exc:
            assert str(exc) == "routed silu product is not swiglu"


def test_other_lfm2_rows_stay_untouched():
    ids = [e["id"] for e in entries()]
    lfm = [mid for mid in ids if "lfm" in mid]
    official = {mid for mid, *_rest in _ROWS}
    assert set(lfm) == official | set(_DENSE) | set(_UNBOUND)
    for mid, idx in _DENSE.items():
        assert ids.index(mid) == idx
        m = get_model(mid)
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert vr.UNBOUND_PRODUCT_RULES[mid] == "dense_silu_product"
        assert m.vec_kind == ""
        assert all(L.product_rules == () and L.product_rule == "dense_silu_product" for L in m.layers)
    for mid, idx in _UNBOUND.items():
        assert ids.index(mid) == idx
        m = get_model(mid)
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert m.vec_kind == ""
        assert all(L.product_rules == () and L.product_rule == "" for L in m.layers)
        assert all(L.product_rules == () and L.product_rule == "" for L in m.mtp_layers)
    ds = get_model("lfm2.5-24b-a2b-fp8-dspark")
    target = get_model("lfm2.5-24b-a2b-fp8")
    assert ds.draft == "dspark" and len(ds.mtp_layers) == 5
    assert tuple(replace(L, product_rules=()) for L in target.layers) == ds.layers
    assert all(L.product_rules == _RULES for L in target.layers)


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
