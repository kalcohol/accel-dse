"""0.524: Jais-3 375B and MoVA bill dense, routed, and shared silu products.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty and product_rule stays empty. ir.py bills
dense_silu_product on the three dense layers and
routed_shared_one_silu_product plus shared_one_silu_product on the MoE
layers. The shared expert has no shared_expert_gate. A one-element
product_rules tuple is not legal, so dense layers store the same three
ids as glm-4.7. No new vec_kind and no new RULES id.
UNBOUND_PRODUCT_RULES stays at 40. UNBOUND_MULTI_PRODUCT_RULES grows
from 7 to 11. Other jais rows stay unbound.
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
    _bill_jais3_horizon_product, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_ROWS = (
    ("jais-3-375b-a23b", "inception42/Jais-3-375B-A23B", 302, "jais3 375b", False, False),
    ("jais-3-375b-a23b-fp8", "IFM/Jais-3-375B-A23B-FP8", 307, "jais3 375b", True, False),
    ("jais-3-mova-36b-a4b", "inception42/Jais-3-MoVA-36B-A4B", 311, "jais3 mova", False, True),
    ("jais-3-mova-36b-a4b-fp8", "IFM/Jais-3-MoVA-36B-A4B-FP8", 312, "jais3 mova", True, True),
)
_RULES = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_PRIOR = {
    "qwen4-35b-a3b", "qwen4-35b-a3b-fp8", "glm-4.7", "glm-4.7-fp8",
    "qwen3-coder-next-fp8", "glm-4.7-flash", "hunyuan-a13b-instruct",
}
_WIDTH = {
    "jais-3-375b-a23b": 3 * 16384 + 58 * (8 + 1) * 1792,
    "jais-3-375b-a23b-fp8": 3 * 16384 + 58 * (8 + 1) * 1792,
    "jais-3-mova-36b-a4b": 3 * 6144 + 45 * (8 + 1) * 768,
    "jais-3-mova-36b-a4b-fp8": 3 * 6144 + 45 * (8 + 1) * 768,
}
_DENSE = {
    "jais-3-375b-a23b": ("jais-3-7b", "jais-3-7b-fp8", "jais-3-3.7b", "jais-3-3.7b-fp8", "jais-3-0.9b"),
}
_KIND = ("jais-3-32b", "jais-3-32b-fp8")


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
    assert __version__ == "0.570.0"
    assert _WIDTH["jais-3-375b-a23b"] == 984_576
    assert _WIDTH["jais-3-375b-a23b"] == 49_152 + 831_488 + 103_936
    assert _WIDTH["jais-3-mova-36b-a4b"] == 329_472
    assert _WIDTH["jais-3-mova-36b-a4b"] == 18_432 + 276_480 + 34_560
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx, _tag, _fp8, _mova in _ROWS:
        assert ids.index(mid) == idx
        assert mid not in ids[:60]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {mid for mid, *_rest in _ROWS} | {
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
    for mid, _hf, _idx, _tag, _fp8, _mova in _ROWS:
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert mid not in vr.JAIS3_IDS
        assert mid not in vr.GLM5_IDS
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.UNBOUND_PRODUCT_RULES)
    assert vr.JAIS3_IDS == frozenset(_KIND)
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
    assert "k2_horizon" not in vr.FROZEN_PRODUCT_KINDS
    assert "jais3_swiglu" in vr.FROZEN_PRODUCT_KINDS


def test_jais3_horizon_bills_dense_routed_and_shared():
    one = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, _tag, fp8, mova in _ROWS:
        m = get_model(mid)
        rel = load_release(hf)
        cfg = rel["config"]
        built = from_release(mid, hf, rel, _tc(cfg))
        assert cfg["model_type"] == "k2_horizon"
        assert cfg["architectures"] == ["K2HorizonForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["mlp_only_layers"] == [0, 1, 2]
        assert cfg["num_shared_experts"] == 1
        assert cfg["decoder_sparse_step"] == 1
        assert "n_routed_experts" not in cfg and "n_shared_experts" not in cfg
        assert "shared_expert_intermediate_size" not in cfg
        assert m.vec_kind == "" and built.vec_kind == ""
        assert m.mtp_layers == () and built.mtp_layers == ()
        assert any(n.startswith("0.524") for n in m.notes)
        assert len(m.layers) == len(built.layers)
        width = 0
        dense_w = routed_w = shared_w = 0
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
            if L.ffn.kind == "dense":
                assert i < 3
                assert len(muls) == 1 and muls[0].vec == L.ffn.d_ff
                assert names.index("mlp.gate_up") < names.index("act")
                assert names.index("act") < names.index("mlp_mul") < names.index("mlp.down")
                dense_w += muls[0].vec
            else:
                assert i >= 3
                assert len(muls) == 2
                assert muls[0].vec == L.ffn.n_shared * L.ffn.d_shared
                assert muls[1].vec == L.ffn.top_k * L.ffn.d_expert
                assert names.index("moe.shared_gate_up") < names.index("mlp_mul")
                assert names.index("expert.gate_up") < names.index("expert_act")
                assert names.index("expert_act") < names.index("expert.down")
                shared_w += muls[0].vec
                routed_w += muls[1].vec
                eact = next(o for o in ops if o.name == "expert_act")
                assert eact.a_fmt == "bf16"
            for mul in muls:
                assert mul.a_fmt == ("fp8" if fp8 else "bf16")
            width += sum(o.vec for o in muls)
            if mova and L.ffn.kind == "dense":
                assert [ln.name for ln in L.attn_linears] == ["q", "k", "v", "o"]
                assert L.core.v_experts == 0 and L.core.out_gate_fn == "softplus"
            elif mova:
                assert [ln.name for ln in L.attn_linears] == ["q", "k", "v_router", "v_experts", "o"]
                assert L.core.v_experts == 64 and L.core.v_topk == 4
                assert L.core.out_gate_fn == "softplus"
            else:
                assert L.core.v_experts == 0 and L.core.out_gate_fn == ""
                assert [ln.name for ln in L.attn_linears] == ["q", "k", "v", "o"]
        assert width == dense_w + routed_w + shared_w == _WIDTH[mid]
        if mova:
            assert dense_w == 3 * 6144 and routed_w == 45 * 8 * 768 and shared_w == 45 * 768
            assert m.act_fmt == ("fp8" if fp8 else "bf16")
        else:
            assert dense_w == 3 * 16384 and routed_w == 58 * 8 * 1792 and shared_w == 58 * 1792
            assert m.act_fmt == ("fp8" if fp8 else "bf16")
        if fp8:
            assert m.quantized_release and m.fmt("expert").fmt == "fp8"
            assert m.fmt("attn").fmt == "bf16" and m.fmt("shared_expert").fmt == "bf16"
            assert m.fmt("mlp").fmt == "bf16" and m.fmt("router").fmt == "bf16"
            assert m.kv_fmt == "bf16"
        elif mova:
            assert not m.quantized_release and m.act_fmt == "bf16" and m.kv_fmt == "bf16"
            assert {m.fmt(r).fmt for r in ("mlp", "expert", "shared_expert", "attn", "router")} == {"fp32"}
        else:
            assert not m.quantized_release and m.act_fmt == "bf16" and m.kv_fmt == "bf16"
            assert {m.fmt(r).fmt for r in ("mlp", "expert", "shared_expert", "attn", "router")} == {"bf16"}


def test_perturbed_configs_are_refused():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, tag, fp8, mova in _ROWS:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        _reject(mid, hf, rel, {**cfg, "model_type": "llama"}, f"{tag} model_type is not k2_horizon")
        _reject(mid, hf, rel, {**cfg, "architectures": ["LlamaForCausalLM"]},
                f"{tag} architecture is not K2HorizonForCausalLM")
        _reject(mid, hf, rel, {**cfg, "hidden_act": "gelu"}, f"{tag} hidden_act is not silu")
        _reject(mid, hf, rel, {**cfg, "dtype": "float16"}, f"{tag} dtype is not bfloat16")
        _reject(mid, hf, rel, {**cfg, "mlp_only_layers": [0]}, f"{tag} mlp_only_layers is not the dense prefix")
        _reject(mid, hf, rel, {**cfg, "decoder_sparse_step": 2}, f"{tag} decoder_sparse_step is not 1")
        _reject(mid, hf, rel, {**cfg, "num_experts": cfg["num_experts"] + 1},
                f"{tag} moe geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_experts_per_tok": 4},
                f"{tag} moe geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_shared_experts": 2},
                f"{tag} moe geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "n_routed_experts": cfg["num_experts"]},
                f"{tag} moe geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "n_shared_experts": 1},
                f"{tag} moe geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
                f"{tag} moe geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
                f"{tag} moe geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "shared_expert_intermediate_size": cfg["moe_intermediate_size"]},
                f"{tag} moe geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "first_k_dense_replace": 3},
                f"{tag} moe geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "hidden_size": cfg["hidden_size"] + 1},
                f"{tag} moe geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_hidden_layers": cfg["num_hidden_layers"] - 1},
                f"{tag} moe geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "swiglu_limit": 7.0}, f"{tag} swiglu_limit is set")
        _reject(mid, hf, rel, {**cfg, "router_score_func": "softmax"},
                f"{tag} router is not the published row")
        _reject(mid, hf, rel, {**cfg, "marker": 1}, f"{tag} config is not the published row")
        if mova:
            _reject(mid, hf, rel, {**cfg, "attention_gate_func": None},
                    f"{tag} attention is not the published row")
            _reject(mid, hf, rel, {**cfg, "mova_num_experts": 32},
                    f"{tag} attention is not the published row")
            _reject(mid, hf, rel, {**cfg, "mova_num_experts_per_tok": 2},
                    f"{tag} attention is not the published row")
        else:
            _reject(mid, hf, rel, {**cfg, "attention_gate_func": "softplus"},
                    f"{tag} attention is not the published row")
            _reject(mid, hf, rel, {**cfg, "mova_num_experts": 64},
                    f"{tag} attention is not the published row")
        if fp8 and mova:
            _reject(mid, hf, rel, {k: v for k, v in cfg.items() if k != "quantization_config"},
                    f"{tag} quantization_config is not fp8")
            _reject(mid, hf, rel, {k: v for k, v in cfg.items() if k != "torch_dtype"},
                    f"{tag} dtype is not bfloat16")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["quant_method"] = "compressed-tensors"
            _reject(mid, hf, rel, bad, f"{tag} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["activation_scheme"] = "static"
            _reject(mid, hf, rel, bad, f"{tag} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["modules_to_not_convert"] = ["lm_head"]
            _reject(mid, hf, rel, bad, f"{tag} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["ignored_layers"] = list(
                bad["quantization_config"]["ignored_layers"]) + ["extra"]
            _reject(mid, hf, rel, bad, f"{tag} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["weight_block_size"] = [64, 64]
            _reject(mid, hf, rel, bad, f"{tag} quantization_config is not fp8")
        elif fp8:
            _reject(mid, hf, rel, {k: v for k, v in cfg.items() if k != "quantization_config"},
                    f"{tag} quantization_config is not fp8")
            _reject(mid, hf, rel, {**cfg, "torch_dtype": "bfloat16"}, f"{tag} dtype is not bfloat16")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["quant_method"] = "fp8"
            _reject(mid, hf, rel, bad, f"{tag} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["config_groups"]["group_0"]["input_activations"] = {
                **bad["quantization_config"]["config_groups"]["group_0"]["input_activations"],
                "strategy": "token",
            }
            _reject(mid, hf, rel, bad, f"{tag} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["ignore"] = list(bad["quantization_config"]["ignore"]) + ["extra"]
            _reject(mid, hf, rel, bad, f"{tag} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["weight_block_size"] = [128, 128]
            _reject(mid, hf, rel, bad, f"{tag} quantization_config is not fp8")
        else:
            _reject(mid, hf, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
                    f"{tag} quantization_config is set")
            _reject(mid, hf, rel, {**cfg, "torch_dtype": "bfloat16"}, f"{tag} dtype is not bfloat16")
        m = get_model(mid)
        if fp8:
            try:
                _bill_jais3_horizon_product(replace(m, act_fmt="bf16"), cfg)
                raise AssertionError("bf16 act on fp8 accepted")
            except ValueError as exc:
                assert str(exc) == f"{tag} quantization_config is not fp8"
        else:
            try:
                _bill_jais3_horizon_product(replace(m, act_fmt="fp8"), cfg)
                raise AssertionError("fp8 act on bf16 accepted")
            except ValueError as exc:
                assert str(exc) == f"{tag} activation is not bf16"
        dense = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=(dense,) + m.layers[1:]), 0, ph, Shard())
            raise AssertionError("ungated dense accepted")
        except ValueError as exc:
            assert str(exc) == "dense silu product is not gate_up then down"
        moe_i = 3
        moe = replace(m.layers[moe_i], ffn=replace(m.layers[moe_i].ffn, gated=False))
        layers = m.layers[:moe_i] + (moe,) + m.layers[moe_i + 1:]
        try:
            build_rank_ops(replace(m, layers=layers), moe_i, ph, Shard())
            raise AssertionError("ungated moe accepted")
        except ValueError as exc:
            assert str(exc) == "shared silu product is not swiglu"


def test_other_jais_rows_stay_unbound():
    ids = [e["id"] for e in entries()]
    jais = [mid for mid in ids if "jais" in mid]
    bound = {mid for mid, *_rest in _ROWS}
    assert set(jais) == bound | set(_KIND) | set(_DENSE["jais-3-375b-a23b"])
    for mid in jais:
        if mid in bound:
            continue
        m = get_model(mid)
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert all(L.product_rules == () for L in m.layers)
        if mid in _KIND:
            assert m.vec_kind == "jais3_swiglu"
            assert mid in vr.JAIS3_IDS
            assert all(L.product_rule == "" for L in m.layers)
        else:
            assert m.vec_kind == ""
            assert mid in vr.UNBOUND_PRODUCT_RULES
            assert m.layers[0].product_rule == "dense_silu_product"
            assert "mlp_mul" in _names(build_rank_ops(m, 0, Phase("prefill", 1, 1, 0), Shard()))


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
