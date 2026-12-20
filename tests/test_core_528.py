"""0.528: official Tencent hy_v3 rows bill dense and shared-one silu products.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty and product_rule stays empty. ir.py bills
dense_silu_product on the one dense layer and
routed_shared_one_silu_product plus shared_one_silu_product on the MoE
layers. The shared expert has no shared_expert_gate. Hy3 MTP stays
untagged. Hy-Memory ships no MTP. No new vec_kind and no new RULES id.
UNBOUND_PRODUCT_RULES stays at 40. UNBOUND_MULTI_PRODUCT_RULES grows
from 14 to 17. hunyuan-a13b-instruct keeps its 0.523 binding.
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
    _bill_hy_v3_product, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_ROWS = (
    ("hy-memory-30b-a3b", "tencent/Hy-Memory-30B-A3B", 205, False,
     48, 6912, 768, 128, 47, 331776, 0, 2048, 32, 4),
    ("hy-memory-30b-a3b-fp8", "tencent/Hy-Memory-30B-A3B-FP8", 206, True,
     48, 6912, 768, 128, 47, 331776, 0, 2048, 32, 4),
    ("hy3", "tencent/Hy3", 329, False,
     80, 13312, 1536, 192, 79, 1105408, 1, 4096, 64, 8),
)
_RULES = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_HUNYUAN = ("routed_shared_one_silu_product", "shared_one_silu_product")
_PRIOR = {
    "qwen4-35b-a3b", "qwen4-35b-a3b-fp8", "glm-4.7", "glm-4.7-fp8",
    "qwen3-coder-next-fp8", "glm-4.7-flash", "hunyuan-a13b-instruct",
    "jais-3-375b-a23b", "jais-3-375b-a23b-fp8",
    "jais-3-mova-36b-a4b", "jais-3-mova-36b-a4b-fp8",
    "lfm2.5-24b-a2b", "lfm2.5-24b-a2b-fp8", "lfm2.5-8b-a1b",
}
_TAG = "hy v3"
_FP8_Q = {
    "activation_scheme": "static",
    "ignored_layers": ["lm_head", "model.embed_tokens"],
    "kv_cache_scheme": "static",
    "quant_method": "fp8",
}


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
    assert __version__ == "0.573.0"
    assert 1 * 6912 + 47 * (8 + 1) * 768 == 331776
    assert 1 * 13312 + 79 * (8 + 1) * 1536 == 1105408
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx, *_rest in _ROWS:
        assert ids.index(mid) == idx
        assert mid not in ids[:60]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {mid for mid, *_rest in _ROWS} | {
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
    assert vr.UNBOUND_MULTI_PRODUCT_RULES["hunyuan-a13b-instruct"] == _HUNYUAN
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
    assert "hy_v3" not in vr.FROZEN_PRODUCT_KINDS
    assert "hy3_swiglu" not in vr.FROZEN_PRODUCT_KINDS


def test_official_hy_v3_bills_dense_routed_and_shared():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    for mid, hf, _idx, fp8, depth, inner, de, n_exp, n_moe, width, n_mtp, h, heads, kv in _ROWS:
        m = get_model(mid)
        rel = load_release(hf)
        cfg = rel["config"]
        built = from_release(mid, hf, rel, _tc(cfg))
        assert cfg["model_type"] == "hy_v3"
        assert cfg["architectures"] == ["HYV3ForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["expert_hidden_dim"] == de
        assert cfg["moe_intermediate_size"] == 1536
        assert cfg["num_experts"] == n_exp
        assert cfg["num_experts_per_tok"] == 8
        assert cfg["num_shared_experts"] == 1
        assert cfg["intermediate_size"] == inner
        assert cfg["first_k_dense_replace"] == 1
        assert cfg["num_nextn_predict_layers"] == n_mtp
        assert "shared_expert_intermediate_size" not in cfg
        assert "shared_expert_gate" not in json.dumps(rel["roles"])
        routed = 3 * n_exp * de * h * n_moe
        shared = 3 * de * h * n_moe
        dense = 3 * inner * h
        weight = "fp8" if fp8 else "bf16"
        assert _role_params(rel, "expert", weight) == routed
        assert _role_params(rel, "mlp", weight) == shared + dense
        assert _role_params(rel, "mlp", "fp32") == n_exp * n_moe
        assert _role_params(rel, "router", "bf16") == h * n_exp * n_moe
        assert m.vec_kind == "" and built.vec_kind == ""
        assert any(n.startswith("0.528") for n in m.notes)
        assert len(m.layers) == depth == len(built.layers)
        assert len(m.mtp_layers) == n_mtp == len(built.mtp_layers)
        total = dense_w = routed_w = shared_w = 0
        n_dense = n_routed = 0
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
            if L.ffn.kind == "dense":
                assert i == 0
                n_dense += 1
                assert L.ffn.gated and L.ffn.d_ff == inner and L.ffn.n_shared == 0
                assert len(muls) == 1 and muls[0].vec == inner and muls[0].a_fmt == act
                assert names.index("mlp.gate_up") < names.index("act")
                assert names.index("act") < names.index("mlp_mul") < names.index("mlp.down")
                dense_w += muls[0].vec
            else:
                assert i >= 1
                n_routed += 1
                assert L.ffn.kind == "moe" and L.ffn.gated
                assert L.ffn.n_experts == n_exp and L.ffn.top_k == 8
                assert L.ffn.d_expert == de and L.ffn.n_shared == 1 and L.ffn.d_shared == de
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
        assert n_dense == 1 and n_routed == n_moe
        assert dense_w == inner and routed_w == n_moe * 8 * de and shared_w == n_moe * de
        assert total == dense_w + routed_w + shared_w == width
        assert m.act_fmt == ("fp8" if fp8 else "bf16")
        assert m.layers[0].core.n_q == heads and m.layers[0].core.n_kv == kv
        if fp8:
            assert m.quantized_release and m.kv_fmt == "fp8"
            assert cfg["quantization_config"] == _FP8_Q
            assert m.fmt("expert").fmt == "fp8" and m.fmt("mlp").fmt == "fp8"
            assert m.fmt("attn").fmt == "fp8" and m.fmt("router").fmt == "bf16"
            assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
        else:
            assert not m.quantized_release and m.kv_fmt == "bf16"
            assert "quantization_config" not in cfg
            assert {m.fmt(r).fmt for r in ("mlp", "expert", "attn", "router", "embed")} == {"bf16"}
        if n_mtp:
            assert len(m.mtp_layers) == 1
            assert m.mtp_layers[0].product_rule == "" and m.mtp_layers[0].product_rules == ()
            assert built.mtp_layers[0].product_rules == ()
            side = build_rank_ops(m, 0, ph, Shard(), layer=m.mtp_layers[0])
            assert "mlp_mul" not in _names(side)
            assert _names(side).index("expert.down") < _names(side).index("expert_act")
        else:
            assert m.mtp_layers == () and built.mtp_layers == ()
        wide = build_rank_ops(m, 1, ph, Shard())
        bare = build_rank_ops(_bare(m), 1, ph, Shard())
        assert _gemms(wide) == _gemms(bare)
        shared_mul, routed_mul = [o for o in wide if o.name == "mlp_mul"]
        assert shared_mul.vec == 16 * de and routed_mul.vec == 16 * 8 * de


def test_perturbed_configs_are_refused():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, fp8, *_rest in _ROWS:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        memory = mid != "hy3"
        _reject(mid, hf, rel, {**cfg, "model_type": "llama"}, f"{_TAG} model_type is not hy_v3")
        _reject(mid, hf, rel, {**cfg, "architectures": ["LlamaForCausalLM"]},
                f"{_TAG} architecture is not HYV3ForCausalLM")
        _reject(mid, hf, rel, {**cfg, "hidden_act": "gelu"}, f"{_TAG} hidden_act is not silu")
        _reject(mid, hf, rel, {**cfg, "swiglu_limit": 7.0}, f"{_TAG} swiglu_limit is set")
        _reject(mid, hf, rel, {**cfg, "num_experts": cfg["num_experts"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_experts_per_tok": 4},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "expert_hidden_dim": cfg["expert_hidden_dim"] // 2},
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
        _reject(mid, hf, rel, {**cfg, "shared_expert_intermediate_size": cfg["expert_hidden_dim"]},
                f"{_TAG} shared expert is not the published row")
        _reject(mid, hf, rel, {**cfg, "first_k_dense_replace": 0},
                f"{_TAG} dense layer is not the published row")
        _reject(mid, hf, rel, {**cfg, "mlp_only_layers": [0]},
                f"{_TAG} dense layer is not the published row")
        _reject(mid, hf, rel, {**cfg, "router_scaling_factor": 1.0},
                f"{_TAG} router is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_router_use_sigmoid": False},
                f"{_TAG} router is not the published row")
        _reject(mid, hf, rel, {**cfg, "qk_norm": False},
                f"{_TAG} attention is not the published row")
        _reject(mid, hf, rel, {**cfg, "marker": 1}, f"{_TAG} config is not the published row")
        if memory:
            types = list(cfg["mlp_layer_types"])
            types[0] = "sparse"
            _reject(mid, hf, rel, {**cfg, "mlp_layer_types": types},
                    f"{_TAG} dense layer is not the published row")
            _reject(mid, hf, rel, {**cfg, "num_nextn_predict_layers": 1}, f"{_TAG} mtp is set")
            _reject(mid, hf, rel, {**cfg, "dtype": "bfloat16"}, f"{_TAG} dtype is not bfloat16")
            _reject(mid, hf, rel, {**cfg, "torch_dtype": "bfloat16"}, f"{_TAG} dtype is not bfloat16")
        else:
            _reject(mid, hf, rel, {**cfg, "mlp_layer_types": ["dense"] + ["sparse"] * 79},
                    f"{_TAG} dense layer is not the published row")
            _reject(mid, hf, rel, {**cfg, "num_nextn_predict_layers": 0},
                    f"{_TAG} mtp is not one layer")
            _reject(mid, hf, rel, {**cfg, "num_nextn_predict_layers": 2},
                    f"{_TAG} mtp is not one layer")
            _reject(mid, hf, rel, {**cfg, "dtype": "float16"}, f"{_TAG} dtype is not bfloat16")
            _reject(mid, hf, rel, {k: v for k, v in cfg.items() if k != "dtype"},
                    f"{_TAG} dtype is not bfloat16")
        if fp8:
            _reject(mid, hf, rel, {k: v for k, v in cfg.items() if k != "quantization_config"},
                    f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["activation_scheme"] = "dynamic"
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["quant_method"] = "compressed-tensors"
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["ignored_layers"] = ["lm_head"]
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["quantization_config"]["kv_cache_scheme"] = "dynamic"
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
            bad = copy.deepcopy(cfg)
            bad["attn_quant_config"]["q_quant"]["scheme"] = "static"
            _reject(mid, hf, rel, bad, f"{_TAG} quantization_config is not fp8")
        else:
            _reject(mid, hf, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
                    f"{_TAG} quantization_config is set")
        m = get_model(mid)
        if fp8:
            try:
                _bill_hy_v3_product(replace(m, act_fmt="bf16"), cfg)
                raise AssertionError("bf16 act on fp8 accepted")
            except ValueError as exc:
                assert str(exc) == f"{_TAG} quantization_config is not fp8"
        else:
            try:
                _bill_hy_v3_product(replace(m, act_fmt="fp8"), cfg)
                raise AssertionError("fp8 act on bf16 accepted")
            except ValueError as exc:
                assert str(exc) == f"{_TAG} activation is not bf16"
        dense = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=(dense,) + m.layers[1:]), 0, ph, Shard())
            raise AssertionError("ungated dense accepted")
        except ValueError as exc:
            assert str(exc) == "dense silu product is not gate_up then down"
        moe = replace(m.layers[1], ffn=replace(m.layers[1].ffn, gated=False))
        layers = (m.layers[0], moe) + m.layers[2:]
        try:
            build_rank_ops(replace(m, layers=layers), 1, ph, Shard())
            raise AssertionError("ungated moe accepted")
        except ValueError as exc:
            assert str(exc) == "shared silu product is not swiglu"


def test_other_hy_and_hunyuan_rows_stay_untouched():
    ids = [e["id"] for e in entries()]
    hy = [mid for mid in ids if mid.startswith("hy") or "hunyuan" in mid]
    official = {mid for mid, *_rest in _ROWS}
    assert set(hy) == official | {"hunyuan-a13b-instruct", "hunyuanvideo"}
    assert ids.index("hunyuan-a13b-instruct") == 116
    assert ids.index("hunyuanvideo") == 63
    kept = get_model("hunyuan-a13b-instruct")
    assert kept.vec_kind == ""
    assert all(L.product_rules == _HUNYUAN and L.product_rule == "" for L in kept.layers)
    assert kept.mtp_layers == ()
    assert any(n.startswith("0.523") for n in kept.notes)
    video = get_model("hunyuanvideo")
    assert video.vec_kind == ""
    assert "hunyuanvideo" not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert "hunyuanvideo" not in vr.UNBOUND_PRODUCT_RULES
    assert all(L.product_rules == () and L.product_rule == "" and L.vec_kind == ""
               for L in video.layers)
    assert all(L.product_rules == () and L.product_rule == "" for L in video.mtp_layers)


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
