"""0.532: official Baidu ERNIE-4.5 21B ernie4_5_moe rows bill three silu products.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays carbon_llama from 0.458 so the fp32 RMSNorm stays. product_rule
stays empty. When product_rules is set and product_rule is empty,
resolve uses the tuple for product sites and still returns the kind
binding. ir.py bills dense_silu_product on the dense layer and
routed_shared_one_silu_product plus shared_one_silu_product on MoE
layers. moe_num_shared_experts is 2 and is one shared SwiGLU of width
3072. There is no shared_expert_gate and no group routing. The PT MTP
stays untagged. Base and Thinking ship no MTP. No new vec_kind and no
new RULES id. UNBOUND_PRODUCT_RULES stays at 40.
UNBOUND_MULTI_PRODUCT_RULES grows from 20 to 23.

The 300B rows stay on ernie300_swiglu. ernie4_5_moe_vl is a separate
outer VL family and stays unbound. The dense 0.3B rows stay off this
MoE pass.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops, head_ops
from accel_dse.core.model import (
    _bill_ernie21_product, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_ROWS = (
    ("ernie-4.5-21b-a3b-pt", "baidu/ERNIE-4.5-21B-A3B-PT", 117, 1),
    ("ernie-4.5-21b-a3b-base-pt", "baidu/ERNIE-4.5-21B-A3B-Base-PT", 118, 0),
    ("ernie-4.5-21b-a3b-thinking", "baidu/ERNIE-4.5-21B-A3B-Thinking", 119, 0),
)
_RULES = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_PRIOR = {
    "qwen4-35b-a3b", "qwen4-35b-a3b-fp8", "glm-4.7", "glm-4.7-fp8",
    "qwen3-coder-next-fp8", "glm-4.7-flash", "hunyuan-a13b-instruct",
    "jais-3-375b-a23b", "jais-3-375b-a23b-fp8",
    "jais-3-mova-36b-a4b", "jais-3-mova-36b-a4b-fp8",
    "lfm2.5-24b-a2b", "lfm2.5-24b-a2b-fp8", "lfm2.5-8b-a1b",
    "hy-memory-30b-a3b", "hy-memory-30b-a3b-fp8", "hy3",
    "ling-3.0-tiny", "ling-3.0-flash", "ling-3.1-flash",
}
_WIDTH = 1 * 12288 + 27 * (6 * 1536 + 3072)
_TAG = "ernie 21b"
_H = 2560
_INNER = 12288
_DE = 1536
_DSH = 3072
_EXP = 64
_TOPK = 6
_VL28 = (
    "ernie-4.5-vl-28b-a3b-pt",
    "ernie-4.5-vl-28b-a3b-thinking",
    "ernie-4.5-vl-28b-a3b",
    "ernie-4.5-vl-28b-a3b-base",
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
    assert __version__ == "0.576.0"
    assert _WIDTH == 344064
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx, _mtp in _ROWS:
        assert ids.index(mid) == idx
        assert mid not in ids[:60]
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {mid for mid, *_rest in _ROWS} | {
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
        assert mid not in vr.ERNIE300_IDS
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.UNBOUND_PRODUCT_RULES)
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.ERNIE300_IDS)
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
    assert "ernie4_5_moe" not in vr.FROZEN_PRODUCT_KINDS
    assert "carbon_llama" in vr.FROZEN_PRODUCT_KINDS
    rules, binding = vr.resolve("carbon_llama", "", _RULES)
    assert binding is not None and binding.vec_kind == "carbon_llama"
    assert tuple(r.rule_id for r in rules) == _RULES
    kind_rules, kind_binding = vr.resolve("carbon_llama", "", ())
    assert kind_binding is not None and kind_binding.vec_kind == "carbon_llama"
    assert tuple(r.rule_id for r in kind_rules) == ("dense_silu_product",)


def test_official_ernie21_bills_dense_routed_and_shared():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    for mid, hf, _idx, n_mtp in _ROWS:
        m = get_model(mid)
        rel = load_release(hf)
        cfg = rel["config"]
        built = from_release(mid, hf, rel, _tc(cfg))
        assert cfg["model_type"] == "ernie4_5_moe"
        assert cfg["architectures"] == ["Ernie4_5_MoeForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["torch_dtype"] == "bfloat16"
        assert "dtype" not in cfg
        assert cfg["moe_intermediate_size"] == _DE
        assert cfg["moe_num_experts"] == _EXP
        assert cfg["moe_k"] == _TOPK
        assert cfg["moe_num_shared_experts"] == 2
        assert cfg["intermediate_size"] == _INNER
        assert cfg["moe_layer_start_index"] == 1
        assert cfg["moe_layer_interval"] == 1
        assert cfg["hidden_size"] == _H
        assert cfg["num_hidden_layers"] == 28
        assert "quantization_config" not in cfg
        assert "shared_expert_gate" not in json.dumps(rel["roles"])
        assert _role_params(rel, "expert", "bf16") == 3 * _EXP * _DE * _H * 27
        assert _role_params(rel, "shared_expert", "bf16") == 3 * _DSH * _H * 27
        assert _role_params(rel, "mlp", "bf16") == 3 * _INNER * _H * 1
        assert _role_params(rel, "router", "fp32") == (_H * _EXP + _EXP) * 27
        assert m.vec_kind == "carbon_llama" and built.vec_kind == "carbon_llama"
        assert any(n.startswith("0.532") for n in m.notes)
        assert any("0.458" in n for n in m.notes)
        assert len(m.layers) == 28 == len(built.layers)
        assert len(m.mtp_layers) == n_mtp == len(built.mtp_layers)
        assert m.hidden == _H and m.max_ctx == 131072 and m.vision is None
        assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and not m.quantized_release
        assert m.fmt("router").fmt == "fp32"
        assert {m.fmt(r).fmt for r in ("mlp", "expert", "shared_expert", "attn", "embed")} == {"bf16"}
        total = dense_w = routed_w = shared_w = 0
        n_dense = n_routed = 0
        for i, L in enumerate(m.layers):
            assert L.product_rules == _RULES
            assert built.layers[i].product_rules == _RULES
            assert L.product_rule == "" and L.vec_kind == "carbon_llama"
            assert "shared_expert_gate" not in [ln.name for ln in L.ffn_linears]
            ops = build_rank_ops(m, i, one, Shard())
            bare = build_rank_ops(_bare(m), i, one, Shard())
            assert _gemms(ops) == _gemms(bare)
            muls = [o for o in ops if o.name == "mlp_mul"]
            names = _names(ops)
            assert next(o for o in ops if o.name == "attn_norm").a_fmt == "fp32"
            assert next(o for o in ops if o.name == "ffn_norm").a_fmt == "fp32"
            if L.ffn.kind == "dense":
                assert i == 0
                n_dense += 1
                assert L.ffn.gated and L.ffn.d_ff == _INNER and L.ffn.n_shared == 0
                assert L.ffn.groups == ()
                assert len(muls) == 1 and muls[0].vec == _INNER and muls[0].a_fmt == "bf16"
                assert names.index("mlp.gate_up") < names.index("act")
                assert names.index("act") < names.index("mlp_mul") < names.index("mlp.down")
                dense_w += muls[0].vec
            else:
                assert i >= 1
                n_routed += 1
                assert L.ffn.kind == "moe" and L.ffn.gated
                assert L.ffn.n_experts == _EXP and L.ffn.top_k == _TOPK
                assert L.ffn.d_expert == _DE and L.ffn.n_shared == 1
                assert L.ffn.d_shared == _DSH
                assert L.ffn.n_experts_b == 0 and L.ffn.groups == ()
                assert [ln.name for ln in L.ffn_linears] == [
                    "router", "shared_gate_up", "shared_down"]
                assert L.ffn_linears[1].n == 2 * _DSH
                assert L.ffn_linears[2].k == _DSH
                assert len(muls) == 2
                shared_mul, routed_mul = muls
                assert shared_mul.vec == _DSH and routed_mul.vec == _TOPK * _DE
                assert shared_mul.a_fmt == routed_mul.a_fmt == "bf16"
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
        assert n_dense == 1 and n_routed == 27
        assert dense_w == _INNER
        assert routed_w == 27 * _TOPK * _DE and shared_w == 27 * _DSH
        assert total == dense_w + routed_w + shared_w == _WIDTH
        head = head_ops(m, one, Shard())
        final = next(o for o in head if o.name == "final_norm")
        assert final.a_fmt == "fp32" and final.sfu == 1.0
        if n_mtp:
            assert len(m.mtp_layers) == 1
            assert m.fmt("mtp").fmt == "bf16"
            assert m.mtp_layers[0].vec_kind == ""
            assert m.mtp_layers[0].product_rule == "" and m.mtp_layers[0].product_rules == ()
            assert built.mtp_layers[0].product_rules == ()
            assert m.mtp_layers[0].ffn.kind == "dense" and m.mtp_layers[0].ffn.d_ff == _INNER
            side = build_rank_ops(m, 0, ph, Shard(), layer=m.mtp_layers[0])
            assert "mlp_mul" not in _names(side)
            assert cfg["num_nextn_predict_layers"] == 1
        else:
            assert m.mtp_layers == () and built.mtp_layers == ()
            assert "mtp" not in dict(m.formats)
            assert "num_nextn_predict_layers" not in cfg
        if mid == "ernie-4.5-21b-a3b-thinking":
            assert cfg["moe_gate"] == "top2_fused"
            assert cfg["moe_capacity"] == [64, 64, 64]
            assert type(cfg["rope_theta"]) is int and cfg["rope_theta"] == 500000
        else:
            assert "moe_gate" not in cfg
            assert type(cfg["rope_theta"]) is float and cfg["rope_theta"] == 500000.0
            assert cfg["moe_layer_end_index"] == 27
        wide = build_rank_ops(m, 1, ph, Shard())
        bare = build_rank_ops(_bare(m), 1, ph, Shard())
        assert _gemms(wide) == _gemms(bare)
        shared_mul, routed_mul = [o for o in wide if o.name == "mlp_mul"]
        assert shared_mul.vec == 16 * _DSH and routed_mul.vec == 16 * _TOPK * _DE


def test_perturbed_configs_are_refused():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, n_mtp in _ROWS:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        think = mid == "ernie-4.5-21b-a3b-thinking"
        _reject(mid, hf, rel, {**cfg, "model_type": "llama"}, f"{_TAG} model_type is not ernie4_5_moe")
        _reject(mid, hf, rel, {**cfg, "architectures": ["LlamaForCausalLM"]},
                f"{_TAG} architecture is not Ernie4_5_MoeForCausalLM")
        _reject(mid, hf, rel, {**cfg, "hidden_act": "gelu"}, f"{_TAG} hidden_act is not silu")
        _reject(mid, hf, rel, {**cfg, "swiglu_limit": 7.0}, f"{_TAG} swiglu_limit is set")
        _reject(mid, hf, rel, {**cfg, "moe_k": cfg["moe_k"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_num_experts": cfg["moe_num_experts"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "hidden_size": cfg["hidden_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_hidden_layers": cfg["num_hidden_layers"] - 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_num_shared_experts": 1},
                f"{_TAG} shared expert is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_num_shared_experts": 0},
                f"{_TAG} shared expert is not the published row")
        _reject(mid, hf, rel, {**cfg, "shared_expert_intermediate_size": _DE},
                f"{_TAG} shared expert is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_layer_start_index": 0},
                f"{_TAG} dense layer is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_layer_interval": 2},
                f"{_TAG} dense layer is not the published row")
        _reject(mid, hf, rel, {**cfg, "head_dim": 64}, f"{_TAG} attention is not the published row")
        _reject(mid, hf, rel, {**cfg, "marker": 1}, f"{_TAG} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "torch_dtype": "float16"}, f"{_TAG} dtype is not bfloat16")
        _reject(mid, hf, rel, {**cfg, "dtype": "bfloat16"}, f"{_TAG} dtype is not bfloat16")
        _reject(mid, hf, rel, {**cfg, "use_bias": True}, f"{_TAG} use_bias is not false")
        _reject(mid, hf, rel, {**cfg, "rope_scaling": {"rope_type": "yarn"}},
                f"{_TAG} rope_scaling is not null")
        _reject(mid, hf, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
                f"{_TAG} quantization_config is set")
        if think:
            _reject(mid, hf, rel, {**cfg, "moe_gate": "topk"}, f"{_TAG} router is not the published row")
            _reject(mid, hf, rel, {**cfg, "moe_capacity": [64, 64]},
                    f"{_TAG} router is not the published row")
            _reject(mid, hf, rel, {**cfg, "num_nextn_predict_layers": 1}, f"{_TAG} mtp is set")
            _reject(mid, hf, rel, {**cfg, "rope_theta": 500000.0},
                    f"{_TAG} config is not the published row")
        else:
            _reject(mid, hf, rel, {**cfg, "moe_gate": "top2_fused"},
                    f"{_TAG} router is not the published row")
            _reject(mid, hf, rel, {**cfg, "rope_theta": 500000},
                    f"{_TAG} config is not the published row")
            if n_mtp:
                _reject(mid, hf, rel, {**cfg, "num_nextn_predict_layers": 0},
                        f"{_TAG} mtp is not one layer")
                _reject(mid, hf, rel, {**cfg, "num_nextn_predict_layers": 2},
                        f"{_TAG} mtp is not one layer")
            else:
                _reject(mid, hf, rel, {**cfg, "num_nextn_predict_layers": 1}, f"{_TAG} mtp is set")
        m = get_model(mid)
        try:
            _bill_ernie21_product(replace(m, act_fmt="fp8"), cfg)
            raise AssertionError("fp8 act on bf16 accepted")
        except ValueError as exc:
            assert str(exc) == f"{_TAG} activation is not bf16"
        dense = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=(dense,) + m.layers[1:]), 0, ph, Shard())
            raise AssertionError("ungated dense accepted")
        except ValueError as exc:
            assert str(exc) == "carbon mlp is not gate_up then down"
        moe = replace(m.layers[1], ffn=replace(m.layers[1].ffn, gated=False))
        layers = m.layers[:1] + (moe,) + m.layers[2:]
        try:
            build_rank_ops(replace(m, layers=layers), 1, ph, Shard())
            raise AssertionError("ungated moe accepted")
        except ValueError as exc:
            assert str(exc) == "shared silu product is not swiglu"
        copied = copy.deepcopy(cfg)
        assert from_release(mid, hf, rel, copied).layers[0].product_rules == _RULES


def test_excluded_ernie_rows_stay_unbound():
    bound = {mid for mid, *_rest in _ROWS}
    top = []
    vl = []
    for e in entries():
        rel = load_release(e["hf_id"])
        if rel is None:
            continue
        mt = rel["config"].get("model_type")
        if mt == "ernie4_5_moe":
            top.append(e["id"])
        if mt == "ernie4_5_moe_vl":
            vl.append(e["id"])
    assert set(top) == bound | set(vr.ERNIE300_IDS)
    assert set(vl) == set(_VL28) | set(vr.ERNIEVL_IDS)
    assert vr.ERNIE300_IDS.isdisjoint(vr.UNBOUND_MULTI_PRODUCT_RULES)
    assert vr.ERNIEVL_IDS.isdisjoint(vr.UNBOUND_MULTI_PRODUCT_RULES)
    for mid in vr.ERNIE300_IDS:
        m = get_model(mid)
        assert m.vec_kind == "ernie300_swiglu"
        assert all(L.product_rules == () for L in m.layers)
        assert all(L.vec_kind == "carbon_llama" for L in m.layers if L.ffn.kind == "dense")
        assert all(L.vec_kind == "ernie300_swiglu" for L in m.layers if L.ffn.kind == "moe")
        moe = next(L for L in m.layers if L.ffn.kind == "moe")
        assert moe.ffn.n_shared == 0 and moe.ffn.d_shared == 0
    for mid in vr.ERNIEVL_IDS:
        m = get_model(mid)
        assert m.vec_kind == "ernievl_swiglu"
        assert m.vision is not None
        assert all(L.product_rules == () for L in m.layers)
    for mid in _VL28:
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        m = get_model(mid)
        assert m.vec_kind == "" and m.vision is not None
        assert all(L.vec_kind == "" and L.product_rules == () and L.product_rule == "" for L in m.layers)
        moe = next(L for L in m.layers if L.ffn.kind == "moe")
        assert moe.ffn.n_experts_b and moe.ffn.n_shared == 1 and moe.ffn.d_shared
    pt = get_model("ernie-4.5-0.3b-pt")
    clone = get_model("ernie-4.5-0.3b-base-pt")
    assert vr.UNBOUND_PRODUCT_RULES["ernie-4.5-0.3b-pt"] == "dense_silu_product"
    assert "ernie-4.5-0.3b-pt" not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert "ernie-4.5-0.3b-base-pt" not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert "ernie-4.5-0.3b-base-pt" not in vr.UNBOUND_PRODUCT_RULES
    assert pt.vec_kind == "" and clone.vec_kind == ""
    assert all(L.ffn.kind == "dense" for L in pt.layers)
    assert all(L.ffn.kind == "dense" for L in clone.layers)
    assert load_release(pt.hf_id)["config"]["model_type"] == "ernie4_5"
    assert load_release(clone.hf_id)["config"]["model_type"] == "ernie4_5"


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
