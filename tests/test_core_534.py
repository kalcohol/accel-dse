"""0.534: official Meituan LongCat-Flash BF16 rows bill two silu products.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty. product_rule stays empty. When product_rules is set and
product_rule is empty, resolve uses the tuple for product sites and
returns no kind binding. ir.py bills dense_silu_product on the dense
sublayer and routed_gated_silu_product on the MoE sublayer. Identity
zero-experts and the parallel dense width reject routed_plain and
routed_shared_one. There is no shared expert and no group routing.
The parallel dense SiLU stays the historical act. MTP stays untagged.
No new vec_kind and no new RULES id. UNBOUND_PRODUCT_RULES stays at 40.
UNBOUND_MULTI_PRODUCT_RULES grows from 23 to 25.

Chat-FP8 and Thinking-FP8 are the same class with mixed bf16 blocks, so
mlp_mul would not match the GEMM activation. Lite is longcat_flash_ngram.
Omni is a separate tower family. Those rows stay unbound. 0.538 bills
LongcatCausalLM.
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
    _bill_longcat_flash_product, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_ROWS = (
    ("longcat-flash-chat", "meituan-longcat/LongCat-Flash-Chat", 105),
    ("longcat-flash-thinking", "meituan-longcat/LongCat-Flash-Thinking", 106),
)
_RULES = ("dense_silu_product", "routed_gated_silu_product")
_PRIOR = {
    "qwen4-35b-a3b", "qwen4-35b-a3b-fp8", "glm-4.7", "glm-4.7-fp8",
    "qwen3-coder-next-fp8", "glm-4.7-flash", "hunyuan-a13b-instruct",
    "jais-3-375b-a23b", "jais-3-375b-a23b-fp8",
    "jais-3-mova-36b-a4b", "jais-3-mova-36b-a4b-fp8",
    "lfm2.5-24b-a2b", "lfm2.5-24b-a2b-fp8", "lfm2.5-8b-a1b",
    "hy-memory-30b-a3b", "hy-memory-30b-a3b-fp8", "hy3",
    "ling-3.0-tiny", "ling-3.0-flash", "ling-3.1-flash",
    "ernie-4.5-21b-a3b-pt", "ernie-4.5-21b-a3b-base-pt",
    "ernie-4.5-21b-a3b-thinking",
}
_EXCLUDED = (
    ("longcat-flash-chat-fp8", 107, "LongcatFlashForCausalLM"),
    ("longcat-flash-thinking-fp8", 108, "LongcatFlashForCausalLM"),
    ("longcat-flash-lite", 109, "LongcatFlashNgramForCausalLM"),
    ("longcat-flash-lite-fp8", 110, "LongcatFlashNgramForCausalLM"),
    ("longcat-flash-omni", 114, "LongcatFlashOmniForCausalLM"),
    ("longcat-flash-omni-fp8", 115, "LongcatFlashOmniForCausalLM"),
)
_TAG = "longcat flash"
_H = 6144
_BLOCKS = 28
_DFF = 12288
_DE = 2048
_EXP = 512
_ZERO = 256
_TOPK = 12
_HITS = _TOPK * _EXP // (_EXP + _ZERO)
_WIDTH = _BLOCKS * _DFF + _BLOCKS * _HITS * _DE
_AUTO = {
    "AutoConfig": "configuration_longcat_flash.LongcatFlashConfig",
    "AutoModel": "modeling_longcat_flash.LongcatFlashModel",
    "AutoModelForCausalLM": "modeling_longcat_flash.LongcatFlashForCausalLM",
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


def test_version_catalog_and_tables():
    assert __version__ == "0.555.0"
    assert _HITS == 8
    assert _WIDTH == 802816
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx in _ROWS:
        assert ids.index(mid) == idx
        assert mid not in ids[:60]
    for mid, idx, _arch in _EXCLUDED:
        assert ids.index(mid) == idx
        assert mid not in ids[:60]
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 34
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {mid for mid, *_rest in _ROWS} | {
        "longcat-flash-thinking-2601", "longcat-flash-prover",
        "longcat-flash-thinking-2601-fp8",
        "beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8",
        "step-3.5-flash", "ling-flash-2.0", "mimo-v2-flash", "flint",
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
    assert "longcat_flash" not in vr.FROZEN_PRODUCT_KINDS
    rules, binding = vr.resolve("", "", _RULES)
    assert binding is None
    assert tuple(r.rule_id for r in rules) == _RULES


def test_official_longcat_flash_bills_dense_and_routed():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    chat_cfg = None
    for mid, hf, _idx in _ROWS:
        m = get_model(mid)
        rel = load_release(hf)
        cfg = rel["config"]
        built = from_release(mid, hf, rel, _tc(cfg))
        assert "model_type" not in cfg and "hidden_act" not in cfg
        assert "torch_dtype" not in cfg and "dtype" not in cfg
        assert "quantization_config" not in cfg
        assert cfg["architectures"] == ["LongcatFlashForCausalLM"]
        assert cfg["auto_map"] == _AUTO
        assert cfg["hidden_size"] == _H and cfg["num_layers"] == _BLOCKS
        assert cfg["ffn_hidden_size"] == _DFF and cfg["expert_ffn_hidden_size"] == _DE
        assert cfg["n_routed_experts"] == _EXP and cfg["zero_expert_num"] == _ZERO
        assert cfg["zero_expert_type"] == "identity" and cfg["moe_topk"] == _TOPK
        assert cfg["attention_method"] == "MLA"
        assert cfg["num_attention_heads"] == 64
        assert cfg["q_lora_rank"] == 1536 and cfg["kv_lora_rank"] == 512
        assert cfg["qk_nope_head_dim"] == 128 and cfg["qk_rope_head_dim"] == 64
        assert cfg["v_head_dim"] == 128
        assert type(cfg["rope_theta"]) is float and cfg["rope_theta"] == 10000000.0
        assert type(cfg["routed_scaling_factor"]) is float and cfg["routed_scaling_factor"] == 6.0
        assert m.vec_kind == "" and built.vec_kind == ""
        assert any(n.startswith("0.534") for n in m.notes)
        assert len(m.layers) == 56 == len(built.layers)
        assert len(m.mtp_layers) == 1 == len(built.mtp_layers)
        assert m.hidden == _H and m.max_ctx == 131072 and m.vocab == 131072
        assert m.vision is None and m.tie_embeddings is False
        assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and not m.quantized_release
        assert m.fmt("router").fmt == "fp32"
        assert {m.fmt(r).fmt for r in ("mlp", "expert", "attn", "embed", "mtp", "lm_head")} == {"bf16"}
        assert m.param_check()["rel_err"] == 0.0
        total = dense_w = routed_w = 0
        n_dense = n_moe = 0
        for i, L in enumerate(m.layers):
            assert L.product_rules == _RULES and built.layers[i].product_rules == _RULES
            assert L.product_rule == "" and L.vec_kind == ""
            ops = build_rank_ops(m, i, one, Shard())
            bare = build_rank_ops(_bare(m), i, one, Shard())
            assert _gemms(ops) == _gemms(bare)
            muls = [o for o in ops if o.name == "mlp_mul"]
            names = _names(ops)
            if i % 2 == 0:
                n_moe += 1
                assert L.ffn.kind == "moe" and L.ffn.gated and L.ffn.d_ff == _DFF
                assert L.ffn.n_experts == _EXP and L.ffn.top_k == _TOPK
                assert L.ffn.d_expert == _DE and L.ffn.zero_experts == _ZERO
                assert L.ffn.n_shared == 0 and L.ffn.groups == ()
                assert [ln.name for ln in L.ffn_linears] == ["gate_up", "down", "router"]
                assert len(muls) == 1 and muls[0].vec == _HITS * _DE and muls[0].a_fmt == "bf16"
                assert names.index("moe.down") < names.index("act") < names.index("expert.gate_up")
                act_at = names.index("expert_act")
                mul_at = names.index("mlp_mul")
                assert names.index("expert.gate_up") < act_at < mul_at < names.index("expert.down")
                assert next(o for o in ops if o.name == "expert_act").a_fmt == "bf16"
                assert next(o for o in ops if o.name == "act").vec == 4 * _DFF
                routed_w += muls[0].vec
            else:
                n_dense += 1
                assert L.ffn.kind == "dense" and L.ffn.gated and L.ffn.d_ff == _DFF
                assert L.ffn.n_experts == 0 and L.ffn.zero_experts == 0
                assert len(muls) == 1 and muls[0].vec == _DFF and muls[0].a_fmt == "bf16"
                assert names.index("mlp.gate_up") < names.index("act")
                assert names.index("act") < names.index("mlp_mul") < names.index("mlp.down")
                dense_w += muls[0].vec
            total += sum(o.vec for o in muls)
        assert n_moe == _BLOCKS and n_dense == _BLOCKS
        assert dense_w == _BLOCKS * _DFF and routed_w == _BLOCKS * _HITS * _DE
        assert total == dense_w + routed_w == _WIDTH
        draft = m.mtp_layers[0]
        assert draft.product_rules == () and draft.product_rule == "" and draft.vec_kind == ""
        assert built.mtp_layers[0].product_rules == ()
        assert draft.ffn.kind == "dense" and draft.ffn.d_ff == _DFF
        assert draft.core.v_dim == 192 and m.layers[0].core.v_dim == 128
        side = build_rank_ops(m, 0, ph, Shard(), layer=draft)
        assert "mlp_mul" not in _names(side)
        wide_moe = build_rank_ops(m, 0, ph, Shard())
        wide_dense = build_rank_ops(m, 1, ph, Shard())
        assert _gemms(wide_moe) == _gemms(build_rank_ops(_bare(m), 0, ph, Shard()))
        assert _gemms(wide_dense) == _gemms(build_rank_ops(_bare(m), 1, ph, Shard()))
        assert [o.vec for o in wide_moe if o.name == "mlp_mul"] == [16 * _HITS * _DE]
        assert [o.vec for o in wide_dense if o.name == "mlp_mul"] == [16 * _DFF]
        if chat_cfg is None:
            chat_cfg = cfg
        else:
            assert cfg == chat_cfg


def test_perturbed_configs_are_refused():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx in _ROWS:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        _reject(mid, hf, rel, {**cfg, "model_type": "llama"}, f"{_TAG} model_type is not longcat_flash")
        _reject(mid, hf, rel, {**cfg, "model_type": "longcat_flash"},
                f"{_TAG} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "architectures": ["LlamaForCausalLM"]},
                f"{_TAG} architecture is not LongcatFlashForCausalLM")
        _reject(mid, hf, rel, {**cfg, "hidden_act": "gelu"}, f"{_TAG} hidden_act is not silu")
        _reject(mid, hf, rel, {**cfg, "hidden_act": "silu"}, f"{_TAG} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "swiglu_limit": 7.0}, f"{_TAG} swiglu_limit is set")
        _reject(mid, hf, rel, {**cfg, "hidden_size": cfg["hidden_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "num_layers": cfg["num_layers"] - 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "ffn_hidden_size": cfg["ffn_hidden_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "expert_ffn_hidden_size": cfg["expert_ffn_hidden_size"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "n_routed_experts": cfg["n_routed_experts"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "zero_expert_num": cfg["zero_expert_num"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "moe_topk": cfg["moe_topk"] + 1},
                f"{_TAG} geometry is not the published row")
        _reject(mid, hf, rel, {**cfg, "zero_expert_type": "copy"}, f"{_TAG} zero expert is not identity")
        _reject(mid, hf, rel, {**cfg, "zero_expert_type": None}, f"{_TAG} zero expert is not identity")
        _reject(mid, hf, rel, {**cfg, "qk_nope_head_dim": 32, "qk_rope_head_dim": 32},
                f"{_TAG} qk_head_dim is not the published row")
        _reject(mid, hf, rel, {**cfg, "attention_method": "MHA"},
                f"{_TAG} attention is not the published row")
        _reject(mid, hf, rel, {**cfg, "marker": 1}, f"{_TAG} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "use_mla": False}, f"{_TAG} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "mla_scale_q_lora": False},
                f"{_TAG} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "routed_scaling_factor": 1.0},
                f"{_TAG} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "torch_dtype": "float16"}, f"{_TAG} dtype is not bfloat16")
        _reject(mid, hf, rel, {**cfg, "torch_dtype": "bfloat16"},
                f"{_TAG} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "dtype": "bfloat16"}, f"{_TAG} config is not the published row")
        _reject(mid, hf, rel, {**cfg, "quantization_config": {"quant_method": "fp8"}},
                f"{_TAG} quantization_config is set")
        cleared = copy.deepcopy(rel)
        cleared["params_mtp"] = 0
        try:
            from_release(mid, hf, cleared, cleared["config"])
            raise AssertionError("mtp drop accepted")
        except ValueError as exc:
            assert str(exc) == f"{_TAG} mtp is not one layer"
        m = get_model(mid)
        try:
            _bill_longcat_flash_product(replace(m, act_fmt="fp8"), cfg)
            raise AssertionError("fp8 act on bf16 accepted")
        except ValueError as exc:
            assert str(exc) == f"{_TAG} activation is not bf16"
        dense = replace(m.layers[1], ffn=replace(m.layers[1].ffn, gated=False))
        layers = m.layers[:1] + (dense,) + m.layers[2:]
        try:
            build_rank_ops(replace(m, layers=layers), 1, ph, Shard())
            raise AssertionError("ungated dense accepted")
        except ValueError as exc:
            assert str(exc) == "dense silu product is not gate_up then down"
        moe = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=(moe,) + m.layers[1:]), 0, ph, Shard())
            raise AssertionError("ungated moe accepted")
        except ValueError as exc:
            assert str(exc) == "routed silu product is not swiglu"
        copied = copy.deepcopy(cfg)
        assert from_release(mid, hf, rel, copied).layers[0].product_rules == _RULES


def test_excluded_longcat_rows_stay_unbound():
    ids = [e["id"] for e in entries()]
    flash = []
    for e in entries():
        rel = load_release(e["hf_id"])
        if rel is None:
            continue
        archs = rel["config"].get("architectures") or []
        if archs == ["LongcatFlashForCausalLM"]:
            flash.append(e["id"])
    assert set(flash) == {
        "longcat-flash-chat", "longcat-flash-thinking",
        "longcat-flash-chat-fp8", "longcat-flash-thinking-fp8",
    }
    bound = {mid for mid, *_rest in _ROWS}
    for mid, idx, arch in _EXCLUDED:
        assert ids.index(mid) == idx
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        m = get_model(mid)
        rel = load_release(m.hf_id)
        assert rel["config"]["architectures"] == [arch]
        assert m.vec_kind == ""
        assert all(L.product_rules == () and L.product_rule == "" and L.vec_kind == ""
                   for L in m.layers)
        assert all(L.product_rules == () for L in m.mtp_layers)
    for mid in ("longcat-flash-chat-fp8", "longcat-flash-thinking-fp8"):
        m = get_model(mid)
        assert m.act_fmt == "fp8"
        assert any(L.ffn.expert_role == "expert_bf16" for L in m.layers)
        assert any(ln.role == "mlp_bf16" for L in m.layers for ln in L.ffn_linears)
    lite = get_model("longcat-flash-lite")
    assert lite.mtp_layers == () and lite.act_fmt == "bf16"
    assert "model_type" not in load_release(lite.hf_id)["config"]
    causal = get_model("longcat-flash-thinking-2601")
    assert causal.mtp_layers
    assert causal.layers[0].product_rules == (
        "dense_silu_product", "routed_gated_silu_product")
    prover = get_model("longcat-flash-prover")
    assert prover.mtp_layers == ()
    assert prover.layers[0].product_rules == causal.layers[0].product_rules
    omni = get_model("longcat-flash-omni")
    assert omni.vision is not None and omni.mtp_layers == ()
    assert bound.isdisjoint({mid for mid, *_rest in _EXCLUDED})


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
