"""0.564: audit every qwen3_5_moe_text row and bind none.

Phase C would store one product_rules tuple on every main layer.
vec_kind stays empty. product_rule stays empty. product_rules needs
at least two rule ids. Every official row in this family already
bills through the qwen35_moe allow row: routed_gated_silu_product
and shared_positive_silu_product. Allow-row ids cannot enter
UNBOUND_MULTI_PRODUCT_RULES. Two of those rows sit inside the
front 60.

drama-3 remaps a fish_omni_text backbone onto the same MoE shape,
then appends 13 dense codebook layers. Routed experts are fp8 while
the shared expert and act_fmt stay bf16, so that wrapper stays off.
UNBOUND_PRODUCT_RULES stays at 40. UNBOUND_MULTI_PRODUCT_RULES
stays at 37.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import (
    RELEASES, _pred_qwen35_moe, _tc, from_release, load_release)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_RULES = ("routed_gated_silu_product", "shared_positive_silu_product")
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
    "longcat-flash-chat", "longcat-flash-thinking",
    "longcat-flash-thinking-2601", "longcat-flash-prover",
    "longcat-flash-thinking-2601-fp8",
    "beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8",
    "step-3.5-flash", "ling-flash-2.0", "mimo-v2-flash", "flint",
    "longcat-flash-omni", "longcat-flash-lite", "longcat-flash-lite-fp8",
}
_FAMILY = (
    ("qwen3.8-2.4t", "Qwen/Qwen3.8-2.4T-A95B", 6,
     8192, 92, 512, 10, 2048, 2048, False, 1, False, "bf16"),
    ("qwen3.5-397b-a17b", "Qwen/Qwen3.5-397B-A17B", 25,
     4096, 60, 512, 10, 1024, 1024, False, 1, True, "bf16"),
    ("intern-s2-397b", "internlm/Intern-S2-397B", 99,
     4096, 60, 512, 10, 1024, 1024, False, 1, True, "bf16"),
    ("minicpm-v-4.7-35b-a3b", "openbmb/MiniCPM-V-4.7-35B-A3B", 100,
     2048, 40, 256, 8, 512, 512, False, 0, True, "bf16"),
    ("startlux-decision-v1-35b-a3b", "startlux-models/StartLux-Decision-v1-35B-A3B", 190,
     2048, 40, 256, 8, 512, 512, False, 1, True, "bf16"),
    ("ornith-1.5-122b", "ornith-ai/Ornith-1.5-122B", 280,
     3072, 48, 256, 8, 1024, 1024, False, 1, True, "bf16"),
    ("ornith-1.5-122b-fp8", "ornith-ai/Ornith-1.5-122B-FP8", 281,
     3072, 48, 256, 8, 1024, 1024, True, 1, True, "fp8"),
    ("ornith-1.5-397b-fp8", "ornith-ai/Ornith-1.5-397B-FP8", 282,
     4096, 60, 512, 10, 1024, 1024, True, 1, True, "fp8"),
    ("ornith-1.5-35b-a3b-fp8", "ornith-ai/Ornith-1.5-35B-A3B-FP8", 283,
     2048, 40, 256, 8, 512, 512, True, 1, True, "fp8"),
    ("ornith-1.5-397b", "ornith-ai/Ornith-1.5-397B", 284,
     4096, 60, 512, 10, 1024, 1024, False, 1, True, "bf16"),
    ("ornith-1.5-35b-a3b", "ornith-ai/Ornith-1.5-35B-A3B", 285,
     2048, 40, 256, 8, 512, 512, False, 1, True, "bf16"),
    ("ornith-1.0-397b", "ornith-ai/Ornith-1.0-397B", 287,
     4096, 60, 512, 10, 1024, 1024, False, 0, True, "bf16"),
    ("ornith-1.0-397b-fp8", "ornith-ai/Ornith-1.0-397B-FP8", 288,
     4096, 60, 512, 10, 1024, 1024, True, 0, True, "fp8"),
    ("ornith-1.0-35b", "ornith-ai/Ornith-1.0-35B", 289,
     2048, 40, 256, 8, 512, 512, False, 0, True, "bf16"),
    ("ornith-1.0-35b-fp8", "ornith-ai/Ornith-1.0-35B-FP8", 290,
     2048, 40, 256, 8, 512, 512, True, 0, True, "fp8"),
    ("qwen3.6-35b-a3b", "Qwen/Qwen3.6-35B-A3B", 379,
     2048, 40, 256, 8, 512, 512, False, 1, True, "bf16"),
    ("qwen3.6-35b-a3b-fp8", "Qwen/Qwen3.6-35B-A3B-FP8", 380,
     2048, 40, 256, 8, 512, 512, True, 1, True, "fp8"),
)
_FAMILY_IDS = tuple(mid for mid, *_rest in _FAMILY)
_NEAR = (
    ("qwen3.8-27b", 7, "qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ("qwen3.5-9b", 184, "qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ("drama-3", 275, "fish_omni", "FishOmniModel"),
    ("ornith-1.5-9b", 286, "qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ("ornith-1.0-9b", 291, "qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ("qwen3.8-27b-fp8", 325, "qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ("qwen4-35b-a3b", 377, "qwen4_moe", "Qwen4MoeForConditionalGeneration"),
    ("qwen4-35b-a3b-fp8", 378, "qwen4_moe", "Qwen4MoeForConditionalGeneration"),
    ("qwen3.6-27b", 381, "qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ("qwen3.6-27b-fp8", 382, "qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ("microsoft-decision-1", 387, "qwen3_5", "Qwen3_5ForConditionalGeneration"),
)
_RELEASE_FILES = {
    "Qwen__Qwen3.5-397B-A17B.json",
    "Qwen__Qwen3.6-35B-A3B-FP8.json",
    "Qwen__Qwen3.6-35B-A3B.json",
    "Qwen__Qwen3.8-2.4T-A95B.json",
    "internlm__Intern-S2-397B.json",
    "openbmb__MiniCPM-V-4.7-35B-A3B.json",
    "ornith-ai__Ornith-1.0-35B-FP8.json",
    "ornith-ai__Ornith-1.0-35B.json",
    "ornith-ai__Ornith-1.0-397B-FP8.json",
    "ornith-ai__Ornith-1.0-397B.json",
    "ornith-ai__Ornith-1.5-122B-FP8.json",
    "ornith-ai__Ornith-1.5-122B.json",
    "ornith-ai__Ornith-1.5-35B-A3B-FP8.json",
    "ornith-ai__Ornith-1.5-35B-A3B.json",
    "ornith-ai__Ornith-1.5-397B-FP8.json",
    "ornith-ai__Ornith-1.5-397B.json",
    "startlux-models__StartLux-Decision-v1-35B-A3B.json",
}
_WIDTH_24T = 92 * (10 + 1) * 2048
_WIDTH_397 = 60 * (10 + 1) * 1024
_WIDTH_122 = 48 * (8 + 1) * 1024
_WIDTH_35 = 40 * (8 + 1) * 512
_TEXT = (
    "moe.shared_gate_up", "mlp_mul", "moe.shared_down", "moe.shared_expert_gate",
    "expert.gate_up", "expert_act", "mlp_mul", "expert.down",
)


def _names(ops):
    return [o.name for o in ops]


def _gemms(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt, o.a_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _bare(m):
    return replace(
        m,
        layers=tuple(replace(L, vec_kind="") for L in m.layers),
        vec_kind="")


def _width_of(layers, topk, de, dsh):
    return layers * (topk * de + dsh)


def _raises(fn, needle: str) -> None:
    try:
        fn()
    except ValueError as exc:
        assert needle in str(exc), str(exc)
        return
    raise AssertionError(needle)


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


def _walk_family(obj, hits):
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        blob = " ".join(
            str(x) for x in (mt, arch) if x is not None).lower()
        if ("qwen3_5_moe" in blob or "qwen3_5moe" in blob
                or "minicpmv4_7" in blob or "qwen3_5moefor" in blob):
            hits.append(blob)
        for v in obj.values():
            _walk_family(v, hits)
    elif isinstance(obj, list):
        for v in obj:
            _walk_family(v, hits)


def test_version_catalog_and_tables():
    assert __version__ == "0.584.0"
    assert _WIDTH_24T == 2072576
    assert _WIDTH_397 == 675840
    assert _WIDTH_122 == 442368
    assert _WIDTH_35 == 184320
    assert len(_PRIOR) == 37
    assert len(_FAMILY) == 17
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids[6] == "qwen3.8-2.4t"
    assert ids[25] == "qwen3.5-397b-a17b"
    for mid, _hf, idx, *_rest in _FAMILY:
        assert ids.index(mid) == idx
        assert mid in vr.QWEN35_IDS
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    assert ids.index("qwen3.8-2.4t") < 60
    assert ids.index("qwen3.5-397b-a17b") < 60
    for mid, _hf, idx, *_rest in _FAMILY:
        if mid not in ("qwen3.8-2.4t", "qwen3.5-397b-a17b"):
            assert idx >= 60
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {
        "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
        "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
        }
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.UNBOUND_PRODUCT_RULES)
    assert set(vr.QWEN35_IDS) == set(_FAMILY_IDS)
    assert len(vr.QWEN35_IDS) == 17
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
    assert "qwen35_moe" in vr.FROZEN_PRODUCT_KINDS
    row = vr.allow_row("qwen35_moe")
    assert row.rule_ids == _RULES
    rules, binding = vr.resolve("qwen35_moe", "")
    assert binding is not None and binding.vec_kind == "qwen35_moe"
    assert tuple(r.rule_id for r in rules) == _RULES
    files = {
        p.name for p in Path(RELEASES).glob("*.json")
        if "qwen3_5_moe_text" in p.read_text(encoding="utf-8")
        or "Qwen3_5MoeForConditionalGeneration" in p.read_text(encoding="utf-8")
        or "Qwen3_5MoeForCausalLM" in p.read_text(encoding="utf-8")
        or "MiniCPMV4_7ForConditionalGeneration" in p.read_text(encoding="utf-8")
    }
    assert files == _RELEASE_FILES


def test_census_of_every_qwen35_moe_row():
    found = []
    for e in entries():
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            _walk_family(rel, hits)
        named = e["id"] in vr.QWEN35_IDS
        if hits or named:
            found.append(e["id"])
    assert found == list(_FAMILY_IDS)

    for mid, hf, idx, hidden, depth, n_exp, topk, de, dsh, fp8, mtp, vision, act in _FAMILY:
        rel = load_release(hf)
        cfg = rel["config"]
        tc = _tc(cfg)
        assert tc["model_type"] == "qwen3_5_moe_text"
        assert tc["hidden_act"] == "silu"
        assert (tc["hidden_size"], tc["num_hidden_layers"], tc["num_experts"],
                tc["num_experts_per_tok"], tc["moe_intermediate_size"],
                tc["shared_expert_intermediate_size"]) == (
                    hidden, depth, n_exp, topk, de, dsh)
        assert not tc.get("mlp_only_layers") and not tc.get("first_k_dense_replace")
        assert not any("swiglu" in k or "clamp" in k for k in tc)
        if mid == "qwen3.8-2.4t":
            assert cfg["architectures"] == ["Qwen3_5MoeForCausalLM"]
            assert cfg["model_type"] == "qwen3_5_moe_text"
            assert "vision_config" not in cfg
        elif mid == "minicpm-v-4.7-35b-a3b":
            assert cfg["architectures"] == ["MiniCPMV4_7ForConditionalGeneration"]
            assert cfg["model_type"] == "minicpmv4_7"
            assert cfg["text_config"]["model_type"] == "qwen3_5_moe_text"
            assert rel["bytes_mtp"] == 0
        else:
            assert cfg["architectures"] == ["Qwen3_5MoeForConditionalGeneration"]
            assert cfg["model_type"] == "qwen3_5_moe"
            assert cfg["text_config"]["model_type"] == "qwen3_5_moe_text"
        m = get_model(mid)
        assert m.hf_id == hf and m.hidden == hidden and len(m.layers) == depth
        assert len(m.mtp_layers) == mtp
        assert (m.vision is not None) == vision
        assert m.vec_kind == "qwen35_moe" and m.act_fmt == act
        assert m.quantized_release == fp8
        assert all(L.vec_kind == "qwen35_moe" and L.product_rule == ""
                   and L.product_rules == () for L in m.layers)
        assert all(L.vec_kind == "" and L.product_rule == ""
                   and L.product_rules == () for L in m.mtp_layers)
        assert all(
            L.ffn.kind == "moe" and L.ffn.gated and L.ffn.n_experts == n_exp
            and L.ffn.top_k == topk and L.ffn.d_expert == de
            and L.ffn.n_shared == 1 and L.ffn.d_shared == dsh
            and not L.ffn.d_ff and not L.ffn.latent and not L.ffn.zero_experts
            and not L.ffn.n_experts_b and not L.ffn.groups
            for L in m.layers)
        names = [ln.name for ln in m.layers[0].ffn_linears]
        assert names == ["router", "shared_gate_up", "shared_down", "shared_expert_gate"]
        if fp8:
            assert m.fmt("expert").fmt == "fp8" and m.fmt("shared_expert").fmt == "fp8"
            qcfg = cfg.get("quantization_config") or tc.get("quantization_config")
            assert isinstance(qcfg, dict)
            if mid == "qwen3.6-35b-a3b-fp8":
                assert qcfg["quant_method"] == "fp8"
                assert qcfg["weight_block_size"] == [128, 128]
                assert m.fmt("attn").fmt == "fp8"
            else:
                assert qcfg["quant_method"] == "compressed-tensors"
                assert m.fmt("attn").fmt == "bf16"
        else:
            assert "quantization_config" not in cfg
            assert m.fmt("expert").fmt == "bf16"
            assert m.fmt("shared_expert").fmt == "bf16"
            assert m.fmt("attn").fmt == "bf16"
        if vision:
            vc = cfg["vision_config"]
            assert vc["hidden_act"] == "gelu_pytorch_tanh"
        tagged = _pred_qwen35_moe(_bare(m), tc)
        assert tagged.vec_kind == "qwen35_moe"
        assert all(L.vec_kind == "qwen35_moe" for L in tagged.layers)

    drama = get_model("drama-3")
    drel = load_release("fishaudio/drama-3")
    dcfg = drel["config"]
    assert dcfg["architectures"] == ["FishOmniModel"]
    assert dcfg["model_type"] == "fish_omni"
    assert dcfg["text_config"]["model_type"] == "fish_omni_text"
    assert dcfg["text_config"]["hidden_act"] == "silu"
    assert dcfg["quantization_config"]["quant_method"] == "bsgemm-moe"
    assert drama.vec_kind == ""
    assert "drama-3" not in vr.QWEN35_IDS
    assert "drama-3" not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert "drama-3" not in vr.UNBOUND_PRODUCT_RULES
    assert len(drama.layers) == 53
    assert sum(1 for L in drama.layers if L.ffn.kind == "moe") == 40
    assert sum(1 for L in drama.layers if L.ffn.kind == "dense") == 13
    assert drama.act_fmt == "bf16"
    assert drama.fmt("expert").fmt == "fp8"
    assert drama.fmt("shared_expert").fmt == "bf16"
    assert all(L.product_rules == () and L.product_rule == "" and L.vec_kind == ""
               for L in drama.layers)
    ops = build_rank_ops(drama, 0, Phase("prefill", 1, 1, 0), Shard())
    assert "mlp_mul" not in _names(ops)
    dense_ops = build_rank_ops(drama, 40, Phase("prefill", 1, 1, 0), Shard())
    assert "mlp_mul" not in _names(dense_ops)


def test_allow_row_billing_parity():
    one = Phase("prefill", 1, 1, 0)
    for mid, _hf, _idx, _h, depth, _n, topk, de, dsh, _fp8, mtp, _vis, act in _FAMILY:
        m = get_model(mid)
        total = 0
        for i, L in enumerate(m.layers):
            assert L.vec_kind == "qwen35_moe"
            assert L.product_rules == () and L.product_rule == ""
            ops = build_rank_ops(m, i, one, Shard())
            bare = build_rank_ops(_bare(m), i, one, Shard())
            assert _gemms(ops) == _gemms(bare)
            names = _names(ops)
            assert [n for n in names if n in _TEXT] == list(_TEXT)
            muls = [o for o in ops if o.name == "mlp_mul"]
            assert len(muls) == 2
            shared, routed = muls
            assert shared.vec == dsh and routed.vec == topk * de
            assert shared.a_fmt == act and routed.a_fmt == act
            total += shared.vec + routed.vec
        assert total == _width_of(depth, topk, de, dsh)
        if mtp:
            side = build_rank_ops(m, 0, one, Shard(), layer=m.mtp_layers[0])
            assert "mlp_mul" not in _names(side)


def test_perturbed_configs_are_refused():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, _h, _depth, n_exp, topk, de, dsh, fp8, _mtp, _vis, _act in _FAMILY:
        m = get_model(mid)
        bare = _bare(m)
        rel = load_release(hf)
        base = _tc(rel["config"])

        def _bad(edit, spec=bare, src=base):
            cfg = dict(src)
            edit(cfg)
            return lambda: _pred_qwen35_moe(spec, cfg)

        _raises(_bad(lambda c: c.__setitem__("hidden_act", "gelu")),
                "qwen35 moe hidden_act is not silu")
        _raises(_bad(lambda c: c.__setitem__("hidden_act", "swigluoai")),
                "qwen35 moe hidden_act is not silu")
        _raises(_bad(lambda c: c.__setitem__("model_type", "qwen3_moe")),
                "qwen35 moe model_type is not qwen3_5_moe_text")
        _raises(_bad(lambda c: c.__setitem__("num_experts", n_exp + 1)),
                "qwen35 moe expert is not swiglu")
        _raises(_bad(lambda c: c.__setitem__("num_experts_per_tok", topk - 1)),
                "qwen35 moe expert is not swiglu")
        _raises(_bad(lambda c: c.__setitem__("moe_intermediate_size", de + 1)),
                "qwen35 moe expert is not swiglu")
        _raises(_bad(lambda c: c.__setitem__("shared_expert_intermediate_size", dsh + 1)),
                "qwen35 moe expert is not swiglu")
        _raises(_bad(lambda c: c.__setitem__("moe_intermediate_size", 0)),
                "qwen35 moe expert width is not positive")
        _raises(_bad(lambda c: c.__setitem__("mlp_only_layers", [0])),
                "qwen35 moe mlp_only_layers is not empty")
        ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False), vec_kind="")
        broken = replace(bare, layers=(ungated,) + bare.layers[1:])
        _raises(lambda: _pred_qwen35_moe(broken, base), "qwen35 moe expert is not swiglu")
        try:
            build_rank_ops(
                replace(m, layers=(replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False)),)
                        + m.layers[1:]),
                0, ph, Shard())
            raise AssertionError("ungated qwen35 expert accepted")
        except ValueError as exc:
            assert str(exc) == "qwen35 moe shared expert is not swiglu"
        rebuilt = from_release(mid, hf, rel, copy.deepcopy(base))
        assert rebuilt.vec_kind == "qwen35_moe"
        assert rebuilt.layers[0].product_rules == ()
        bad_act = dict(base)
        bad_act["hidden_act"] = "gelu"
        try:
            from_release(mid, hf, rel, bad_act)
            raise AssertionError("gelu qwen35 rebuild accepted")
        except ValueError as exc:
            assert str(exc) == "qwen35 moe hidden_act is not silu"
        patched = []
        for key, val in (
                ("num_experts", n_exp + 1),
                ("num_experts_per_tok", max(1, topk - 1)),
                ("moe_intermediate_size", de + 1),
                ("shared_expert_intermediate_size", dsh + 1),
                ("hidden_size", base["hidden_size"] + 1),
        ):
            item = dict(base)
            item[key] = val
            patched.append(item)
        if not fp8:
            patched.append({**base, "quantization_config": {"quant_method": "fp8"}})
        else:
            qbad = copy.deepcopy(base)
            qbad["quantization_config"] = {"quant_method": "fp8"}
            patched.append(qbad)
        for item in patched:
            try:
                built = from_release(mid, hf, rel, item)
            except (ValueError, KeyError, TypeError):
                continue
            assert built.layers[0].product_rules == ()
            assert built.layers[0].product_rule == ""
            assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
            assert mid not in vr.UNBOUND_PRODUCT_RULES

    drama_hf = "fishaudio/drama-3"
    drama_rel = load_release(drama_hf)
    drama_cfg = copy.deepcopy(drama_rel["config"])
    published = from_release("drama-3", drama_hf, drama_rel, copy.deepcopy(drama_cfg))
    assert published.vec_kind == ""
    assert all(L.product_rules == () and L.product_rule == "" for L in published.layers)
    drama_patched = []
    for key, val in (
            ("hidden_act", "gelu"),
            ("num_experts", 128),
            ("num_experts_per_tok", 4),
            ("moe_intermediate_size", 256),
            ("shared_expert_intermediate_size", 256),
    ):
        item = copy.deepcopy(drama_cfg)
        item["text_config"][key] = val
        drama_patched.append(item)
    drama_patched.extend((
        {**drama_cfg, "model_type": "qwen3_5_moe"},
        {**drama_cfg, "architectures": ["Qwen3_5MoeForConditionalGeneration"]},
        {**drama_cfg, "quantization_config": {"quant_method": "fp8"}},
        {**drama_cfg, "dtype": "float16"},
    ))
    for item in drama_patched:
        try:
            built = from_release("drama-3", drama_hf, drama_rel, item)
        except (ValueError, KeyError, TypeError):
            continue
        assert built.vec_kind == ""
        assert all(L.product_rules == () and L.product_rule == ""
                   and L.vec_kind == "" for L in built.layers)
        assert "drama-3" not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert "drama-3" not in vr.UNBOUND_PRODUCT_RULES
    tagged = replace(published.layers[0], product_rules=_RULES)
    ops = build_rank_ops(
        replace(published, layers=(tagged,) + published.layers[1:]),
        0, ph, Shard())
    assert "mlp_mul" in _names(ops)
    assert published.layers[0].product_rules == ()


def test_excluded_neighbors_stay_off_this_table():
    ids = [e["id"] for e in entries()]
    for mid, idx, model_type, arch in _NEAR:
        assert ids.index(mid) == idx
        rel = load_release(get_model(mid).hf_id)
        assert rel["config"]["model_type"] == model_type
        assert rel["config"]["architectures"] == [arch]
        other = get_model(mid)
        if mid.startswith("qwen4-35b"):
            assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES
            assert other.vec_kind == ""
            assert other.layers[0].product_rules == _RULES
        else:
            assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
            if mid in ("qwen3.8-27b", "qwen3.8-27b-fp8", "qwen3.5-9b"):
                assert mid in vr.UNBOUND_PRODUCT_RULES
            else:
                assert mid not in vr.UNBOUND_PRODUCT_RULES
            if mid == "drama-3":
                assert other.vec_kind == ""
                assert all(L.product_rules == () for L in other.layers)
    for mid in _FAMILY_IDS:
        assert get_model(mid).vec_kind == "qwen35_moe"
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

