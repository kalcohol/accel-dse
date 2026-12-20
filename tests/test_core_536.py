"""0.536: audit official glm4_moe rows and bind none of them.

Phase C would store one product_rules tuple on every main layer.
vec_kind stays empty. product_rule stays empty. The FFN of every
top-level Glm4MoeForCausalLM row matches
(dense_silu_product, routed_shared_one_silu_product,
shared_one_silu_product): n_group is 1, so groups is empty, and there
is one shared SwiGLU and no shared_expert_gate. ir.py bills the dense
rule only on dense layers and the two MoE rules only on MoE layers.

glm-4.5, glm-4.5-air, and glm-4.6 sit inside the front 60. Tagging
them would move the stage and pipe fingerprints, so they stay
untagged. glm-4.7 and glm-4.7-fp8 stay on the 0.518 binding.
glm-4.7-flash is glm4_moe_lite. GLM-5 rows are glm_moe_dsa.
No new vec_kind and no new RULES id. UNBOUND_PRODUCT_RULES stays at
40. UNBOUND_MULTI_PRODUCT_RULES stays at 25.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import RELEASES, _tc, from_release, load_release
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_RULES = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_FRONT = (
    ("glm-4.5", "zai-org/GLM-4.5", 16, 3, 89, 12288, 1536, 160, 8, 1_267_200),
    ("glm-4.5-air", "zai-org/GLM-4.5-Air", 17, 1, 45, 10944, 1408, 128, 8, 581_184),
    ("glm-4.6", "zai-org/GLM-4.6", 18, 3, 89, 12288, 1536, 160, 8, 1_267_200),
)
_BOUND = (
    ("glm-4.7", "zai-org/GLM-4.7", 385, "bf16", 1_267_200),
    ("glm-4.7-fp8", "zai-org/GLM-4.7-FP8", 386, "fp8", 1_267_200),
)
_FLASH = ("glm-4.7-flash", "zai-org/GLM-4.7-Flash", 330, 363_520)
_GLM5 = (
    "glm-5", "glm-5.2", "glm-5.1", "glm-5.1-fp8", "glm-5.3",
    "atria-dawn", "atria-dawn-fp8",
)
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
    "step-3.5-flash",
    "ling-flash-2.0",
    "mimo-v2-flash",
    "flint",
    "longcat-flash-omni", "longcat-flash-lite", "longcat-flash-lite-fp8",
}
_RELEASE_FILES = {
    "zai-org__GLM-4.5.json",
    "zai-org__GLM-4.5-Air.json",
    "zai-org__GLM-4.6.json",
    "zai-org__GLM-4.7.json",
    "zai-org__GLM-4.7-FP8.json",
    "zai-org__GLM-4.7-Flash.json",
}


def _names(ops):
    return [o.name for o in ops]


def _gemms(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt, o.a_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _tagged(m):
    return replace(m, layers=tuple(replace(L, product_rules=_RULES) for L in m.layers))


def _walk(obj, path=""):
    hits = []
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        if isinstance(mt, str) and "glm4_moe" in mt:
            hits.append((path or "<root>", "model_type", mt))
        if isinstance(arch, list) and any(isinstance(a, str) and "Glm4Moe" in a for a in arch):
            hits.append((path or "<root>", "architectures", tuple(arch)))
        for key, val in obj.items():
            if key in ("model_type", "architectures"):
                continue
            child = f"{path}.{key}" if path else key
            hits.extend(_walk(val, child))
    elif isinstance(obj, list):
        for i, val in enumerate(obj):
            if isinstance(val, (dict, list)):
                hits.extend(_walk(val, f"{path}[{i}]"))
    return hits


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
    assert __version__ == "0.573.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx, *_rest in _FRONT:
        assert ids.index(mid) == idx
        assert idx < 60
    for mid, _hf, idx, *_rest in _BOUND:
        assert ids.index(mid) == idx
        assert idx >= 60
    assert ids.index(_FLASH[0]) == _FLASH[2]
    assert _FLASH[2] >= 60
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {
        "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
        "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
        }
    for mid, *_rest in _FRONT:
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert mid not in vr.GLM5_IDS
    for mid, *_rest in _BOUND:
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert mid not in vr.GLM5_IDS
    assert vr.UNBOUND_MULTI_PRODUCT_RULES[_FLASH[0]] == _RULES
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
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert "glm4_moe" not in vr.FROZEN_PRODUCT_KINDS
    assert "glm4_moe_lite" not in vr.FROZEN_PRODUCT_KINDS
    assert "glm4_swiglu" not in vr.FROZEN_PRODUCT_KINDS
    rules, binding = vr.resolve("", "", _RULES)
    assert binding is None
    assert tuple(r.rule_id for r in rules) == _RULES
    files = {
        p.name for p in Path(RELEASES).glob("*.json")
        if "glm4_moe" in p.read_text(encoding="utf-8") or "Glm4Moe" in p.read_text(encoding="utf-8")
    }
    assert files == _RELEASE_FILES


def test_census_of_every_glm4_moe_row():
    top = []
    lite = []
    other = []
    for i, e in enumerate(entries()):
        rel = load_release(e["release"])
        assert rel is not None
        hits = _walk(rel["config"])
        if not hits:
            continue
        kinds = {h[2] if h[1] == "model_type" else h[2][0] for h in hits}
        row = (i, e["id"], e["hf_id"], rel["config"].get("model_type"), tuple(hits))
        if any(k == "glm4_moe" or k == "Glm4MoeForCausalLM" for k in kinds):
            top.append(row)
        elif any(k == "glm4_moe_lite" or k == "Glm4MoeLiteForCausalLM" for k in kinds):
            lite.append(row)
        else:
            other.append(row)
    assert [(i, mid) for i, mid, *_rest in top] == [
        (16, "glm-4.5"), (17, "glm-4.5-air"), (18, "glm-4.6"),
        (385, "glm-4.7"), (386, "glm-4.7-fp8"),
    ]
    assert [(i, mid) for i, mid, *_rest in lite] == [(330, "glm-4.7-flash")]
    assert other == []
    for _i, mid, hf, mt, hits in top:
        assert mt == "glm4_moe"
        assert hits == (
            ("<root>", "model_type", "glm4_moe"),
            ("<root>", "architectures", ("Glm4MoeForCausalLM",)),
        )
        cfg = load_release(hf)["config"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["n_group"] == 1 and cfg["topk_group"] == 1
        assert cfg["n_shared_experts"] == 1
        assert cfg["architectures"] == ["Glm4MoeForCausalLM"]
        assert "text_config" not in cfg and "vision_config" not in cfg
    flash = get_model("glm-4.7-flash")
    assert flash.hf_id == _FLASH[1]
    rel = load_release(flash.hf_id)
    assert rel["config"]["model_type"] == "glm4_moe_lite"
    assert rel["config"]["architectures"] == ["Glm4MoeLiteForCausalLM"]
    for mid in _GLM5:
        cfg = load_release(get_model(mid).hf_id)["config"]
        assert cfg["model_type"] == "glm_moe_dsa"
        assert cfg["architectures"] == ["GlmMoeDsaForCausalLM"]
        assert mid in vr.GLM5_IDS
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
    vl = get_model("glm-5.3-flash")
    assert vl.vision is not None
    vcfg = load_release(vl.hf_id)["config"]
    assert vcfg["model_type"] == "glm5_next"
    assert vcfg["architectures"] == ["Glm5NextForConditionalGeneration"]
    assert "glm4_moe" not in json.dumps(vcfg)


def test_front60_rows_match_the_tuple_and_stay_unbound():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    for mid, hf, idx, n_dense, n_moe, inner, de, n_exp, topk, width in _FRONT:
        assert n_dense * inner + n_moe * (topk + 1) * de == width
        m = get_model(mid)
        rel = load_release(hf)
        cfg = rel["config"]
        built = from_release(mid, hf, rel, _tc(cfg))
        assert [e["id"] for e in entries()].index(mid) == idx
        assert m.vec_kind == "" and built.vec_kind == ""
        assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and not m.quantized_release
        assert m.vision is None and len(m.mtp_layers) == 1 == len(built.mtp_layers)
        assert cfg.get("quantization_config") is None and rel.get("quantization_config") is None
        assert {m.fmt(r).fmt for r in ("mlp", "expert", "shared_expert", "attn")} == {"bf16"}
        assert all(L.product_rules == () and L.product_rule == "" and L.vec_kind == ""
                   for L in m.layers)
        assert all(L.product_rules == () and L.product_rule == "" for L in built.layers)
        assert m.mtp_layers[0].product_rules == () and built.mtp_layers[0].product_rules == ()
        assert sum(L.ffn.kind == "dense" for L in m.layers) == n_dense
        assert sum(L.ffn.kind == "moe" for L in m.layers) == n_moe
        dense_w = routed_w = shared_w = 0
        tagged = _tagged(m)
        for i, L in enumerate(m.layers):
            bare = build_rank_ops(m, i, one, Shard())
            ops = build_rank_ops(tagged, i, one, Shard())
            assert _gemms(ops) == _gemms(bare)
            assert "mlp_mul" not in _names(bare)
            f = L.ffn
            muls = [o for o in ops if o.name == "mlp_mul"]
            if i < n_dense:
                assert f.kind == "dense" and f.gated and f.d_ff == inner
                assert f.n_experts == 0 and f.n_shared == 0 and f.groups == ()
                assert [ln.name for ln in L.ffn_linears] == ["gate_up", "down"]
                assert len(muls) == 1 and muls[0].vec == inner and muls[0].a_fmt == "bf16"
                dense_w += muls[0].vec
            else:
                assert (f.kind == "moe" and f.gated and f.d_ff == 0 and f.n_experts == n_exp
                        and f.top_k == topk and f.d_expert == de and f.n_shared == 1
                        and f.d_shared == de and f.groups == () and f.zero_experts == 0
                        and not f.latent and not f.expert_role)
                assert [ln.name for ln in L.ffn_linears] == ["router", "shared_gate_up", "shared_down"]
                assert "shared_expert_gate" not in [ln.name for ln in L.ffn_linears]
                assert vr.expert_failure("", "", f, _RULES) == ""
                assert vr.expert_failure("", "", f, ("dense_silu_product", "routed_plain_silu_product")) != ""
                assert len(muls) == 2
                shared, routed = muls
                assert shared.vec == de and routed.vec == topk * de
                assert shared.a_fmt == routed.a_fmt == "bf16"
                routed_w += routed.vec
                shared_w += shared.vec
                assert next(o for o in ops if o.name == "expert_act").a_fmt == "bf16"
        assert dense_w == n_dense * inner
        assert routed_w == n_moe * topk * de
        assert shared_w == n_moe * de
        assert dense_w + routed_w + shared_w == width
        assert "mlp_mul" not in _names(build_rank_ops(m, 0, ph, Shard(), layer=m.mtp_layers[0]))
        wide = build_rank_ops(tagged, n_dense, ph, Shard())
        assert _gemms(wide) == _gemms(build_rank_ops(m, n_dense, ph, Shard()))
        assert [o.vec for o in wide if o.name == "mlp_mul"] == [16 * de, 16 * topk * de]
        if mid == "glm-4.5":
            assert entries()[idx]["merged_into"] == "glm-4.6"
            assert entries()[idx]["listed"] is False


def test_bound_glm4_moe_rows_keep_their_widths():
    one = Phase("prefill", 1, 1, 0)
    for mid, hf, idx, act, width in _BOUND:
        m = get_model(mid)
        rel = load_release(hf)
        assert [e["id"] for e in entries()].index(mid) == idx
        assert m.vec_kind == "" and m.act_fmt == act
        assert all(L.product_rules == _RULES and L.product_rule == "" and L.vec_kind == ""
                   for L in m.layers)
        assert m.mtp_layers[0].product_rules == ()
        total = 0
        for i, L in enumerate(m.layers):
            ops = build_rank_ops(m, i, one, Shard())
            bare = build_rank_ops(replace(m, layers=tuple(
                replace(x, product_rules=()) for x in m.layers)), i, one, Shard())
            assert _gemms(ops) == _gemms(bare)
            muls = [o for o in ops if o.name == "mlp_mul"]
            assert muls and all(o.a_fmt == act for o in muls)
            total += sum(o.vec for o in muls)
            if L.ffn.kind == "moe":
                assert next(o for o in ops if o.name == "expert_act").a_fmt == "bf16"
        assert total == width
        if mid == "glm-4.7-fp8":
            roles = rel["roles"]
            assert set(roles["expert"]) == {"fp8"}
            assert set(roles["mlp"]) == {"fp8"}
            assert set(roles["shared_expert"]) == {"fp8"}
            assert set(roles["embed"]) == {"bf16"}
            assert set(roles["lm_head"]) == {"bf16"}
            moe = build_rank_ops(m, 3, one, Shard())
            by = {o.name: o for o in moe}
            assert by["expert.gate_up"].a_fmt == "fp8" and by["expert.gate_up"].w_fmt == "fp8"
            assert by["moe.shared_gate_up"].a_fmt == "fp8"
            assert by["mlp_mul"].a_fmt == "fp8"
            assert by["moe.router"].w_fmt == "bf16"
        else:
            assert rel.get("quantization_config") is None
            assert m.fmt("expert").fmt == "bf16" and m.fmt("mlp").fmt == "bf16"
    flash = get_model(_FLASH[0])
    assert flash.act_fmt == "bf16" and not flash.quantized_release
    total = 0
    for i, L in enumerate(flash.layers):
        assert L.product_rules == _RULES and L.product_rule == ""
        total += sum(o.vec for o in build_rank_ops(flash, i, one, Shard()) if o.name == "mlp_mul")
    assert total == _FLASH[3]
    assert flash.mtp_layers[0].product_rules == ()


def test_perturbed_configs_do_not_gain_rules():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, n_dense, *_rest in _FRONT:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        published = from_release(mid, hf, rel, cfg)
        assert published.layers[0].product_rules == ()
        assert published.layers[n_dense].ffn.groups == ()
        cases = (
            {**cfg, "hidden_act": "gelu"},
            {**cfg, "model_type": "llama"},
            {**cfg, "model_type": "glm4_moe_lite"},
            {**cfg, "architectures": ["LlamaForCausalLM"]},
            {**cfg, "n_group": 8, "topk_group": 4},
            {**cfg, "n_shared_experts": 0},
            {**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
            {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
            {**cfg, "first_k_dense_replace": 0},
            {**cfg, "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic"}},
            {**cfg, "torch_dtype": "float16"},
        )
        for patched in cases:
            try:
                built = from_release(mid, hf, rel, patched)
            except ValueError:
                continue
            assert all(L.product_rules == () and L.product_rule == "" and L.vec_kind == ""
                       for L in built.layers)
            assert all(L.product_rules == () for L in built.mtp_layers)
        grouped = from_release(mid, hf, rel, {**cfg, "n_group": 8, "topk_group": 4})
        moe = next(L for L in grouped.layers if L.ffn.kind == "moe")
        assert moe.ffn.groups == (8, 4)
        assert moe.product_rules == ()
        assert vr.expert_failure("", "", moe.ffn, _RULES) == "routed silu product is not swiglu"
        bad = replace(grouped, layers=tuple(replace(L, product_rules=_RULES) for L in grouped.layers))
        try:
            build_rank_ops(bad, n_dense, ph, Shard())
            raise AssertionError("grouped moe accepted the shared-one rule")
        except ValueError as exc:
            assert str(exc) == "routed silu product is not swiglu"
        m = get_model(mid)
        dense = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False), product_rules=_RULES)
        layers = (dense,) + tuple(replace(L, product_rules=_RULES) for L in m.layers[1:])
        try:
            build_rank_ops(replace(m, layers=layers), 0, ph, Shard())
            raise AssertionError("ungated dense accepted")
        except ValueError as exc:
            assert str(exc) == "dense silu product is not gate_up then down"
        src = m.layers[n_dense]
        ungated = replace(src, ffn=replace(src.ffn, gated=False), product_rules=_RULES)
        moe_layers = tuple(replace(L, product_rules=_RULES) for L in m.layers)
        moe_layers = moe_layers[:n_dense] + (ungated,) + moe_layers[n_dense + 1:]
        try:
            build_rank_ops(replace(m, layers=moe_layers), n_dense, ph, Shard())
            raise AssertionError("ungated moe accepted")
        except ValueError as exc:
            assert str(exc) == "shared silu product is not swiglu"


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
