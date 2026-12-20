"""0.548: audit official Atria-Dawn glm_moe_dsa rows and bind none of them.

Phase C would store one product_rules tuple on every main layer.
vec_kind stays empty. product_rule stays empty. The FFN of every
top-level GlmMoeDsaForCausalLM row matches
(dense_silu_product, routed_shared_one_silu_product,
shared_one_silu_product): n_group is 1, so groups is empty, and there
is one shared SwiGLU and no shared_expert_gate. Official FP8 ignore
leaves dense, expert, and shared GEMMs quantized, so mlp_mul matches
act_fmt.

Those seven rows already bill through glm5_swiglu. Allow-row ids
cannot enter UNBOUND_MULTI_PRODUCT_RULES. glm-5, glm-5.2, and glm-5.3
also sit inside the front 60. glm-5.3-flash is glm5_next with a
vision tower. No new vec_kind and no new RULES id.
UNBOUND_PRODUCT_RULES stays at 40. UNBOUND_MULTI_PRODUCT_RULES stays
at 33.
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
from accel_dse.core.ir import Phase, Shard, _mtp_ops, build_rank_ops
from accel_dse.core.model import RELEASES, _tc, from_release, load_release
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_RULES = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_ATRIA = (
    ("atria-dawn", "internlm/Atria-Dawn", 170, "bf16", False),
    ("atria-dawn-fp8", "internlm/Atria-Dawn-FP8", 171, "fp8", True),
)
_FAMILY = (
    ("glm-5.3", "zai-org/GLM-5.3", 0, "fp8", True),
    ("glm-5", "zai-org/GLM-5", 14, "bf16", False),
    ("glm-5.2", "zai-org/GLM-5.2", 15, "bf16", False),
    ("atria-dawn", "internlm/Atria-Dawn", 170, "bf16", False),
    ("atria-dawn-fp8", "internlm/Atria-Dawn-FP8", 171, "fp8", True),
    ("glm-5.1", "zai-org/GLM-5.1", 383, "bf16", False),
    ("glm-5.1-fp8", "zai-org/GLM-5.1-FP8", 384, "fp8", True),
)
_FRONT = frozenset({"glm-5.3", "glm-5", "glm-5.2"})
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
_H = 6144
_INNER = 12288
_DE = 2048
_EXP = 256
_TOPK = 8
_DEPTH = 78
_DENSE_N = 3
_MOE_N = _DEPTH - _DENSE_N
_WIDTH = _DENSE_N * _INNER + _MOE_N * (_TOPK + 1) * _DE
_RELEASE_FILES = {
    "internlm__Atria-Dawn.json",
    "internlm__Atria-Dawn-FP8.json",
    "zai-org__GLM-5.json",
    "zai-org__GLM-5.1.json",
    "zai-org__GLM-5.1-FP8.json",
    "zai-org__GLM-5.2.json",
    "zai-org__GLM-5.3.json",
}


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


def _walk(obj, path=""):
    hits = []
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        if isinstance(mt, str) and "glm_moe_dsa" in mt:
            hits.append((path or "<root>", "model_type", mt))
        if isinstance(arch, list) and any(
                isinstance(a, str) and "GlmMoeDsa" in a for a in arch):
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


def _ignore_names(cfg):
    qc = cfg.get("quantization_config") or {}
    names = qc.get("modules_to_not_convert") or qc.get("ignored_layers") or []
    return list(names)


def _proj_ignored(names):
    keys = ("gate_proj", "up_proj", "down_proj", "gate_up_proj")
    return [n for n in names if any(k in n for k in keys)]


def test_version_catalog_and_tables():
    assert __version__ == "0.581.0"
    assert _WIDTH == 1419264
    assert _TOPK * _DE == 16384
    assert len(_PRIOR) == 37
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx, *_rest in _FAMILY:
        assert ids.index(mid) == idx
        if mid in _FRONT:
            assert idx < 60
        else:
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
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.GLM5_IDS)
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
    assert "glm5_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert "glm_moe_dsa" not in vr.FROZEN_PRODUCT_KINDS
    assert vr.BINDINGS["glm5_swiglu"].rule_ids == _RULES
    rules, binding = vr.resolve("glm5_swiglu", "", ())
    assert binding is not None
    assert tuple(r.rule_id for r in rules) == _RULES
    files = {
        p.name for p in Path(RELEASES).glob("*.json")
        if "glm_moe_dsa" in p.read_text(encoding="utf-8")
        or "GlmMoeDsa" in p.read_text(encoding="utf-8")
    }
    assert files == _RELEASE_FILES


def test_census_of_every_glm_moe_dsa_row():
    found = []
    nested = []
    for i, e in enumerate(entries()):
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            _walk_into = _walk(rel)
            hits = _walk_into
        if not hits:
            continue
        root = [h for h in hits if h[0] in ("<root>", "config")]
        if root:
            found.append((i, e["id"], e["hf_id"], hits))
        else:
            nested.append((i, e["id"], hits))
    assert [(i, mid) for i, mid, *_rest in found] == [
        (0, "glm-5.3"), (14, "glm-5"), (15, "glm-5.2"),
        (170, "atria-dawn"), (171, "atria-dawn-fp8"),
        (383, "glm-5.1"), (384, "glm-5.1-fp8"),
    ]
    assert nested == []
    for _i, mid, hf, hits in found:
        cfg = load_release(hf)["config"]
        assert cfg["model_type"] == "glm_moe_dsa"
        assert cfg["architectures"] == ["GlmMoeDsaForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["hidden_size"] == _H
        assert cfg["intermediate_size"] == _INNER
        assert cfg["moe_intermediate_size"] == _DE
        assert cfg["num_hidden_layers"] == _DEPTH
        assert cfg["first_k_dense_replace"] == _DENSE_N
        assert cfg["moe_layer_freq"] == 1
        assert "mlp_only_layers" not in cfg
        assert cfg["n_routed_experts"] == _EXP
        assert cfg["num_experts_per_tok"] == _TOPK
        assert cfg["n_shared_experts"] == 1
        assert cfg["n_group"] == 1 and cfg["topk_group"] == 1
        assert cfg["num_nextn_predict_layers"] == 1
        assert "text_config" not in cfg and "vision_config" not in cfg
        assert mid in vr.GLM5_IDS
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert hits == [
            ("config", "model_type", "glm_moe_dsa"),
            ("config", "architectures", ("GlmMoeDsaForCausalLM",)),
        ]


def test_official_atria_dawn_keeps_glm5_product_width():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    for mid, hf, idx, act, quant in _ATRIA:
        m = get_model(mid)
        rel = load_release(hf)
        cfg = rel["config"]
        built = from_release(mid, hf, rel, copy.deepcopy(cfg))
        assert [e["id"] for e in entries()].index(mid) == idx
        assert cfg["dtype"] == "bfloat16"
        assert "torch_dtype" not in cfg
        assert m.vec_kind == "glm5_swiglu" and built.vec_kind == "glm5_swiglu"
        assert m.act_fmt == act and m.kv_fmt == "bf16"
        assert m.quantized_release is quant
        assert m.vision is None and m.draft == ""
        assert m.hidden == _H and len(m.layers) == _DEPTH == len(built.layers)
        assert len(m.mtp_layers) == 1 == len(built.mtp_layers)
        assert m.fmt("router").fmt == "bf16"
        if quant:
            assert cfg["quantization_config"]["quant_method"] == "fp8"
            assert cfg["quantization_config"]["activation_scheme"] == "dynamic"
            assert cfg["quantization_config"]["weight_block_size"] == [128, 128]
            assert cfg["quantization_config"]["scale_fmt"] == "ue8m0"
            names = _ignore_names(cfg)
            assert len(names) == 443
            assert _proj_ignored(names) == []
            assert m.fmt("mlp").fmt == "fp8" and m.fmt("expert").fmt == "fp8"
            assert m.fmt("shared_expert").fmt == "fp8"
            roles = rel["roles"]
            assert set(roles["mlp"]) == {"fp8"}
            assert set(roles["expert"]) == {"fp8"}
            assert set(roles["shared_expert"]) == {"fp8"}
        else:
            assert cfg.get("quantization_config") is None
            assert rel.get("quantization_config") is None
            assert m.fmt("mlp").fmt == "bf16" and m.fmt("expert").fmt == "bf16"
            assert m.fmt("shared_expert").fmt == "bf16"
        total = dense_w = routed_w = shared_w = 0
        n_dense = n_moe = 0
        for i, layer in enumerate(m.layers):
            assert layer.vec_kind == "glm5_swiglu"
            assert layer.product_rules == () and layer.product_rule == ""
            assert built.layers[i].vec_kind == "glm5_swiglu"
            assert built.layers[i].product_rules == ()
            ops = build_rank_ops(m, i, one, Shard())
            bare = build_rank_ops(_bare(m), i, one, Shard())
            assert _gemms(ops) == _gemms(bare)
            muls = [o for o in ops if o.name == "mlp_mul"]
            names = _names(ops)
            if i < _DENSE_N:
                n_dense += 1
                assert layer.ffn.kind == "dense" and layer.ffn.gated
                assert layer.ffn.d_ff == _INNER and layer.ffn.n_experts == 0
                assert layer.ffn.n_shared == 0 and layer.ffn.groups == ()
                assert [ln.name for ln in layer.ffn_linears] == ["gate_up", "down"]
                assert len(muls) == 1 and muls[0].vec == _INNER
                assert muls[0].a_fmt == m.act_fmt
                assert names.index("mlp.gate_up") < names.index("act")
                assert names.index("act") < names.index("mlp_mul") < names.index("mlp.down")
                dense_w += muls[0].vec
            else:
                n_moe += 1
                assert layer.ffn.kind == "moe" and layer.ffn.gated
                assert layer.ffn.n_experts == _EXP and layer.ffn.top_k == _TOPK
                assert layer.ffn.d_expert == _DE
                assert layer.ffn.n_shared == 1 and layer.ffn.d_shared == _DE
                assert layer.ffn.groups == () and layer.ffn.latent == 0
                assert [ln.name for ln in layer.ffn_linears] == [
                    "router", "shared_gate_up", "shared_down"]
                assert "shared_expert_gate" not in [ln.name for ln in layer.ffn_linears]
                assert vr.expert_failure("glm5_swiglu", "", layer.ffn, ()) == ""
                assert vr.expert_failure(
                    "", "", layer.ffn,
                    ("dense_silu_product", "routed_plain_silu_product")) != ""
                assert len(muls) == 2
                shared, routed = muls
                assert shared.vec == _DE and routed.vec == _TOPK * _DE
                assert shared.a_fmt == routed.a_fmt == m.act_fmt
                act_at = names.index("expert_act")
                routed_at = names.index("mlp_mul", act_at)
                assert names.index("expert.gate_up") < act_at < routed_at
                assert routed_at < names.index("expert.down")
                assert next(o for o in ops if o.name == "expert_act").a_fmt == "bf16"
                shared_w += shared.vec
                routed_w += routed.vec
            total += sum(o.vec for o in muls)
        assert n_dense == _DENSE_N and n_moe == _MOE_N
        assert dense_w == _DENSE_N * _INNER
        assert shared_w == _MOE_N * _DE
        assert routed_w == _MOE_N * _TOPK * _DE
        assert total == _WIDTH
        mtp = m.mtp_layers[0]
        assert mtp.vec_kind == "" and mtp.product_rules == () and mtp.product_rule == ""
        assert mtp.ffn.kind == "moe" and mtp.ffn.n_shared == 1
        assert built.mtp_layers[0].product_rules == ()
        assert "mlp_mul" not in _names(_mtp_ops(m, one, Shard()))
        wide_dense = build_rank_ops(m, 0, ph, Shard())
        wide_moe = build_rank_ops(m, _DENSE_N, ph, Shard())
        assert _gemms(wide_dense) == _gemms(build_rank_ops(_bare(m), 0, ph, Shard()))
        assert _gemms(wide_moe) == _gemms(build_rank_ops(_bare(m), _DENSE_N, ph, Shard()))
        assert [o.vec for o in wide_dense if o.name == "mlp_mul"] == [16 * _INNER]
        assert [o.vec for o in wide_moe if o.name == "mlp_mul"] == [
            16 * _DE, 16 * _TOPK * _DE]


def test_family_rows_keep_allow_row_and_flash_stays_unbound():
    one = Phase("prefill", 1, 1, 0)
    ids = [e["id"] for e in entries()]
    for mid, hf, idx, act, quant in _FAMILY:
        m = get_model(mid)
        rel = load_release(hf)
        assert ids.index(mid) == idx
        assert m.vec_kind == "glm5_swiglu" and m.act_fmt == act
        assert m.quantized_release is quant
        assert all(L.vec_kind == "glm5_swiglu" and L.product_rules == ()
                   and L.product_rule == "" for L in m.layers)
        assert m.mtp_layers[0].vec_kind == "" and m.mtp_layers[0].product_rules == ()
        total = 0
        for i, _layer in enumerate(m.layers):
            ops = build_rank_ops(m, i, one, Shard())
            muls = [o for o in ops if o.name == "mlp_mul"]
            assert muls and all(o.a_fmt == act for o in muls)
            total += sum(o.vec for o in muls)
        assert total == _WIDTH
        if quant:
            names = _ignore_names(rel["config"])
            assert _proj_ignored(names) == []
            assert m.fmt("mlp").fmt == "fp8" and m.fmt("expert").fmt == "fp8"
            moe = build_rank_ops(m, _DENSE_N, one, Shard())
            by = {o.name: o for o in moe}
            assert by["expert.gate_up"].a_fmt == "fp8"
            assert by["expert.gate_up"].w_fmt == "fp8"
            assert by["moe.shared_gate_up"].a_fmt == "fp8"
            assert by["mlp_mul"].a_fmt == "fp8"
            assert by["moe.router"].w_fmt == "bf16"
        else:
            assert rel["config"].get("quantization_config") is None
    flash = get_model("glm-5.3-flash")
    assert ids.index("glm-5.3-flash") == 1
    vcfg = load_release(flash.hf_id)["config"]
    assert vcfg["model_type"] == "glm5_next"
    assert vcfg["architectures"] == ["Glm5NextForConditionalGeneration"]
    assert vcfg["text_config"]["model_type"] == "glm5_next_text"
    assert flash.vision is not None
    assert flash.vec_kind == ""
    assert "glm-5.3-flash" not in vr.GLM5_IDS
    assert "glm-5.3-flash" not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert all(L.product_rules == () and L.product_rule == "" and L.vec_kind == ""
               for L in flash.layers)
    names = _names(build_rank_ops(flash, 3, one, Shard()))
    assert "mlp_mul" not in names


def test_perturbed_configs_do_not_enter_phase_c():
    ph = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx, _act, quant in _ATRIA:
        rel = load_release(hf)
        cfg = _tc(rel["config"])
        published = from_release(mid, hf, rel, copy.deepcopy(cfg))
        assert published.vec_kind == "glm5_swiglu"
        assert published.layers[0].product_rules == ()
        identity = (
            ({**cfg, "hidden_act": "gelu"}, "glm5 swiglu hidden_act is not silu"),
            ({**cfg, "model_type": "llama"}, "glm5 swiglu model_type is not glm_moe_dsa"),
            ({**cfg, "architectures": ["LlamaForCausalLM"]},
             "glm5 swiglu architecture is not glm_moe_dsa"),
            ({**cfg, "n_group": 8}, "glm5 swiglu groups are not one"),
            ({**cfg, "topk_group": 4}, "glm5 swiglu groups are not one"),
        )
        for patched, message in identity:
            try:
                from_release(mid, hf, rel, patched)
                raise AssertionError(message)
            except ValueError as exc:
                assert str(exc) == message, (message, str(exc))
        geometry = (
            {**cfg, "hidden_size": cfg["hidden_size"] + 1},
            {**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
            {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
            {**cfg, "n_routed_experts": cfg["n_routed_experts"] + 1},
            {**cfg, "num_experts_per_tok": cfg["num_experts_per_tok"] + 1},
            {**cfg, "first_k_dense_replace": 1},
            {**cfg, "n_shared_experts": 0},
            {**cfg, "moe_layer_freq": 2},
        )
        for patched in geometry:
            try:
                built = from_release(mid, hf, rel, patched)
            except ValueError:
                continue
            assert built.vec_kind == ""
            assert all(L.product_rules == () and L.product_rule == ""
                       and L.vec_kind == "" for L in built.layers)
            assert all(L.product_rules == () for L in built.mtp_layers)
        if quant:
            qc = copy.deepcopy(cfg["quantization_config"])
            qc["modules_to_not_convert"] = list(qc["modules_to_not_convert"]) + [
                "model.layers.3.mlp.experts.0.gate_proj"]
            try:
                built = from_release(mid, hf, rel, {**cfg, "quantization_config": qc})
            except ValueError:
                built = None
            if built is not None:
                assert built.layers[0].product_rules == ()
                assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        m = get_model(mid)
        dense = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
        try:
            build_rank_ops(replace(m, layers=(dense,) + m.layers[1:]), 0, ph, Shard())
            raise AssertionError("ungated dense accepted")
        except ValueError as exc:
            assert str(exc) == "glm5 swiglu mlp is not gate_up then down"
        src = m.layers[_DENSE_N]
        ungated = replace(src, ffn=replace(src.ffn, gated=False))
        layers = m.layers[:_DENSE_N] + (ungated,) + m.layers[_DENSE_N + 1:]
        try:
            build_rank_ops(replace(m, layers=layers), _DENSE_N, ph, Shard())
            raise AssertionError("ungated moe accepted")
        except ValueError as exc:
            assert str(exc) in (
                "glm5 swiglu expert is not swiglu",
                "glm5 swiglu shared expert is not swiglu",
            )


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

