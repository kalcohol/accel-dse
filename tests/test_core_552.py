"""0.552: audit official Raon1MiniForCausalLM and bind none of the rows.

Phase C would store one product_rules tuple on every main layer.
vec_kind stays empty. product_rule stays empty. The FFN of the one
top-level Raon1MiniForCausalLM row matches
(dense_silu_product, routed_shared_one_silu_product,
shared_one_silu_product): first_k_dense_replace is 1, there is one
shared expert of width 1088, and groups is empty.

hidden_act is situ, not silu. SituAndMul is not silu(gate)*up. The
frozen product rules bill the silu product. kimi_situ bills a
different situ op and does not list this id. The row stays unbound.
No new vec_kind and no new RULES id. UNBOUND_PRODUCT_RULES stays at
40. UNBOUND_MULTI_PRODUCT_RULES stays at 34.

The catalog has one official raon1_mini row. There is no nested
text_config raon, and no VLM wrapper. Nearby catalog rows stay as
they already are.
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
from accel_dse.core.model import RELEASES, from_release, load_release
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "raon-1-mini-preview"
_HF = "KRAFTON/Raon-1-mini-preview"
_IDX = 319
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
    "ernie-4.5-21b-a3b-pt", "ernie-4.5-21b-a3b-base-pt",
    "ernie-4.5-21b-a3b-thinking",
    "longcat-flash-chat", "longcat-flash-thinking",
    "longcat-flash-thinking-2601", "longcat-flash-prover",
    "longcat-flash-thinking-2601-fp8",
    "beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8",
    "step-3.5-flash", "ling-flash-2.0", "mimo-v2-flash", "flint",
    "longcat-flash-omni", "longcat-flash-lite", "longcat-flash-lite-fp8",
}
_NEAR = (
    ("flint", 318, "flint", "FlintForCausalLM"),
    ("qwen3-14b", 320, "qwen3", "Qwen3ForCausalLM"),
)
_SITU = (
    ("kimi-k3", 4, "kimi_k3", "KimiK3ForConditionalGeneration"),
    ("kimi-k3.1-pro", 376, "kimi_k31", "KimiK31ForConditionalGeneration"),
)
_H = 2560
_INNER = 12032
_DE = 1088
_DSH = 1088
_EXP = 128
_TOPK = 6
_DEPTH = 25
_DENSE_N = 1
_MOE_N = _DEPTH - _DENSE_N
_WIDTH = _DENSE_N * _INNER + _MOE_N * (_TOPK * _DE + _DSH)
_HEADS = 40
_HD = 128
_VOCAB = 259840
_CTX = 262144
_MLA = (3, 7, 11, 15, 19, 23, 24)
_RELEASE_FILES = {"KRAFTON__Raon-1-mini-preview.json"}


def _names(ops):
    return [o.name for o in ops]


def _gemms(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt, o.a_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _walk(obj, path=""):
    hits = []
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        if isinstance(mt, str) and "raon1_mini" in mt:
            hits.append((path or "<root>", "model_type", mt))
        if isinstance(arch, list) and any(
                isinstance(a, str) and "Raon1Mini" in a for a in arch):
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
    assert __version__ == "0.567.0"
    assert _WIDTH == 194816
    assert _TOPK * _DE == 6528
    assert _TOPK * _DE + _DSH == 7616
    assert len(_PRIOR) == 37
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == _IDX
    assert _MID not in ids[:60]
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {
        "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
        "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
        }
    assert _MID not in vr.UNBOUND_MULTI_PRODUCT_RULES
    assert _MID not in vr.UNBOUND_PRODUCT_RULES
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
    assert "raon1_mini" not in vr.FROZEN_PRODUCT_KINDS
    assert "raon_situ" not in vr.FROZEN_PRODUCT_KINDS
    assert "kimi_situ" not in vr.FROZEN_PRODUCT_KINDS
    rules, binding = vr.resolve("", "", _RULES)
    assert binding is None
    assert tuple(r.rule_id for r in rules) == _RULES
    files = {
        p.name for p in Path(RELEASES).glob("*.json")
        if "raon1_mini" in p.read_text(encoding="utf-8")
        or "Raon1Mini" in p.read_text(encoding="utf-8")
    }
    assert files == _RELEASE_FILES


def test_census_of_every_raon1_mini_row():
    found = []
    nested = []
    for i, e in enumerate(entries()):
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            hits = _walk(rel)
        if not hits:
            continue
        root = [h for h in hits if h[0] in ("<root>", "config")]
        if root:
            found.append((i, e["id"], e["hf_id"], hits))
        else:
            nested.append((i, e["id"], hits))
    assert [(i, mid) for i, mid, *_rest in found] == [(319, _MID)]
    assert nested == []
    cfg = load_release(_HF)["config"]
    assert cfg["model_type"] == "raon1_mini"
    assert cfg["architectures"] == ["Raon1MiniForCausalLM"]
    assert cfg["hidden_act"] == "situ"
    assert cfg["activation_situ_beta"] == 4.0
    assert cfg["activation_situ_linear_beta"] == 25.0
    assert cfg["hidden_size"] == _H
    assert cfg["intermediate_size"] == _INNER
    assert cfg["moe_intermediate_size"] == _DE
    assert cfg["num_hidden_layers"] == _DEPTH
    assert cfg["first_k_dense_replace"] == _DENSE_N
    assert cfg["moe_layer_freq"] == 1
    assert "mlp_only_layers" not in cfg
    assert cfg["num_experts"] == _EXP
    assert cfg["num_experts_per_token"] == _TOPK
    assert "num_experts_per_tok" not in cfg
    assert cfg["num_shared_experts"] == 1
    assert "shared_expert_intermediate_size" not in cfg
    assert "n_group" not in cfg and "topk_group" not in cfg
    assert "num_nextn_predict_layers" not in cfg
    assert "text_config" not in cfg and "vision_config" not in cfg
    assert found[0][3] == [
        ("config", "model_type", "raon1_mini"),
        ("config", "architectures", ("Raon1MiniForCausalLM",)),
    ]


def test_official_raon_stays_unbound():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    m = get_model(_MID)
    rel = load_release(_HF)
    cfg = rel["config"]
    built = from_release(_MID, _HF, rel, copy.deepcopy(cfg))
    assert cfg["dtype"] == "bfloat16"
    assert "torch_dtype" not in cfg
    assert rel["torch_dtype"] == "bfloat16"
    assert cfg["quantization_config"]["quant_method"] == "mxfp8"
    assert cfg["quantization_config"]["weight_block_size"] == [1, 32]
    assert cfg["quantization_config"]["ignored_layers"] == [
        "lm_head",
        "model.layers.*.self_attn*",
        "model.layers.*.mlp*",
        "model.layers.*.moe.gate*",
        "model.layers.*.moe.shared_experts*",
        "model.layers.*.moe.experts$",
    ]
    assert rel["params_mtp"] == 0 and rel["params_vision"] == 0
    assert rel["bytes_mtp"] == 0
    assert m.vec_kind == "" and built.vec_kind == ""
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16"
    assert m.quantized_release is True
    assert m.vision is None and m.draft == "" and m.draft_dflash2 == ()
    assert m.hidden == _H and m.max_ctx == _CTX and m.vocab == _VOCAB
    assert m.tie_embeddings is False
    assert len(m.layers) == _DEPTH == len(built.layers)
    assert m.mtp_layers == () and built.mtp_layers == ()
    assert m.fmt("mlp").fmt == "bf16" and m.fmt("shared_expert").fmt == "bf16"
    assert m.fmt("expert").fmt == "fp8" and m.fmt("attn").fmt == "bf16"
    assert m.fmt("router").fmt == "bf16"
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.act_fmt_for("mlp") == m.act_fmt
    assert m.act_fmt_for("expert") == m.act_fmt
    assert m.act_fmt_for("shared_expert") == m.act_fmt
    assert m.param_check()["rel_err"] == 0.0
    assert m.release_params == 28783218602
    n_dense = n_moe = n_mla = n_rda = 0
    for i, layer in enumerate(m.layers):
        assert layer.product_rules == () and built.layers[i].product_rules == ()
        assert layer.product_rule == "" and layer.vec_kind == ""
        assert built.layers[i].product_rule == "" and built.layers[i].vec_kind == ""
        ops = build_rank_ops(m, i, one, Shard())
        names = _names(ops)
        assert "mlp_mul" not in names and "situ" not in names
        if i in _MLA:
            n_mla += 1
            assert layer.core.kind == "mla"
        else:
            n_rda += 1
            assert layer.core.kind == "linear" and layer.core.lin == "kda"
        if i < _DENSE_N:
            n_dense += 1
            assert layer.ffn.kind == "dense" and layer.ffn.gated
            assert layer.ffn.d_ff == _INNER and layer.ffn.n_experts == 0
            assert layer.ffn.n_shared == 0 and layer.ffn.groups == ()
            assert [ln.name for ln in layer.ffn_linears] == ["gate_up", "down"]
            assert names.index("mlp.gate_up") < names.index("mlp.down")
            assert names.index("mlp.down") < names.index("act")
            gate_up = next(o for o in ops if o.name == "mlp.gate_up")
            down = next(o for o in ops if o.name == "mlp.down")
            assert gate_up.w_fmt == down.w_fmt == "bf16"
            assert gate_up.a_fmt == down.a_fmt == m.act_fmt
        else:
            n_moe += 1
            assert layer.ffn.kind == "moe" and layer.ffn.gated
            assert layer.ffn.n_experts == _EXP and layer.ffn.top_k == _TOPK
            assert layer.ffn.d_expert == _DE
            assert layer.ffn.n_shared == 1 and layer.ffn.d_shared == _DSH
            assert layer.ffn.groups == () and layer.ffn.latent == 0
            assert [ln.name for ln in layer.ffn_linears] == [
                "router", "shared_gate_up", "shared_down"]
            assert "shared_expert_gate" not in [ln.name for ln in layer.ffn_linears]
            assert vr.expert_failure("", "", layer.ffn, _RULES) == ""
            assert vr.expert_failure(
                "", "", layer.ffn,
                ("dense_silu_product", "routed_plain_silu_product")) != ""
            emit, err = vr.shared_site("", "", "shared_gate_up", layer.ffn, _RULES)
            assert emit is True and err == ""
            assert names.index("expert.gate_up") < names.index("expert.down")
            assert names.index("expert.down") < names.index("expert_act")
            expert = next(o for o in ops if o.name == "expert.gate_up")
            shared = next(o for o in ops if o.name == "moe.shared_gate_up")
            router = next(o for o in ops if o.name == "moe.router")
            assert expert.w_fmt == "fp8" and expert.a_fmt == m.act_fmt
            assert shared.w_fmt == "bf16" and shared.a_fmt == m.act_fmt
            assert router.w_fmt == "bf16" and router.a_fmt == m.act_fmt
            assert next(o for o in ops if o.name == "expert_act").a_fmt == "bf16"
    assert n_dense == _DENSE_N and n_moe == _MOE_N
    assert n_mla == 7 and n_rda == 18
    wide_dense = build_rank_ops(m, 0, ph, Shard())
    wide_moe = build_rank_ops(m, 1, ph, Shard())
    assert "mlp_mul" not in _names(wide_dense)
    assert "mlp_mul" not in _names(wide_moe)
    assert _gemms(wide_dense) == _gemms(build_rank_ops(m, 0, ph, Shard()))
    assert _gemms(wide_moe) == _gemms(build_rank_ops(m, 1, ph, Shard()))


def test_perturbed_configs_do_not_enter_phase_c():
    rel = load_release(_HF)
    cfg = copy.deepcopy(rel["config"])
    published = from_release(_MID, _HF, rel, copy.deepcopy(cfg))
    assert published.vec_kind == ""
    assert all(L.product_rules == () and L.product_rule == ""
               and L.vec_kind == "" for L in published.layers)
    patched = (
        {**cfg, "hidden_act": "silu"},
        {**cfg, "hidden_act": "gelu"},
        {**cfg, "model_type": "llama"},
        {**cfg, "architectures": ["LlamaForCausalLM"]},
        {**cfg, "hidden_size": cfg["hidden_size"] + 1},
        {**cfg, "intermediate_size": cfg["intermediate_size"] + 1},
        {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
        {**cfg, "num_experts": cfg["num_experts"] + 1},
        {**cfg, "num_experts_per_token": cfg["num_experts_per_token"] + 1},
        {**cfg, "first_k_dense_replace": 2},
        {**cfg, "moe_layer_freq": 2},
        {**cfg, "num_shared_experts": 0},
        {**cfg, "n_group": 8},
        {**cfg, "dtype": "float16"},
        {**cfg, "quantization_config": None},
        {**cfg, "activation_situ_beta": 5.0},
        {**cfg, "num_hidden_layers": cfg["num_hidden_layers"] - 1},
    )
    for item in patched:
        try:
            built = from_release(_MID, _HF, rel, item)
        except (ValueError, KeyError, TypeError):
            continue
        assert built.vec_kind == ""
        assert all(L.product_rules == () and L.product_rule == ""
                   and L.vec_kind == "" for L in built.layers)
        assert all(L.product_rules == () for L in built.mtp_layers)
        assert _MID not in vr.UNBOUND_MULTI_PRODUCT_RULES
    tagged = replace(
        published.layers[0], product_rules=_RULES)
    ops = None
    try:
        ops = build_rank_ops(
            replace(published, layers=(tagged,) + published.layers[1:]),
            0, Phase("prefill", 1, 1, 0), Shard())
    except ValueError:
        ops = None
    if ops is not None:
        assert _MID not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert published.layers[0].product_rules == ()


def test_excluded_raon_rows_stay_unbound():
    ids = [e["id"] for e in entries()]
    found = []
    for e in entries():
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            hits = _walk(rel)
        if hits:
            found.append(e["id"])
    assert found == [_MID]
    krafton = [e["id"] for e in entries() if e["hf_id"].startswith("KRAFTON/")]
    assert krafton == [_MID]
    m = get_model(_MID)
    assert all(layer.product_rules == () and layer.product_rule == ""
               and layer.vec_kind == "" for layer in m.layers)
    assert all(layer.product_rules == () for layer in m.mtp_layers)
    for mid, idx, model_type, arch in _NEAR:
        assert ids.index(mid) == idx
        rel = load_release(get_model(mid).hf_id)
        assert rel["config"]["model_type"] == model_type
        assert rel["config"]["architectures"] == [arch]
        if mid == "flint":
            assert mid in vr.UNBOUND_MULTI_PRODUCT_RULES
            assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _RULES
        else:
            assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
            other = get_model(mid)
            assert all(layer.product_rules == () and layer.product_rule == ""
                       for layer in other.layers)
    for mid, idx, model_type, arch in _SITU:
        assert ids.index(mid) == idx
        rel = load_release(get_model(mid).hf_id)
        text = rel["config"]["text_config"]
        assert rel["config"]["model_type"] == model_type
        assert rel["config"]["architectures"] == [arch]
        assert text["model_type"] == "kimi_linear"
        assert text["hidden_act"] == "situ"
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        other = get_model(mid)
        assert all(layer.product_rules == () and layer.product_rule == ""
                   for layer in other.layers)
    assert get_model("kimi-k3").vec_kind == "kimi_situ"


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

