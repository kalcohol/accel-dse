"""0.556: audit official Qwen3-Omni-30B-A3B rows and bind none.

Phase C would store one product_rules tuple on every main layer.
vec_kind stays empty. product_rule stays empty. product_rules needs
at least two rule ids. The Thinker text stack is 48 routed SwiGLU
MoE layers with no shared expert and no dense prefix, so the only
matching frozen rule is routed_plain_silu_product. That is a
single-rule bill. UNBOUND_PRODUCT_RULES stays at 40, so the rows
cannot enter that table either.

The catalog has three top-level Qwen3OmniMoeForConditionalGeneration
rows. Index-Echo reuses only the AuT encoder. Vision is
gelu_pytorch_tanh and AuT is gelu; neither tower is a catalog layer.
Instruct Talker is a sidecar MoE with one shared expert.
UNBOUND_MULTI_PRODUCT_RULES stays at 34.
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
from accel_dse.core.qwen3_omni import (
    _talker_model, code2wav_ops, code_predictor_ops, talker_ops)
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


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
_TOP = (
    ("qwen3-omni-30b-a3b", "Qwen/Qwen3-Omni-30B-A3B-Instruct", 246, True),
    ("qwen3-omni-30b-a3b-thinking", "Qwen/Qwen3-Omni-30B-A3B-Thinking", 247, False),
    ("qwen3-omni-30b-a3b-captioner", "Qwen/Qwen3-Omni-30B-A3B-Captioner", 248, False),
)
_FAMILY = tuple(mid for mid, *_rest in _TOP)
_NESTED_AUDIO = (
    ("index-echo-s2st-2b", "IndexTeam/Index-Echo-S2ST-2B", 277),
    ("index-echo-s2st-9b", "IndexTeam/Index-Echo-S2ST-9B", 278),
)
_NEAR = (
    ("qwen2.5-omni-3b", 245, "qwen2_5_omni", "Qwen2_5OmniModel"),
    ("moss-tts", 249, "moss_tts_delay", "MossTTSDelayModel"),
    ("qwen3-asr-1.7b", 227, "qwen3_asr", "Qwen3ASRForConditionalGeneration"),
    ("qwen3-vl-30b-a3b", 335, "qwen3_vl_moe", "Qwen3VLMoeForConditionalGeneration"),
    ("qwen3-30b-a3b", 22, "qwen3_moe", "Qwen3MoeForCausalLM"),
)
_RELEASE_FILES = {
    "IndexTeam__Index-Echo-S2ST-2B.json",
    "IndexTeam__Index-Echo-S2ST-9B.json",
    "Qwen__Qwen3-Omni-30B-A3B-Captioner.json",
    "Qwen__Qwen3-Omni-30B-A3B-Instruct.json",
    "Qwen__Qwen3-Omni-30B-A3B-Thinking.json",
}
_H = 2048
_DE = 768
_EXP = 128
_TOPK = 8
_DEPTH = 48
_WIDTH = _DEPTH * _TOPK * _DE
_HEADS = 32
_KV = 4
_HD = 128
_VOCAB = 152064
_VISION = 1186558576
_AUT = 647927168
_PLAIN = "routed_plain_silu_product"
_SHARED_RULES = (
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_TALKER_H = 1024
_TALKER_LAYERS = 20
_TALKER_DE = 384
_TALKER_TOPK = 6
_TALKER_DSH = 768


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
        if isinstance(mt, str) and "qwen3_omni" in mt:
            hits.append((path or "<root>", "model_type", mt))
        if isinstance(arch, list) and any(
                isinstance(a, str) and "Qwen3Omni" in a for a in arch):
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


def _unbound(m):
    assert m.vec_kind == ""
    assert all(L.product_rules == () and L.product_rule == ""
               and L.vec_kind == "" for L in m.layers)
    assert all(L.product_rules == () and L.product_rule == ""
               and L.vec_kind == "" for L in m.mtp_layers)


def _text(cfg):
    return cfg["thinker_config"]["text_config"]


def test_version_catalog_and_tables():
    assert __version__ == "0.571.0"
    assert _WIDTH == 294912
    assert len(_PRIOR) == 37
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx, _talker in _TOP:
        assert ids.index(mid) == idx
        assert mid not in ids[:60]
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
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
    assert "qwen3_omni" not in vr.FROZEN_PRODUCT_KINDS
    assert "qwen3_omni_moe" not in vr.FROZEN_PRODUCT_KINDS
    try:
        vr.resolve("", "", (_PLAIN,))
        raise AssertionError("product_rules accepted a single rule")
    except ValueError as exc:
        assert str(exc) == "product_rules needs at least two rules"
    files = {
        p.name for p in Path(RELEASES).glob("*.json")
        if "qwen3_omni" in p.read_text(encoding="utf-8")
        or "Qwen3Omni" in p.read_text(encoding="utf-8")
    }
    assert files == _RELEASE_FILES


def test_census_of_every_qwen3_omni_row():
    found_top = []
    found_nested = []
    for i, e in enumerate(entries()):
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            hits = _walk(rel)
        if not hits:
            continue
        root = [h for h in hits if h[0] in ("<root>", "config")]
        nested_audio = [h for h in hits if h[0] == "config.audio_config"]
        if root and any(h[2] == "qwen3_omni_moe" or h[2] == (
                "Qwen3OmniMoeForConditionalGeneration",) for h in root):
            found_top.append((i, e["id"], e["hf_id"], hits))
        elif nested_audio:
            found_nested.append((i, e["id"], e["hf_id"], hits))
        else:
            raise AssertionError((e["id"], hits))
    assert [(i, mid) for i, mid, *_rest in found_top] == [
        (idx, mid) for mid, _hf, idx, _talker in _TOP]
    assert [(i, mid) for i, mid, *_rest in found_nested] == [
        (idx, mid) for mid, _hf, idx in _NESTED_AUDIO]
    for mid, hf, _idx, talker in _TOP:
        cfg = load_release(hf)["config"]
        text = _text(cfg)
        vision = cfg["thinker_config"]["vision_config"]
        audio = cfg["thinker_config"]["audio_config"]
        assert cfg["model_type"] == "qwen3_omni_moe"
        assert cfg["architectures"] == ["Qwen3OmniMoeForConditionalGeneration"]
        assert cfg["dtype"] == "bfloat16"
        assert "quantization_config" not in cfg or cfg["quantization_config"] is None
        assert cfg["enable_audio_output"] is talker
        assert cfg["thinker_config"]["model_type"] == "qwen3_omni_moe_thinker"
        assert text["model_type"] == "qwen3_omni_moe_text"
        assert text["hidden_act"] == "silu"
        assert text["hidden_size"] == _H
        assert text["num_hidden_layers"] == _DEPTH
        assert text["num_experts"] == _EXP
        assert text["num_experts_per_tok"] == _TOPK
        assert text["moe_intermediate_size"] == _DE
        assert text["intermediate_size"] == _DE
        assert text["shared_expert_intermediate_size"] == 0
        assert text["decoder_sparse_step"] == 1
        assert text["mlp_only_layers"] == []
        assert "first_k_dense_replace" not in text
        assert "n_group" not in text and "topk_group" not in text
        assert "num_nextn_predict_layers" not in text
        assert vision["model_type"] == "qwen3_omni_moe_vision_encoder"
        assert vision["hidden_act"] == "gelu_pytorch_tanh"
        assert vision["depth"] == 27
        assert vision["hidden_size"] == 1152
        assert vision["intermediate_size"] == 4304
        assert vision["deepstack_visual_indexes"] == [8, 16, 24]
        assert audio["model_type"] == "qwen3_omni_moe_audio_encoder"
        assert audio["activation_function"] == "gelu"
        assert audio["encoder_layers"] == 32
        assert audio["d_model"] == 1280
        if talker:
            talk = cfg["talker_config"]
            ttext = talk["text_config"]
            pred = talk["code_predictor_config"]
            c2 = cfg["code2wav_config"]
            assert talk["model_type"] == "qwen3_omni_moe_talker"
            assert ttext["hidden_act"] == "silu"
            assert ttext["hidden_size"] == _TALKER_H
            assert ttext["num_hidden_layers"] == _TALKER_LAYERS
            assert ttext["num_experts"] == 128
            assert ttext["num_experts_per_tok"] == _TALKER_TOPK
            assert ttext["moe_intermediate_size"] == _TALKER_DE
            assert ttext["shared_expert_intermediate_size"] == _TALKER_DSH
            assert pred["model_type"] == "qwen3_omni_moe_talker_code_predictor"
            assert pred["hidden_act"] == "silu"
            assert pred["hidden_size"] == 1024
            assert pred["intermediate_size"] == 3072
            assert pred["num_hidden_layers"] == 5
            assert c2["hidden_act"] == "silu"
            assert c2["hidden_size"] == 1024
            assert c2["num_hidden_layers"] == 8
        else:
            assert "talker_config" not in cfg
            assert "code2wav_config" not in cfg
    for mid, hf, _idx in _NESTED_AUDIO:
        cfg = load_release(hf)["config"]
        assert cfg["model_type"] == "index_echo_s2st"
        assert cfg["architectures"] == ["DubbingBridgeModel"]
        assert cfg["audio_config"]["model_type"] == "qwen3_omni_moe_audio_encoder"
        assert cfg["text_config"]["model_type"] == "qwen3_5_text"


def test_official_omni_rows_stay_unbound():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    for mid, hf, _idx, talker in _TOP:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
        _unbound(m)
        _unbound(built)
        assert m.hf_id == hf
        assert m.hidden == _H
        assert m.vocab == _VOCAB
        assert m.tie_embeddings is False
        assert len(m.layers) == _DEPTH == len(built.layers)
        assert m.mtp_layers == () and built.mtp_layers == ()
        assert m.draft == ""
        assert m.act_fmt == "bf16" and m.kv_fmt == "bf16"
        assert m.quantized_release is False
        assert m.fmt("expert").fmt == "bf16" and m.fmt("attn").fmt == "bf16"
        assert m.fmt("router").fmt == "bf16"
        assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
        assert m.vision is not None
        assert m.vision.params == _VISION
        assert m.vision.audio is not None
        assert m.vision.audio.kind == "aut"
        assert m.vision.audio.params == _AUT
        assert m.vision.depth == 27
        assert rel["params_vision"] == _VISION
        assert rel["params_llm"] == 30532646912
        assert m.params() == 30532646912
        assert m.param_check()["rel_err"] == 0.0
        if talker:
            assert m.qwen3_omni is not None
            assert m.qwen3_omni.t_h == _TALKER_H
            assert m.qwen3_omni.t_layers == _TALKER_LAYERS
            assert m.qwen3_omni.t_shared_inter == _TALKER_DSH
            assert m.qwen3_omni.talker_params == 3183026176
            assert m.qwen3_omni.cp_params == 141570304
            assert m.qwen3_omni.code2wav_params == 216000193
        else:
            assert m.qwen3_omni is None
        n_moe = 0
        for i, layer in enumerate(m.layers):
            assert layer.product_rules == () and built.layers[i].product_rules == ()
            assert layer.product_rule == "" and layer.vec_kind == ""
            ops = build_rank_ops(m, i, one, Shard())
            names = _names(ops)
            assert "mlp_mul" not in names
            n_moe += 1
            assert layer.ffn.kind == "moe" and layer.ffn.gated
            assert layer.ffn.n_experts == _EXP and layer.ffn.top_k == _TOPK
            assert layer.ffn.d_expert == _DE
            assert layer.ffn.n_shared == 0 and layer.ffn.d_shared == 0
            assert layer.ffn.d_ff == 0 and layer.ffn.latent == 0
            assert layer.ffn.groups == () and layer.ffn.expert_role == ""
            assert [ln.name for ln in layer.ffn_linears] == ["router"]
            assert vr.expert_failure("", _PLAIN, layer.ffn) == ""
            assert vr.expert_failure("", "", layer.ffn, _SHARED_RULES) != ""
            assert names.index("expert.gate_up") < names.index("expert.down")
            assert names.index("expert.down") < names.index("expert_act")
            expert = next(o for o in ops if o.name == "expert.gate_up")
            down = next(o for o in ops if o.name == "expert.down")
            router = next(o for o in ops if o.name == "moe.router")
            assert expert.n == 2 * _DE
            assert expert.w_fmt == down.w_fmt == "bf16"
            assert expert.a_fmt == down.a_fmt == m.act_fmt
            assert router.w_fmt == "bf16" and router.a_fmt == m.act_fmt
            assert layer.core.kind == "gqa"
            assert layer.core.n_q == _HEADS and layer.core.n_kv == _KV
            assert layer.core.qk_dim == _HD and layer.core.qk_norm
            assert [ln.name for ln in layer.attn_linears] == ["q", "k", "v", "o"]
            assert layer.attn_linears[0].n == _HEADS * _HD
            assert layer.misc_params == 2 * _H + 2 * _HD
        assert n_moe == _DEPTH
        wide = build_rank_ops(m, 0, ph, Shard())
        assert "mlp_mul" not in _names(wide)
        assert _gemms(wide) == _gemms(build_rank_ops(m, 0, ph, Shard()))
        got = sum(layer.ffn.top_k * layer.ffn.d_expert for layer in m.layers)
        assert got == _WIDTH


def test_talker_and_aux_towers_stay_off_the_catalog_bill():
    one = Phase("prefill", 1, 1, 0)
    m = get_model("qwen3-omni-30b-a3b")
    spec = m.qwen3_omni
    tm = _talker_model(spec)
    _unbound(tm)
    assert len(tm.layers) == _TALKER_LAYERS
    f = tm.layers[0].ffn
    assert f.kind == "moe" and f.gated
    assert f.n_experts == 128 and f.top_k == _TALKER_TOPK
    assert f.d_expert == _TALKER_DE
    assert f.n_shared == 1 and f.d_shared == _TALKER_DSH
    assert [ln.name for ln in tm.layers[0].ffn_linears] == [
        "router", "shared_gate_up", "shared_down", "shared_expert_gate"]
    assert vr.expert_failure("", _PLAIN, f) != ""
    assert vr.expert_failure("", "", f, _SHARED_RULES) == ""
    emit, err = vr.shared_site("", "", "shared_gate_up", f, _SHARED_RULES)
    assert emit is True and err == ""
    tops = talker_ops(spec, 1, 1, 8)
    tnames = _names(tops)
    assert "mlp_mul" not in tnames
    assert "expert_act" in tnames
    assert "moe.shared_expert_gate" in tnames
    cops = build_rank_ops(tm, 0, one, Shard())
    assert "mlp_mul" not in _names(cops)
    pred = code_predictor_ops(spec, 1)
    assert all("mlp_mul" not in o.name for o in pred)
    assert any(o.name.endswith(".gate") for o in pred)
    wav = code2wav_ops(spec, 1, 1)
    assert all("mlp_mul" not in o.name for o in wav)
    assert any(o.name.endswith(".gate_up") for o in wav)
    for mid, _hf, _idx, talker in _TOP:
        other = get_model(mid)
        assert (other.qwen3_omni is not None) is talker
        _unbound(other)


def test_perturbed_configs_do_not_enter_phase_c():
    mid = "qwen3-omni-30b-a3b"
    hf = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    rel = load_release(hf)
    cfg = copy.deepcopy(rel["config"])
    published = from_release(mid, hf, rel, copy.deepcopy(cfg))
    _unbound(published)
    text = copy.deepcopy(_text(cfg))
    patched = []
    for key, val in (
            ("hidden_act", "gelu"),
            ("hidden_act", "situ"),
            ("hidden_size", text["hidden_size"] + 1),
            ("moe_intermediate_size", text["moe_intermediate_size"] + 1),
            ("num_experts", text["num_experts"] + 1),
            ("num_experts_per_tok", text["num_experts_per_tok"] + 1),
            ("shared_expert_intermediate_size", 768),
            ("mlp_only_layers", [0]),
            ("decoder_sparse_step", 2),
            ("num_hidden_layers", text["num_hidden_layers"] - 1),
            ("dtype", "float16"),
    ):
        item = copy.deepcopy(cfg)
        item["thinker_config"]["text_config"][key] = val
        patched.append(item)
    patched.extend((
        {**cfg, "model_type": "llama"},
        {**cfg, "architectures": ["LlamaForCausalLM"]},
        {**cfg, "dtype": "float16"},
        {**cfg, "enable_audio_output": False},
        {**cfg, "quantization_config": {"quant_method": "fp8"}},
    ))
    for item in patched:
        try:
            built = from_release(mid, hf, rel, item)
        except (ValueError, KeyError, TypeError):
            continue
        assert built.vec_kind == ""
        assert all(L.product_rules == () and L.product_rule == ""
                   and L.vec_kind == "" for L in built.layers)
        assert all(L.product_rules == () for L in built.mtp_layers)
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    tagged = replace(published.layers[0], product_rules=_SHARED_RULES)
    try:
        build_rank_ops(replace(published, layers=(tagged,) + published.layers[1:]),
                       0, Phase("prefill", 1, 1, 0), Shard())
        raise AssertionError("thinker with no shared expert billed shared-one")
    except ValueError as exc:
        assert str(exc) == "routed silu product is not swiglu"
    assert published.layers[0].product_rules == ()
    for vmid, vhf, _idx, _talker in _TOP:
        vrel = load_release(vhf)
        vcfg = copy.deepcopy(vrel["config"])
        built = from_release(vmid, vhf, vrel, vcfg)
        _unbound(built)
        text = copy.deepcopy(_text(vcfg))
        text["hidden_act"] = "gelu"
        thinker = copy.deepcopy(vcfg["thinker_config"])
        thinker["text_config"] = text
        try:
            rebuilt = from_release(vmid, vhf, vrel, {**vcfg, "thinker_config": thinker})
        except (ValueError, KeyError, TypeError):
            continue
        _unbound(rebuilt)


def test_excluded_omni_rows_stay_unbound():
    ids = [e["id"] for e in entries()]
    found = []
    for e in entries():
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            hits = _walk(rel)
        if hits:
            found.append(e["id"])
    assert found == [
        "qwen3-omni-30b-a3b",
        "qwen3-omni-30b-a3b-thinking",
        "qwen3-omni-30b-a3b-captioner",
        "index-echo-s2st-2b",
        "index-echo-s2st-9b",
    ]
    qwen = [e["id"] for e in entries() if e["hf_id"].startswith("Qwen/Qwen3-Omni")]
    assert qwen == list(_FAMILY)
    for mid, hf, idx in _NESTED_AUDIO:
        assert ids.index(mid) == idx
        other = get_model(mid)
        rel = load_release(hf)
        assert rel["config"]["model_type"] == "index_echo_s2st"
        _unbound(other)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
    for mid, idx, model_type, arch in _NEAR:
        assert ids.index(mid) == idx
        rel = load_release(get_model(mid).hf_id)
        assert rel["config"]["model_type"] == model_type
        assert rel["config"]["architectures"] == [arch]
        other = get_model(mid)
        if mid == "qwen3-vl-30b-a3b":
            assert vr.UNBOUND_PRODUCT_RULES[mid] == _PLAIN
            assert other.layers[0].product_rule == _PLAIN
            assert other.layers[0].product_rules == ()
        elif mid == "qwen2.5-omni-3b":
            assert other.vec_kind == "qwen2_text"
            assert all(L.product_rules == () and L.product_rule == ""
                       for L in other.layers)
        elif mid == "moss-tts":
            assert other.vec_kind == "qwen3"
            assert all(L.product_rules == () and L.product_rule == ""
                       for L in other.layers)
        else:
            assert other.vec_kind == ""
            assert all(L.product_rule == "" and L.product_rules == ()
                       for L in other.layers)
        if mid != "qwen3-vl-30b-a3b":
            assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
    asr = load_release(get_model("qwen3-asr-1.7b").hf_id)
    assert asr["config"]["thinker_config"]["audio_config"]["model_type"] == (
        "qwen3_asr_audio_encoder")
    assert _walk(asr) == []
    for mid in _FAMILY:
        _unbound(get_model(mid))


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

