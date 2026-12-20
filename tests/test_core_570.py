"""0.570: close the Phase C MoE tail and account for every idx>=60 MoE row.

Phase C stores one product_rules tuple on every main layer. vec_kind
stays empty. product_rule stays empty. product_rules needs at least two
rule ids. Every frozen product rule bills silu(gate)*up.

The last five unbound tail rows stay off UNBOUND_MULTI_PRODUCT_RULES:
the LFM2.5 DSpark wrapper, the two Beam NVFP4 rows, the NVIDIA local
FP4 Flash-Next wrapper, and LingBot-Video MoE-DMD. No new vec_kind and
no new RULES id. UNBOUND_PRODUCT_RULES stays at 40.
UNBOUND_MULTI_PRODUCT_RULES stays at 42.

Every MoE row at idx>=60 falls into exactly one bucket: the multi
table, the single-rule table, a vec_kind allow / kind row, or the
audited exclusion ledger below.
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import from_release, load_release
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp
from tests.test_core_525 import _fpx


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
    "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
    "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
}
_TAIL = (
    ("lfm2.5-24b-a2b-fp8-dspark",
     "LiquidAI/LFM2.5-24B-A2B-FP8+LiquidAI/LFM2.5-24B-A2B-DSpark", 182),
    ("beam-1.0-501b-a23b-nvfp4",
     "reflection/Beam-1.0-501B-A23B-NVFP4", 216),
    ("beam-1.0-501b-a23b-nvfp4-dflash2",
     "reflection/Beam-1.0-501B-A23B-NVFP4+reflection/Beam-1.0-501B-A23B-DFlash2",
     217),
    ("qwen3.8-flash-next-fp4-local",
     "nvidia/Qwen3.8-Flash-Next-FP4-Local", 279),
    ("lingbot-video-moe-dmd",
     "robbyant/lingbot-video-moe-dmd-30b-a3b", 79),
)
_BOUND_LFM = (
    ("lfm2.5-24b-a2b", 94, "bf16"),
    ("lfm2.5-24b-a2b-fp8", 95, "fp8"),
    ("lfm2.5-8b-a1b", 128, "bf16"),
)
_BOUND_BEAM = (
    ("beam-1.0-501b-a23b", 214, "bf16"),
    ("beam-1.0-501b-a23b-fp8", 215, "fp8"),
)
_LFM_RULES = ("dense_silu_product", "routed_plain_silu_product")
_BEAM_RULES = ("dense_silu_product", "routed_gated_silu_product")
_EXCLUSIONS = {
    "lingbot-video-moe-dmd":
        "video DiT domain gen; LingBotVideoTransformer3DModel; not a language FFN stack",
    "minimax-m3.1-flash":
        "hidden_act swigluoai; NVFP4 expert GEMMs while act_fmt stays bf16",
    "minimax-m3":
        "hidden_act swigluoai, not silu",
    "step-5-preview":
        "mixed precision: dense MLP and shared expert stay bf16 while act_fmt is fp8",
    "mimo-v2.6-flash":
        "mixed precision: mxfp4 expert weights while act_fmt is fp8",
    "mimo-v2.6-pro":
        "mixed precision: mxfp4 expert weights while act_fmt is fp8",
    "longcat-flash-chat-fp8":
        "mixed precision: ignored expert and dense blocks stay bf16 while act_fmt is fp8",
    "longcat-flash-thinking-fp8":
        "mixed precision: ignored expert and dense blocks stay bf16 while act_fmt is fp8",
    "longcat-flash-omni-fp8":
        "mixed precision: ignored expert and dense blocks stay bf16 while act_fmt is fp8",
    "ernie-4.5-vl-28b-a3b-pt":
        "dual-pool MoE plus one shared expert; no frozen 2+ rule tuple",
    "ernie-4.5-vl-28b-a3b-thinking":
        "dual-pool MoE plus one shared expert; no frozen 2+ rule tuple",
    "ernie-4.5-vl-28b-a3b":
        "dual-pool MoE plus one shared expert; no frozen 2+ rule tuple",
    "ernie-4.5-vl-28b-a3b-base":
        "dual-pool MoE plus one shared expert; no frozen 2+ rule tuple",
    "lfm2.5-24b-a2b-fp8-dspark":
        "speculative DSpark draft wrapper on the official FP8 Lfm2Moe target",
    "step-5-preview-nvfp4":
        "mixed precision: NVFP4 expert GEMMs while dense, shared, and act_fmt stay bf16",
    "beam-1.0-501b-a23b-nvfp4":
        "mixed precision: NVFP4 expert GEMMs while act_fmt stays bf16",
    "beam-1.0-501b-a23b-nvfp4-dflash2":
        "NVFP4 expert GEMMs versus act_fmt bf16, plus a DFlash2 speculative draft wrapper",
    "qwen3-omni-30b-a3b":
        "single-rule only: routed_plain_silu_product; Phase C needs two rule ids",
    "qwen3-omni-30b-a3b-thinking":
        "single-rule only: routed_plain_silu_product; Phase C needs two rule ids",
    "qwen3-omni-30b-a3b-captioner":
        "single-rule only: routed_plain_silu_product; Phase C needs two rule ids",
    "drama-3":
        "mixed precision FishOmni wrapper: fp8 routed experts while shared expert and act_fmt stay bf16",
    "nemotron-3.5-super-vl-120b-a12b-nvfp4":
        "ungated relu2 latent MoE and mixed NVFP4 precision",
    "qwen3.8-flash-next-fp4-local":
        "NVIDIA ModelOpt MIXED_PRECISION local wrapper: NVFP4 experts, MXFP8 shared expert, act_fmt bf16",
    "nemotron-3.5-bolt-74b-a9b-24gb":
        "ungated relu2 latent MoE and mixed iq2_xxs / q8_0 precision",
    "nemotron-3.5-bolt-74b-a9b-bf16":
        "ungated relu2 latent MoE, not silu(gate)*up",
    "nemotron-3.5-lightning-30b-a3b-nvfp4":
        "ungated relu2 MoE and mixed NVFP4 precision",
    "nemotron-3.5-lightning-30b-a3b-bf16":
        "ungated relu2 MoE, not silu(gate)*up",
    "nemotron-3.5-super-vl-120b-a12b-bf16":
        "ungated relu2 latent MoE, not silu(gate)*up",
    "ling-3.0-tiny-ubtree":
        "speculative UBTree / dspark draft wrapper",
    "raon-1-mini-preview":
        "hidden_act situ; expert weights fp8 while act_fmt stays bf16",
    "nemotron-3-ultra-550b-a55b-bf16":
        "ungated relu2 latent MoE, not silu(gate)*up",
    "gemma-4-26b-a4b-it":
        "hidden_activation gelu_pytorch_tanh GeGLU, not silu(gate)*up",
    "gemma-4-26b-a4b":
        "hidden_activation gelu_pytorch_tanh GeGLU, not silu(gate)*up",
    "kimi-k3.1-pro":
        "hidden_act situ; mxfp4 expert weights while act_fmt stays bf16",
}
_DRAFTS = Path(__file__).resolve().parents[1] / "accel_dse" / "data" / "drafts"


def _names(ops):
    return [o.name for o in ops]


def _is_moe(m):
    return any(
        L.ffn.kind == "moe" or (getattr(L.ffn, "n_experts", 0) or 0) > 1
        for L in m.layers)


def _unbound(built):
    assert built.layers[0].product_rules == ()
    assert all(L.product_rules == () and L.product_rule == "" for L in built.layers)
    assert all(L.product_rules == () for L in built.mtp_layers)


def _allow_ids():
    ids = set()
    for row in vr.ALLOW_ROWS:
        ids |= set(row.model_ids)
    return ids


def _bucket(mid, m):
    # A billed multi row may keep a historical vec_kind such as
    # carbon_llama. Count the Phase C table first so each MoE row
    # still lands in exactly one bucket.
    if mid in vr.UNBOUND_MULTI_PRODUCT_RULES:
        return ["multi"]
    if mid in vr.UNBOUND_PRODUCT_RULES:
        return ["product"]
    if m.vec_kind:
        return ["allow"]
    if mid in _EXCLUSIONS:
        return ["exclusion"]
    return []


def test_version_catalog_and_tables():
    assert __version__ == "0.570.0"
    assert len(_PRIOR) == 42
    assert len(_TAIL) == 5
    assert len(_EXCLUSIONS) == 34
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx in _TAIL:
        assert ids.index(mid) == idx
        assert idx >= 60
        assert mid in _EXCLUSIONS
    for mid, idx, _act in _BOUND_LFM + _BOUND_BEAM:
        assert ids.index(mid) == idx
        assert idx >= 60
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR
    for mid, _hf, _idx in _TAIL:
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.UNBOUND_PRODUCT_RULES)
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(_EXCLUSIONS)
    assert set(vr.UNBOUND_PRODUCT_RULES).isdisjoint(_EXCLUSIONS)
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
    allow = _allow_ids()
    assert allow.isdisjoint(_EXCLUSIONS)
    assert allow.isdisjoint(vr.UNBOUND_MULTI_PRODUCT_RULES)


def test_tail_five_rows_against_bound_neighbors():
    ids = [e["id"] for e in entries()]
    for mid, idx, act in _BOUND_LFM:
        m = get_model(mid)
        assert ids.index(mid) == idx
        assert mid in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _LFM_RULES
        assert m.vec_kind == "" and m.act_fmt == act
        assert all(L.product_rules == _LFM_RULES and L.product_rule == ""
                   for L in m.layers)
        moe = next(L for L in m.layers if L.ffn.kind == "moe")
        assert moe.ffn.n_shared == 0 and moe.ffn.groups == ()
        assert m.fmt("expert").fmt == act and m.fmt("mlp").fmt == act

    ds = get_model("lfm2.5-24b-a2b-fp8-dspark")
    target = get_model("lfm2.5-24b-a2b-fp8")
    rel = load_release("LiquidAI/LFM2.5-24B-A2B-FP8")
    cfg = rel["config"]
    assert cfg["model_type"] == "lfm2_moe"
    assert cfg["architectures"] == ["Lfm2MoeForCausalLM"]
    assert "hidden_act" not in cfg
    assert cfg["num_experts"] == 64 and cfg["num_experts_per_tok"] == 4
    assert cfg["num_hidden_layers"] == 40 and cfg["num_dense_layers"] == 2
    assert cfg["intermediate_size"] == 11776
    assert cfg["moe_intermediate_size"] == 1536
    q = cfg["quantization_config"]
    assert q["quant_method"] == "compressed-tensors"
    assert ds.hf_id == _TAIL[0][1]
    assert ds.draft == "dspark" and ds.draft_block == 9
    assert len(ds.mtp_layers) == 5
    assert ds.act_fmt == "fp8" and ds.vec_kind == ""
    assert ds.fmt("expert").fmt == ds.fmt("mlp").fmt == "fp8"
    assert tuple(replace(L, product_rules=()) for L in target.layers) == ds.layers
    moe = next(L for L in ds.layers if L.ffn.kind == "moe")
    assert moe.ffn.n_experts == 64 and moe.ffn.top_k == 4
    assert moe.ffn.d_expert == 1536 and moe.ffn.n_shared == 0
    _unbound(ds)
    draft = json.loads(
        (_DRAFTS / "LiquidAI__LFM2.5-24B-A2B-DSpark.json").read_text(encoding="utf-8"))
    dcfg = draft["config"]
    assert dcfg["architectures"] == ["Lfm2DSparkDraftModel"]
    assert dcfg["model_type"] == "qwen3"
    assert dcfg["hidden_act"] == "silu"
    assert dcfg["num_hidden_layers"] == 5
    assert dcfg["intermediate_size"] == 6144

    for mid, idx, act in _BOUND_BEAM:
        m = get_model(mid)
        assert ids.index(mid) == idx
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == _BEAM_RULES
        assert m.vec_kind == "" and m.act_fmt == act
        assert all(L.product_rules == _BEAM_RULES for L in m.layers)
        moe = m.layers[3]
        assert moe.ffn.n_experts == 256 and moe.ffn.top_k == 8
        assert moe.ffn.d_expert == 2560 and moe.ffn.groups == (8, 4)
        assert moe.ffn.n_shared == 0
        assert m.fmt("expert").fmt == act and m.fmt("mlp").fmt == act

    for mid, hf, idx in _TAIL[1:3]:
        m = get_model(mid)
        rel = load_release(hf)
        cfg = rel["config"]
        assert ids.index(mid) == idx
        assert cfg["model_type"] == "beam"
        assert cfg["architectures"] == ["BeamForCausalLM"]
        assert cfg["hidden_act"] == "silu"
        assert cfg["num_experts"] == 256 and cfg["num_experts_per_tok"] == 8
        assert cfg["n_group"] == 8 and cfg["topk_group"] == 4
        qc = cfg["quantization_config"]
        assert qc["quant_method"] == "modelopt" and qc["quant_algo"] == "NVFP4"
        assert len(qc["ignore"]) == 103
        assert m.act_fmt == "bf16" and m.vec_kind == ""
        assert m.fmt("expert").fmt == "nvfp4" and m.fmt("mlp").fmt == "bf16"
        assert m.act_fmt_for("expert") == "nvfp4"
        _unbound(m)
        if mid.endswith("dflash2"):
            assert m.draft == "dspark"
            assert m.draft_dflash2 == (2, 16, 256, 16, 16)
            assert m.draft_block == 8
            assert len(m.mtp_layers) == 5
            draft = load_release(hf)["dspark"]["config"]
            assert draft["model_type"] == "qwen3"
            assert draft["architectures"] == ["DFlash2BeamDraftModel"]
            assert draft["hidden_act"] == "silu"
            assert draft["num_hidden_layers"] == 5
            assert draft["intermediate_size"] == 17408
        else:
            assert m.draft == "" and m.mtp_layers == ()

    local = get_model("qwen3.8-flash-next-fp4-local")
    base = get_model("qwen3.8-flash-next")
    rel = load_release("nvidia/Qwen3.8-Flash-Next-FP4-Local")
    cfg = rel["config"]
    tc = cfg["text_config"]
    assert ids.index("qwen3.8-flash-next") == 8
    assert ids.index("qwen3.8-flash-next-fp4-local") == 279
    assert cfg["model_type"] == "qwen4_exp"
    assert cfg["architectures"] == ["Qwen4ExpForConditionalGeneration"]
    assert tc["model_type"] == "qwen4_exp_text"
    assert tc["hidden_act"] == "silu"
    assert tc["hidden_size"] == 2560 and tc["num_hidden_layers"] == 48
    assert tc["num_experts"] == 512 and tc["num_experts_per_tok"] == 10
    assert tc["moe_intermediate_size"] == 640
    assert tc["shared_expert_intermediate_size"] == 640
    assert tc["ple_embedding_dtype"] == "nvfp4"
    q = cfg["quantization_config"]
    assert q["quant_method"] == "modelopt"
    assert q["quant_algo"] == "MIXED_PRECISION"
    assert q["algo_by_role"]["expert"] == ["NVFP4"]
    assert q["algo_by_role"]["shared_expert"] == ["MXFP8"]
    assert cfg["vision_config"]["hidden_act"] == "gelu_pytorch_tanh"
    assert local.act_fmt == "bf16" and local.vec_kind == ""
    assert local.fmt("expert").fmt == "nvfp4"
    assert local.fmt("mlp").fmt == "fp8"
    assert local.fmt("shared_expert").fmt == "fp8"
    assert local.act_fmt_for("expert") == "nvfp4"
    assert local.act_fmt_for("mlp") == "bf16"
    assert local.act_fmt_for("shared_expert") == "fp8"
    assert local.vision is not None and local.vision.family == "qwen"
    assert next(fmt for role, fmt, *_rest in local.vision.wfmt if role == "mlp") == "nvfp4"
    moe = local.layers[0]
    assert moe.ffn.kind == "moe" and moe.ffn.n_experts == 512
    assert moe.ffn.top_k == 10 and moe.ffn.d_expert == 640
    assert moe.ffn.n_shared == 1 and moe.ffn.d_shared == 640
    assert [ln.name for ln in moe.ffn_linears] == [
        "router", "shared_gate_up", "shared_down", "shared_expert_gate"]
    assert len(local.mtp_layers) == 1
    _unbound(local)
    assert base.vec_kind == "" and base.act_fmt == "bf16"
    _unbound(base)
    assert "qwen3.8-flash-next" not in vr.UNBOUND_MULTI_PRODUCT_RULES

    video = get_model("lingbot-video-moe-dmd")
    rel = load_release("robbyant/lingbot-video-moe-dmd-30b-a3b")
    cfg = rel["config"]
    entry = next(e for e in entries() if e["id"] == "lingbot-video-moe-dmd")
    assert entry["domain"] == "gen"
    assert cfg["_class_name"] == "LingBotVideoTransformer3DModel"
    assert "hidden_act" not in cfg and "architectures" not in cfg
    assert cfg["depth"] == 48 and cfg["hidden_size"] == 2048
    assert cfg["num_experts"] == 128 and cfg["num_experts_per_tok"] == 8
    assert cfg["moe_intermediate_size"] == 768
    assert cfg["n_shared_experts"] == 1
    assert cfg["n_group"] == 4 and cfg["topk_group"] == 2
    assert cfg["score_func"] == "sigmoid"
    assert video.domain == "gen" and video.vec_kind == ""
    assert video.act_fmt == "bf16" and video.n_layers == 48
    assert video.hidden == 2048 and video.vision is None
    assert all(L.ffn.kind == "moe" for L in video.layers)
    moe = video.layers[0]
    assert moe.ffn.n_experts == 128 and moe.ffn.top_k == 8
    assert moe.ffn.d_expert == 768 and moe.ffn.n_shared == 1
    assert moe.core.causal is False
    _unbound(video)


def test_catalog_moe_completeness_invariant():
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    moe_tail = []
    counts = Counter()
    for i, e in enumerate(entries()):
        if i < 60:
            continue
        m = get_model(e["id"])
        if not _is_moe(m):
            continue
        moe_tail.append(e["id"])
        hits = _bucket(e["id"], m)
        assert hits, e["id"]
        assert len(hits) == 1, (e["id"], hits)
        counts[hits[0]] += 1
        if hits[0] == "multi":
            assert m.layers[0].product_rules == vr.UNBOUND_MULTI_PRODUCT_RULES[e["id"]]
            assert all(L.product_rule == "" for L in m.layers)
        elif hits[0] == "product":
            assert m.layers[0].product_rule == vr.UNBOUND_PRODUCT_RULES[e["id"]]
            assert all(L.product_rules == () for L in m.layers)
        elif hits[0] == "allow":
            assert m.vec_kind
            assert all(L.product_rules == () for L in m.layers)
        else:
            assert m.vec_kind == ""
            _unbound(m)
            assert _EXCLUSIONS[e["id"]]
    assert len(moe_tail) == 117
    assert counts["multi"] == 42
    assert counts["product"] == 11
    assert counts["allow"] == 30
    assert counts["exclusion"] == 34
    assert set(_EXCLUSIONS) == {
        mid for mid in moe_tail
        if mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        and mid not in vr.UNBOUND_PRODUCT_RULES
        and not get_model(mid).vec_kind
    }
    for mid, reason in _EXCLUSIONS.items():
        assert ids.index(mid) >= 60
        assert reason
        assert _is_moe(get_model(mid))
    front_moe = [
        e["id"] for i, e in enumerate(entries())
        if i < 60 and _is_moe(get_model(e["id"]))
    ]
    assert "qwen3.8-flash-next" in front_moe
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]


def test_excluded_rows_stay_unbound_and_unbilled():
    one = Phase("prefill", 1, 1, 0)
    for mid, hf, _idx in _TAIL:
        m = get_model(mid)
        _unbound(m)
        assert m.vec_kind == ""
        names = _names(build_rank_ops(m, 0, one, Shard()))
        assert "mlp_mul" not in names
        if m.n_layers > 3:
            assert "mlp_mul" not in _names(build_rank_ops(m, 3, one, Shard()))
        assert all("mlp_mul" not in _names(
            build_rank_ops(m, 0, one, Shard(), layer=L)) for L in m.mtp_layers)
        if mid != "lingbot-video-moe-dmd":
            rel = load_release(hf)
            built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
            _unbound(built)
            assert built.vec_kind == ""
    nv = get_model("beam-1.0-501b-a23b-nvfp4")
    stamped = replace(
        nv, layers=tuple(replace(L, product_rules=_BEAM_RULES) for L in nv.layers))
    moe = build_rank_ops(stamped, 3, one, Shard())
    mul = next(o for o in moe if o.name == "mlp_mul")
    gate = next(o for o in moe if o.name == "expert.gate_up")
    assert mul.a_fmt == "bf16" and gate.a_fmt == "nvfp4"
    local = get_model("qwen3.8-flash-next-fp4-local")
    stamped = replace(
        local,
        layers=tuple(
            replace(L, product_rules=(
                "routed_gated_silu_product", "shared_positive_silu_product"))
            for L in local.layers))
    live = build_rank_ops(stamped, 0, one, Shard())
    muls = [o for o in live if o.name == "mlp_mul"]
    expert = next(o for o in live if o.name == "expert.gate_up")
    shared = next(o for o in live if o.name == "moe.shared_gate_up")
    assert muls and all(o.a_fmt == "bf16" for o in muls)
    assert expert.a_fmt == "nvfp4" and shared.a_fmt == "fp8"


def test_perturbed_tail_rows_do_not_enter_phase_c():
    ds_hf = "LiquidAI/LFM2.5-24B-A2B-FP8+LiquidAI/LFM2.5-24B-A2B-DSpark"
    rel = load_release(ds_hf)
    cfg = copy.deepcopy(rel["config"])
    published = from_release(
        "lfm2.5-24b-a2b-fp8-dspark", ds_hf, rel, copy.deepcopy(cfg))
    _unbound(published)
    patches = []
    for key, val in (
            ("num_experts", cfg["num_experts"] + 1),
            ("num_experts_per_tok", 8),
            ("moe_intermediate_size", cfg["moe_intermediate_size"] + 1),
            ("intermediate_size", cfg["intermediate_size"] + 1),
            ("num_dense_layers", 1),
            ("num_hidden_layers", cfg["num_hidden_layers"] - 1),
    ):
        patches.append({**cfg, key: val})
    qbad = copy.deepcopy(cfg)
    qbad["quantization_config"] = {"quant_method": "fp8"}
    patches.append(qbad)
    for item in patches:
        try:
            built = from_release(
                "lfm2.5-24b-a2b-fp8-dspark", ds_hf, rel, item)
        except (ValueError, KeyError, TypeError):
            continue
        assert built.vec_kind == ""
        _unbound(built)
        assert "lfm2.5-24b-a2b-fp8-dspark" not in vr.UNBOUND_MULTI_PRODUCT_RULES

    for mid, hf, _idx in _TAIL[1:3]:
        rel = load_release(hf)
        cfg = copy.deepcopy(rel["config"])
        published = from_release(mid, hf, rel, copy.deepcopy(cfg))
        _unbound(published)
        patches = []
        for key, val in (
                ("hidden_act", "gelu"),
                ("num_experts", cfg["num_experts"] + 1),
                ("num_experts_per_tok", 4),
                ("moe_intermediate_size", cfg["moe_intermediate_size"] + 1),
                ("intermediate_size", cfg["intermediate_size"] + 1),
                ("n_group", 1),
                ("num_hidden_layers", cfg["num_hidden_layers"] - 1),
        ):
            patches.append({**cfg, key: val})
        qbad = copy.deepcopy(cfg)
        qbad["quantization_config"] = dict(cfg["quantization_config"])
        qbad["quantization_config"]["quant_algo"] = "FP8"
        patches.append(qbad)
        for item in patches:
            try:
                built = from_release(mid, hf, rel, item)
            except (ValueError, KeyError, TypeError):
                continue
            assert built.vec_kind == ""
            _unbound(built)
            assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
            assert mid not in vr.UNBOUND_PRODUCT_RULES

    mid = "qwen3.8-flash-next-fp4-local"
    hf = "nvidia/Qwen3.8-Flash-Next-FP4-Local"
    rel = load_release(hf)
    cfg = copy.deepcopy(rel["config"])
    published = from_release(mid, hf, rel, copy.deepcopy(cfg))
    _unbound(published)
    patches = []
    for key, val in (
            ("hidden_act", "gelu"),
            ("num_experts", 511),
            ("num_experts_per_tok", 8),
            ("moe_intermediate_size", 641),
            ("shared_expert_intermediate_size", 641),
            ("num_hidden_layers", 47),
    ):
        item = copy.deepcopy(cfg)
        item["text_config"][key] = val
        patches.append(item)
    qbad = copy.deepcopy(cfg)
    qbad["quantization_config"] = {"quant_method": "fp8"}
    patches.append(qbad)
    for item in patches:
        try:
            built = from_release(mid, hf, rel, item)
        except (ValueError, KeyError, TypeError):
            continue
        assert built.vec_kind == ""
        _unbound(built)
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES

    video = get_model("lingbot-video-moe-dmd")
    rel = load_release(video.hf_id)
    cfg = copy.deepcopy(rel["config"])
    try:
        from_release(video.id, video.hf_id, rel, cfg)
        raise AssertionError("lingbot from_release accepted a language config")
    except (ValueError, KeyError, TypeError):
        pass
    moe = replace(video.layers[0], ffn=replace(video.layers[0].ffn, n_experts=127))
    perturbed = replace(video, layers=(moe,) + video.layers[1:])
    _unbound(perturbed)
    assert perturbed.vec_kind == ""
    assert "lingbot-video-moe-dmd" not in vr.UNBOUND_MULTI_PRODUCT_RULES
    ungated = replace(video.layers[0], ffn=replace(video.layers[0].ffn, gated=False))
    _unbound(replace(video, layers=(ungated,) + video.layers[1:]))


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

