"""0.514: Qwen3.6-35B-A3B reuses qwen35_moe.

Official bf16 and official block-128 FP8 twins join QWEN35_IDS. The published
text stack is qwen3_5_moe_text, hidden_act silu, L=40, d_expert=512, top_k=8,
d_shared=512. vec_kind stays qwen35_moe. The two existing rules are
routed_gated_silu_product and shared_positive_silu_product. No new vec_kind
and no new product_rule. UNBOUND_PRODUCT_RULES stays at 40. qwen4-35b-a3b
and its FP8 twin are not in QWEN35_IDS. 0.517 bills them through
product_rules. glm-4.5 / glm-4.6 stay off glm5_swiglu.
Fingerprints and the 388-row catalog stay put. The front 60 still ends at
wan2.1-14b and wan2.1-1.3b.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import _pred_qwen35_moe, _tc, load_release
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_ROWS = (
    ("qwen3.6-35b-a3b", "Qwen/Qwen3.6-35B-A3B", "bf16"),
    ("qwen3.6-35b-a3b-fp8", "Qwen/Qwen3.6-35B-A3B-FP8", "fp8"),
)
_PRIOR = frozenset({
    "qwen3.8-2.4t", "qwen3.5-397b-a17b", "intern-s2-397b",
    "minicpm-v-4.7-35b-a3b", "startlux-decision-v1-35b-a3b",
    "ornith-1.5-122b", "ornith-1.5-122b-fp8",
    "ornith-1.5-397b", "ornith-1.5-397b-fp8",
    "ornith-1.5-35b-a3b", "ornith-1.5-35b-a3b-fp8",
    "ornith-1.0-397b", "ornith-1.0-397b-fp8",
    "ornith-1.0-35b", "ornith-1.0-35b-fp8",
})
_KINDS = frozenset({
    "carbon_llama", "carbon_qwen", "qwen3vl_text", "granite", "qwen3",
    "step_audio", "mistral_small", "qwen2_text", "exaone4",
    "seed_swiglu", "olmo3_swiglu", "jais3_swiglu", "ernievl_swiglu",
    "qwen35_moe", "muse_swiglu", "mixtral_swiglu", "minimax_swiglu",
    "ernie300_swiglu", "glm5_swiglu",
})
_RULES = {
    "dense_silu_product",
    "routed_gated_silu_product",
    "routed_plain_silu_product",
    "routed_latent_silu_product",
    "routed_vision_silu_product",
    "routed_shared_one_silu_product",
    "shared_positive_silu_product",
    "shared_one_silu_product",
}
_GLM5 = frozenset({
    "glm-5", "glm-5.2", "glm-5.3", "atria-dawn", "atria-dawn-fp8",
    "glm-5.1", "glm-5.1-fp8",
})
_TEXT = (
    "moe.shared_gate_up", "mlp_mul", "moe.shared_down", "moe.shared_expert_gate",
    "expert.gate_up", "expert_act", "mlp_mul", "expert.down",
)
_T = 64
_DE = 512
_TOPK = 8
_DSH = 512


def _bare(model):
    return replace(
        model,
        layers=tuple(replace(L, vec_kind="") for L in model.layers),
        vec_kind="")


def _raises(fn, needle: str) -> None:
    try:
        fn()
    except ValueError as exc:
        assert needle in str(exc), str(exc)
        return
    raise AssertionError(needle)


def _names(ops):
    return [o.name for o in ops]


def _gemms(ops):
    return [(o.name, o.k, o.n, o.flops, o.w_fmt) for o in ops if o.kind == "gemm"]


def _fpx(top):
    from accel_dse.core.evaluate import evaluate
    from accel_dse.core.scenario import Scenario
    h = hashlib.sha256()
    for e in entries()[:60]:
        if e["id"].startswith("deepseek-v4"):
            continue
        for extra in ({}, {"chip": {"slc_mib": 256}}, {"chip": {"slc_mib": 256, "slc_policy": "lru"}},
                      {"layout": {"tp": 2}}):
            try:
                h.update(json.dumps(evaluate(Scenario.from_dict({"model": e["id"], **top, **extra})).summary(),
                                    sort_keys=True, default=str).encode())
            except Exception as ex:  # noqa: BLE001
                h.update(type(ex).__name__.encode())
    return h.hexdigest()[:16]


def test_version_allowlist_and_catalog():
    assert __version__ == "0.525.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[58:60] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids[379] == "qwen3.6-35b-a3b"
    assert ids[380] == "qwen3.6-35b-a3b-fp8"
    assert ids.index("qwen4-35b-a3b") == 377
    assert ids.index("qwen4-35b-a3b-fp8") == 378
    assert all(ids.index(mid) >= 60 for mid, _, _ in _ROWS)
    assert vr.QWEN35_IDS == _PRIOR | {"qwen3.6-35b-a3b", "qwen3.6-35b-a3b-fp8"}
    assert len(vr.QWEN35_IDS) == 17
    assert "qwen3.6-27b" not in vr.QWEN35_IDS
    assert "qwen3.6-27b-fp8" not in vr.QWEN35_IDS
    assert "qwen4-35b-a3b" not in vr.QWEN35_IDS
    assert "qwen4-35b-a3b-fp8" not in vr.QWEN35_IDS
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert "qwen3.6-35b-a3b" not in vr.UNBOUND_PRODUCT_RULES
    assert "qwen3.6-35b-a3b-fp8" not in vr.UNBOUND_PRODUCT_RULES
    assert set(vr.RULES) == _RULES
    assert len(vr.RULES) == 8
    assert vr.FROZEN_PRODUCT_KINDS == _KINDS
    assert vr.GLM5_IDS == _GLM5
    row = vr.allow_row("qwen35_moe")
    assert row.rule_ids == (vr.RULE_ROUTED_GATED, vr.RULE_SHARED_POSITIVE)
    assert row.rule_ids == ("routed_gated_silu_product", "shared_positive_silu_product")
    rules, binding = vr.resolve("qwen35_moe", "")
    assert tuple(r.rule_id for r in rules) == row.rule_ids
    assert binding is not None and binding.vec_kind == "qwen35_moe"
    assert len(vr.ALLOW_ROWS) == 10


def test_published_configs_match_billed_35b():
    ornith = get_model("ornith-1.5-35b-a3b")
    startlux = get_model("startlux-decision-v1-35b-a3b")
    for mid, hf, af in _ROWS:
        rel = load_release(hf)
        cfg = rel["config"]
        tc = cfg["text_config"]
        vc = cfg["vision_config"]
        assert cfg["architectures"] == ["Qwen3_5MoeForConditionalGeneration"]
        assert cfg["model_type"] == "qwen3_5_moe"
        assert tc["model_type"] == "qwen3_5_moe_text"
        assert tc["hidden_act"] == "silu"
        assert (tc["hidden_size"], tc["num_hidden_layers"], tc["num_experts"],
                tc["num_experts_per_tok"], tc["moe_intermediate_size"],
                tc["shared_expert_intermediate_size"]) == (2048, 40, 256, 8, 512, 512)
        assert not tc.get("mlp_only_layers") and not tc.get("first_k_dense_replace")
        assert not any("swiglu" in k or "clamp" in k for k in tc)
        assert tc["layer_types"] == (["linear_attention"] * 3 + ["full_attention"]) * 10
        assert vc["model_type"] == "qwen3_5_moe"
        assert (vc["depth"], vc["hidden_size"], vc["out_hidden_size"],
                vc["hidden_act"]) == (27, 1152, 2048, "gelu_pytorch_tanh")
        m = get_model(mid)
        assert m.hf_id == hf and m.act_fmt == af and m.vec_kind == "qwen35_moe"
        assert m.hidden == 2048 and len(m.layers) == 40 and len(m.mtp_layers) == 1
        assert all(L.vec_kind == "qwen35_moe" for L in m.layers)
        assert all(L.vec_kind == "" and L.product_rule == "" for L in m.mtp_layers)
        assert all(L.product_rule == "" for L in m.layers)
        assert all(
            L.ffn.kind == "moe" and L.ffn.gated and L.ffn.n_experts == 256
            and L.ffn.top_k == _TOPK and L.ffn.d_expert == _DE
            and L.ffn.n_shared == 1 and L.ffn.d_shared == _DSH
            for L in m.layers)
        assert [(L.ffn.kind, L.ffn.d_expert, L.ffn.top_k, L.ffn.d_shared, L.core.kind)
                for L in m.layers] == [
            (L.ffn.kind, L.ffn.d_expert, L.ffn.top_k, L.ffn.d_shared, L.core.kind)
            for L in ornith.layers]
        assert m.layers[0].vec_kind == ornith.layers[0].vec_kind == "qwen35_moe"
        assert m.layers[0].vec_kind == startlux.layers[0].vec_kind
        if mid.endswith("-fp8"):
            qc = cfg["quantization_config"]
            assert qc["quant_method"] == "fp8" and qc["fmt"] == "e4m3"
            assert qc["activation_scheme"] == "dynamic"
            assert qc["weight_block_size"] == [128, 128]
            assert m.fmt("expert").fmt == "fp8" and m.fmt("shared_expert").fmt == "fp8"
        else:
            assert "quantization_config" not in cfg
            assert m.fmt("expert").fmt == "bf16"
        tagged = _pred_qwen35_moe(_bare(m), _tc(cfg))
        assert tagged.vec_kind == "qwen35_moe"
        assert all(L.vec_kind == "qwen35_moe" for L in tagged.layers)


def test_product_ops_follow_the_two_rules():
    ph = Phase("prefill", 1, _T, 0)
    ornith = get_model("ornith-1.5-35b-a3b")
    for mid, _hf, af in _ROWS:
        m = get_model(mid)
        for li in (0, 3):
            ops = build_rank_ops(m, li, ph, Shard())
            names = _names(ops)
            assert [n for n in names if n in _TEXT] == list(_TEXT)
            muls = [o for o in ops if o.name == "mlp_mul"]
            assert len(muls) == 2
            shared, routed = muls
            assert shared.kind == "vector" and shared.vec == float(_T * _DSH)
            assert shared.sfu == 0.0 and shared.flops == 0 and shared.a_fmt == af
            assert routed.kind == "vector" and routed.vec == float(_T * _TOPK * _DE)
            assert routed.sfu == 0.0 and routed.flops == 0 and routed.a_fmt == af
            act = next(o for o in ops if o.name == "expert_act")
            assert act.a_fmt == "bf16" and act.vec == _T * _TOPK * _DE * 4
            assert names.index("moe.shared_gate_up") < names.index("mlp_mul")
            assert names.index("expert.gate_up") < names.index("expert_act") < names.index("expert.down")
            bare = _bare(m)
            assert _gemms(ops) == _gemms(build_rank_ops(bare, li, ph, Shard()))
            assert "mlp_mul" not in _names(build_rank_ops(bare, li, ph, Shard()))
        if af == "bf16":
            ours = _names(build_rank_ops(m, 0, ph, Shard()))
            twin = _names(build_rank_ops(ornith, 0, ph, Shard()))
            assert [n for n in ours if n in _TEXT] == [n for n in twin if n in _TEXT]
        side = build_rank_ops(m, 0, ph, Shard(), layer=m.mtp_layers[0])
        assert "mlp_mul" not in _names(side)
        assert _names(side).index("expert.down") < _names(side).index("expert_act")


def test_perturbed_configs_are_refused():
    for mid, hf, _af in _ROWS:
        m = get_model(mid)
        bare = _bare(m)
        base = _tc(load_release(hf)["config"])

        def _bad(edit, spec=bare, src=base):
            cfg = dict(src)
            edit(cfg)
            return lambda: _pred_qwen35_moe(spec, cfg)

        _raises(_bad(lambda c: c.__setitem__("hidden_act", "gelu")),
                "qwen35 moe hidden_act is not silu")
        _raises(_bad(lambda c: c.__setitem__("model_type", "qwen3_moe")),
                "qwen35 moe model_type is not qwen3_5_moe_text")
        _raises(_bad(lambda c: c.__setitem__("model_type", "qwen4_moe_text")),
                "qwen35 moe model_type is not qwen3_5_moe_text")
        _raises(_bad(lambda c: c.__setitem__("swiglu_limit", 7.0)),
                "qwen35 moe swiglu_limit is set")
        _raises(_bad(lambda c: c.__setitem__("mlp_only_layers", [0])),
                "qwen35 moe mlp_only_layers is not empty")
        _raises(_bad(lambda c: c.__setitem__("moe_intermediate_size", 0)),
                "qwen35 moe expert width is not positive")
        _raises(_bad(lambda c: c.__setitem__("first_k_dense_replace", 1)),
                "qwen35 moe first_k_dense_replace is set")
        _raises(_bad(lambda c: c.__setitem__("num_experts_per_tok", 4)),
                "qwen35 moe expert is not swiglu")
        ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False), vec_kind="")
        broken = replace(bare, layers=(ungated,) + bare.layers[1:])
        _raises(lambda: _pred_qwen35_moe(broken, base), "qwen35 moe expert is not swiglu")
    q4 = get_model("qwen4-35b-a3b")
    spoof = replace(_bare(q4), id="qwen3.6-35b-a3b")
    _raises(lambda: _pred_qwen35_moe(spoof, _tc(load_release(q4.hf_id)["config"])),
            "qwen35 moe model_type is not qwen3_5_moe_text")
    kept = replace(_bare(get_model("qwen3.6-35b-a3b")), id="qwen4-35b-a3b")
    assert _pred_qwen35_moe(kept, _tc(load_release("Qwen/Qwen3.6-35B-A3B")["config"])).vec_kind == ""


def test_qwen4_phase_c_and_glm_stay_unbound():
    rules = ("routed_gated_silu_product", "shared_positive_silu_product")
    for mid in ("qwen4-35b-a3b", "qwen4-35b-a3b-fp8"):
        m = get_model(mid)
        assert m.vec_kind == ""
        assert mid not in vr.QWEN35_IDS
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == rules
        assert {L.vec_kind for L in m.layers} == {""}
        assert {L.product_rule for L in m.layers} == {""}
        assert {L.product_rules for L in m.layers} == {rules}
        assert {L.product_rule for L in m.mtp_layers} == {""}
        assert {L.product_rules for L in m.mtp_layers} == {()}
        names = _names(build_rank_ops(m, 0, Phase("prefill", 1, 16, 0), Shard()))
        assert names.count("mlp_mul") == 2, mid
    for mid in ("glm-4.5", "glm-4.6", "qwen3.6-27b", "qwen3.6-27b-fp8"):
        m = get_model(mid)
        assert m.vec_kind == ""
        assert mid not in vr.QWEN35_IDS
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.GLM5_IDS
        assert {L.vec_kind for L in m.layers} == {""}
        assert {L.product_rule for L in m.layers} == {""}
        assert {L.product_rules for L in m.layers} == {()}
        assert {L.product_rule for L in m.mtp_layers} == {""}
        assert {L.product_rules for L in m.mtp_layers} == {()}
        li = next(i for i, L in enumerate(m.layers) if L.ffn.kind == "moe") if any(
            L.ffn.kind == "moe" for L in m.layers) else 0
        names = _names(build_rank_ops(m, li, Phase("prefill", 1, 16, 0), Shard()))
        assert "mlp_mul" not in names, mid
    assert get_model("glm-5").vec_kind == "glm5_swiglu"
    assert "glm-4.5" not in vr.GLM5_IDS and "glm-4.6" not in vr.GLM5_IDS


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
