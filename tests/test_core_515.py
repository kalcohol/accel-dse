"""0.515: GLM-5.1 reuses glm5_swiglu.

Official bf16 and official block-128 FP8 twins join GLM5_BF16_IDS and
GLM5_FP8_IDS. The published stack is glm_moe_dsa, hidden_act silu, L=78,
first_k_dense_replace=3, hidden=6144, intermediate=12288, d_expert=2048,
256 experts, top-8, one shared expert. vec_kind stays glm5_swiglu. The
three existing rules are dense_silu_product, routed_shared_one_silu_product,
and shared_one_silu_product. No new vec_kind and no new product_rule.
UNBOUND_PRODUCT_RULES stays at 40. glm-4.5 / glm-4.6 stay untagged.
0.518 bills glm-4.7 through product_rules. qwen4-35b-a3b plus its FP8
twin are outside GLM5_IDS. 0.517 bills them through product_rules.
Fingerprints and the
388-row catalog stay put. The front 60 still ends at wan2.1-14b and
wan2.1-1.3b.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import _pred_glm5_swiglu, _tc, load_release
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_ROWS = (
    ("glm-5.1", "zai-org/GLM-5.1", "bf16"),
    ("glm-5.1-fp8", "zai-org/GLM-5.1-FP8", "fp8"),
)
_PRIOR_BF16 = frozenset({"glm-5", "glm-5.2", "atria-dawn"})
_PRIOR_FP8 = frozenset({"glm-5.3", "atria-dawn-fp8"})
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
_DENSE = ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
_MOE = (
    "moe.router", "moe.shared_gate_up", "mlp_mul", "moe.shared_down",
    "expert.gate_up", "expert_act", "mlp_mul", "expert.down",
)
_SHAPE = (
    "model_type", "hidden_act", "dtype", "hidden_size", "num_hidden_layers",
    "first_k_dense_replace", "intermediate_size", "moe_intermediate_size",
    "n_routed_experts", "n_shared_experts", "num_experts_per_tok",
)
_T = 64
_H = 6144
_INNER = 12288
_DE = 2048
_TOPK = 8
_DEPTH = 78
_DENSE_N = 3
_PRODUCT = 3 * _INNER + (_DEPTH - _DENSE_N) * (_TOPK + 1) * _DE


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


def _ffn(model):
    out = []
    for layer in model.layers:
        ffn = layer.ffn
        out.append((
            ffn.kind, ffn.gated, ffn.d_ff, ffn.n_experts, ffn.top_k,
            ffn.d_expert, ffn.n_shared, ffn.d_shared,
        ))
    return out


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
    assert __version__ == "0.561.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[58:60] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids[383] == "glm-5.1"
    assert ids[384] == "glm-5.1-fp8"
    assert ids[385] == "glm-4.7"
    assert ids[386] == "glm-4.7-fp8"
    assert all(ids.index(mid) >= 60 for mid, _, _ in _ROWS)
    assert vr.GLM5_BF16_IDS == _PRIOR_BF16 | {"glm-5.1"}
    assert vr.GLM5_FP8_IDS == _PRIOR_FP8 | {"glm-5.1-fp8"}
    assert len(vr.GLM5_BF16_IDS) == 4
    assert len(vr.GLM5_FP8_IDS) == 3
    assert vr.GLM5_IDS == vr.GLM5_BF16_IDS | vr.GLM5_FP8_IDS
    assert len(vr.GLM5_IDS) == 7
    assert "glm-4.5" not in vr.GLM5_IDS and "glm-4.6" not in vr.GLM5_IDS
    assert "glm-4.7" not in vr.GLM5_IDS and "glm-4.7-fp8" not in vr.GLM5_IDS
    assert "qwen4-35b-a3b" not in vr.GLM5_IDS
    assert "qwen4-35b-a3b-fp8" not in vr.GLM5_IDS
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert "glm-5.1" not in vr.UNBOUND_PRODUCT_RULES
    assert "glm-5.1-fp8" not in vr.UNBOUND_PRODUCT_RULES
    assert set(vr.RULES) == _RULES
    assert len(vr.RULES) == 8
    assert vr.FROZEN_PRODUCT_KINDS == _KINDS
    row = vr.allow_row("glm5_swiglu")
    assert row.rule_ids == (vr.RULE_DENSE, vr.RULE_ROUTED_SHARED_ONE, vr.RULE_SHARED_ONE)
    assert row.rule_ids == (
        "dense_silu_product",
        "routed_shared_one_silu_product",
        "shared_one_silu_product",
    )
    rules, binding = vr.resolve("glm5_swiglu", "")
    assert tuple(r.rule_id for r in rules) == row.rule_ids
    assert binding is not None and binding.vec_kind == "glm5_swiglu"
    assert len(vr.ALLOW_ROWS) == 10
    assert _PRODUCT == 1_419_264


def test_published_configs_match_billed_glm5():
    twin = get_model("glm-5")
    billed = get_model("glm-5.3")
    base = load_release("zai-org/GLM-5")["config"]
    for mid, hf, af in _ROWS:
        rel = load_release(hf)
        cfg = rel["config"]
        assert cfg["architectures"] == ["GlmMoeDsaForCausalLM"]
        assert tuple(cfg[k] for k in _SHAPE) == (
            "glm_moe_dsa", "silu", "bfloat16", _H, _DEPTH, _DENSE_N, _INNER,
            _DE, 256, 1, _TOPK,
        )
        assert not any("swiglu" in k or "clamp" in k for k in cfg)
        m = get_model(mid)
        assert m.hf_id == hf and m.act_fmt == af and m.vec_kind == "glm5_swiglu"
        assert m.hidden == _H and len(m.layers) == _DEPTH and len(m.mtp_layers) == 1
        assert all(L.vec_kind == "glm5_swiglu" and L.product_rule == "" for L in m.layers)
        assert all(L.vec_kind == "" and L.product_rule == "" for L in m.mtp_layers)
        assert _ffn(m) == _ffn(twin)
        assert m.layers[0].vec_kind == twin.layers[0].vec_kind == "glm5_swiglu"
        assert m.layers[0].vec_kind == billed.layers[0].vec_kind
        assert sum(L.ffn.kind == "dense" for L in m.layers) == _DENSE_N
        assert sum(L.ffn.kind == "moe" for L in m.layers) == _DEPTH - _DENSE_N
        assert any(n.startswith("0.479") for n in m.notes)
        tagged = _pred_glm5_swiglu(_bare(m), _tc(cfg))
        assert tagged.vec_kind == "glm5_swiglu"
        assert all(L.vec_kind == "glm5_swiglu" for L in tagged.layers)
        assert tagged.mtp_layers[0].vec_kind == ""
        if mid.endswith("-fp8"):
            qc = cfg["quantization_config"]
            assert qc["quant_method"] == "fp8" and qc["fmt"] == "e4m3"
            assert qc["activation_scheme"] == "dynamic"
            assert qc["weight_block_size"] == [128, 128]
            assert {k: v for k, v in cfg.items() if k != "quantization_config"} == load_release(
                "zai-org/GLM-5.1")["config"]
            assert m.quantized_release is True
            assert m.fmt("mlp").fmt == "fp8" and m.fmt("expert").fmt == "fp8"
            assert m.fmt("shared_expert").fmt == "fp8" and m.fmt("attn").fmt == "fp8"
            assert m.fmt("router").fmt == "bf16"
            assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
            assert m.kv_fmt == "bf16"
        else:
            assert "quantization_config" not in cfg
            assert {k: v for k, v in cfg.items() if k != "transformers_version"} == {
                k: v for k, v in base.items() if k != "transformers_version"}
            assert m.quantized_release is False
            for role in ("mlp", "expert", "shared_expert", "attn", "router"):
                assert m.fmt(role).fmt == "bf16"


def test_product_ops_follow_the_three_rules():
    ph = Phase("prefill", 1, _T, 0)
    one = Phase("prefill", 1, 1, 0)
    twin = get_model("glm-5")
    for mid, _hf, af in _ROWS:
        m = get_model(mid)
        dense = build_rank_ops(m, 0, ph, Shard())
        assert [n for n in _names(dense) if n in _DENSE] == list(_DENSE)
        dmul = next(o for o in dense if o.name == "mlp_mul")
        assert dmul.kind == "vector" and dmul.vec == float(_T * _INNER)
        assert dmul.sfu == 0.0 and dmul.flops == 0 and dmul.a_fmt == af
        assert next(o for o in dense if o.name == "act").a_fmt == af
        ops = build_rank_ops(m, _DENSE_N, ph, Shard())
        assert [n for n in _names(ops) if n in _MOE] == list(_MOE)
        muls = [o for o in ops if o.name == "mlp_mul"]
        assert len(muls) == 2
        shared, routed = muls
        assert shared.vec == float(_T * _DE) and shared.a_fmt == af
        assert shared.sfu == 0.0 and shared.flops == 0
        assert routed.vec == float(_T * _TOPK * _DE) and routed.a_fmt == af
        assert routed.sfu == 0.0 and routed.flops == 0
        act = next(o for o in ops if o.name == "expert_act")
        assert act.a_fmt == "bf16" and act.vec == _T * _TOPK * _DE * 4
        bare = _bare(m)
        assert _gemms(ops) == _gemms(build_rank_ops(bare, _DENSE_N, ph, Shard()))
        assert _gemms(dense) == _gemms(build_rank_ops(bare, 0, ph, Shard()))
        assert "mlp_mul" not in _names(build_rank_ops(bare, _DENSE_N, ph, Shard()))
        if af == "bf16":
            ours = _names(build_rank_ops(m, _DENSE_N, ph, Shard()))
            other = _names(build_rank_ops(twin, _DENSE_N, ph, Shard()))
            assert [n for n in ours if n in _MOE] == [n for n in other if n in _MOE]
        side = build_rank_ops(m, 0, ph, Shard(), layer=m.mtp_layers[0])
        assert "mlp_mul" not in _names(side)
        assert _names(side).index("expert.down") < _names(side).index("expert_act")
        total = 0.0
        for li in range(m.n_layers):
            total += sum(o.vec for o in build_rank_ops(m, li, one, Shard()) if o.name == "mlp_mul")
        assert total == float(_PRODUCT)


def test_perturbed_configs_are_refused():
    for mid, hf, _af in _ROWS:
        m = get_model(mid)
        bare = _bare(m)
        base = _tc(load_release(hf)["config"])

        def _bad(edit, spec=bare, src=base):
            cfg = dict(src)
            edit(cfg)
            return lambda: _pred_glm5_swiglu(spec, cfg)

        _raises(_bad(lambda c: c.__setitem__("hidden_act", "gelu")),
                "glm5 swiglu hidden_act is not silu")
        _raises(_bad(lambda c: c.__setitem__("model_type", "glm4_moe")),
                "glm5 swiglu model_type is not glm_moe_dsa")
        _raises(_bad(lambda c: c.__setitem__("architectures", ["LlamaForCausalLM"])),
                "glm5 swiglu architecture is not glm_moe_dsa")
        _raises(_bad(lambda c: c.__setitem__("swiglu_limit", 7.0)),
                "glm5 swiglu swiglu_limit is set")
        _raises(_bad(lambda c: c.__setitem__("rope_scaling", {"rope_type": "yarn"})),
                "glm5 swiglu rope_scaling is set")
        _raises(_bad(lambda c: c.__setitem__("dtype", "float16")),
                "glm5 swiglu dtype is not bfloat16")
        if mid.endswith("-fp8"):
            def _quant(c, src=base):
                q = dict(src["quantization_config"])
                q["quant_method"] = "compressed-tensors"
                c["quantization_config"] = q
            _raises(_bad(_quant), "glm5 swiglu quant method is not fp8")
        else:
            _raises(_bad(lambda c: c.__setitem__(
                "quantization_config", {"quant_method": "fp8"})),
                "glm5 swiglu quantization_config is set")
        for key, value in (
            ("hidden_size", 5120),
            ("intermediate_size", 1536),
            ("moe_intermediate_size", 1536),
            ("num_hidden_layers", 80),
            ("first_k_dense_replace", 0),
            ("n_routed_experts", 128),
            ("num_experts_per_tok", 4),
            ("n_shared_experts", 0),
        ):
            assert _bad(lambda c, k=key, v=value: c.__setitem__(k, v))().vec_kind == ""
        ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False), vec_kind="")
        broken = replace(bare, layers=(ungated,) + bare.layers[1:])
        _raises(lambda broken=broken, src=base: _pred_glm5_swiglu(broken, src),
                "glm5 swiglu dense mlp is not swiglu")
    parked = get_model("glm-4.7")
    spoof = replace(_bare(parked), id="glm-5.1")
    _raises(lambda: _pred_glm5_swiglu(spoof, _tc(load_release(parked.hf_id)["config"])),
            "glm5 swiglu model_type is not glm_moe_dsa")
    kept = replace(_bare(get_model("glm-5.1")), id="glm-4.7")
    assert _pred_glm5_swiglu(kept, _tc(load_release("zai-org/GLM-5.1")["config"])).vec_kind == ""
    q4 = get_model("qwen4-35b-a3b")
    spoof_q = replace(_bare(q4), id="glm-5.1")
    _raises(lambda: _pred_glm5_swiglu(spoof_q, _tc(load_release(q4.hf_id)["config"])),
            "glm5 swiglu model_type is not glm_moe_dsa")
    kept_q = replace(_bare(get_model("glm-5.1-fp8")), id="qwen4-35b-a3b-fp8")
    assert _pred_glm5_swiglu(
        kept_q, _tc(load_release("zai-org/GLM-5.1-FP8")["config"])).vec_kind == ""


def test_glm45_stays_unbound_and_qwen4_glm47_use_product_rules():
    rules = ("routed_gated_silu_product", "shared_positive_silu_product")
    for mid in ("qwen4-35b-a3b", "qwen4-35b-a3b-fp8"):
        m = get_model(mid)
        assert m.vec_kind == ""
        assert mid not in vr.GLM5_IDS
        assert mid not in vr.GLM5_BF16_IDS and mid not in vr.GLM5_FP8_IDS
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == rules
        assert {L.product_rule for L in m.layers} == {""}
        assert {L.product_rules for L in m.layers} == {rules}
        assert {L.product_rules for L in m.mtp_layers} == {()}
        names = _names(build_rank_ops(m, 0, Phase("prefill", 1, 16, 0), Shard()))
        assert names.count("mlp_mul") == 2, mid
    for mid in ("glm-4.5", "glm-4.6"):
        m = get_model(mid)
        assert m.vec_kind == ""
        assert mid not in vr.GLM5_IDS
        assert mid not in vr.GLM5_BF16_IDS and mid not in vr.GLM5_FP8_IDS
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert {L.vec_kind for L in m.layers} == {""}
        assert {L.product_rule for L in m.layers} == {""}
        assert {L.product_rules for L in m.layers} == {()}
        assert {L.product_rule for L in m.mtp_layers} == {""}
        assert {L.product_rules for L in m.mtp_layers} == {()}
        li = next((i for i, L in enumerate(m.layers) if L.ffn.kind == "moe"), 0)
        names = _names(build_rank_ops(m, li, Phase("prefill", 1, 16, 0), Shard()))
        assert "mlp_mul" not in names, mid
    glm_rules = (
        "dense_silu_product",
        "routed_shared_one_silu_product",
        "shared_one_silu_product",
    )
    for mid in ("glm-4.7", "glm-4.7-fp8"):
        m = get_model(mid)
        assert m.vec_kind == ""
        assert mid not in vr.GLM5_IDS
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert vr.UNBOUND_MULTI_PRODUCT_RULES[mid] == glm_rules
        assert {L.product_rule for L in m.layers} == {""}
        assert {L.product_rules for L in m.layers} == {glm_rules}
        assert {L.product_rules for L in m.mtp_layers} == {()}
        assert _names(build_rank_ops(m, 0, Phase("prefill", 1, 16, 0), Shard())).count("mlp_mul") == 1
        li = next(i for i, L in enumerate(m.layers) if L.ffn.kind == "moe")
        assert _names(build_rank_ops(m, li, Phase("prefill", 1, 16, 0), Shard())).count("mlp_mul") == 2
    assert get_model("glm-5").vec_kind == "glm5_swiglu"
    assert get_model("glm-5.1").vec_kind == "glm5_swiglu"
    assert get_model("glm-5.1-fp8").vec_kind == "glm5_swiglu"
    assert get_model("qwen3.6-35b-a3b").vec_kind == "qwen35_moe"


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
