"""0.503: Mellum2.1-12B-A2.5B-Thinking silu(gate)*up uses routed_plain_silu_product.

The published experts are plain down(silu(gate) * up) with no shared expert,
no swiglu clamp, and no upcast of the product. vec_kind stays empty. The
row stays outside the front 60. glm-4.5 / glm-4.6 stay off this table and
off glm5_swiglu. llama-3.2-3b stays unbound. 0.507 bills jais-3-0.9b.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops, head_ops
from accel_dse.core.model import _apply_unbound_product_rule, _tc, from_release, load_release
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "mellum2.1-12b-a2.5b-thinking"
WIDTH = 28 * 8 * 896


def _gemm_sig(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _ffn_names(ops):
    keep = {"act", "mlp_mul", "expert_act", "expert_b.act"}
    out = []
    for o in ops:
        if o.kind == "comm":
            continue
        if o.name in keep or o.name.startswith(("mlp.", "moe.", "expert")):
            out.append(o.name)
    return tuple(out)


def _bare(m):
    return replace(m, layers=tuple(replace(L, product_rule="") for L in m.layers))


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


def _vec(ops):
    return sum(o.vec for o in ops if o.kind == "vector"), sum(o.sfu for o in ops if o.kind == "vector")


def test_version_and_catalog_stay():
    assert __version__ == "0.582.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 313
    assert _MID not in ids[:60]
    assert "mellum" not in vr.FROZEN_PRODUCT_KINDS
    assert "glm5_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert "glm-4.5" not in vr.GLM5_IDS and "glm-4.6" not in vr.GLM5_IDS
    assert vr.RULE_ROUTED_PLAIN == "routed_plain_silu_product"
    assert vr.UNBOUND_PRODUCT_RULES[_MID] == vr.RULE_ROUTED_PLAIN
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40


def test_mellum_uses_the_existing_routed_rule():
    """The one row bills silu(gate)*up. vec_kind stays empty."""
    m = get_model(_MID)
    assert m.hf_id == "JetBrains/Mellum2.1-12B-A2.5B-Thinking"
    assert m.vec_kind == ""
    assert all(L.vec_kind == "" and L.product_rule == vr.RULE_ROUTED_PLAIN for L in m.layers)
    assert m.hidden == 2304 and m.n_layers == 28 and not m.mtp_layers
    assert m.vision is None and m.vision_params == 0
    f0 = m.layers[0].ffn
    assert f0.kind == "moe" and f0.gated and f0.d_expert == 896 and f0.top_k == 8
    assert f0.n_experts == 64 and f0.n_shared == 0 and f0.d_shared == 0 and f0.d_ff == 0
    assert m.n_layers * f0.top_k * f0.d_expert == WIDTH
    assert vr.expert_failure("", vr.RULE_ROUTED_PLAIN, f0) == ""
    assert m.layers[0].attn_linears[0].n == 32 * 128
    assert m.layers[0].attn_linears[0].n != m.hidden
    assert m.layers[0].misc_params == 2 * 2304 + 2 * 128
    assert m.layers[0].core.window == 1024 and m.layers[3].core.window is None
    assert [L.core.window for L in m.layers].count(1024) == 21
    assert [L.core.window for L in m.layers].count(None) == 7
    assert m.params() == 12_149_923_072
    assert m.param_check()["rel_err"] == 0.0
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and not m.quantized_release
    assert any(n.startswith("0.503:") for n in m.notes)
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    bare = _bare(m)
    for li in (0, 3):
        ops = build_rank_ops(m, li, ph, Shard())
        bare_ops = build_rank_ops(bare, li, ph, Shard())
        assert _ffn_names(ops) == ("moe.router", "expert.gate_up", "expert_act", "mlp_mul", "expert.down")
        assert _ffn_names(bare_ops) == ("moe.router", "expert.gate_up", "expert.down", "expert_act")
        by = {o.name: o for o in ops}
        bare_by = {o.name: o for o in bare_ops}
        assert _gemm_sig(ops) == _gemm_sig(bare_ops)
        assert by["mlp_mul"].vec == float(4096 * 8 * 896) and by["mlp_mul"].sfu == 0.0
        assert by["mlp_mul"].flops == 0.0 and by["mlp_mul"].a_fmt == "bf16"
        assert by["expert_act"].a_fmt == "bf16"
        assert by["expert_act"].vec == bare_by["expert_act"].vec == 4096 * 8 * 896 * 4
        assert by["expert_act"].sfu == bare_by["expert_act"].sfu == float(4096 * 8 * 896 * 2)
        assert _vec(ops)[0] - _vec(bare_ops)[0] == float(4096 * 8 * 896)
        assert _vec(ops)[1] == _vec(bare_ops)[1]
        assert by["attn_norm"].a_fmt == "bf16" and by["ffn_norm"].a_fmt == "bf16"
        assert "q_rms" not in by and "k_rms" not in by and "gelu" not in by
        assert by["expert.gate_up"].k == 2304 and by["expert.gate_up"].n == 2 * 896
        assert by["expert.down"].k == 896 and by["expert.down"].n == 2304
        assert by["expert.gate_up"].w_fmt == "bf16" and by["expert.down"].w_fmt == "bf16"
        assert by["moe.router"].w_fmt == "bf16"
        assert by["rope"].vec == bare_by["rope"].vec
    got = sum(next(o for o in build_rank_ops(m, li, one, Shard()) if o.name == "mlp_mul").vec
              for li in range(m.n_layers))
    assert got == WIDTH
    head = {o.name: o for o in head_ops(m, ph, Shard())}
    assert head["final_norm"].a_fmt == "bf16" and head["final_norm"].sfu == 0.0
    billed = 0.0
    cleared = 0.0
    for li in range(m.n_layers):
        for o in build_rank_ops(m, li, ph, Shard()):
            if o.kind == "gemm" and o.name.startswith("expert"):
                billed += o.flops
        for o in build_rank_ops(bare, li, ph, Shard()):
            if o.kind == "gemm" and o.name.startswith("expert"):
                cleared += o.flops
    assert billed == cleared == 11_364_483_465_216.0
    split = build_rank_ops(m, 0, ph, Shard(tp=2, ep=2))
    assert next(o for o in split if o.name == "mlp_mul").vec * 2 == 4096 * 8 * 896
    assert next(o for o in split if o.name == "expert.down").k == 896
    narrow = build_rank_ops(m, 0, ph, Shard(tp=2, etp=2))
    assert next(o for o in narrow if o.name == "mlp_mul").vec * 2 == 4096 * 8 * 896
    assert next(o for o in narrow if o.name == "expert.down").k == 448
    try:
        build_rank_ops(m, 0, ph, Shard(tp=2))
        raise AssertionError("tp without ep accepted")
    except ValueError as exc:
        assert "ep" in str(exc) and "tp" in str(exc)
    asked = replace(m, act_fmt="fp8")
    got_fp8 = {o.name: o for o in build_rank_ops(asked, 0, ph, Shard())}
    assert got_fp8["mlp_mul"].a_fmt == "fp8" and got_fp8["expert_act"].a_fmt == "bf16"
    assert got_fp8["expert.gate_up"].a_fmt == "fp8" and got_fp8["expert.gate_up"].w_fmt == "bf16"
    assert got_fp8["attn_norm"].a_fmt == "bf16" and got_fp8["ffn_norm"].a_fmt == "bf16"


def test_gate_rejects_perturbed_configs():
    """A shared expert, a clamp, a dense MLP layer, or a non-silu act is not this rule."""
    m = get_model(_MID)
    rel = load_release(m.hf_id)
    cfg = _tc(rel["config"])
    ph = Phase("prefill", 1, 16, 0)
    cases = (
        ({**cfg, "hidden_act": "gelu"}, "mellum hidden_act is not silu"),
        ({**cfg, "swiglu_limit": 7.0}, "mellum swiglu_limit is set"),
        ({**cfg, "num_shared_experts": 1}, "mellum shared expert is set"),
        ({**cfg, "mlp_layer_types": ["dense"] + list(cfg["mlp_layer_types"][1:])},
         "mellum mlp_layer_types is not all sparse"),
        ({**cfg, "moe_intermediate_size": 768}, "mellum geometry is not the published row"),
        ({**cfg, "sliding_window": 2048}, "mellum sliding_window is not 1024"),
        ({**cfg, "layer_types": ["full_attention"] * 28},
         "mellum layer_types is not the published pattern"),
        ({**cfg, "dtype": "float16"}, "mellum dtype is not bfloat16"),
    )
    for patched, message in cases:
        try:
            from_release(m.id, m.hf_id, rel, patched)
            raise AssertionError(message)
        except ValueError as exc:
            assert str(exc) == message
    shared = replace(m.layers[0], ffn=replace(m.layers[0].ffn, n_shared=1, d_shared=896))
    try:
        build_rank_ops(replace(m, layers=(shared,) + m.layers[1:]), 0, ph, Shard())
        raise AssertionError("shared expert accepted")
    except ValueError as exc:
        assert str(exc) == "routed silu product is not swiglu"
    try:
        from_release(m.id, m.hf_id, rel, cfg)
    except ValueError as exc:
        raise AssertionError(f"published config rejected: {exc}") from exc


def test_other_rows_stay_unbound():
    """glm-4.5 / glm-4.6 stay off Phase C and off glm5_swiglu.

    llama-3.2-3b is inside the front 60.
    gpt-oss-20b has swiglu_limit and is inside the front 60.
    0.507 bills jais-3-0.9b through dense_silu_product.
    """
    ph = Phase("prefill", 1, 16, 0)
    ids = [e["id"] for e in entries()]
    for mid in ("glm-4.5", "glm-4.6", "llama-3.2-3b", "gpt-oss-20b",
                "qwen3-30b-a3b", "qwen3-30b-a3b-fp8"):
        other = get_model(mid)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert other.vec_kind != "glm5_swiglu"
        assert other.layers[0].product_rule == ""
        skipped = _apply_unbound_product_rule(other, _tc(load_release(other.hf_id)["config"]))
        assert skipped is other
        assert "mlp_mul" not in _ffn_names(build_rank_ops(other, 0, ph, Shard()))
    assert ids.index("llama-3.2-3b") == 53 and ids.index("llama-3.2-3b") < 60
    assert ids.index("gpt-oss-20b") == 38 and ids.index("gpt-oss-20b") < 60
    assert ids.index("jais-3-0.9b") == 306 and ids.index("jais-3-0.9b") > 59
    assert get_model("qwen3-vl-30b-a3b").layers[0].product_rule == vr.RULE_ROUTED_PLAIN
    assert get_model("qwen3-vl-30b-a3b").vec_kind == ""
    jais = get_model("jais-3-0.9b")
    assert "jais-3-0.9b" in vr.UNBOUND_PRODUCT_RULES
    assert jais.vec_kind == ""
    assert jais.layers[0].product_rule == vr.RULE_DENSE
    assert jais.n_layers * jais.layers[0].ffn.d_ff == 28 * 5120
    llama = get_model("llama-3.2-3b")
    assert llama.n_layers * llama.layers[0].ffn.d_ff == 28 * 8192
    oss = get_model("gpt-oss-20b")
    assert "swiglu_limit" in load_release(oss.hf_id)["config"]
    assert load_release(oss.hf_id)["config"]["swiglu_limit"] == 7.0


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
