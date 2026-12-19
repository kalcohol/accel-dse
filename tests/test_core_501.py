"""0.501: four official GLM releases on the existing GLM builders.

GLM-5.1 and GLM-5.1-FP8 are GlmMoeDsaForCausalLM (glm_moe_dsa). The bf16
header matches GLM-5 except transformers_version. The FP8 twin is official
block-128 dynamic FP8 of that geometry, not GLM-5.3 (the FP8 of GLM-5.2).
GLM-4.7 and GLM-4.7-FP8 are Glm4MoeForCausalLM (glm4_moe). The bf16 config
matches GLM-4.6. The language param residual matches GLM-4.5 and GLM-4.6.
The FP8 twin is official compressed-tensors W8A8.

No new vec_kind. 0.515 puts the two GLM-5.1 ids on GLM5_IDS
(glm5_swiglu). GLM-4.7 does not reuse glm5_swiglu. 0.518 bills the two
GLM-4.7 rows through product_rules. The four rows stay outside the front 60.
"""
from __future__ import annotations

from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import DECISION_IDS, entries, get_model, list_models
from accel_dse.core.ir import Phase, build_rank_ops, mtp_ops
from accel_dse.core.model import (
    _GLM5_SWIGLU, _tag_glm5_swiglu_vectors, _tc, load_release,
)
from accel_dse.core.vector_rules import (
    FROZEN_PRODUCT_KINDS, GLM5_IDS, UNBOUND_MULTI_PRODUCT_RULES, UNBOUND_PRODUCT_RULES,
)

_GLM47_RULES = (
    "dense_silu_product",
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)

_ROWS = ("glm-5.1", "glm-5.1-fp8", "glm-4.7", "glm-4.7-fp8")
_HF = {
    "glm-5.1": "zai-org/GLM-5.1",
    "glm-5.1-fp8": "zai-org/GLM-5.1-FP8",
    "glm-4.7": "zai-org/GLM-4.7",
    "glm-4.7-fp8": "zai-org/GLM-4.7-FP8",
}
_GLM5_SET = frozenset({
    "glm-5", "glm-5.2", "glm-5.3", "atria-dawn", "atria-dawn-fp8",
    "glm-5.1", "glm-5.1-fp8",
})
_BLOCK = 8.0 + 1.0 / 512.0
_GAP = 92 * 2 * 128 + 89 * 160


def _rel(mid):
    return load_release(_HF[mid])


def _bare(model, new_id):
    return replace(
        model,
        id=new_id,
        layers=tuple(replace(L, vec_kind="") for L in model.layers),
        vec_kind="")


def _bits(role):
    params = sum(slot["params"] for slot in role.values())
    stored = sum(slot["bytes"] * 8 for slot in role.values())
    return stored / params


def _gemms(ops):
    return {o.name: o for o in ops if o.kind == "gemm"}


def _shape(layer):
    ffn, core = layer.ffn, layer.core
    return (
        ffn.kind, ffn.gated, ffn.d_ff, ffn.n_experts, ffn.top_k, ffn.d_expert,
        ffn.n_shared, ffn.d_shared, ffn.latent, layer.misc_params,
        core.kind, core.n_q, core.n_kv, core.qk_dim, core.v_dim, core.kv_lora,
        core.rope_dim, core.idx_heads, core.idx_dim, core.topk,
    )


def test_version():
    assert __version__ == "0.554.0"


def test_catalog_tail_and_billing_invariants():
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[58:60] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index("glm-5.3") == 0
    assert ids.index("glm-5") == 14
    assert ids.index("glm-5.2") == 15
    assert ids[379:383] == [
        "qwen3.6-35b-a3b", "qwen3.6-35b-a3b-fp8", "qwen3.6-27b", "qwen3.6-27b-fp8"]
    assert ids[383:387] == list(_ROWS)
    assert ids.index("microsoft-decision-1") == 387
    assert "glm-5-fp8" not in ids and "glm-4.6-fp8" not in ids
    assert all(ids.index(mid) >= 60 for mid in _ROWS)
    rows = {x["id"]: x for x in list_models()}
    for mid in _ROWS:
        row = rows[mid]
        assert row["hf_id"] == _HF[mid]
        assert row["provider"] == "zhipu" and row["domain"] == "llm"
        assert mid not in DECISION_IDS and mid not in UNBOUND_PRODUCT_RULES
    for mid in ("glm-5.1", "glm-5.1-fp8"):
        assert mid in GLM5_IDS and mid in _GLM5_SWIGLU
    for mid in ("glm-4.7", "glm-4.7-fp8"):
        assert mid not in GLM5_IDS and mid not in _GLM5_SWIGLU
    assert rows["glm-5.1"]["family"] == "GLM-5"
    assert rows["glm-5.1-fp8"]["family"] == "GLM-5"
    assert rows["glm-4.7"]["family"] == "GLM-4.7"
    assert rows["glm-4.7-fp8"]["family"] == "GLM-4.7"
    assert rows["glm-5.1"]["param_err"] == 0.0
    assert rows["glm-5.1-fp8"]["param_err"] == 0.0
    assert rows["glm-4.7"]["param_err"] == rows["glm-4.6"]["param_err"]
    assert rows["glm-4.7-fp8"]["param_err"] == rows["glm-4.6"]["param_err"]
    assert GLM5_IDS == _GLM5_SET and _GLM5_SWIGLU == _GLM5_SET
    for parked in ("glm-4.5", "glm-4.6"):
        spec = get_model(parked)
        assert spec.vec_kind == "" and parked not in UNBOUND_PRODUCT_RULES
        assert parked not in UNBOUND_MULTI_PRODUCT_RULES
        assert {L.product_rule for L in spec.layers} == {""}
        assert {L.product_rules for L in spec.layers} == {()}
        assert {L.vec_kind for L in spec.layers} == {""}
        assert spec.mtp_layers[0].vec_kind == "" and spec.mtp_layers[0].product_rule == ""
    for mid in ("glm-4.7", "glm-4.7-fp8"):
        spec = get_model(mid)
        assert spec.vec_kind == "" and mid not in UNBOUND_PRODUCT_RULES
        assert mid not in GLM5_IDS
        assert UNBOUND_MULTI_PRODUCT_RULES[mid] == _GLM47_RULES
        assert {L.product_rule for L in spec.layers} == {""}
        assert {L.product_rules for L in spec.layers} == {_GLM47_RULES}
        assert {L.vec_kind for L in spec.layers} == {""}
        assert spec.mtp_layers[0].vec_kind == "" and spec.mtp_layers[0].product_rule == ""
        assert spec.mtp_layers[0].product_rules == ()
    for mid in ("glm-5.1", "glm-5.1-fp8"):
        spec = get_model(mid)
        assert spec.vec_kind == "glm5_swiglu" and mid not in UNBOUND_PRODUCT_RULES
        assert {L.product_rule for L in spec.layers} == {""}
        assert {L.vec_kind for L in spec.layers} == {"glm5_swiglu"}
        assert spec.mtp_layers[0].vec_kind == "" and spec.mtp_layers[0].product_rule == ""
    assert "glm-5.1" not in FROZEN_PRODUCT_KINDS and "glm-4.7" not in FROZEN_PRODUCT_KINDS
    assert get_model("glm-5").vec_kind == "glm5_swiglu"
    assert get_model("glm-5.3").vec_kind == "glm5_swiglu"


def test_glm51_matches_glm5_geometry():
    rel = _rel("glm-5.1")
    base = load_release("zai-org/GLM-5")
    assert rel["config"]["transformers_version"] == "5.4.0"
    assert base["config"]["transformers_version"] == "5.0.2.dev0"
    dropped = ("repo", "fetched")
    assert {k: v for k, v in rel.items() if k not in ("config", *dropped)} == {
        k: v for k, v in base.items() if k not in ("config", *dropped)}
    assert {k: v for k, v in rel["config"].items() if k != "transformers_version"} == {
        k: v for k, v in base["config"].items() if k != "transformers_version"}
    cfg = rel["config"]
    assert cfg["architectures"] == ["GlmMoeDsaForCausalLM"]
    assert cfg["model_type"] == "glm_moe_dsa"
    assert "indexer_types" not in cfg and cfg["head_dim"] == 64
    assert cfg["index_n_heads"] == 32 and cfg["index_head_dim"] == 128
    assert cfg["index_topk"] == 2048 and cfg["num_nextn_predict_layers"] == 1
    assert cfg.get("auto_map") is None and cfg.get("quantization_config") is None
    m = get_model("glm-5.1")
    twin = get_model("glm-5")
    assert m.arch == twin.arch == "MLA + DSA MoE"
    assert m.hidden == 6144 and m.vocab == 154880 and m.max_ctx == 202752
    assert m.n_layers == 78 and len(m.mtp_layers) == 1 and m.tie_embeddings is False
    assert [_shape(L) for L in m.layers] == [
        _shape(replace(L, vec_kind="")) for L in twin.layers]
    assert all(L.core.idx_heads == 32 and L.core.idx_dim == 128 for L in m.layers)
    assert sum(L.ffn.kind == "dense" for L in m.layers) == 3
    assert sum(L.ffn.kind == "moe" for L in m.layers) == 75
    width = (3 * 12288 + 75 * (8 + 1) * 2048)
    assert width == 1_419_264
    pc = m.param_check()
    assert pc["rel_err"] == 0.0 and pc["ours"] == pc["release"] == 743_911_218_432
    assert pc["mtp_ours"] == pc["mtp_release"] == 9_952_920_576
    assert m.active_params() == twin.active_params() == 41_784_728_832
    assert m.params() == twin.params() and m.coverage == "full" and not m.coverage_reasons
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and m.quantized_release is False
    assert list(m.formats) == list(twin.formats)
    tagged = _tag_glm5_swiglu_vectors(_bare(m, "glm-5"), _tc(cfg))
    assert tagged.vec_kind == "glm5_swiglu"
    assert all(L.vec_kind == "glm5_swiglu" for L in tagged.layers)
    assert tagged.mtp_layers[0].vec_kind == ""
    own = _tag_glm5_swiglu_vectors(_bare(m, "glm-5.1"), _tc(cfg))
    assert own.vec_kind == "glm5_swiglu"
    assert all(L.vec_kind == "glm5_swiglu" for L in own.layers)
    assert own.mtp_layers[0].vec_kind == ""


def test_glm51_fp8_roles_and_ir():
    rel = _rel("glm-5.1-fp8")
    bf = _rel("glm-5.1")
    cfg = rel["config"]
    assert set(cfg) - set(bf["config"]) == {"quantization_config"}
    assert {k: v for k, v in cfg.items() if k != "quantization_config"} == bf["config"]
    qc = cfg["quantization_config"]
    assert qc["quant_method"] == "fp8" and qc["activation_scheme"] == "dynamic"
    assert qc["fmt"] == "e4m3" and qc["weight_block_size"] == [128, 128]
    assert len(qc["modules_to_not_convert"]) == 712
    assert rel["n_tensors"] == 119028
    assert rel["params_llm"] == bf["params_llm"] and rel["params_mtp"] == bf["params_mtp"]
    assert rel["bytes_llm"] == 746_130_054_912 and rel["bytes_total"] == 756_162_687_872
    assert rel["roles"]["attn"]["bf16"]["params"] == 78 * 6144 * 32 == 15_335_424
    assert rel["roles"]["expert"]["fp8"]["params"] == bf["roles"]["expert"]["bf16"]["params"]
    assert rel["roles"]["norm"]["bf16"]["params"] == bf["roles"]["norm"]["bf16"]["params"]
    m = get_model("glm-5.1-fp8")
    assert m.param_check()["rel_err"] == 0.0
    assert m.param_check()["mtp_ours"] == m.param_check()["mtp_release"]
    assert m.act_fmt == "fp8" and m.kv_fmt == "bf16" and m.quantized_release is True
    assert {k for k, _ in m.formats if k.startswith("act_")} == set()
    for role in ("attn", "mlp", "expert", "shared_expert", "router", "embed", "lm_head", "mtp", "norm"):
        assert m.act_fmt_for(role) == "fp8"
    assert m.fmt("expert").fmt == "fp8" and m.fmt("expert").bits == _BLOCK
    assert m.fmt("mlp").bits == _BLOCK and m.fmt("shared_expert").bits == _BLOCK
    assert m.fmt("attn").fmt == "fp8" and m.fmt("attn").bits == _bits(rel["roles"]["attn"])
    assert m.fmt("router").fmt == "bf16" and m.fmt("router").bits == get_model("glm-5").fmt("router").bits
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.fmt("mtp").fmt == "fp8" and m.fmt("mtp").bits == _bits(rel["roles"]["mtp"])
    assert m.vec_kind == "glm5_swiglu" and m.layers[3].vec_kind == "glm5_swiglu"
    assert m.layers[3].product_rule == "" and m.mtp_layers[0].vec_kind == ""
    ops = _gemms(build_rank_ops(m, 3, Phase("prefill", batch=1, q=8, ctx=0)))
    attn_bits = m.fmt("attn").bits
    for name, op in ops.items():
        if name.startswith("attn.") or name.startswith("idx_"):
            assert op.w_fmt == "fp8" and op.a_fmt == "fp8" and op.w_bits == attn_bits
    assert ops["moe.router"].w_fmt == "bf16" and ops["moe.router"].a_fmt == "fp8"
    assert ops["moe.router"].w_bits == m.fmt("router").bits
    for name in ("expert.gate_up", "expert.down", "moe.shared_gate_up", "moe.shared_down"):
        assert ops[name].w_fmt == "fp8" and ops[name].a_fmt == "fp8"
        assert ops[name].w_bits == _BLOCK
    layer_ops = build_rank_ops(m, 3, Phase("prefill", batch=1, q=8, ctx=0))
    vectors = {o.name: o for o in layer_ops if o.kind == "vector"}
    assert vectors["expert_act"].a_fmt == "bf16"
    muls = [o for o in layer_ops if o.name == "mlp_mul"]
    assert len(muls) == 2
    assert muls[0].vec == float(8 * 2048) and muls[0].a_fmt == "fp8" and muls[0].sfu == 0.0
    assert muls[1].vec == float(8 * 8 * 2048) and muls[1].a_fmt == "fp8" and muls[1].flops == 0
    mo = _gemms(mtp_ops(m, Phase("decode", 1, 1, 1000)))
    assert mo["mtp.eh_proj"].w_fmt == "fp8" and mo["mtp.eh_proj"].a_fmt == "fp8"
    assert mo["mtp.eh_proj"].w_bits == m.fmt("mtp").bits
    assert mo["mtp.head"].w_fmt == "bf16" and mo["mtp.head"].w_bits == 16.0
    assert mo["mtp.head"].a_fmt == "fp8"
    tagged = _tag_glm5_swiglu_vectors(_bare(m, "glm-5.3"), _tc(cfg))
    assert tagged.vec_kind == "glm5_swiglu"
    assert _tag_glm5_swiglu_vectors(_bare(m, "glm-5.1-fp8"), _tc(cfg)).vec_kind == "glm5_swiglu"


def test_glm47_matches_glm46_language_and_glm45_mtp():
    rel = _rel("glm-4.7")
    g46 = load_release("zai-org/GLM-4.6")
    g45 = load_release("zai-org/GLM-4.5")
    assert rel["config"] == g46["config"]
    assert rel["config"]["transformers_version"] == "4.54.0"
    assert rel["config"]["max_position_embeddings"] == 202752
    assert g45["config"]["max_position_embeddings"] == 131072
    assert {k: v for k, v in rel["config"].items() if k != "max_position_embeddings"} == {
        k: v for k, v in g45["config"].items() if k != "max_position_embeddings"}
    cfg = rel["config"]
    assert cfg["architectures"] == ["Glm4MoeForCausalLM"]
    assert cfg["model_type"] == "glm4_moe"
    assert cfg["use_qk_norm"] is True and cfg["partial_rotary_factor"] == 0.5
    assert cfg["attention_bias"] is True and cfg.get("auto_map") is None
    assert rel["n_tensors"] == g45["n_tensors"] == 44691
    assert g46["n_tensors"] == 44689
    assert rel["params_llm"] == g46["params_llm"] == g45["params_llm"] == 352_797_829_024
    assert rel["bytes_llm"] == g46["bytes_llm"] == g45["bytes_llm"]
    assert rel["params_mtp"] == g45["params_mtp"] == 5_539_962_272
    assert g46["params_mtp"] == 3_988_069_792
    assert rel["params_mtp"] - g46["params_mtp"] == 2 * 151552 * 5120
    assert rel["roles"]["mtp"] == g45["roles"]["mtp"]
    assert {k: v for k, v in rel["roles"].items() if k != "mtp"} == {
        k: v for k, v in g46["roles"].items() if k != "mtp"}
    m = get_model("glm-4.7")
    old = get_model("glm-4.6")
    air = get_model("glm-4.5")
    assert m.arch == old.arch == "GQA MoE"
    assert m.hidden == 5120 and m.vocab == 151552 and m.max_ctx == 202752
    assert air.max_ctx == 131072
    assert m.n_layers == 92 and len(m.mtp_layers) == 1 and m.tie_embeddings is False
    assert m.layers[0].core.kind == "gqa" and m.layers[0].core.rope_dim == 0
    assert m.layers[0].core.n_q == 96 and m.layers[0].core.n_kv == 8
    assert m.layers[0].core.qk_dim == 128 and m.layers[0].ffn.kind == "dense"
    assert m.layers[3].ffn.kind == "moe" and m.layers[3].ffn.n_experts == 160
    assert m.layers[3].ffn.top_k == 8 and m.layers[3].ffn.d_expert == 1536
    assert m.layers[3].ffn.n_shared == 1 and m.layers[3].ffn.d_shared == 1536
    assert sum(L.ffn.kind == "dense" for L in m.layers) == 3
    assert sum(L.ffn.kind == "moe" for L in m.layers) == 89
    assert 3 * 12288 + 89 * 8 * 1536 + 89 * 1536 == 1_267_200
    pc = m.param_check()
    assert pc["rel_err"] == old.param_check()["rel_err"] == air.param_check()["rel_err"]
    assert pc["rel_err"] != 0.0
    assert pc["ours"] == old.param_check()["ours"] == pc["release"] - _GAP
    assert pc["release"] == 352_797_829_024
    assert pc["mtp_ours"] == pc["mtp_release"] == air.param_check()["mtp_ours"]
    assert m.mtp_extra_params == air.mtp_extra_params == 1_604_351_392
    assert old.mtp_extra_params == 52_458_912
    assert m.active_params() == old.active_params() == 33_632_228_352
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and m.quantized_release is False
    assert m.coverage == "full" and not m.coverage_reasons
    assert m.vec_kind == "" and m.layers[3].product_rule == ""
    assert m.layers[0].product_rules == _GLM47_RULES
    assert m.layers[3].product_rules == _GLM47_RULES
    assert m.mtp_layers[0].product_rules == ()
    try:
        _tag_glm5_swiglu_vectors(_bare(m, "glm-5"), _tc(cfg))
    except ValueError as exc:
        assert "glm_moe_dsa" in str(exc)
    else:
        raise AssertionError("glm-4.7 must not reuse glm5_swiglu")


def test_glm47_fp8_roles_and_ir():
    rel = _rel("glm-4.7-fp8")
    bf = _rel("glm-4.7")
    cfg = rel["config"]
    assert cfg["model_type"] == "glm4_moe"
    assert cfg["transformers_version"] == "4.52.3"
    assert set(bf["config"]) - set(cfg) == {"initializer_range", "use_cache"}
    assert set(cfg) - set(bf["config"]) == {
        "moe_router_dtype", "quantization_config", "scoring_func", "topk_method"}
    assert cfg["moe_router_dtype"] == "float32"
    assert cfg["scoring_func"] == "sigmoid" and cfg["topk_method"] == "noaux_tc"
    qc = cfg["quantization_config"]
    assert qc["quant_method"] == "compressed-tensors"
    assert qc["format"] == "float-quantized" and qc["quantization_status"] == "compressed"
    assert len(qc["ignore"]) == 839
    group = qc["config_groups"]["group_0"]
    assert group["targets"] == ["Linear"] and group["output_activations"] is None
    act = group["input_activations"]
    weights = group["weights"]
    assert act["dynamic"] is True and act["strategy"] == "token"
    assert act["num_bits"] == 8 and act["type"] == "float" and act["symmetric"] is True
    assert weights["dynamic"] is False and weights["strategy"] == "channel"
    assert weights["num_bits"] == 8 and weights["type"] == "float"
    assert weights["observer"] == "minmax" and weights["symmetric"] is True
    assert rel["n_tensors"] == 88542
    assert rel["params_llm"] == bf["params_llm"] and rel["params_mtp"] == bf["params_mtp"]
    assert rel["bytes_llm"] == 354_902_011_520 and rel["bytes_total"] == 362_052_508_416
    assert rel["roles"]["attn"]["bf16"]["params"] == 92 * 14336 == 1_318_912
    for role in ("embed", "expert", "lm_head", "mlp", "norm", "router", "shared_expert"):
        bf_params = sum(slot["params"] for slot in bf["roles"][role].values())
        fp_params = sum(slot["params"] for slot in rel["roles"][role].values())
        assert fp_params == bf_params
    expert_bits = 8.0 + 32 * (1536 + 1536 + 5120) / (3 * 1536 * 5120)
    mlp_bits = 8.0 + 32 * (12288 + 12288 + 5120) / (3 * 12288 * 5120)
    m = get_model("glm-4.7-fp8")
    assert m.param_check()["rel_err"] == get_model("glm-4.6").param_check()["rel_err"]
    assert m.param_check()["ours"] == get_model("glm-4.7").param_check()["ours"]
    assert m.param_check()["mtp_ours"] == m.param_check()["mtp_release"]
    assert m.act_fmt == "fp8" and m.kv_fmt == "bf16" and m.quantized_release is True
    assert {k for k, _ in m.formats if k.startswith("act_")} == set()
    for role in ("attn", "mlp", "expert", "shared_expert", "router", "embed", "lm_head", "mtp"):
        assert m.act_fmt_for(role) == "fp8"
    assert m.fmt("expert").fmt == "fp8" and m.fmt("expert").bits == expert_bits
    assert m.fmt("shared_expert").bits == expert_bits
    assert m.fmt("mlp").fmt == "fp8" and m.fmt("mlp").bits == mlp_bits
    assert m.fmt("attn").fmt == "fp8" and m.fmt("attn").bits == _bits(rel["roles"]["attn"])
    assert m.fmt("router").fmt == "bf16" and m.fmt("router").bits == get_model("glm-4.7").fmt("router").bits
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.fmt("mtp").fmt == "fp8" and m.fmt("mtp").bits == _bits(rel["roles"]["mtp"])
    assert m.vec_kind == "" and all(L.product_rule == "" for L in m.layers)
    assert all(L.product_rules == _GLM47_RULES for L in m.layers)
    assert m.mtp_layers[0].product_rules == ()
    ops = _gemms(build_rank_ops(m, 3, Phase("prefill", batch=1, q=8, ctx=0)))
    for name in ("attn.qkv", "attn.o"):
        assert ops[name].w_fmt == "fp8" and ops[name].a_fmt == "fp8"
        assert ops[name].w_bits == m.fmt("attn").bits
    assert ops["moe.router"].w_fmt == "bf16" and ops["moe.router"].a_fmt == "fp8"
    assert ops["moe.router"].w_bits == m.fmt("router").bits
    for name in ("expert.gate_up", "expert.down", "moe.shared_gate_up", "moe.shared_down"):
        assert ops[name].w_fmt == "fp8" and ops[name].a_fmt == "fp8"
        assert ops[name].w_bits == expert_bits
    dense = _gemms(build_rank_ops(m, 0, Phase("prefill", batch=1, q=8, ctx=0)))
    for name in ("mlp.gate_up", "mlp.down"):
        assert dense[name].w_fmt == "fp8" and dense[name].a_fmt == "fp8"
        assert dense[name].w_bits == mlp_bits
    layer_ops = build_rank_ops(m, 3, Phase("prefill", batch=1, q=8, ctx=0))
    vectors = {o.name: o for o in layer_ops if o.kind == "vector" and o.name != "mlp_mul"}
    assert vectors["expert_act"].a_fmt == "bf16"
    muls = [o for o in layer_ops if o.name == "mlp_mul"]
    assert len(muls) == 2
    assert muls[0].vec == float(8 * 1536) and muls[0].a_fmt == "fp8" and muls[0].sfu == 0.0
    assert muls[1].vec == float(8 * 8 * 1536) and muls[1].a_fmt == "fp8" and muls[1].flops == 0
    mo = _gemms(mtp_ops(m, Phase("decode", 1, 1, 1000)))
    assert mo["mtp.eh_proj"].w_fmt == "fp8" and mo["mtp.eh_proj"].a_fmt == "fp8"
    assert mo["mtp.eh_proj"].w_bits == m.fmt("mtp").bits
    assert mo["mtp.head"].w_fmt == "bf16" and mo["mtp.head"].w_bits == 16.0
    assert mo["mtp.head"].a_fmt == "fp8"
    try:
        _tag_glm5_swiglu_vectors(_bare(m, "glm-5.3"), _tc(cfg))
    except ValueError as exc:
        assert "glm_moe_dsa" in str(exc)
    else:
        raise AssertionError("glm-4.7-fp8 must not reuse glm5_swiglu")


def test_fingerprints_unchanged():
    import hashlib
    import json

    from tests.test_core_0100 import _fp

    def fpx(top):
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

    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert fpx({}) == "8b2b2628ae241327"
