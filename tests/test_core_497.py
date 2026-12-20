"""0.497: Ling-3.2-air and Ling-3.2-flash on the existing Bailing VL builder.

inclusionAI/Ling-3.2-air (2026-11-23) and inclusionAI/Ling-3.2-flash
(2026-12-07) are BailingMoeV3VLForConditionalGeneration, outer model_type
bailing_moe_v3_vl, text nested as bailing_hybrid. Official dtype is block
fp8 e4m3 with dynamic activations. No new vec_kind and no new product_rule.
The language stacks are same-width clones of the unbilled Ling rows, so both
stay out of UNBOUND_PRODUCT_RULES. Both rows stay outside the front 60.
"""
from __future__ import annotations

import copy

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model, list_models
from accel_dse.core.model import _tc, from_release, load_release
from accel_dse.core.vector_rules import GLM5_IDS, UNBOUND_PRODUCT_RULES
from accel_dse.core.vision import image_grid, video_pre


def _stack(m):
    out = []
    for L in m.layers:
        f = L.ffn
        out.append((
            L.core.kind,
            tuple((x.name, x.k, x.n) for x in L.attn_linears),
            f.kind, f.d_ff, f.n_experts, f.top_k, f.d_expert, f.n_shared, f.d_shared,
            L.misc_params, L.vec_kind, L.product_rule,
        ))
    return out


def _mtp(m):
    L = m.mtp_layers[0]
    f = L.ffn
    return (
        L.core.kind,
        tuple((x.name, x.k, x.n) for x in L.attn_linears),
        f.kind, f.n_experts, f.top_k, f.n_shared, f.d_expert,
        L.misc_params, m.mtp_extra_params, m.mtp_params(),
        L.vec_kind, L.product_rule,
    )


def test_version():
    assert __version__ == "0.572.0"


def test_ling32_reuses_bailing_vl():
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[58:60] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index("ling-3.2-air") == 374
    assert ids.index("ling-3.2-flash") == 375
    assert ids.index("microsoft-decision-1") == 387
    assert ids[ids.index("eta0-27b") + 1:ids.index("ling-3.2-flash") + 1] == [
        "ling-3.2-air", "ling-3.2-flash"]

    air, flash = get_model("ling-3.2-air"), get_model("ling-3.2-flash")
    text, vl, prev = get_model("ling-3.0-flash"), get_model("ling-3.0-flash-vl"), get_model("ling-3.1-flash")
    rel_air, rel_flash = load_release(air.hf_id), load_release(flash.hf_id)

    assert _stack(air) == _stack(text)
    assert _stack(flash) == _stack(prev)
    assert _mtp(air) == _mtp(text)
    gemm_air = _mtp(air)[:7]
    gemm_flash, gemm_prev = _mtp(flash), _mtp(prev)
    assert gemm_flash[:7] == gemm_prev[:7]
    assert gemm_flash[7] - gemm_prev[7] == 512
    assert gemm_prev[8] - gemm_flash[8] == 512
    assert gemm_flash[9] == gemm_prev[9] == 8_174_197_248
    assert gemm_air == _mtp(text)[:7]
    # Air declares one MTP layer. Flash-VL has no MTP, so the 0.566 notes
    # differ only in that sentence. Flash omits num_nextn_predict_layers:
    # one extra note is the weight-inferred MTP, one is the vision note,
    # and one is the 0.566 bill. Only the vision note is shared with flash-VL.
    air_only = [n for n in air.notes if n not in vl.notes]
    vl_only = [n for n in vl.notes if n not in air.notes]
    assert len(air_only) == 1 and air_only[0].startswith("0.566")
    assert len(vl_only) == 1 and vl_only[0].startswith("0.566")
    assert "MTP stays untagged." in air_only[0]
    assert "There is no MTP." in vl_only[0]
    flash_only = [n for n in flash.notes if n not in prev.notes]
    assert len(flash_only) == 3
    assert sum(n in vl.notes for n in flash_only) == 1
    assert any(n.startswith("0.566") for n in flash_only)

    assert air.vision == vl.vision
    assert air.vision.params == 434_248_944
    assert flash.vision.params == 451_553_520
    assert flash.vision.post == ((4608, 4096), (4096, 4096))
    assert air.vision.post == ((4608, 2560), (2560, 2560))
    assert air.vision.family == flash.vision.family == "qwen"
    assert air.vision.ln_mode == flash.vision.ln_mode == "ling"
    assert air.vision.hidden == flash.vision.hidden == 1152
    assert air.vision.deepstack == flash.vision.deepstack == 0
    assert image_grid(air.vision, 1024, 768).llm_tokens == 768
    assert image_grid(flash.vision, 1024, 768).llm_tokens == 768
    assert video_pre(air) is None and video_pre(flash) is None

    for m, rel, language, mtp, vis, nt, total, llm_b, mtp_b, layers, group, dense, hidden, inter, de in (
        (air, rel_air, 124_414_211_552, 3_072_194_048, 434_248_944, 127_464,
         129_263_339_472, 125_307_468_144, 3_087_373_440, 42, 6, 2, 2560, 6144, 768),
        (flash, rel_flash, 563_946_483_520, 8_174_197_248, 451_553_520, 214_358,
         574_656_388_192, 565_541_421_184, 8_211_859_968, 72, 8, 4, 4096, 10240, 1280),
    ):
        cfg, tc = rel["config"], rel["config"]["text_config"]
        q = cfg["quantization_config"]
        assert m.hf_id == rel["repo"]
        assert cfg["architectures"] == ["BailingMoeV3VLForConditionalGeneration"]
        assert cfg["model_type"] == "bailing_moe_v3_vl" and tc["model_type"] == "bailing_hybrid"
        assert cfg["dtype"] == "bfloat16" and q["quant_method"] == "fp8"
        assert q["fmt"] == "e4m3" and q["activation_scheme"] == "dynamic"
        assert q["weight_block_size"] == [128, 128]
        assert any("visual" in name for name in q["modules_to_not_convert"])
        assert any("linear_proj" in name for name in q["modules_to_not_convert"])
        assert tc.get("num_shared_experts") is None
        assert tc["moe_shared_expert_intermediate_size"] == de
        assert tc.get("shared_expert_intermediate_size") is None
        assert (tc["hidden_size"], tc["intermediate_size"], tc["num_hidden_layers"],
                tc["layer_group_size"], tc["first_k_dense_replace"]) == (
            hidden, inter, layers, group, dense)
        assert (tc["num_experts"], tc["num_experts_per_tok"], tc["moe_intermediate_size"]) == (512, 8, de)
        assert tc["gated_attention_proj_granularity_type"] == "head_wise"
        assert (tc["n_group"], tc["topk_group"]) == (8, 4)
        assert tc["vocab_size"] == 157184 and tc["max_position_embeddings"] == 262144
        assert isinstance(tc["expert_swiglu_limit_list"], list) and len(tc["expert_swiglu_limit_list"]) == layers
        vc = cfg["vision_config"]
        assert vc["model_type"] == "qwen3_moe_vit" and vc["disable_merger_proj"] is True
        assert vc["out_hidden_size"] == 4608 and vc["deepstack_visual_indexes"] == []
        assert vc["hidden_act"] == "gelu_pytorch_tanh"
        assert m.param_check()["rel_err"] == 0.0
        assert m.params() == language == rel["params_llm"]
        assert m.mtp_params() == mtp == rel["params_mtp"]
        assert m.vision.params == vis == rel["params_vision"]
        assert rel["n_tensors"] == nt and rel["bytes_total"] == total
        assert rel["bytes_llm"] == llm_b and rel["bytes_mtp"] == mtp_b
        assert rel["roles"]["vision"] == {"bf16": {"params": vis, "bytes": vis * 2}}
        assert m.quantized_release is True and m.act_fmt == "fp8" and m.kv_fmt == "bf16"
        assert m.hidden == hidden and len(m.layers) == layers
        moe = [L.ffn for L in m.layers if L.ffn.kind == "moe"]
        dense_l = [L for L in m.layers if L.ffn.kind == "dense"]
        assert len(dense_l) == dense and len(moe) == layers - dense
        assert (moe[0].n_experts, moe[0].top_k, moe[0].d_expert, moe[0].n_shared, moe[0].d_shared) == (
            512, 8, de, 1, de)
        assert moe[0].groups == (8, 4)
        assert {L.vec_kind for L in m.layers} == {""}
        assert {L.product_rule for L in m.layers} == {""}
        assert m.vec_kind == "" and m.id not in UNBOUND_PRODUCT_RULES
        assert m.coverage == "full" and m.tie_embeddings is False
        assert m.max_ctx == 262144 and m.vocab == 157184
        assert rel.get("domain") is None
        row = next(e for e in entries() if e["id"] == m.id)
        listed = next(e for e in list_models() if e["id"] == m.id)
        assert row["decision"] is False and listed["domain"] == "vlm"
        assert listed["provider"] == "ant" and listed["family"] == "Ling-3.2"
        fmts = dict(m.formats)
        assert set(fmts) == {"attn", "embed", "expert", "lm_head", "mlp", "mtp", "router", "shared_expert"}
        for role in ("attn", "expert", "mlp", "mtp", "shared_expert"):
            assert fmts[role].fmt == "fp8" and fmts[role].bits > 8.0
        for role in ("embed", "lm_head", "router"):
            assert fmts[role].fmt == "bf16" and fmts[role].bits == 16.0

    assert air.formats != text.formats
    assert flash.formats == prev.formats
    assert air.active_params() == text.active_params() == 5_505_693_152
    assert flash.active_params() == prev.active_params() == 24_894_533_440
    assert air.params() + air.mtp_params() + air.vision.params == 127_920_654_544
    assert flash.params() + flash.mtp_params() + flash.vision.params == 572_572_234_288
    assert rel_air["config"]["rope_scaling"]["rope_type"] == "yarn"
    assert rel_air["config"]["rope_scaling"]["factor"] == 4.0
    assert "rope_scaling" not in rel_flash["config"]
    assert rel_air["config"]["text_config"]["num_nextn_predict_layers"] == 1
    assert "num_nextn_predict_layers" not in rel_flash["config"]["text_config"]
    assert [e["id"] for e in list_models() if e["family"] == "Ling-3.2"] == [
        "ling-3.2-flash", "ling-3.2-air"]


def test_outer_vl_type_keeps_the_shared_expert():
    air = load_release("inclusionAI/Ling-3.2-air")
    flash = load_release("inclusionAI/Ling-3.2-flash")
    old = load_release("inclusionAI/Ling-3.0-flash-VL")
    assert _tc(air["config"])["model_type"] == "bailing_moe_v3_vl"
    assert _tc(flash["config"])["model_type"] == "bailing_moe_v3_vl"
    assert _tc(old["config"])["model_type"] == "bailing_moe_v3_vl"
    assert old["config"]["text_config"].get("model_type") is None
    bad = copy.deepcopy(air["config"])
    bad["text_config"]["model_type"] = "bailing_moe"
    try:
        from_release("ling-3.2-air", air["repo"], air, bad)
    except ValueError as exc:
        assert str(exc) == "bailing_moe_v3_vl text model_type is not bailing_hybrid"
    else:
        raise AssertionError("nested model_type accepted")


def test_glm_phase_c_unchanged():
    for mid in ("glm-4.5", "glm-4.6"):
        m = get_model(mid)
        assert m.vec_kind == "" and mid not in GLM5_IDS and mid not in UNBOUND_PRODUCT_RULES
        assert {L.product_rule for L in m.layers} == {""}
        assert {L.vec_kind for L in m.layers} == {""}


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

