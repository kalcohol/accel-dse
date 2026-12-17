"""0.500: four official Qwen3.6 releases on the existing Qwen3.5 builders.

Qwen3.6-35B-A3B is Qwen3_5MoeForConditionalGeneration (qwen3_5_moe /
qwen3_5_moe_text). The bf16 header matches startlux-decision-v1-35b-a3b.
Qwen3.6-27B is Qwen3_5ForConditionalGeneration (qwen3_5 / qwen3_5_text).
The bf16 and official FP8 headers match Qwen3.8-27B except transformers_version.
No new vec_kind and no product_rule. 0.514 puts the two 35B-A3B ids on
QWEN35_IDS. The 27B rows stay out of UNBOUND_PRODUCT_RULES and off the
qwen35_moe allowlist. The four rows stay outside the front 60.
"""
from __future__ import annotations

from accel_dse import __version__
from accel_dse.core.catalog import DECISION_IDS, entries, get_model, list_models
from accel_dse.core.ir import Phase, build_rank_ops, mtp_ops
from accel_dse.core.model import load_release
from accel_dse.core.vector_rules import FROZEN_PRODUCT_KINDS, GLM5_IDS, QWEN35_IDS, UNBOUND_PRODUCT_RULES
from accel_dse.core.vision import image_grid, video_pre

_ROWS = (
    "qwen3.6-35b-a3b",
    "qwen3.6-35b-a3b-fp8",
    "qwen3.6-27b",
    "qwen3.6-27b-fp8",
)
_HF = {
    "qwen3.6-35b-a3b": "Qwen/Qwen3.6-35B-A3B",
    "qwen3.6-35b-a3b-fp8": "Qwen/Qwen3.6-35B-A3B-FP8",
    "qwen3.6-27b": "Qwen/Qwen3.6-27B",
    "qwen3.6-27b-fp8": "Qwen/Qwen3.6-27B-FP8",
}
_MOE = ("qwen3.6-35b-a3b", "qwen3.6-35b-a3b-fp8")
_DENSE = ("qwen3.6-27b", "qwen3.6-27b-fp8")
_ROUTED = 40 * 8 * 512
_SHARED = 40 * 512
_DENSE_W = 64 * 17408
_BLOCK = 8.0009765625


def _drop_tv(cfg):
    out = {k: v for k, v in cfg.items() if k != "transformers_version"}
    for side in ("text_config", "vision_config"):
        block = out.get(side)
        if isinstance(block, dict):
            out[side] = {k: v for k, v in block.items() if k != "transformers_version"}
    return out


def test_version():
    assert __version__ == "0.515.0"


def test_catalog_tail_and_unbound_invariants():
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[58:60] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index("qwen4-35b-a3b-fp8") == 378
    assert ids[379:383] == list(_ROWS)
    assert ids.index("microsoft-decision-1") == 387
    assert all(ids.index(mid) >= 60 for mid in _ROWS)
    rows = {x["id"]: x for x in list_models()}
    for mid in _ROWS:
        row = rows[mid]
        assert row["hf_id"] == _HF[mid]
        assert row["family"] == "Qwen3.6" and row["provider"] == "alibaba" and row["domain"] == "vlm"
        assert row["param_err"] == 0.0
        assert mid not in DECISION_IDS and mid not in UNBOUND_PRODUCT_RULES
    for mid in _MOE:
        assert mid in QWEN35_IDS
    for mid in _DENSE:
        assert mid not in QWEN35_IDS
    assert "qwen3.6" not in FROZEN_PRODUCT_KINDS and "qwen3_5_moe" not in FROZEN_PRODUCT_KINDS
    assert "startlux-decision-v1-35b-a3b" in QWEN35_IDS
    assert "ornith-1.5-35b-a3b" in QWEN35_IDS and "ornith-1.5-35b-a3b-fp8" in QWEN35_IDS
    assert "qwen3.8-27b" in UNBOUND_PRODUCT_RULES and "qwen3.8-27b-fp8" in UNBOUND_PRODUCT_RULES
    assert "sage-decision-1.5-27b" not in UNBOUND_PRODUCT_RULES
    assert "sage-decision-1.5-9b" not in UNBOUND_PRODUCT_RULES
    assert get_model("qwen3.8-27b").layers[0].product_rule == "dense_silu_product"
    assert get_model("qwen3.8-27b").vec_kind == ""
    assert get_model("startlux-decision-v1-35b-a3b").layers[0].vec_kind == "qwen35_moe"
    assert get_model("sage-decision-1.5-27b").layers[0].product_rule == ""
    assert get_model("sage-decision-1.5-27b").vec_kind == ""
    for parked in ("glm-4.5", "glm-4.6"):
        g = get_model(parked)
        assert g.vec_kind == "" and parked not in GLM5_IDS and parked not in UNBOUND_PRODUCT_RULES
        assert {L.product_rule for L in g.layers} == {""}
        assert {L.vec_kind for L in g.layers} == {""}


def test_official_geometry_reuses_qwen35():
    moe, dense = get_model("qwen3.6-35b-a3b"), get_model("qwen3.6-27b")
    twin_m, twin_d = get_model("startlux-decision-v1-35b-a3b"), get_model("qwen3.8-27b")
    rel_m, rel_s = load_release(moe.hf_id), load_release(twin_m.hf_id)
    rel_d, rel_q = load_release(dense.hf_id), load_release(twin_d.hf_id)
    assert {k: v for k, v in rel_m.items() if k not in ("repo", "fetched")} == {
        k: v for k, v in rel_s.items() if k not in ("repo", "fetched")}
    assert _drop_tv(rel_d["config"]) == _drop_tv(rel_q["config"])
    assert rel_d["config"]["transformers_version"] == "4.57.1"
    assert rel_q["config"]["transformers_version"] == "5.8.0.dev0"
    assert {k: v for k, v in rel_d.items() if k not in ("repo", "fetched", "config")} == {
        k: v for k, v in rel_q.items() if k not in ("repo", "fetched", "config")}
    cfg, tc = rel_m["config"], rel_m["config"]["text_config"]
    assert cfg["architectures"] == ["Qwen3_5MoeForConditionalGeneration"]
    assert cfg["model_type"] == "qwen3_5_moe" and tc["model_type"] == "qwen3_5_moe_text"
    assert cfg["vision_config"]["model_type"] == "qwen3_5_moe"
    assert "quantization_config" not in cfg and tc["dtype"] == "bfloat16"
    assert (tc["hidden_size"], tc["num_hidden_layers"], tc["num_experts"],
            tc["num_experts_per_tok"], tc["moe_intermediate_size"],
            tc["shared_expert_intermediate_size"]) == (2048, 40, 256, 8, 512, 512)
    assert (tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"],
            tc["partial_rotary_factor"]) == (16, 2, 256, 0.25)
    assert (tc["linear_num_key_heads"], tc["linear_key_head_dim"],
            tc["linear_num_value_heads"], tc["linear_value_head_dim"]) == (16, 128, 32, 128)
    assert tc["hidden_act"] == "silu" and tc["attn_output_gate"] is True
    assert tc["layer_types"] == (["linear_attention"] * 3 + ["full_attention"]) * 10
    assert tc["mtp_num_hidden_layers"] == 1 and tc["vocab_size"] == 248320
    assert tc["rope_parameters"]["mrope_section"] == [11, 11, 10]
    assert tc["rope_parameters"]["partial_rotary_factor"] == 0.25
    assert rel_m["n_tensors"] == 1045 and rel_m["params_llm"] == 34_660_610_688
    assert rel_m["params_mtp"] == 844_640_768 and rel_m["params_vision"] == 446_571_248
    assert rel_m["bytes_total"] == 71_903_645_408
    dcfg, dtc = rel_d["config"], rel_d["config"]["text_config"]
    assert dcfg["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert dcfg["model_type"] == "qwen3_5" and dtc["model_type"] == "qwen3_5_text"
    assert dcfg["vision_config"]["model_type"] == "qwen3_5"
    assert dcfg["language_model_only"] is False and dtc["output_gate_type"] == "swish"
    assert (dtc["hidden_size"], dtc["intermediate_size"], dtc["num_hidden_layers"]) == (5120, 17408, 64)
    assert (dtc["num_attention_heads"], dtc["num_key_value_heads"], dtc["head_dim"]) == (24, 4, 256)
    assert (dtc["linear_num_key_heads"], dtc["linear_num_value_heads"]) == (16, 48)
    assert rel_d["n_tensors"] == 1199 and rel_d["params_llm"] == 26_895_998_464
    assert rel_d["params_mtp"] == 424_699_392 and rel_d["params_vision"] == 460_730_096
    assert rel_d["bytes_llm"] == 53_791_996_928 and rel_d["bytes_total"] == 55_562_855_904
    for mid in _MOE:
        m = get_model(mid)
        pc = m.param_check()
        assert pc["rel_err"] == 0.0 and pc["ours"] == pc["release"] == 34_660_610_688
        assert pc["mtp_ours"] == pc["mtp_release"] == 844_640_768
        assert m.coverage == "full" and not m.coverage_reasons
        assert m.hidden == 2048 and len(m.layers) == 40 and len(m.mtp_layers) == 1
        ffn = m.layers[0].ffn
        assert (ffn.kind, ffn.n_experts, ffn.top_k, ffn.d_expert, ffn.n_shared, ffn.d_shared, ffn.gated) == (
            "moe", 256, 8, 512, 1, 512, True)
        assert sum(L.core.kind == "linear" for L in m.layers) == 30
        assert sum(L.core.kind == "gqa" for L in m.layers) == 10
        assert m.mtp_layers[0].core.kind == "gqa" and m.mtp_layers[0].ffn.kind == "moe"
        assert m.vec_kind == "qwen35_moe" and {L.vec_kind for L in m.layers} == {"qwen35_moe"}
        assert {L.vec_kind for L in m.mtp_layers} == {""}
        assert {L.product_rule for L in m.layers} == {""}
        assert {L.product_rule for L in m.mtp_layers} == {""}
        assert m.vision is not None and m.vision.params == 446_571_248 and m.vision.extra == 0
        assert m.vision.ln_mode == "qwen35" and m.vision.family == "qwen"
        assert m.vision.post[1] == (4608, 2048) and m.vision.vec_fmt == "bf16"
        assert image_grid(m.vision, 1024, 1024) == image_grid(twin_m.vision, 1024, 1024)
        assert video_pre(m) == {"min_px": 4096, "max_px": 25165824}
        assert m.active_params() == twin_m.active_params() == 3_454_988_928
        assert m.max_ctx == 262144 and m.vocab == 248320 and m.tie_embeddings is False
    assert _ROUTED == 163_840 and _SHARED == 20_480
    for mid in _DENSE:
        m = get_model(mid)
        pc = m.param_check()
        assert pc["rel_err"] == 0.0 and pc["ours"] == pc["release"] == 26_895_998_464
        assert pc["mtp_ours"] == pc["mtp_release"] == 424_699_392
        assert m.coverage == "full" and m.hidden == 5120 and len(m.layers) == 64
        assert len(m.mtp_layers) == 1 and m.mtp_layers[0].ffn.kind == "dense"
        ffn = m.layers[0].ffn
        assert (ffn.kind, ffn.d_ff, ffn.gated, ffn.n_experts) == ("dense", 17408, True, 0)
        assert sum(L.core.kind == "linear" for L in m.layers) == 48
        assert sum(L.core.kind == "gqa" for L in m.layers) == 16
        assert m.vec_kind == "" and {L.vec_kind for L in m.layers} == {""}
        assert {L.product_rule for L in m.layers} == {""}
        assert {L.product_rule for L in m.mtp_layers} == {""}
        assert m.vision is not None and m.vision.params == 460_730_096
        assert m.vision.post[1] == (4608, 5120) and m.vision.ln_mode == "qwen35"
        assert image_grid(m.vision, 1024, 1024) == image_grid(twin_d.vision, 1024, 1024)
        assert video_pre(m) == video_pre(twin_d)
        assert m.active_params() == 26_895_998_464
    assert _DENSE_W == 1_114_112
    assert get_model("qwen3.6-27b").release_bytes == get_model("qwen3.8-27b").release_bytes


def test_official_fp8_roles():
    moe, dense = get_model("qwen3.6-35b-a3b-fp8"), get_model("qwen3.6-27b-fp8")
    twin = get_model("qwen3.8-27b-fp8")
    rel, rel_d = load_release(moe.hf_id), load_release(dense.hf_id)
    rel_q = load_release(twin.hf_id)
    assert rel_d["quantization_config"] == rel_q["quantization_config"]
    assert list(dense.formats) == list(twin.formats)
    assert dense.act_fmt == twin.act_fmt == "fp8" and dense.kv_fmt == "bf16"
    assert dense.quantized_release is True and dense.release_bytes == twin.release_bytes == 29_468_003_328
    assert rel_d["n_tensors"] == 1606 and rel_d["bytes_total"] == rel_q["bytes_total"] == 30_866_663_264
    qc = rel["quantization_config"]
    assert qc["quant_method"] == "fp8" and qc["activation_scheme"] == "dynamic"
    assert qc["fmt"] == "e4m3" and qc["weight_block_size"] == [128, 128]
    assert len(qc["modules_to_not_convert"]) == 648
    assert "lm_head" in qc["modules_to_not_convert"]
    assert any(name.endswith("embed_tokens") for name in qc["modules_to_not_convert"])
    assert any(name.endswith("linear_attn.in_proj_a") for name in qc["modules_to_not_convert"])
    assert any(name.endswith("linear_attn.in_proj_b") for name in qc["modules_to_not_convert"])
    assert not any("experts" in name and "shared" not in name for name in qc["modules_to_not_convert"])
    assert rel["n_tensors"] == 64196
    assert rel["params_llm"] == 34_660_610_688 and rel["bytes_llm"] == 35_707_978_496
    assert rel["bytes_total"] == 37_454_789_472
    assert set(rel["roles"]["expert"]) == {"fp8"}
    assert set(rel["roles"]["shared_expert"]) == {"fp8"}
    assert set(rel["roles"]["embed"]) == {"bf16"} and set(rel["roles"]["lm_head"]) == {"bf16"}
    assert set(rel["roles"]["router"]) == {"bf16"} and set(rel["roles"]["vision"]) == {"bf16"}
    assert set(rel["roles"]["attn"]) == {"bf16", "fp8"}
    assert set(rel["roles"]["mtp"]) == {"bf16", "fp8"}
    assert moe.fmt("expert").fmt == "fp8" and moe.fmt("expert").bits == _BLOCK
    assert moe.fmt("shared_expert").fmt == "fp8" and moe.fmt("shared_expert").bits == _BLOCK
    assert moe.fmt("attn").fmt == "fp8" and moe.fmt("attn").bits == _BLOCK
    assert moe.fmt("lin_ba").fmt == "bf16" and moe.fmt("lin_ba").bits == 16.0
    assert moe.fmt("router").fmt == "bf16" and moe.fmt("embed").fmt == "bf16"
    assert moe.fmt("lm_head").fmt == "bf16"
    mtp = rel["roles"]["mtp"]
    bits = 8.0 * (mtp["bf16"]["bytes"] + mtp["fp8"]["bytes"]) / (mtp["bf16"]["params"] + mtp["fp8"]["params"])
    assert moe.fmt("mtp").fmt == "fp8" and moe.fmt("mtp").bits == bits
    assert moe.act_fmt == "fp8" and moe.kv_fmt == "bf16" and moe.quantized_release is True
    assert moe.act_fmt_for("expert") == "fp8" and moe.act_fmt_for("shared_expert") == "fp8"
    assert moe.act_fmt_for("attn") == "fp8" and moe.act_fmt_for("lin_ba") == "fp8"
    assert moe.act_fmt_for("router") == "fp8"
    assert moe.vision.vec_fmt == "bf16" and moe.release_bytes == rel["bytes_llm"]
    ops = {o.name: o for o in build_rank_ops(moe, 0, Phase("prefill", batch=1, q=8, ctx=0))}
    assert ops["expert.gate_up"].w_fmt == "fp8" and ops["expert.gate_up"].a_fmt == "fp8"
    assert ops["expert.gate_up"].w_bits == _BLOCK
    assert ops["moe.shared_gate_up"].w_fmt == "fp8" and ops["moe.shared_gate_up"].a_fmt == "fp8"
    assert ops["attn.lin_qkv"].w_fmt == "fp8" and ops["attn.lin_ba"].w_fmt == "bf16"
    assert ops["attn.lin_ba"].a_fmt == "fp8" and ops["attn.lin_ba"].w_bits == 16.0
    assert ops["moe.router"].w_fmt == "bf16" and ops["moe.router"].a_fmt == "fp8"
    assert ops["moe.shared_expert_gate"].w_fmt == "bf16"
    full = {o.name: o for o in build_rank_ops(moe, 3, Phase("prefill", batch=1, q=8, ctx=0))}
    assert full["attn.qkv"].w_fmt == "fp8" and full["attn.o"].w_fmt == "fp8"
    assert full["attn.qkv"].a_fmt == "fp8"
    mo = {o.name: o for o in mtp_ops(moe, Phase("decode", 1, 1, 1000))}
    assert mo["expert.gate_up"].w_fmt == "fp8" and mo["mtp.eh_proj"].w_fmt == "fp8"
    assert mo["mtp.eh_proj"].w_bits == bits and mo["mtp.head"].w_fmt == "bf16"
    dops = {o.name: o for o in build_rank_ops(dense, 0, Phase("prefill", batch=1, q=8, ctx=0))}
    tops = {o.name: o for o in build_rank_ops(twin, 0, Phase("prefill", batch=1, q=8, ctx=0))}
    for name in ("attn.lin_qkv", "attn.lin_ba", "mlp.gate_up", "mlp.down"):
        assert (dops[name].w_fmt, dops[name].a_fmt, dops[name].w_bits) == (
            tops[name].w_fmt, tops[name].a_fmt, tops[name].w_bits)
    assert dops["mlp.gate_up"].w_fmt == "fp8" and dops["attn.lin_ba"].w_fmt == "bf16"
    assert dops["mlp.gate_up"].a_fmt == "fp8" and dops["attn.lin_ba"].a_fmt == "fp8"
    bf = get_model("qwen3.6-35b-a3b")
    assert bf.quantized_release is False and bf.act_fmt == "bf16"
    assert all(fmt.fmt == "bf16" and fmt.bits == 16.0 for _, fmt in bf.formats)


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
