"""0.499: Qwen4-35B-A3B and the official FP8 twin on the Qwen4-Exp builder.

Qwen4MoeForConditionalGeneration subclasses Qwen4Exp. The published forward
is the same GDN / QSA / gated-residual / PLE / shared-expert MoE stack.
Geometry is not Qwen3.8-Flash-Next. No new vec_kind and no new product_rule.
Routed plus shared is two rules, so both rows stay out of UNBOUND_PRODUCT_RULES.
0.517 sets product_rules to those two existing ids. product_rule stays empty.
Official FP8 quantizes routed experts and the PLE table only.
"""
from __future__ import annotations

import copy

from accel_dse import __version__
from accel_dse.core.catalog import DECISION_IDS, entries, get_model, list_models
from accel_dse.core.ir import Phase, build_rank_ops, mtp_ops
from accel_dse.core.model import _tc, from_release, load_release
from accel_dse.core.vector_rules import FROZEN_PRODUCT_KINDS, GLM5_IDS, UNBOUND_PRODUCT_RULES
from accel_dse.core.vision import _PREPROC, _VIDEO


_BF = "qwen4-35b-a3b"
_FP = "qwen4-35b-a3b-fp8"
_HF = "Qwen/Qwen4-35B-A3B"
_HF_FP = "Qwen/Qwen4-35B-A3B-FP8"
_FULL = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
_PLE = 128 * 1250028 * 128
_ROUTED = 40 * 8 * 512
_SHARED = 40 * 512


def test_version():
    assert __version__ == "0.521.0"


def test_catalog_tail_and_family():
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[58:60] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index("kimi-k3.1-pro") == 376
    assert ids.index(_BF) == 377
    assert ids.index(_FP) == 378
    assert ids.index("microsoft-decision-1") == 387
    assert ids[ids.index("kimi-k3.1-pro") + 1:ids.index(_FP) + 1] == [_BF, _FP]
    assert ids[ids.index(_FP) + 1:ids.index("microsoft-decision-1")] == [
        "qwen3.6-35b-a3b", "qwen3.6-35b-a3b-fp8", "qwen3.6-27b", "qwen3.6-27b-fp8",
        "glm-5.1", "glm-5.1-fp8", "glm-4.7", "glm-4.7-fp8"]
    assert not any(i.startswith("qwen3-6") for i in ids)
    rows = {x["id"]: x for x in list_models()}
    for mid, hf in ((_BF, _HF), (_FP, _HF_FP)):
        row = rows[mid]
        assert row["hf_id"] == hf
        assert row["family"] == "Qwen4" and row["provider"] == "alibaba" and row["domain"] == "vlm"
        assert row["param_err"] == 0.0
        assert mid not in DECISION_IDS and mid not in UNBOUND_PRODUCT_RULES
    assert rows["qwen3.8-flash-next"]["family"] == "Qwen3.8"
    assert "qwen4_moe" not in FROZEN_PRODUCT_KINDS


def test_official_geometry_reuses_qwen4exp():
    bf, fp, flash = get_model(_BF), get_model(_FP), get_model("qwen3.8-flash-next")
    rel, rel_fp = load_release(_HF), load_release(_HF_FP)
    cfg, tc = rel["config"], rel["config"]["text_config"]
    assert cfg["architectures"] == ["Qwen4MoeForConditionalGeneration"]
    assert cfg["model_type"] == "qwen4_moe" and tc["model_type"] == "qwen4_moe_text"
    assert _tc(cfg)["model_type"] == "qwen4_moe_text"
    assert "quantization_config" not in cfg and rel.get("torch_dtype") == "bfloat16"
    assert (tc["hidden_size"], tc["num_hidden_layers"], tc["num_experts"],
            tc["num_experts_per_tok"], tc["moe_intermediate_size"],
            tc["shared_expert_intermediate_size"]) == (2048, 40, 256, 8, 512, 512)
    assert (tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"],
            tc["partial_rotary_factor"]) == (16, 2, 256, 0.25)
    assert (tc["linear_num_key_heads"], tc["linear_key_head_dim"],
            tc["linear_num_value_heads"], tc["linear_value_head_dim"]) == (16, 128, 32, 128)
    assert (tc["hc_count"], tc["hc_lowrank"]) == (4, 256)
    assert tc["layer_types"] == (["linear_attention"] * 3 + ["full_attention"]) * 10
    assert tc["ple_layer_ids"] == [2] and tc["ple_embed_dim"] == 2048
    assert tc["ngram_vocab_size_base"] == 10_000_000
    assert tc["make_ngram_vocab_size_divisible_by"] == 512
    assert cfg["vision_config"]["model_type"] == "qwen4_moe_vision"
    assert cfg["vision_config"]["out_hidden_size"] == 2048
    assert cfg["vision_config"]["depth"] == 27 and cfg["vision_config"]["hidden_size"] == 1152
    assert tc["mtp_num_hidden_layers"] == 1
    assert tc["mtp"]["layer_types"] == ["full_attention"]
    assert rel["n_tensors"] == 1466 and rel["params_llm"] == 55_518_065_792
    assert rel["params_mtp"] == 858_624_768 and rel["params_vision"] == 446_571_248
    assert rel["bytes_llm"] == 111_036_131_584
    assert set(rel["roles"]["embed"]) == {"bf16"}
    assert set(rel["roles"]["expert"]) == {"bf16"}
    # Flash-Next is the same operator family and a different width. Not this row.
    ft = load_release(flash.hf_id)["config"]["text_config"]
    assert ft["model_type"] == "qwen4_exp_text"
    assert (ft["hidden_size"], ft["num_hidden_layers"], ft["num_experts"]) == (2560, 48, 512)
    assert ft["hc_lowrank"] == 320 and ft["moe_intermediate_size"] == 640
    assert flash.notes[0].startswith("Qwen4Exp 按 transformers modeling_qwen4_exp")
    assert bf.arch == fp.arch == flash.arch
    assert bf.notes[0].startswith("Qwen4 MoE 按 transformers modeling_qwen4_moe")
    for m in (bf, fp):
        pc = m.param_check()
        assert pc["rel_err"] == 0.0 and pc["ours"] == pc["release"] == 55_518_065_792
        assert pc["mtp_ours"] == pc["mtp_release"] == 858_624_768
        assert m.coverage == "full" and not m.coverage_reasons
        assert m.final_norm_params == 0 and m.hidden == 2048 and len(m.layers) == 40
        assert m.lookup_params == _PLE
        assert [i for i, L in enumerate(m.layers) if L.core.kind == "gqa"] == list(_FULL)
        assert sum(L.core.kind == "linear" for L in m.layers) == 30
        assert [i for i, L in enumerate(m.layers) if L.ple_rows] == [1]
        ple = m.layers[1]
        assert (ple.ple_rows, ple.ple_row_dim, ple.ple_conv, ple.ple_dil) == (16, 128, 4, 3)
        assert all(L.gres_n == 4 for L in m.layers)
        assert m.layers[-1].gres_head and len(m.mtp_layers) == 1 and m.mtp_layers[0].gres_head
        ffn = m.layers[0].ffn
        assert (ffn.n_experts, ffn.top_k, ffn.d_expert, ffn.n_shared, ffn.d_shared) == (256, 8, 512, 1, 512)
        assert m.vec_kind == "" and {L.vec_kind for L in m.layers} == {""}
        assert {L.product_rule for L in m.layers} == {""}
        assert {L.product_rules for L in m.layers} == {
            ("routed_gated_silu_product", "shared_positive_silu_product")}
        assert {L.product_rule for L in m.mtp_layers} == {""}
        assert {L.product_rules for L in m.mtp_layers} == {()}
        assert m.vision is not None and m.vision.params == 446_571_248 and m.vision.extra == 0
        assert m.vision.ln_mode == "qwen35" and m.vision.post[1] == (4608, 2048)
        assert m.active_params() == 3_831_985_280
        c = m.layers[3].core
        assert c.qsa == 4 and c.topk == 2048 and c.ctx_eff(2051) == 2051 and c.ctx_eff(2053) == 2049
        assert c.keys_sum(5000) == sum(p if p // 4 <= 512 else 2048 + p % 4 for p in range(1, 5001))
    assert _ROUTED == 163_840 and _SHARED == 20_480
    assert _ROUTED != 48 * 8 * 768   # qwen3-30b-a3b routed width, one rule, not this row
    assert bf.fmt("embed").fmt == "bf16" and bf.fmt("embed").bits == 16.0
    assert bf.lookup_bits == 0.0 and bf.act_fmt == "bf16" and bf.kv_fmt == "bf16"
    assert bf.quantized_release is False
    assert _PREPROC[_HF] == _PREPROC[_HF_FP] == {"min_px": 65536, "max_px": 16777216}
    assert _VIDEO[_HF] == _VIDEO[_HF_FP] == {"min_px": 4096, "max_px": 25165824}

    t, n, h = 8192, 4, bf.hidden
    ops = {o.name: o for o in build_rank_ops(bf, 1, Phase("prefill", batch=1, q=t, ctx=0))}
    assert ops["attn.gr_a_down"].flops == 2 * t * n * h * 256
    assert ops["attn.ple_key"].flops == 2 * t * 2048 * n * h
    assert ops["ple_lookup"].kv_read == t * 16 * 128 * 2
    assert "attn_norm" not in ops and "ffn_norm" not in ops
    mo = {o.name: o for o in mtp_ops(bf, Phase("decode", 1, 1, 1000))}
    assert mo["mtp.fc_hidden"].flops == 2 * n * h * h and mo["mtp.fc_embedding"].flops == 2 * h * h


def test_indexed_attention_is_the_qsa_path():
    rel = load_release(_HF)
    cfg = copy.deepcopy(rel["config"])
    types = cfg["text_config"]["layer_types"]
    cfg["text_config"]["layer_types"] = [
        "indexed_attention" if typ == "full_attention" else typ for typ in types]
    built = from_release("synth", _HF, rel=rel, cfg=cfg)
    base = get_model(_BF)
    assert [L.core.kind for L in built.layers] == [L.core.kind for L in base.layers]
    assert built.param_check()["rel_err"] == 0.0
    bad = copy.deepcopy(rel["config"])
    bad["text_config"]["layer_types"] = list(types)
    bad["text_config"]["layer_types"][0] = "sliding_attention"
    try:
        from_release("bad", _HF, rel=rel, cfg=bad)
    except ValueError as exc:
        assert str(exc) == "qwen4 layer type is not full_attention or linear_attention"
    else:
        raise AssertionError("sliding_attention")


def test_official_fp8_is_expert_and_ple_only():
    m = get_model(_FP)
    rel = load_release(_HF_FP)
    qc = rel["quantization_config"]
    assert qc["quant_method"] == "fp8" and qc["activation_scheme"] == "dynamic"
    assert qc["weight_block_size"] == [128, 128] and qc["weight_per_tensor"] is False
    assert qc["modules_to_convert"] == ["ple.ple_embedding.ngram_embedding"]
    assert len(qc["modules_to_not_convert"]) == 809
    assert not any("experts" in name and "shared" not in name for name in qc["modules_to_not_convert"])
    assert rel["n_tensors"] == 64361
    assert rel["params_llm"] == 55_518_065_792 and rel["params_vision"] == 446_571_248
    assert set(rel["roles"]["expert"]) == {"fp8"}
    assert set(rel["roles"]["attn"]) == {"bf16"}
    assert set(rel["roles"]["shared_expert"]) == {"bf16"}
    assert set(rel["roles"]["embed"]) == {"bf16", "fp8"}
    assert set(rel["roles"]["mtp"]) == {"bf16", "fp8"}
    assert "scale" not in rel["roles"]
    ple = rel["roles"]["embed"]["fp8"]
    assert ple["params"] == _PLE and ple["bytes"] == _PLE + 2
    assert m.lookup_params == _PLE
    assert m.lookup_bits == 8.0 * ple["bytes"] / ple["params"]
    assert m.fmt("embed").fmt == "bf16" and m.fmt("embed").bits == 16.0
    expert = rel["roles"]["expert"]["fp8"]
    assert m.fmt("expert").fmt == "fp8" and m.fmt("expert").bits == 8.0 * expert["bytes"] / expert["params"]
    assert m.fmt("expert").bits == 8.001953125
    assert m.fmt("mtp").fmt == "bf16" and m.fmt("mtp").bits == 16.0
    assert m.act_fmt == "bf16" and m.act_fmt_for("expert") == "fp8" and m.act_fmt_for("attn") == "bf16"
    assert m.kv_fmt == "bf16" and m.quantized_release is True
    assert m.release_bytes == rel["bytes_llm"] == 58_351_282_434
    t = 8192
    ops = {o.name: o for o in build_rank_ops(m, 1, Phase("prefill", batch=1, q=t, ctx=0))}
    assert ops["expert.gate_up"].a_fmt == "fp8" and ops["expert.gate_up"].w_fmt == "fp8"
    assert ops["expert.gate_up"].w_bits == m.fmt("expert").bits
    assert ops["expert.down"].a_fmt == "fp8" and ops["moe.shared_gate_up"].a_fmt == "bf16"
    assert ops["moe.shared_gate_up"].w_fmt == "bf16" and ops["attn.lin_qkv"].a_fmt == "bf16"
    assert ops["attn.lin_qkv"].w_fmt == "bf16" and ops["moe.router"].w_fmt == "bf16"
    assert ops["ple_lookup"].kv_read == t * 16 * 128 * m.lookup_bits / 8
    mo = {o.name: o for o in mtp_ops(m, Phase("decode", 1, 1, 1000))}
    assert mo["mtp.fc_hidden"].w_fmt == "bf16" and mo["mtp.fc_hidden"].a_fmt == "bf16"
    assert mo["mtp.fc_hidden"].w_bits == 16.0
    assert "官方 FP8 只量化路由专家" in " ".join(m.notes)
    assert "词嵌入保持 bf16" in " ".join(m.notes)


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
