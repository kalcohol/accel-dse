"""0.496: Sage-Decision-1.5 and ETA0-27B on the existing Qwen3.5 hybrid builder.

Five Sage-Decision-1.5 releases (2026-12-15) and OpenMOSS-Team/ETA0-27B
(2026-12-12) are Qwen3_5ForConditionalGeneration, model_type qwen3_5, bf16.
Sage marks full attention non-causal through the existing AttnCore.causal
flag. No new vec_kind and no new product_rule. Same-width clones of the
already billed qwen3.5-9b and qwen3.8-27b stay out of UNBOUND_PRODUCT_RULES.
The six rows stay outside the front 60.
"""
from __future__ import annotations

import copy

from accel_dse.core.catalog import entries, get_model, list_models
from accel_dse.core.model import from_release, load_release
from accel_dse.core.vector_rules import UNBOUND_PRODUCT_RULES
from accel_dse.core.vision import image_grid, video_pre

# id, hf, twin, hidden, intermediate, layers, q heads, kv heads, head dim,
# linear key heads, value heads, key dim, value dim, linear layers, full layers,
# language params, vision params, tensors, bytes_total, tie, full-attention causal
_ROWS = (
    ("sage-decision-1.5-0.8b", "internlm/Sage-Decision-1.5-0.8B", "intern-decision-0.8b",
     1024, 3584, 24, 8, 2, 256, 16, 16, 128, 128, 18, 6,
     752_393_024, 100_592_896, 473, 1_705_971_840, True, False),
    ("sage-decision-1.5-2b", "internlm/Sage-Decision-1.5-2B", "intern-decision-2b",
     2048, 6144, 24, 8, 2, 256, 16, 16, 128, 128, 18, 6,
     1_881_825_088, 331_416_576, 617, 4_426_483_328, True, False),
    ("sage-decision-1.5-4b", "internlm/Sage-Decision-1.5-4B", "intern-decision-4b",
     2560, 9216, 32, 16, 4, 256, 16, 32, 128, 128, 24, 8,
     4_205_751_296, 333_514_240, 723, 9_078_531_072, True, False),
    ("sage-decision-1.5-9b", "internlm/Sage-Decision-1.5-9B", "qwen3.5-9b",
     4096, 12288, 32, 16, 4, 256, 16, 32, 128, 128, 24, 8,
     8_953_803_264, 456_010_480, 760, 18_819_627_488, False, False),
    ("sage-decision-1.5-27b", "internlm/Sage-Decision-1.5-27B", "qwen3.8-27b",
     5120, 17408, 64, 24, 4, 256, 16, 48, 128, 128, 48, 16,
     26_895_998_464, 460_730_096, 1184, 54_713_457_120, False, False),
    ("eta0-27b", "OpenMOSS-Team/ETA0-27B", "qwen3.8-27b",
     5120, 17408, 64, 24, 4, 256, 16, 48, 128, 128, 48, 16,
     26_895_998_464, 460_730_096, 1199, 55_562_855_904, False, True),
)


def _strip(cfg: dict) -> dict:
    out = {k: v for k, v in cfg.items() if k not in ("sage_decision_attention", "transformers_version")}
    for side in ("text_config", "vision_config"):
        block = out.get(side)
        if isinstance(block, dict):
            out[side] = {k: v for k, v in block.items() if k != "transformers_version"}
    return out


def test_sage_and_eta0_reuse_qwen35():
    ids = [e["id"] for e in entries()]
    assert ids[58:60] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids[ids.index("exaone-4.0-1.2b") + 1:ids.index("microsoft-decision-1")] == [r[0] for r in _ROWS]
    assert all(ids.index(r[0]) >= 60 for r in _ROWS)
    for (mid, hf, twin, h, inter, layers, nq, nkv, hd, nk, nv, dk, dv, n_lin, n_full,
         language, vis, nt, total, tie, full_causal) in _ROWS:
        m, t = get_model(mid), get_model(twin)
        rel, old = load_release(m.hf_id), load_release(t.hf_id)
        cfg, tc = rel["config"], rel["config"]["text_config"]
        assert m.hf_id == hf and cfg["model_type"] == "qwen3_5", mid
        assert cfg["architectures"] == ["Qwen3_5ForConditionalGeneration"], mid
        assert tc["model_type"] == "qwen3_5_text" and tc["hidden_act"] == "silu", mid
        assert tc["dtype"] == "bfloat16" and rel["quantization_config"] is None, mid
        assert m.quantized_release is False and m.act_fmt == "bf16" and m.kv_fmt == "bf16", mid
        assert all(f.fmt == "bf16" and f.bits == 16.0 for _, f in m.formats), mid
        assert m.param_check()["rel_err"] == 0.0 and m.params() == language == rel["params_llm"], mid
        assert m.params() == t.params() and m.vision.params == vis == rel["params_vision"] == t.vision.params, mid
        assert rel["n_tensors"] == nt and rel["bytes_total"] == total, mid
        assert (m.hidden, m.n_layers, m.layers[0].ffn.d_ff, m.layers[0].ffn.kind, m.layers[0].ffn.gated) == (
            h, layers, inter, "dense", True), mid
        assert (tc["hidden_size"], tc["intermediate_size"], tc["num_hidden_layers"]) == (h, inter, layers), mid
        assert (tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]) == (nq, nkv, hd), mid
        assert (tc["linear_num_key_heads"], tc["linear_num_value_heads"],
                tc["linear_key_head_dim"], tc["linear_value_head_dim"],
                tc["linear_conv_kernel_dim"]) == (nk, nv, dk, dv, 4), mid
        full = [L for L in m.layers if L.core.kind in ("gqa", "mla")]
        lin = [L for L in m.layers if L.core.kind == "linear"]
        assert len(full) == n_full and len(lin) == n_lin, mid
        assert {L.core.causal for L in full} == {full_causal}, mid
        assert {L.core.causal for L in lin} == {True} and {L.core.lin for L in lin} == {"gdn"}, mid
        c, lc = full[0].core, lin[0].core
        assert (c.n_q, c.n_kv, c.qk_dim) == (nq, nkv, hd), mid
        assert (lc.n_state_heads, lc.state_dk, lc.state_dv, lc.conv_kernel) == (nv, dk, dv, 4), mid
        assert {L.vec_kind for L in m.layers} == {""} and {L.product_rule for L in m.layers} == {""}, mid
        assert m.vec_kind == "" and mid not in UNBOUND_PRODUCT_RULES, mid
        assert m.tie_embeddings is tie and m.max_ctx == t.max_ctx == 262144 and m.vocab == t.vocab == 248320, mid
        assert m.coverage == "full" and m.vision.family == "qwen" and m.vision == t.vision, mid
        assert image_grid(m.vision, 1024, 1024) == image_grid(t.vision, 1024, 1024), mid
        assert video_pre(m) == {"min_px": 4096, "max_px": 25165824}, mid
        assert [(x.name, x.k, x.n) for x in m.io_post] == [(x.name, x.k, x.n) for x in t.io_post], mid
        listed = next(e for e in list_models() if e["id"] == mid)
        row = next(e for e in entries() if e["id"] == mid)
        assert row["decision"] is False and listed["domain"] == "vlm" and listed["hf_id"] == hf, mid
        if mid.startswith("sage-"):
            assert rel["params_mtp"] == 0 and rel["bytes_mtp"] == 0 and m.mtp_layers == (), mid
            assert cfg["sage_decision_attention"]["mode"] == "noncausal_full_attention", mid
            assert cfg["sage_decision_attention"]["head"] == "marker", mid
            assert cfg["sage_decision_attention"]["full_attention_layers"] == n_full, mid
            assert cfg["sage_decision_attention"]["gated_delta_net_layers"] == n_lin, mid
            assert any("noncausal_full_attention" in n for n in m.notes), mid
            assert _strip(cfg) == _strip(old["config"]), mid
            assert listed["family"] == "Sage-Decision 1.5" and listed["provider"] == "internlm", mid
        else:
            assert rel["params_mtp"] == old["params_mtp"] == 424_699_392, mid
            assert rel["bytes_llm"] == old["bytes_llm"] and rel["bytes_total"] == old["bytes_total"], mid
            assert rel["roles"] == old["roles"] and len(m.mtp_layers) == 1, mid
            assert m.mtp_params() == 424_699_392 and m.mtp_layers[0].product_rule == "", mid
            assert m.mtp_layers[0].vec_kind == "" and m.mtp_layers[0].core.causal is True, mid
            assert "sage_decision_attention" not in cfg, mid
            assert cfg["vision_config"]["model_type"] == "qwen3_5_vision", mid
            assert old["config"]["vision_config"]["model_type"] == "qwen3_5", mid
            assert listed["family"] == "ETA0" and listed["provider"] == "openmoss", mid
            assert {L.product_rule for L in t.layers} == {"dense_silu_product"}, mid
    assert [e["id"] for e in list_models() if e["family"] == "Sage-Decision 1.5"] == [
        "sage-decision-1.5-27b", "sage-decision-1.5-9b", "sage-decision-1.5-4b",
        "sage-decision-1.5-2b", "sage-decision-1.5-0.8b"]
    assert "qwen3.5-9b" in UNBOUND_PRODUCT_RULES and "qwen3.8-27b" in UNBOUND_PRODUCT_RULES
    assert get_model("qwen3.5-9b").layers[0].product_rule == "dense_silu_product"
    assert get_model("qwen3.8-27b").layers[0].product_rule == "dense_silu_product"
    for parked in ("glm-4.5", "glm-4.6"):
        g = get_model(parked)
        assert g.vec_kind != "glm5_swiglu" and {L.product_rule for L in g.layers} == {""}, parked
        assert {L.vec_kind for L in g.layers} != {"glm5_swiglu"}, parked


def test_sage_attention_marker_is_strict():
    rel = load_release("internlm/Sage-Decision-1.5-0.8B")
    cfg = copy.deepcopy(rel["config"])
    cfg["sage_decision_attention"]["mode"] = "causal"
    try:
        from_release("sage-decision-1.5-0.8b", rel["repo"], rel, cfg)
        raise AssertionError("causal mode accepted")
    except ValueError as exc:
        assert str(exc) == "sage_decision_attention is not the published noncausal marker"
    cfg = copy.deepcopy(rel["config"])
    cfg["sage_decision_attention"]["head"] = "readout"
    try:
        from_release("sage-decision-1.5-0.8b", rel["repo"], rel, cfg)
        raise AssertionError("readout head accepted")
    except ValueError as exc:
        assert str(exc) == "sage_decision_attention is not the published noncausal marker"
    cfg = copy.deepcopy(rel["config"])
    cfg["sage_decision_attention"]["full_attention_layers"] = 1
    try:
        from_release("sage-decision-1.5-0.8b", rel["repo"], rel, cfg)
        raise AssertionError("layer count accepted")
    except ValueError as exc:
        assert str(exc) == "sage_decision_attention layer counts do not match"
