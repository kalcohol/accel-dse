"""0.505: Granite-Speech-5.0-2B silu(gate)*up uses dense_silu_product.

The text stack is GraniteForCausalLM. GraniteMLP is dense SwiGLU,
hidden_act silu, 40 * 4096. vec_kind stays empty. The row is outside the
front 60 and is not moved. residual_multiplier 0.22 is outside GraniteMLP.
The speech encoder and the Q-Former stay on their existing ops. The
same-width clone granite-speech-4.1-2b-plus stays unbound. glm-4.5 /
glm-4.6 stay unbound and off glm5_swiglu. No new vec_kind.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops, head_ops
from accel_dse.core.model import (
    _apply_unbound_product_rule, _bill_granite_speech_5_0_2b_product, _tc, from_release, load_release)
from accel_dse.core.vision import audio_ops
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_MID = "granite-speech-5.0-2b"
_CLONE = "granite-speech-4.1-2b-plus"
_CTC = "granite-speech-5.0-470m-turboctc"
WIDTH = 40 * 4096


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


def _vec(ops):
    return sum(o.vec for o in ops if o.kind == "vector"), sum(o.sfu for o in ops if o.kind == "vector")


def _audio_sig(m):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.vec, o.sfu, o.w_fmt, o.a_fmt)
        for o in audio_ops(m.vision.audio, 1.0, 1)
    ]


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


def _reject(mid, hf, rel, raw, where, key, value, message):
    patched = copy.deepcopy(raw)
    if where == "text":
        patched["text_config"][key] = value
    elif where == "encoder":
        patched["encoder_config"][key] = value
    elif where == "projector":
        patched["projector_config"][key] = value
    else:
        patched[key] = value
    try:
        from_release(mid, hf, rel, patched)
        raise AssertionError(message)
    except ValueError as exc:
        assert str(exc) == message, str(exc)


def test_version_catalog_and_rule():
    assert __version__ == "0.581.0"
    assert WIDTH == 163_840
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 147
    assert ids.index(_CLONE) == 148
    assert _MID not in ids[:60] and _CLONE not in ids[:60]
    assert "granite-speech-5.0-2b-fp8" not in ids
    assert "granite_speech" not in vr.FROZEN_PRODUCT_KINDS
    assert "granite" in vr.FROZEN_PRODUCT_KINDS
    assert "glm5_swiglu" in vr.FROZEN_PRODUCT_KINDS
    assert vr.RULE_DENSE == "dense_silu_product"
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
    assert vr.UNBOUND_PRODUCT_RULES[_MID] == vr.RULE_DENSE
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert _CLONE not in vr.UNBOUND_PRODUCT_RULES
    assert _CTC not in vr.UNBOUND_PRODUCT_RULES
    assert "glm-4.5" not in vr.GLM5_IDS and "glm-4.6" not in vr.GLM5_IDS
    assert "glm-4.5" not in vr.UNBOUND_PRODUCT_RULES
    assert "glm-4.6" not in vr.UNBOUND_PRODUCT_RULES
    raw = load_release("ibm-granite/granite-speech-5.0-2b")["config"]
    assert raw["model_type"] == "granite_speech"
    assert raw["architectures"] == ["GraniteSpeechForConditionalGeneration"]
    text = raw["text_config"]
    assert text["model_type"] == "granite"
    assert text["architectures"] == ["GraniteForCausalLM"]
    assert text["hidden_act"] == "silu"
    assert text["residual_multiplier"] == 0.22
    assert text["hidden_size"] == 2048
    assert text["intermediate_size"] == 4096
    assert text["num_hidden_layers"] == 40
    assert raw["encoder_config"]["model_type"] == "granite_speech_encoder"
    assert raw["projector_config"]["model_type"] == "blip_2_qformer"
    assert raw["projector_config"]["hidden_act"] == "gelu"
    assert raw["transformers_version"] == "4.57.0"
    flat = _tc(raw)
    assert flat["model_type"] == "granite"
    assert flat["architectures"] == ["GraniteForCausalLM"]
    assert flat["encoder_config"]["model_type"] == "granite_speech_encoder"


def test_granite_speech_5_0_2b_bills_dense_product():
    """SiLU stays act. The new vector work is mlp_mul and nothing else."""
    m = get_model(_MID)
    assert m.hf_id == "ibm-granite/granite-speech-5.0-2b"
    assert m.vec_kind == ""
    assert all(L.vec_kind == "" and L.product_rule == vr.RULE_DENSE for L in m.layers)
    assert m.mtp_layers == ()
    assert m.hidden == 2048 and m.n_layers == 40 and m.max_ctx == 16384
    assert m.layers[0].ffn.d_ff == 4096 and m.layers[0].ffn.kind == "dense" and m.layers[0].ffn.gated
    assert m.n_layers * m.layers[0].ffn.d_ff == WIDTH
    assert m.layers[0].core.kind == "gqa" and m.layers[0].core.causal is True
    assert m.layers[0].core.n_q == 16 and m.layers[0].core.n_kv == 4
    assert m.layers[0].core.qk_dim == 128 and m.layers[0].attn_linears[0].n == 2048
    assert m.layers[0].attn_linears[0].n == m.hidden
    assert m.layers[0].misc_params == 2 * 2048
    assert m.act_fmt == "bf16" and m.kv_fmt == "bf16" and m.quantized_release is False
    assert m.fmt("embed").fmt == "bf16" and m.fmt("lm_head").fmt == "bf16"
    assert m.fmt("mlp").fmt == "bf16" and m.fmt("attn").fmt == "bf16"
    assert m.tie_embeddings is False and m.readout_rows == 0
    assert m.params() == 1_837_275_136
    assert m.param_check()["rel_err"] == 0.0
    assert m.release_bytes == 3_674_550_272
    assert m.vision is not None and m.vision.params == 475_866_460
    assert m.vision.family == "audio" and m.vision.audio.kind == "gspeech"
    assert m.vision.audio.gs_cross == 1024
    assert any(n.startswith("0.505:") for n in m.notes)
    assert any("Shaw" in n and "GEMM" in n for n in m.notes)
    aliased = get_model(m.hf_id)
    assert aliased.id == _MID and aliased.layers[0].product_rule == vr.RULE_DENSE
    ph = Phase("prefill", 1, 4096, 0)
    one = Phase("prefill", 1, 1, 0)
    bare = _bare(m)
    flops_expect = 40 * (2 * 4096 * 2048 * (2 * 4096) + 2 * 4096 * 4096 * 2048)
    ops = build_rank_ops(m, 0, ph, Shard())
    bare_ops = build_rank_ops(bare, 0, ph, Shard())
    assert _ffn_names(ops) == ("mlp.gate_up", "act", "mlp_mul", "mlp.down")
    assert _ffn_names(bare_ops) == ("mlp.gate_up", "mlp.down", "act")
    by = {o.name: o for o in ops}
    bare_by = {o.name: o for o in bare_ops}
    assert _gemm_sig(ops) == _gemm_sig(bare_ops)
    assert by["mlp_mul"].vec == float(4096 * 4096) and by["mlp_mul"].sfu == 0.0
    assert by["mlp_mul"].flops == 0.0 and by["mlp_mul"].a_fmt == "bf16"
    assert by["act"].a_fmt == "bf16"
    assert by["act"].vec == bare_by["act"].vec == 4096 * 4096 * 4
    assert by["act"].sfu == bare_by["act"].sfu == float(4096 * 4096 * 2)
    assert _vec(ops)[0] - _vec(bare_ops)[0] == float(4096 * 4096)
    assert _vec(ops)[1] == _vec(bare_ops)[1]
    assert by["residual"].vec == bare_by["residual"].vec == float(4096 * 2048 * 2)
    assert by["residual"].a_fmt == "bf16" and by["residual"].sfu == 0.0
    assert by["attn_norm"].a_fmt == "bf16" and by["ffn_norm"].a_fmt == "bf16"
    assert by["attn_norm"].sfu == 4096 and by["ffn_norm"].sfu == 4096
    assert "q_rms" not in by and "k_rms" not in by and "gelu" not in by
    assert by["mlp.gate_up"].k == 2048 and by["mlp.gate_up"].n == 2 * 4096
    assert by["mlp.down"].k == 4096 and by["mlp.down"].n == 2048
    assert by["mlp.gate_up"].w_fmt == "bf16" and by["mlp.down"].w_fmt == "bf16"
    assert by["rope"].vec == bare_by["rope"].vec
    assert by["mlp.gate_up"].w_bits == bare_by["mlp.gate_up"].w_bits
    got = sum(next(o for o in build_rank_ops(m, li, one, Shard()) if o.name == "mlp_mul").vec
              for li in range(m.n_layers))
    assert got == WIDTH
    flops = 0.0
    bare_flops = 0.0
    for li in range(m.n_layers):
        flops += sum(o.flops for o in build_rank_ops(m, li, ph, Shard())
                     if o.kind == "gemm" and o.name.startswith("mlp."))
        bare_flops += sum(o.flops for o in build_rank_ops(bare, li, ph, Shard())
                          if o.kind == "gemm" and o.name.startswith("mlp."))
    assert flops == bare_flops == flops_expect
    head = {o.name: o for o in head_ops(m, ph, Shard())}
    bare_head = {o.name: o for o in head_ops(bare, ph, Shard())}
    assert head["final_norm"].a_fmt == "bf16" and head["final_norm"].sfu == 0.0
    assert head["final_norm"].vec == bare_head["final_norm"].vec == 4096 * 2048 * 4
    for tp in (2, 4, 8):
        split = build_rank_ops(m, 0, ph, Shard(tp=tp))
        assert next(o for o in split if o.name == "mlp_mul").vec * tp == 4096 * 4096
        assert next(o for o in split if o.name == "mlp.down").k == 4096 // tp
    asked = replace(m, act_fmt="fp8")
    got_fp8 = {o.name: o for o in build_rank_ops(asked, 0, ph, Shard())}
    assert got_fp8["act"].a_fmt == "fp8" and got_fp8["mlp_mul"].a_fmt == "fp8"
    assert got_fp8["mlp.gate_up"].a_fmt == "fp8" and got_fp8["mlp.gate_up"].w_fmt == "bf16"
    assert got_fp8["attn_norm"].a_fmt == "bf16" and got_fp8["ffn_norm"].a_fmt == "bf16"
    assert got_fp8["residual"].a_fmt == "bf16" and got_fp8["residual"].vec == float(4096 * 2048 * 2)
    assert _audio_sig(m) == _audio_sig(bare)
    assert "mlp_mul" not in {o.name for o in audio_ops(m.vision.audio, 1.0, 1)}
    assert next(o for o in audio_ops(m.vision.audio, 1.0, 1) if o.name == "aud.proj").n == 2048
    assert next(o for o in audio_ops(m.vision.audio, 1.0, 1) if o.name == "aud.qf.0.ck").k == 1024


def test_gate_rejects_perturbed_configs():
    m = get_model(_MID)
    rel = load_release(m.hf_id)
    raw = rel["config"]
    cfg = _tc(raw)
    ph = Phase("prefill", 1, 16, 0)
    try:
        built = from_release(m.id, m.hf_id, rel, raw)
    except ValueError as exc:
        raise AssertionError(f"published config rejected: {exc}") from exc
    assert built.vision is not None and built.layers[0].product_rule == vr.RULE_DENSE
    cases = (
        ("text", "hidden_act", "gelu", "granite speech 5.0 2b hidden_act is not silu"),
        ("text", "swiglu_limit", 7.0, "granite speech 5.0 2b swiglu_limit is set"),
        ("text", "num_experts", 8, "granite speech 5.0 2b moe key is set"),
        ("text", "output_gate_type", "swish", "granite speech 5.0 2b output_gate_type is set"),
        ("text", "head_dim", 64, "granite speech 5.0 2b head_dim is set"),
        ("text", "layer_types", ["full_attention"] * 40, "granite speech 5.0 2b layer_types is set"),
        ("text", "rope_parameters", {"rope_type": "yarn"}, "granite speech 5.0 2b rope_parameters is set"),
        ("text", "residual_multiplier", 1.0, "granite speech 5.0 2b residual_multiplier is not 0.22"),
        ("text", "attention_multiplier", 1.0,
         "granite speech 5.0 2b attention_multiplier is not 0.0078125"),
        ("text", "embedding_multiplier", 1, "granite speech 5.0 2b embedding_multiplier is not 12"),
        ("text", "logits_scaling", 1, "granite speech 5.0 2b logits_scaling is not 8"),
        ("text", "tie_word_embeddings", True, "granite speech 5.0 2b tie_word_embeddings is not false"),
        ("text", "dtype", "float32", "granite speech 5.0 2b dtype is not bfloat16"),
        ("text", "rope_scaling", None, "granite speech 5.0 2b rope_scaling is not yarn"),
        ("text", "hidden_size", 4096, "granite speech 5.0 2b geometry is not the published row"),
        ("text", "max_position_embeddings", 4096,
         "granite speech 5.0 2b max_position_embeddings is not 16384"),
        ("outer", "transformers_version", "5.19.0",
         "granite speech 5.0 2b transformers_version is not 4.57.0"),
        ("text", "model_type", "llama", "granite speech 5.0 2b model_type is not granite"),
        ("text", "architectures", ["GraniteSpeechPlusForConditionalGeneration"],
         "granite speech 5.0 2b architecture is not granite"),
        ("outer", "window_size", 16, "granite speech 5.0 2b window_size is not 15"),
        ("outer", "has_lora_adapter", True, "granite speech 5.0 2b lora adapter is set"),
        ("encoder", "model_type", "granite_speech_plus_encoder",
         "granite speech 5.0 2b encoder is not the published conformer"),
        ("projector", "hidden_act", "silu", "granite speech 5.0 2b projector is not the published qformer"),
        ("text", "quantization_config", {"quant_method": "fp8"},
         "granite speech 5.0 2b quantization_config is set"),
    )
    for where, key, value, message in cases:
        _reject(m.id, m.hf_id, rel, raw, where, key, value, message)
    ungated = replace(m.layers[0], ffn=replace(m.layers[0].ffn, gated=False))
    try:
        build_rank_ops(replace(m, layers=(ungated,) + m.layers[1:]), 0, ph, Shard())
        raise AssertionError("ungated accepted")
    except ValueError as exc:
        assert str(exc) == "dense silu product is not gate_up then down"
    tagged = replace(m, vec_kind="granite")
    try:
        _bill_granite_speech_5_0_2b_product(tagged, cfg)
        raise AssertionError("tagged kind accepted")
    except ValueError as exc:
        assert str(exc) == "granite speech 5.0 2b vec_kind is already set"
    readout = replace(m, readout_rows=255, layers=tuple(replace(L, product_rule="") for L in m.layers))
    try:
        _bill_granite_speech_5_0_2b_product(readout, cfg)
        raise AssertionError("readout accepted")
    except ValueError as exc:
        assert str(exc) == "granite speech 5.0 2b readout is set"


def test_same_width_clone_and_glm_stay_unbound():
    ph = Phase("prefill", 1, 16, 0)
    other = get_model(_CLONE)
    assert other.id == _CLONE
    assert other.hf_id == "ibm-granite/granite-speech-4.1-2b-plus"
    assert other.vec_kind == ""
    assert _CLONE not in vr.UNBOUND_PRODUCT_RULES
    assert other.layers[0].product_rule == ""
    assert other.n_layers == 40 and other.layers[0].ffn.d_ff == 4096
    assert other.hidden == 2048
    assert other.n_layers * other.layers[0].ffn.d_ff == WIDTH
    assert other.max_ctx == 4096 and other.tie_embeddings is True
    skipped = _apply_unbound_product_rule(other, _tc(load_release(other.hf_id)["config"]))
    assert skipped is other
    assert "mlp_mul" not in _ffn_names(build_rank_ops(other, 0, ph, Shard()))
    assert other.vision is not None and other.vision.audio.gs_cross == 2048
    assert "mlp_mul" not in {o.name for o in audio_ops(other.vision.audio, 1.0, 1)}
    plus_raw = load_release(other.hf_id)["config"]
    assert plus_raw["model_type"] == "granite_speech_plus"
    assert plus_raw["text_config"]["model_type"] == "granite"
    assert plus_raw["text_config"]["dtype"] == "float32"
    assert plus_raw["text_config"]["residual_multiplier"] == 0.22
    assert plus_raw["encoder_config"]["model_type"] == "granite_speech_plus_encoder"
    ctc = get_model(_CTC)
    assert ctc.vec_kind == "" and _CTC not in vr.UNBOUND_PRODUCT_RULES
    assert all(L.vec_kind == "" and L.product_rule == "" for L in ctc.layers)
    billed = get_model("granite-4.1-3b")
    assert billed.vec_kind == "granite"
    assert "granite-4.1-3b" not in vr.UNBOUND_PRODUCT_RULES
    assert billed.layers[0].product_rule == ""
    assert "mlp_mul" in _ffn_names(build_rank_ops(billed, 0, ph, Shard()))
    for mid in ("glm-4.5", "glm-4.6"):
        row = get_model(mid)
        assert mid not in vr.UNBOUND_PRODUCT_RULES
        assert row.vec_kind != "glm5_swiglu"
        assert row.layers[0].product_rule == ""
        skipped = _apply_unbound_product_rule(row, _tc(load_release(row.hf_id)["config"]))
        assert skipped is row
        assert "mlp_mul" not in _ffn_names(build_rank_ops(row, 0, ph, Shard()))
    assert get_model("intern-decision-4b").layers[0].product_rule == vr.RULE_DENSE
    assert get_model("qwen3.5-9b").layers[0].product_rule == vr.RULE_DENSE


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
