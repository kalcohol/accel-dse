"""0.520: Qwen3-Omni thinker.visual is the Qwen3-VL deepstack ViT, with AuT attached.

The three qwen3_omni_moe rows stay outside the front 60. 0.522 models
qwen2_5_omni on the same pattern; this file no longer treats it as storage-only.
vec_kind, RULES, and the product tables do not move.
0.523 adds hunyuan-a13b-instruct, so the live multi table is 7.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from accel_dse import __version__
from accel_dse.api import api_sweep
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.evaluate import evaluate
from accel_dse.core.hardware import CHIPS
from accel_dse.core.model import load_release
from accel_dse.core.pipeline import pipeline_for
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core.vision import image_grid, video_grid, video_pre, vision_ops, vision_spec
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


ROOT = Path(__file__).resolve().parents[1]
LP = "lpddr5x_4x64_8533_16g"
OMNI = (
    ("qwen3-omni-30b-a3b", "Qwen/Qwen3-Omni-30B-A3B-Instruct", 246),
    ("qwen3-omni-30b-a3b-thinking", "Qwen/Qwen3-Omni-30B-A3B-Thinking", 247),
    ("qwen3-omni-30b-a3b-captioner", "Qwen/Qwen3-Omni-30B-A3B-Captioner", 248),
)
VIT = 538_631_408
AUDIO = 647_927_168
VISION = VIT + AUDIO
GEOM = {
    "model_type": "qwen3_omni_moe_vision_encoder",
    "depth": 27,
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_heads": 16,
    "out_hidden_size": 2048,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "deepstack_visual_indexes": [8, 16, 24],
    "hidden_act": "gelu_pytorch_tanh",
    "in_channels": 3,
}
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
_KINDS = frozenset({
    "carbon_llama", "carbon_qwen", "qwen3vl_text", "granite", "qwen3",
    "step_audio", "mistral_small", "qwen2_text", "exaone4",
    "seed_swiglu", "olmo3_swiglu", "jais3_swiglu", "ernievl_swiglu",
    "qwen35_moe", "muse_swiglu", "mixtral_swiglu", "minimax_swiglu",
    "ernie300_swiglu", "glm5_swiglu",
})


def _lin(i: int, o: int) -> int:
    return i * o + o


def _vit_params() -> int:
    h, inter, out, mk = 1152, 4304, 2048, 2
    hm = h * mk * mk
    block = 4 * h + _lin(h, 3 * h) + _lin(h, h) + _lin(h, inter) + _lin(inter, h)
    merger = 2 * h + _lin(hm, hm) + _lin(hm, out)
    deep = 2 * hm + _lin(hm, hm) + _lin(hm, out)
    return (_lin(3 * 2 * 16 * 16, h) + 2304 * h + 27 * block + merger + 3 * deep)


def _scn(mid: str, *, images: int = 0, audio: float = 0.0, videos: int = 0,
         overlap: str = "stage", phase: str = "prefill") -> Scenario:
    return Scenario(
        model=mid, chip=CHIPS["1P"], mem_id=LP, exec_overlap=overlap,
        serving=Serving(phase=phase, batch=1, prompt=128, out_len=16, ctx=128,
                        images=images, image_w=1024, image_h=1024, audio_s=audio,
                        videos=videos, video_frames=32, video_w=1280, video_h=720))


def _fpx(top: dict) -> str:
    h = hashlib.sha256()
    for e in entries()[:60]:
        if e["id"].startswith("deepseek-v4"):
            continue
        for extra in ({}, {"chip": {"slc_mib": 256}}, {"chip": {"slc_mib": 256, "slc_policy": "lru"}},
                      {"layout": {"tp": 2}}):
            try:
                h.update(json.dumps(evaluate(Scenario.from_dict(
                    {"model": e["id"], **top, **extra})).summary(), sort_keys=True, default=str).encode())
            except Exception as ex:  # noqa: BLE001
                h.update(type(ex).__name__.encode())
    return h.hexdigest()[:16]


def _raises(hf: str, cfg: dict, needle: str) -> None:
    try:
        vision_spec(hf, cfg)
    except ValueError as exc:
        assert needle in str(exc), str(exc)
        return
    raise AssertionError(needle)


def test_version_catalog_and_tables():
    assert __version__ == "0.564.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 37
    assert set(vr.RULES) == _RULES
    assert vr.FROZEN_PRODUCT_KINDS == _KINDS
    for mid, _hf, idx in OMNI:
        assert ids.index(mid) == idx
        assert ids.index(mid) > 59


def test_published_vision_config_matches_qwen3_vl():
    assert _vit_params() == VIT
    assert _lin(4608, 4608) + _lin(4608, 2048) == 30_677_504
    assert 2 * 1152 == 2304 and 2 * 4608 == 9216
    vl = get_model("qwen3-vl-30b-a3b").vision
    assert vl.params == VIT
    first = None
    for mid, hf, _idx in OMNI:
        rel = load_release(hf)
        vc = rel["config"]["thinker_config"]["vision_config"]
        assert "num_position_embeddings" not in vc, mid
        got = {k: vc[k] for k in GEOM}
        assert got == GEOM, mid
        assert rel["params_vision"] == VISION, mid
        if first is None:
            first = got
        assert got == first


def test_three_omni_rows_bill_the_vit_and_the_audio_tower():
    for mid, hf, idx in OMNI:
        ents = {e["id"]: e for e in entries()}
        m = get_model(mid)
        v = m.vision
        assert ents[mid]["domain"] == "omni", mid
        assert m.coverage == "full" and m.coverage_reasons == (), mid
        assert m.vec_kind == "" and m.layers[0].product_rule == "", mid
        assert m.param_check()["rel_err"] == 0.0, mid
        assert m.vision_params == VISION, mid
        assert v is not None and v.family == "qwen" and v.approx == "", mid
        assert v.audio is not None and v.audio.kind == "aut" and v.audio.params == AUDIO, mid
        assert v.params == VISION and v.extra == 0, mid
        assert v.params - v.audio.params == VIT, mid
        assert v.ln_mode == "qwen3vl" and v.vec_fmt == "bf16", mid
        assert v.depth == 27 and v.hidden == 1152 and v.inter == 4304 and v.heads == 16, mid
        assert v.patch == 16 and v.tpatch == 2 and v.merge == 2, mid
        assert v.deepstack == 3 and v.ds_idx == (8, 16, 24), mid
        assert v.post == ((4608, 4608), (4608, 2048)) * 4, mid
        assert dict(v.pre) == {"factor": 32, "max_px": 12845056, "min_px": 3136}, mid
        assert hf == m.hf_id and idx > 59
        g = image_grid(v, 1024, 1024)
        assert (g.ph, g.pw, g.llm_tokens) == (64, 64, 1024), mid
        names = [op.name for op in vision_ops(v, g, 1)]
        assert "vis.deepstack" in names and "vis.ds0.gelu" in names and "vis.mgelu" in names, mid
        assert sum(op.flops for op in vision_ops(v, g, 1)) > 0, mid
        r = evaluate(_scn(mid, images=1))
        assert r.vision is not None and r.vision["tflop"] > 1.0 and r.vision["s"] > 0.0, mid
        assert r.vision["image_tokens"] == 1024 and r.vision["weights_GB"] == VISION * 2 / 1e9, mid
        assert r.warnings == [], mid


def test_audio_only_stays_put_and_combined_adds_the_towers():
    aud = evaluate(_scn("qwen3-omni-30b-a3b", audio=2.0))
    assert aud.ttft == 0.3216953245421848
    assert aud.vision["s"] == 0.006773988381242571
    assert aud.vision["tflop"] == 0.04197507072
    assert aud.vision["weights_GB"] == 2.373117152
    assert aud.vision["image_tokens"] == 26
    assert "audio" in aud.vision and aud.vision["images"] == 0
    dec = evaluate(_scn("qwen3-omni-30b-a3b", audio=2.0, phase="decode"))
    assert dec.tpot == 0.030516421510636445
    assert dec.vision["s"] == 0.0 and dec.vision["tflop"] == 0.0
    assert dec.vision["weights_GB"] == 2.373117152
    pipe = evaluate(_scn("qwen3-omni-30b-a3b", audio=2.0, overlap="pipe"))
    assert pipe.ttft == 0.32169548049531005
    assert pipe.vision["tflop"] == aud.vision["tflop"]
    img = evaluate(_scn("qwen3-omni-30b-a3b", images=1))
    both = evaluate(_scn("qwen3-omni-30b-a3b", images=1, audio=2.0, overlap="pipe"))
    assert both.vision["tflop"] == img.vision["tflop"] + aud.vision["tflop"]
    assert both.vision["weights_GB"] == aud.vision["weights_GB"] == img.vision["weights_GB"]
    assert both.vision["image_tokens"] == 1024 + 26
    assert both.vision["audio"]["tflop"] == aud.vision["tflop"]
    assert both.vision["s"] > aud.vision["s"] and both.vision["s"] > img.vision["s"]
    assert pipeline_for("qwen3-omni-30b-a3b") is None
    pre = video_pre(get_model("qwen3-omni-30b-a3b"))
    assert pre is not None and pre["per_frame"] == 1
    assert pre["min_px"] == 128 * 32 * 32 and pre["max_px"] == 768 * 32 * 32
    vg = video_grid(get_model("qwen3-omni-30b-a3b").vision, pre, 32, 1280, 720)
    assert vg.frames == 32 and vg.t == 16 and vg.llm_tokens == 16 * vg.slice.llm_tokens
    assert pre["min_px"] <= vg.slice.px[0] * vg.slice.px[1] <= pre["max_px"]
    one = video_grid(get_model("qwen3-omni-30b-a3b").vision, pre, 1, 1024, 1024)
    assert one.t == 1 and one.llm_tokens == one.slice.llm_tokens
    vid = evaluate(_scn("qwen3-omni-30b-a3b", videos=1))
    assert vid.vision["video"]["slices"] == 16 and vid.vision["tflop"] > img.vision["tflop"]
    body = {
        "chip_preset": "1P",
        "scenario": {
            "model": "qwen3-omni-30b-a3b",
            "mem_id": LP,
            "exec_overlap": "stage",
            "serving": {"phase": "prefill", "batch": 1, "prompt": 128, "out_len": 16},
        },
    }
    swept = api_sweep({**body, "path": "serving.images", "values": [0, 1]})
    assert swept["rows"][1]["ttft_ms"] > swept["rows"][0]["ttft_ms"]
    audio_sweep = api_sweep({**body, "path": "serving.audio_s", "values": [0.0, 2.0]})
    assert audio_sweep["rows"][1]["ttft_ms"] > audio_sweep["rows"][0]["ttft_ms"]


def test_qwen25_omni_bills_the_vit():
    rows = (
        ("qwen2.5-omni-7b", 244, 676_550_144, 639_647_232, 1_316_197_376),
        ("qwen2.5-omni-3b", 245, 668_684_288, 637_676_544, 1_306_360_832),
    )
    ids = [e["id"] for e in entries()]
    for mid, idx, vit, audio, params in rows:
        m = get_model(mid)
        ents = {e["id"]: e for e in entries()}
        assert ids.index(mid) == idx
        assert ents[mid]["domain"] == "omni"
        assert m.vision.family == "qwen" and m.vision.extra == 0 and m.vision.approx == ""
        assert m.vision.params == params and m.vision_params == params
        assert m.vision.audio is not None and m.vision.audio.params == audio
        assert m.vision.params - m.vision.audio.params == vit
        assert m.vision.ln_mode == "qwen25vl"
        assert m.vec_kind == "qwen2_text"
        assert m.coverage == "full" and m.coverage_reasons == ()


def test_omni_vision_refuses_a_different_tower():
    hf = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    cfg = load_release(hf)["config"]
    built = vision_spec(hf, cfg)
    assert built is not None and built.params == VISION and built.extra == 0
    bad = json.loads(json.dumps(cfg))
    bad["thinker_config"]["vision_config"]["hidden_act"] = "gelu"
    _raises(hf, bad, "gelu_pytorch_tanh")
    missing = json.loads(json.dumps(cfg))
    missing["thinker_config"]["vision_config"]["model_type"] = "qwen3_vl"
    _raises(hf, missing, "qwen3_omni_moe_vision_encoder")
    other = json.loads(json.dumps(cfg))
    other["thinker_config"]["vision_config"]["num_position_embeddings"] = 2304
    same = vision_spec(hf, other)
    assert same is not None and same.params == built.params
    shifted = json.loads(json.dumps(cfg))
    shifted["thinker_config"]["vision_config"]["num_position_embeddings"] = 2305
    moved = vision_spec(hf, shifted)
    assert moved is not None and moved.params == built.params + 1152


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
