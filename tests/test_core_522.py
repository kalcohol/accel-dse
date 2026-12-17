"""0.522: Qwen2.5-Omni thinker.visual is the Qwen2.5-VL ViT, with Whisper-v3 attached.

Both qwen2_5_omni rows stay outside the front 60. vec_kind, RULES, and the
product tables do not move. Audio-only timings stay at the storage-only values.
"""
from __future__ import annotations

import hashlib
import json

from accel_dse import __version__
from accel_dse.api import api_sweep
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.evaluate import evaluate
from accel_dse.core.hardware import CHIPS
from accel_dse.core.model import load_release
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core.vision import image_grid, video_grid, video_pre, vision_ops, vision_spec
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


LP = "lpddr5x_4x64_8533_16g"
ROWS = (
    ("qwen2.5-omni-7b", "Qwen/Qwen2.5-Omni-7B", 244, 676_550_144, 639_647_232, 1_316_197_376, 3584),
    ("qwen2.5-omni-3b", "Qwen/Qwen2.5-Omni-3B", 245, 668_684_288, 637_676_544, 1_306_360_832, 2048),
)
GEOM = {
    "model_type": "qwen2_5_omni_vision_encoder",
    "depth": 32,
    "hidden_size": 1280,
    "intermediate_size": 3420,
    "num_heads": 16,
    "patch_size": 14,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "window_size": 112,
    "fullatt_block_indexes": [7, 15, 23, 31],
    "hidden_act": "silu",
    "in_chans": 3,
    "in_channels": 3,
    "embed_dim": 1280,
    "spatial_patch_size": 14,
}
AUDIO_ONLY = {
    "qwen2.5-omni-7b": {
        "ttft": 0.07947840219642574,
        "vision_s": 0.006687689809311748,
        "tflop": 0.12910592,
        "weights_GB": 2.632394752,
        "tpot": 0.07264116859495194,
        "pipe_ttft": 0.07947855804111163,
    },
    "qwen2.5-omni-3b": {
        "ttft": 0.03767803816811613,
        "vision_s": 0.006667117577137499,
        "tflop": 0.128909312,
        "weights_GB": 2.612721664,
        "tpot": 0.030928852064709245,
        "pipe_ttft": 0.03767819409771224,
    },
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


def _vit_params(out: int) -> int:
    h, inter, depth, p, t, mk = 1280, 3420, 32, 14, 2, 2
    hm = h * mk * mk
    block = 2 * h + _lin(h, 3 * h) + _lin(h, h) + 2 * _lin(h, inter) + _lin(inter, h)
    return 3 * t * p * p * h + depth * block + h + _lin(hm, hm) + _lin(hm, out)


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
    assert __version__ == "0.532.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 23
    assert set(vr.RULES) == _RULES
    assert vr.FROZEN_PRODUCT_KINDS == _KINDS
    for mid, _hf, idx, *_rest in ROWS:
        assert ids.index(mid) == idx
        assert ids.index(mid) > 59


def test_published_vision_config_matches_the_vit_formula():
    for mid, hf, _idx, vit, audio, total, out in ROWS:
        rel = load_release(hf)
        vc = rel["config"]["thinker_config"]["vision_config"]
        got = {k: vc[k] for k in GEOM}
        assert got == GEOM, mid
        assert vc["out_hidden_size"] == out, mid
        assert _vit_params(out) == vit, mid
        assert vit + audio == total == rel["params_vision"], mid


def test_both_rows_bill_the_vit_and_the_audio_tower():
    for mid, hf, idx, vit, audio, total, out in ROWS:
        ents = {e["id"]: e for e in entries()}
        m = get_model(mid)
        v = m.vision
        assert ents[mid]["domain"] == "omni", mid
        assert idx > 59
        assert m.coverage == "full" and m.coverage_reasons == (), mid
        assert m.vec_kind == "qwen2_text", mid
        assert m.param_check()["rel_err"] == 0.0, mid
        assert m.vision_params == total, mid
        assert v is not None and v.family == "qwen" and v.approx == "", mid
        assert v.audio is not None and v.audio.kind == "whisper" and v.audio.params == audio, mid
        assert v.params == total and v.extra == 0, mid
        assert v.params - v.audio.params == vit, mid
        assert v.ln_mode == "qwen25vl" and v.vec_fmt == "bf16", mid
        assert v.depth == 32 and v.hidden == 1280 and v.inter == 3420 and v.heads == 16, mid
        assert v.patch == 14 and v.tpatch == 2 and v.merge == 2, mid
        assert v.gated and v.qkv == 1280 and v.deepstack == 0, mid
        assert v.full_idx == (7, 15, 23, 31) and v.win == 112 and v.perm == 1, mid
        assert v.post == ((5120, 5120), (5120, out)), mid
        assert dict(v.pre) == {"factor": 28, "max_px": 12845056, "min_px": 3136}, mid
        assert hf == m.hf_id
        g = image_grid(v, 1024, 1024)
        assert (g.ph, g.pw) == (74, 74) and g.llm_tokens == 1369, mid
        ops = vision_ops(v, g, 1)
        names = [op.name for op in ops]
        assert "vis.mgelu" in names and "vis.ln_q" in names, mid
        assert "vis.win_perm" in names and "vis.win_rev" in names, mid
        assert "vis.0.norm1" in names and "vis.0.norm2" in names, mid
        assert "vis.0.silu" in names and "vis.0.mlp_mul" in names, mid
        by_name = {op.name: op for op in ops}
        assert by_name["vis.7.qk"].causal == 1.0, mid
        assert by_name["vis.0.qk"].causal == 336400 / (74 * 74) ** 2, mid
        assert sum(op.flops for op in ops) > 0, mid
        r = evaluate(_scn(mid, images=1))
        assert r.vision is not None and r.vision["tflop"] > 1.0 and r.vision["s"] > 0.0, mid
        assert r.vision["image_tokens"] == 1369, mid
        assert r.vision["weights_GB"] == total * 2 / 1e9, mid
        assert r.warnings == [], mid


def test_audio_only_stays_put_and_image_video_add():
    for mid, _hf, _idx, _vit, _audio, total, _out in ROWS:
        pin = AUDIO_ONLY[mid]
        aud = evaluate(_scn(mid, audio=2.0))
        assert aud.ttft == pin["ttft"], mid
        assert aud.vision["s"] == pin["vision_s"], mid
        assert aud.vision["tflop"] == pin["tflop"], mid
        assert aud.vision["weights_GB"] == pin["weights_GB"] == total * 2 / 1e9, mid
        assert aud.vision["image_tokens"] == 50 and aud.vision["images"] == 0, mid
        assert aud.warnings == [], mid
        dec = evaluate(_scn(mid, audio=2.0, phase="decode"))
        assert dec.tpot == pin["tpot"], mid
        assert dec.vision["s"] == 0.0 and dec.vision["tflop"] == 0.0, mid
        assert dec.vision["weights_GB"] == pin["weights_GB"], mid
        pipe = evaluate(_scn(mid, audio=2.0, overlap="pipe"))
        assert pipe.ttft == pin["pipe_ttft"], mid
        assert pipe.vision["tflop"] == aud.vision["tflop"], mid
        img = evaluate(_scn(mid, images=1))
        both = evaluate(_scn(mid, images=1, audio=2.0))
        assert both.vision["tflop"] == img.vision["tflop"] + aud.vision["tflop"], mid
        assert both.vision["weights_GB"] == aud.vision["weights_GB"] == img.vision["weights_GB"], mid
        assert both.vision["image_tokens"] == 1369 + 50, mid
        assert both.vision["audio"]["tflop"] == aud.vision["tflop"], mid
        assert both.warnings == [] and img.warnings == [], mid
        pre = video_pre(get_model(mid))
        assert pre is not None and pre["per_frame"] == 1, mid
        assert pre["min_px"] == 128 * 28 * 28 and pre["max_px"] == 768 * 28 * 28, mid
        vg = video_grid(get_model(mid).vision, pre, 32, 1280, 720)
        assert vg.frames == 32 and vg.t == 16 and vg.llm_tokens == 16 * vg.slice.llm_tokens, mid
        vid = evaluate(_scn(mid, videos=1))
        assert vid.vision["video"]["slices"] == 16, mid
        assert vid.vision["tflop"] > img.vision["tflop"] and vid.warnings == [], mid
        body = {
            "chip_preset": "1P",
            "scenario": {
                "model": mid,
                "mem_id": LP,
                "exec_overlap": "stage",
                "serving": {"phase": "prefill", "batch": 1, "prompt": 128, "out_len": 16},
            },
        }
        swept = api_sweep({**body, "path": "serving.images", "values": [0, 1]})
        assert swept["rows"][1]["ttft_ms"] > swept["rows"][0]["ttft_ms"], mid
        audio_sweep = api_sweep({**body, "path": "serving.audio_s", "values": [0.0, 2.0]})
        assert audio_sweep["rows"][1]["ttft_ms"] > audio_sweep["rows"][0]["ttft_ms"], mid


def test_perturbed_vision_config_is_refused():
    hf = "Qwen/Qwen2.5-Omni-7B"
    cfg = load_release(hf)["config"]
    built = vision_spec(hf, cfg)
    assert built is not None and built.params == 1_316_197_376 and built.extra == 0
    bad_act = json.loads(json.dumps(cfg))
    bad_act["thinker_config"]["vision_config"]["hidden_act"] = "gelu"
    _raises(hf, bad_act, "silu")
    bad_type = json.loads(json.dumps(cfg))
    bad_type["thinker_config"]["vision_config"]["model_type"] = "qwen2_5_vl"
    _raises(hf, bad_type, "qwen2_5_omni_vision_encoder")
    bad_win = json.loads(json.dumps(cfg))
    bad_win["thinker_config"]["vision_config"]["window_size"] = 13
    _raises(hf, bad_win, "window")
    bad_idx = json.loads(json.dumps(cfg))
    bad_idx["thinker_config"]["vision_config"]["fullatt_block_indexes"] = [7, 15, 23, 32]
    _raises(hf, bad_idx, "outside")
    empty = json.loads(json.dumps(cfg))
    empty["thinker_config"]["vision_config"]["fullatt_block_indexes"] = []
    _raises(hf, empty, "empty")
    dup = json.loads(json.dumps(cfg))
    dup["thinker_config"]["vision_config"]["fullatt_block_indexes"] = [7, 15, 23, 7]
    _raises(hf, dup, "unique")
    chans = json.loads(json.dumps(cfg))
    chans["thinker_config"]["vision_config"]["in_channels"] = 4
    _raises(hf, chans, "in_channels")
    _raises("other/repo", cfg, "published")
    shifted = json.loads(json.dumps(cfg))
    shifted["thinker_config"]["vision_config"]["out_hidden_size"] = 3585
    moved = vision_spec(hf, shifted)
    assert moved is not None and moved.params == built.params + 5121


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
