"""0.525: exact C-RADIO ViT-H/16 for the four Nemotron-3.5 VLM rows.

Block ops use N_patch + 10. The patch embed and the projector stay on the
spatial patches. A video tubelet uses the 2-frame linear. The six fp32
conditioner buffers stay in extra. Bolt-24GB stays partial for its ggml
block formats, so non-full coverage goes from 17 to 14.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from accel_dse import __version__
from accel_dse.api import api_sweep
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.evaluate import evaluate
from accel_dse.core.hardware import CHIPS
from accel_dse.core.model import load_release
from accel_dse.core.scenario import Scenario, Serving
from accel_dse.core.vision import _radio_video, image_grid, video_grid_of, vision_flops, vision_ops, vision_spec
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


LP = "lpddr5x_4x64_8533_16g"
H = 1280
PREFIX = 10
ROWS = (
    ("nemotron-3.5-super-vl-120b-a12b-nvfp4", "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", 276, 842_362_886, True, "full"),
    ("nemotron-3.5-bolt-74b-a9b-24gb", "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB", 292, 842_360_326, False, "partial"),
    ("nemotron-3.5-bolt-74b-a9b-bf16", "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16", 293, 842_360_326, False, "full"),
    ("nemotron-3.5-super-vl-120b-a12b-bf16", "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", 297, 842_362_886, True, "full"),
)
# 1024^2 image, sequence 4106. Was 8297.339944960 GFLOP at sequence 4096.
IMAGE_GFLOP = 8323.361013760
IMAGE_DELTA = 26_021_068_800
# 48 x 64 patches. Was 5707.608883200 GFLOP.
WIDE_GFLOP = 5730.274508800
# 16 tubelets of 1008 patches. Was 24.51100925952 TFLOP with a 1-frame embed and no prefix.
VIDEO_TFLOP = 24.79715516416
VIDEO_DELTA = 286_145_904_640
VIDEO_EMBED_DELTA = 31_708_938_240
VIDEO_PREFIX_DELTA = 254_436_966_400


def _flops(n_patch: int, embed_k: int = 768, prefix: int = PREFIX) -> int:
    h, inter, depth, text = H, 5120, 32, 4096
    seq = n_patch + prefix
    merged = n_patch // 4
    patch = 2 * n_patch * embed_k * h
    gemm = depth * (2 * seq * h * 3 * h + 2 * seq * h * h + 2 * seq * h * inter + 2 * seq * inter * h)
    attn = depth * 4 * seq * seq * h
    proj = 2 * merged * 5120 * 20480 + 2 * merged * 20480 * text
    return patch + gemm + attn + proj


def _scn(mid: str, **serving) -> Scenario:
    base = dict(phase="prefill", batch=1, prompt=128, out_len=16, ctx=128,
                image_w=1024, image_h=1024, video_frames=32, video_w=1280, video_h=720)
    base.update(serving)
    return Scenario(model=mid, chip=CHIPS["1P"], mem_id=LP, serving=Serving(**base))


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


def _raises(fn, needle: str) -> None:
    try:
        fn()
    except ValueError as exc:
        assert needle in str(exc), str(exc)
        return
    raise AssertionError(needle)


def test_version_catalog_and_tables():
    assert __version__ == "0.530.0"
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 20
    for mid, _hf, idx, *_rest in ROWS:
        assert ids.index(mid) == idx
        assert idx > 59


def test_four_rows_are_exact_and_coverage_drops_to_14():
    ids = [e["id"] for e in entries()]
    nonfull = []
    for mid in ids:
        m = get_model(mid)
        if m.coverage != "full":
            nonfull.append(mid)
    # 0.524 counted 17. Three vision-only rows become full. Bolt-24GB keeps ggml.
    assert len(nonfull) == 14
    assert nonfull.count("nemotron-3.5-bolt-74b-a9b-24gb") == 1
    for mid, hf, _idx, params, final, coverage in ROWS:
        m = get_model(mid)
        rel = load_release(hf)
        v = m.vision
        assert v is not None and v.family == "radio" and v.approx == "" and v.prefix == PREFIX, mid
        assert v.extra == 6 and v.params == params == rel["params_vision"], mid
        assert m.vision_params == params and m.param_check()["rel_err"] == 0.0, mid
        assert v.post_ln is final, mid
        roles = rel["roles"]["vision"]
        assert roles["fp32"]["params"] == 6 and roles["bf16"]["params"] == params - 6, mid
        assert m.coverage == coverage, mid
        if coverage == "full":
            assert m.coverage_reasons == () and mid not in nonfull, mid
        else:
            assert len(m.coverage_reasons) == 1 and "ggml" in m.coverage_reasons[0], mid
            assert "cls" not in m.coverage_reasons[0] and "tubelet" not in m.coverage_reasons[0], mid


def test_image_and_video_flops_use_prefix_and_the_tubelet_gemm():
    assert _flops(4096) - _flops(4096, prefix=0) == IMAGE_DELTA
    assert _flops(48 * 64) / 1e9 == WIDE_GFLOP
    assert _flops(4096) / 1e9 == IMAGE_GFLOP
    embed = 16 * (_flops(1008, 1536) - _flops(1008, 768))
    prefix = 16 * (_flops(1008, 768) - _flops(1008, 768, prefix=0))
    assert embed == VIDEO_EMBED_DELTA and prefix == VIDEO_PREFIX_DELTA
    assert embed + prefix == VIDEO_DELTA
    assert 16 * _flops(1008, 1536) / 1e12 == VIDEO_TFLOP
    for mid, _hf, _idx, params, final, _cov in ROWS:
        m = get_model(mid)
        g = image_grid(m.vision, 1024, 1024)
        assert g.embed_frames == 1 and (g.ph, g.pw, g.merged) == (64, 64, 1024), mid
        ops = vision_ops(m.vision, g, 1, "bf16")
        by = {op.name: op for op in ops}
        assert by["vis.patch_embed"].m == 4096 and by["vis.patch_embed"].k == 768 and by["vis.patch_embed"].n == H, mid
        assert by["vis.patch_embed"].w_params == 768 * H, mid
        assert by["vis.0.qkv"].m == 4106 and by["vis.0.o"].m == 4106, mid
        assert by["vis.0.mlp_in"].m == 4106 and by["vis.0.mlp_out"].m == 4106, mid
        assert by["vis.0.qk"].m == 4106 and by["vis.0.pv"].m == 4106 and by["vis.0.qk"].count == 16, mid
        assert by["vis.0.gelu"].vec == 4106 * 5120 * 5, mid
        assert by["vis.0.attn_ln"].vec == 4106 * H * 4 and by["vis.0.mlp_ln"].sfu == 4106.0, mid
        assert by["vis.proj_rms"].vec == 1024 * 5120 * 4, mid
        assert by["vis.merger.0"].m == 1024 and by["vis.merger.0"].k == 5120 and by["vis.merger.0"].n == 20480, mid
        assert by["vis.merger.1"].m == 1024 and by["vis.merger.1"].n == 4096, mid
        if final:
            assert by["vis.final_ln"].vec == 4096 * H * 4, mid
        else:
            assert "vis.final_ln" not in by, mid
        assert vision_flops(m.vision, g, 1) == _flops(4096), mid
        assert vision_flops(m.vision, g, 2) == 2 * _flops(4096), mid
        wide = image_grid(m.vision, 1024, 768)
        assert vision_flops(m.vision, wide, 1) == _flops(48 * 64), mid
        img = evaluate(_scn(mid, images=1))
        assert img.vision["tflop"] == _flops(4096) / 1e12, mid
        assert abs(img.vision["tflop"] * 1e3 - IMAGE_GFLOP) < 1e-9, mid
        assert img.vision["tflop_per_image"] == img.vision["tflop"], mid
        assert img.vision["weights_GB"] == params * 2 / 1e9, mid
        sv = _scn(mid, videos=1).serving
        vg = video_grid_of(m, sv)
        assert vg.slice.embed_frames == 2 and (vg.frames, vg.t, vg.slice.ph, vg.slice.pw) == (32, 16, 24, 42), mid
        assert vg.llm_tokens == 1209 + 32 and vg.slice.merged == 252, mid
        sl = vision_ops(m.vision, vg.slice, 1, "bf16")
        sb = {op.name: op for op in sl}
        assert sb["vis.patch_embed"].m == 1008 and sb["vis.patch_embed"].k == 1536, mid
        assert sb["vis.patch_embed"].w_params == 1536 * H == 1_966_080, mid
        assert sb["vis.0.qkv"].m == 1018 and sb["vis.0.qk"].m == 1018 and sb["vis.0.qk"].count == 16, mid
        assert sb["vis.proj_rms"].vec == 252 * 5120 * 4, mid
        assert sb["vis.merger.0"].m == 252 and sb["vis.merger.1"].m == 252, mid
        if final:
            assert sb["vis.final_ln"].vec == 1008 * H * 4, mid
        assert vision_flops(m.vision, vg.slice, 1) == _flops(1008, 1536), mid
        vid = evaluate(_scn(mid, videos=1))
        assert vid.vision["tflop"] == 16 * _flops(1008, 1536) / 1e12 == VIDEO_TFLOP, mid
        assert vid.vision["video"]["frames_per_slice"] == 2 and vid.vision["video"]["slices"] == 16, mid
        assert vid.vision["video"]["tflop"] == VIDEO_TFLOP, mid
        assert vid.vision["weights_GB"] == img.vision["weights_GB"], mid
        body = {
            "chip_preset": "1P",
            "scenario": {
                "model": mid,
                "mem_id": LP,
                "exec_overlap": "stage",
                "serving": {"phase": "prefill", "batch": 1, "prompt": 128, "out_len": 16},
            },
        }
        images = api_sweep({**body, "path": "serving.images", "values": [0, 1]})
        videos = api_sweep({**body, "path": "serving.videos", "values": [0, 1]})
        assert images["rows"][1]["ttft_ms"] > images["rows"][0]["ttft_ms"], mid
        assert videos["rows"][1]["ttft_ms"] > videos["rows"][0]["ttft_ms"], mid
        assert videos["rows"][1]["ttft_ms"] > images["rows"][1]["ttft_ms"], mid


def test_perturbed_radio_config_is_refused():
    hf = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
    cfg = load_release(hf)["config"]
    built = vision_spec(hf, cfg)
    assert built is not None and built.approx == "" and built.prefix == PREFIX and built.extra == 0
    assert built.params == 842_362_886 - 6

    def bad(path, value):
        copied = json.loads(json.dumps(cfg))
        cursor = copied
        for key in path[:-1]:
            cursor = cursor[key]
        cursor[path[-1]] = value
        return copied

    _raises(lambda: vision_spec(hf, bad(("vision_config", "hidden_act"), "silu")), "radio hidden_act is not gelu")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "use_swiglu_ffn"), True)), "radio use_swiglu_ffn is not false")
    missing = json.loads(json.dumps(cfg))
    del missing["vision_config"]["use_swiglu_ffn"]
    _raises(lambda: vision_spec(hf, missing), "radio use_swiglu_ffn is not false")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "num_cls_tokens"), 4)), "radio num_cls_tokens is not 3")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "num_registers"), 8)), "radio num_registers is not 7")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "summary_idxs"), [0])), "radio summary_idxs is not [0, 1]")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "video_temporal_patch_size"), 1)),
            "radio video_temporal_patch_size is not 2")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "patch_size"), 14)), "radio patch_size is not 16")
    _raises(lambda: vision_spec(hf, bad(("ps_version",), "v1")), "radio ps_version is not v2")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "mlp_ratio"), 8.0)), "radio mlp_ratio is not 4")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "qkv_bias"), False)), "radio qkv_bias is not true")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "norm_mean"), [0.0, 0.0, 0.0])),
            "radio norm_mean is not the published triple")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "args", "cpe_max_size"), 1024)), "radio cpe_max_size is not 2048")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "max_img_size"), 1024)), "radio max_img_size is not 2048")
    _raises(lambda: vision_spec(hf, bad(("projector_hidden_size",), 4096)), "radio projector_hidden_size is not 20480")
    _raises(lambda: vision_spec(hf, bad(("llm_config", "hidden_size"), 5120)), "radio projector text width is not 4096")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "args", "register_multiple"), 8)),
            "radio register_multiple is not 10")
    _raises(lambda: vision_spec(hf, bad(("vision_config", "args", "teachers"), [])),
            "radio teachers are not the published three")
    _raises(lambda: vision_spec(hf, bad(("video_pruning_rate",), 0.5)), "radio video_pruning_rate is not 0.7")
    _raises(lambda: vision_spec(hf, bad(("vision_final_layernorm",), "yes")), "radio vision_final_layernorm is not a bool")
    bolt = load_release("nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16")["config"]
    bolt_vs = vision_spec("nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16", bolt)
    assert bolt_vs is not None and bolt_vs.post_ln is False and bolt_vs.params == 842_360_326 - 6
    flipped = json.loads(json.dumps(bolt))
    flipped["vision_final_layernorm"] = True
    turned = vision_spec("nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16", flipped)
    assert turned is not None and turned.post_ln is True and turned.params == bolt_vs.params + 2 * H
    m = get_model("nemotron-3.5-super-vl-120b-a12b-bf16")
    g = image_grid(m.vision, 1024, 1024)
    _raises(lambda: vision_ops(m.vision, replace(g, embed_frames=3), 1),
            "radio tower sequence is not spatial patches plus 10")
    _raises(lambda: vision_ops(replace(m.vision, prefix=0), g, 1),
            "radio tower sequence is not spatial patches plus 10")
    _raises(lambda: _radio_video(m.vision, {"tp": 1, "radio_frame": 1024, "evs": 0.7}, 32, 1280, 720),
            "radio video tubelet is not 2 frames")


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"
