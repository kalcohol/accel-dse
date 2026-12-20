"""0.571: Multimodal vision / audio tower and Omni pipeline insight.

Every TTFT, TPOT, tower time, visual / audio token count, KV byte count and
fits flag is an evaluate() of the scenario after replacing serving.images,
serving.image_w / image_h, serving.videos / video_frames or serving.audio_s.
Nothing is fitted. Prefill TTFT is Result.ttft. Tower time is Result.vision["s"]
of that prefill evaluate() (the same serial encoder evaluate() adds before the
LLM step). Vision-tower time is that total minus Result.vision["audio"]["s"].
LLM prefill time is TTFT minus tower time. Visual / audio tokens injected into
the prompt are serving.image_tokens after vision.expand_images, and
Result.vision["audio"]["tokens"]. KV bytes are MemPlan.kv_total of the decode
evaluate(). Crossover and HBM ceilings are bisections of those evaluate()
predicates.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .evaluate import evaluate
from .hardware import CHIPS
from .scenario import SERVING_MAX, Scenario
from .vision import expand_images

DEFAULT_MODEL = "qwen3-vl-8b"
DEFAULT_IMAGE_COUNTS = (0, 1, 2, 4, 8, 16, 32)
DEFAULT_RESOLUTIONS = (448, 768, 1024, 1280)
DEFAULT_AUDIO_S = (0.0, 1.0, 5.0, 10.0, 30.0)
DEFAULT_COMPARE_MODELS = ("qwen3-vl-8b", "qwen2.5-omni-7b", "qwen3-omni-30b-a3b")
_MAX_LIST = 64
_GIB = 1024.0 * 1024.0 * 1024.0
_IMAGE_MAX = 64
_SIDE_MAX = 16384
_AUDIO_MAX = 36000.0
_VIDEO_MAX = 16
_FRAME_LO = 2
_FRAME_HI = 768


def _require_scenario(sc) -> Scenario:
    if not isinstance(sc, Scenario):
        raise ValueError("scenario must be a Scenario")
    return sc


def _load_model(model_id: str):
    try:
        return get_model(model_id)
    except KeyError as exc:
        raise ValueError(str(exc).strip("'\"")) from None


def _has_vision(model) -> bool:
    v = getattr(model, "vision", None)
    return v is not None and getattr(v, "family", "") != "audio"


def _has_audio(model) -> bool:
    v = getattr(model, "vision", None)
    return v is not None and getattr(v, "audio", None) is not None


def _require_model(model) -> None:
    if model.domain not in ("llm", "vlm") or not model.kv_cache:
        raise ValueError(f"omni insight needs an autoregressive LLM (domain {model.domain!r})")
    if not _has_vision(model) and not _has_audio(model):
        raise ValueError("omni insight needs a multimodal model with a vision or audio tower")
    params = int(model.params())
    if params <= 0:
        raise ValueError("omni insight needs a model with positive parameters")


def _pos_int(v, name: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return v


def _pos_float(v, name: str, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be a finite number > 0")
    x = float(v)
    if not 0.0 < x <= hi:
        raise ValueError(f"{name} must be a finite number in (0, {hi:g}]")
    return x


def _finite(v):
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return v
    x = float(v)
    return x if math.isfinite(x) else None


def _int_list(raw, name: str, lo: int, hi: int, nmax: int) -> list[int] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a sequence of integers")
    if not raw or len(raw) > nmax:
        raise ValueError(f"{name} must have 1 to {nmax} entries")
    return [_pos_int(v, f"{name} entry", lo, hi) for v in raw]


def _float_list(raw, name: str, hi: float, nmax: int, lo: float = 0.0) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a sequence of numbers")
    if not raw or len(raw) > nmax:
        raise ValueError(f"{name} must have 1 to {nmax} entries")
    out = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{name} entries must be finite numbers")
        x = float(v)
        if not lo <= x <= hi:
            raise ValueError(f"{name} entries must be finite numbers in [{lo:g}, {hi:g}]")
        out.append(x)
    return out


def _alias_raw(a, b, name_a: str, name_b: str):
    if a is not None and b is not None and a != b:
        raise ValueError(f"{name_a} and {name_b} must match when both are set")
    return a if a is not None else b


def _alias_int(a, b, name_a: str, name_b: str, lo: int, hi: int) -> int | None:
    raw = _alias_raw(a, b, name_a, name_b)
    if raw is None:
        return None
    return _pos_int(raw, name_a, lo, hi)


def _fmt(v, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{digits}g}"


def _opt_ms(v, name: str) -> float | None:
    if v is None:
        return None
    return _pos_float(v, name, 1e9)


def _gib(n: float) -> float:
    return float(n) / _GIB


def _share(part: float, whole: float) -> float | None:
    if whole <= 0.0:
        return None
    return 100.0 * float(part) / float(whole)


def _image_grid(image_counts, n_images, serving_images: int) -> tuple[int, ...]:
    raw = _alias_raw(image_counts, n_images, "image_counts", "n_images")
    src = _int_list(raw, "image_counts", 0, _IMAGE_MAX, _MAX_LIST)
    vals = list(DEFAULT_IMAGE_COUNTS if src is None else src)
    if 0 <= serving_images <= _IMAGE_MAX:
        vals.append(serving_images)
    return tuple(sorted(set(vals)))


def _res_pair(item) -> tuple[int, int]:
    if isinstance(item, int) and not isinstance(item, bool):
        side = _pos_int(item, "resolutions entry", 1, _SIDE_MAX)
        return (side, side)
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return (_pos_int(item[0], "resolutions.w", 1, _SIDE_MAX),
                _pos_int(item[1], "resolutions.h", 1, _SIDE_MAX))
    if isinstance(item, dict) and set(item) == {"w", "h"}:
        return (_pos_int(item["w"], "resolutions.w", 1, _SIDE_MAX),
                _pos_int(item["h"], "resolutions.h", 1, _SIDE_MAX))
    raise ValueError("resolutions entries must be a side length, [w, h] or {w, h}")


def _resolutions(raw, serving_w: int, serving_h: int) -> tuple[tuple[int, int], ...]:
    if raw is None:
        out = [(s, s) for s in DEFAULT_RESOLUTIONS]
    else:
        if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
            raise ValueError("resolutions must be a sequence of sides or (w, h) pairs")
        if not raw or len(raw) > _MAX_LIST:
            raise ValueError(f"resolutions must have 1 to {_MAX_LIST} entries")
        out = [_res_pair(item) for item in raw]
    if 1 <= serving_w <= _SIDE_MAX and 1 <= serving_h <= _SIDE_MAX:
        out.append((serving_w, serving_h))
    seen = set()
    uniq = []
    for pair in out:
        if pair in seen:
            continue
        seen.add(pair)
        uniq.append(pair)
    uniq.sort()
    return tuple(uniq)


def _audio_grid(raw, serving_audio: float) -> tuple[float, ...]:
    src = _float_list(raw, "audio_seconds", _AUDIO_MAX, _MAX_LIST, lo=0.0)
    vals = list(DEFAULT_AUDIO_S if src is None else src)
    if 0.0 <= serving_audio <= _AUDIO_MAX:
        vals.append(float(serving_audio))
    return tuple(sorted(set(vals)))


def _compare_ids(compare_models, compare) -> tuple[str, ...] | None:
    if compare_models is None and compare in (None, False):
        return None
    if compare_models is None and compare is True:
        return DEFAULT_COMPARE_MODELS
    if compare_models is True:
        return DEFAULT_COMPARE_MODELS
    if compare_models is False:
        if compare in (None, False):
            return None
        raise ValueError("compare_models and compare must match when both are set")
    if isinstance(compare_models, str) or not isinstance(compare_models, (list, tuple)):
        raise ValueError("compare_models must be a sequence of model ids")
    if not compare_models or len(compare_models) > 16:
        raise ValueError("compare_models must have 1 to 16 model ids")
    out = []
    seen = set()
    for mid in compare_models:
        if not isinstance(mid, str) or not mid:
            raise ValueError("compare_models entries must be model ids")
        if mid in seen:
            continue
        seen.add(mid)
        _require_model(_load_model(mid))
        out.append(mid)
    return tuple(out)


def _tower_meta(model) -> dict:
    v = model.vision
    au = None if v is None else getattr(v, "audio", None)
    dtype = None
    if v is not None:
        dtype = v.vec_fmt or ("bf16" if float(v.w_Bpp) == 2.0 else None)
    audio_dtype = None
    if au is not None:
        audio_dtype = au.vec_fmt or au.w_fmt or None
    return {
        "has_vision": _has_vision(model),
        "has_audio": au is not None,
        "vision_family": None if v is None else v.family,
        "vision_label": None if v is None else v.label,
        "vision_depth": None if v is None else int(v.depth),
        "vision_hidden": None if v is None else int(v.hidden),
        "vision_params": None if v is None else int(v.params),
        "vision_params_B": None if v is None else float(v.params) / 1e9,
        "vision_w_Bpp": None if v is None else float(v.w_Bpp),
        "vision_dtype": dtype,
        "audio_kind": None if au is None else au.kind,
        "audio_params": None if au is None else int(au.params),
        "audio_params_M": None if au is None else float(au.params) / 1e6,
        "audio_dtype": audio_dtype,
        "audio_rate": None if au is None else int(au.rate),
    }


def _mm_sc(sc: Scenario, phase: str, batch: int, prompt: int, out_len: int,
           images: int, image_w: int, image_h: int, videos: int, video_frames: int,
           audio_s: float) -> Scenario:
    sv = replace(sc.serving, phase=phase, batch=batch, ctx=prompt, prompt=prompt,
                 out_len=out_len, images=images, image_w=image_w, image_h=image_h,
                 videos=videos, video_frames=video_frames, audio_s=float(audio_s),
                 image_tokens=0)
    return replace(sc, serving=sv)


class _Eval:
    """evaluate() cache keyed by model and multimodal serving knobs."""

    def __init__(self, base: Scenario):
        self.base = base
        self.cache: dict = {}
        self.n = 0

    def run(self, model_id: str, phase: str, batch: int, prompt: int, out_len: int,
            images: int, image_w: int, image_h: int, videos: int, video_frames: int,
            audio_s: float):
        key = (model_id, phase, int(batch), int(prompt), int(out_len), int(images),
               int(image_w), int(image_h), int(videos), int(video_frames), float(audio_s))
        hit = self.cache.get(key)
        if hit is None:
            sc = self.base if model_id == self.base.model else replace(self.base, model=model_id)
            sc = _mm_sc(sc, phase, batch, prompt, out_len, images, image_w, image_h,
                        videos, video_frames, audio_s)
            try:
                r = evaluate(sc)
                hit = (None, "evaluate returned no stages") if not r.stages else (r, None)
            except (ValueError, KeyError) as exc:
                hit = (None, str(exc))
            self.cache[key] = hit
            self.n += 1
        return hit


def _tight(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index))


def _kv_bytes(r) -> float:
    return sum(stage.mem.kv_total for stage in r.stages)


def _split(rp) -> dict:
    vis = rp.vision or {}
    audio = vis.get("audio") or {}
    tower = float(vis.get("s") or 0.0)
    audio_s = float(audio.get("s") or 0.0)
    vision_s = max(0.0, tower - audio_s)
    ttft = float(rp.ttft)
    llm = max(0.0, ttft - tower)
    expanded = expand_images(rp.scenario, rp.model)
    image_tokens = int(expanded.serving.image_tokens or vis.get("image_tokens") or 0)
    audio_tokens = int(audio.get("tokens") or 0)
    text_prompt = int(vis.get("text_prompt") or (expanded.serving.prompt - image_tokens))
    return {
        "tower_s": tower, "vision_s": vision_s, "audio_enc_s": audio_s, "llm_s": llm,
        "ttft_s": ttft, "image_tokens": image_tokens, "audio_tokens": audio_tokens,
        "text_prompt": text_prompt, "tokens_per_image": vis.get("tokens_per_image"),
        "expanded_prompt": int(expanded.serving.prompt),
        "video": vis.get("video"),
    }


def _pair(ev: _Eval, model_id: str, batch: int, prompt: int, out_len: int,
          images: int, image_w: int, image_h: int, videos: int, video_frames: int,
          audio_s: float):
    rd, err_d = ev.run(model_id, "decode", batch, prompt, out_len, images, image_w,
                       image_h, videos, video_frames, audio_s)
    rp, err_p = ev.run(model_id, "prefill", batch, prompt, out_len, images, image_w,
                       image_h, videos, video_frames, audio_s)
    return rd, rp, err_d, err_p


def _fits_pair(ev: _Eval, model_id: str, batch: int, prompt: int, out_len: int,
               images: int, image_w: int, image_h: int, videos: int, video_frames: int,
               audio_s: float) -> bool:
    rd, rp, err_d, err_p = _pair(ev, model_id, batch, prompt, out_len, images, image_w,
                                 image_h, videos, video_frames, audio_s)
    return (rd is not None and rp is not None and err_d is None and err_p is None
            and bool(rd.fits) and bool(rp.fits))


def _point(ev: _Eval, model_id: str, batch: int, prompt: int, out_len: int,
           images: int, image_w: int, image_h: int, videos: int, video_frames: int,
           audio_s: float, max_tpot_ms: float | None, max_ttft_ms: float | None) -> dict:
    rd, rp, err_d, err_p = _pair(ev, model_id, batch, prompt, out_len, images, image_w,
                                 image_h, videos, video_frames, audio_s)
    err = err_d or err_p
    feasible = (rd is not None and rp is not None and err is None
                and bool(rd.fits) and bool(rp.fits))
    split = None if rp is None else _split(rp)
    kv_b = kv_gib = hbm_need = hbm_cap = hbm_util = None
    fits_hbm = False
    if rd is not None:
        kv_b = _kv_bytes(rd)
        kv_gib = _gib(kv_b)
        mem_d = _tight(rd).mem
        mem_p = _tight(rp).mem if rp is not None else mem_d
        tight = mem_p if (mem_p.dram_cap - mem_p.dram_need) < (mem_d.dram_cap - mem_d.dram_need) else mem_d
        hbm_need = _gib(tight.dram_need)
        hbm_cap = _gib(tight.dram_cap)
        hbm_util = _share(tight.dram_need, tight.dram_cap)
        fits_hbm = bool(rd.fits and (rp.fits if rp is not None else False))
    tpot_ms = None if rd is None else _finite(rd.tpot * 1e3)
    ttft_ms = None if rp is None else _finite(rp.ttft * 1e3)
    sla_ok = bool(feasible)
    if max_tpot_ms is not None and (tpot_ms is None or tpot_ms > max_tpot_ms):
        sla_ok = False
    if max_ttft_ms is not None and (ttft_ms is None or ttft_ms > max_ttft_ms):
        sla_ok = False
    audio_dur = float(audio_s)
    rtf = None
    rtf_ttft = None
    if split is not None and audio_dur > 0.0:
        rtf = split["audio_enc_s"] / audio_dur
        rtf_ttft = split["ttft_s"] / audio_dur
    asr = None if rp is None else rp.asr
    return {
        "images": int(images), "image_w": int(image_w), "image_h": int(image_h),
        "videos": int(videos), "video_frames": int(video_frames),
        "audio_s": audio_dur, "batch": int(batch),
        "prompt_len": int(prompt), "text_prompt": None if split is None else split["text_prompt"],
        "expanded_prompt": None if split is None else split["expanded_prompt"],
        "out_len": int(out_len), "gen_len": int(out_len),
        "feasible": feasible, "fits_hbm": fits_hbm,
        "oom": (rd is not None and not rd.fits) or (rp is not None and not rp.fits),
        "error": err,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "prefill_tok_s": None if rp is None else _finite(rp.throughput),
        "decode_tok_s": None if rd is None else _finite(rd.throughput),
        "vision_tower_ms": None if split is None else split["vision_s"] * 1e3,
        "audio_encoder_ms": None if split is None else split["audio_enc_s"] * 1e3,
        "tower_ms": None if split is None else split["tower_s"] * 1e3,
        "llm_prefill_ms": None if split is None else split["llm_s"] * 1e3,
        "vision_share_pct": None if split is None else _finite(_share(split["vision_s"], split["ttft_s"])),
        "audio_share_pct": None if split is None else _finite(_share(split["audio_enc_s"], split["ttft_s"])),
        "tower_share_pct": None if split is None else _finite(_share(split["tower_s"], split["ttft_s"])),
        "llm_prefill_share_pct": None if split is None else _finite(_share(split["llm_s"], split["ttft_s"])),
        "image_tokens": None if split is None else split["image_tokens"],
        "audio_tokens": None if split is None else split["audio_tokens"],
        "tokens_per_image": None if split is None else split["tokens_per_image"],
        "visual_tokens": None if split is None else split["image_tokens"],
        "kv_bytes": _finite(kv_b), "kv_gib": _finite(kv_gib),
        "hbm_need_gib": _finite(hbm_need), "hbm_cap_gib": _finite(hbm_cap),
        "hbm_util_pct": _finite(hbm_util),
        "rtf": _finite(rtf), "rtf_ttft": _finite(rtf_ttft),
        "asr_encoder_s": None if not asr else _finite(asr.get("encoder_s")),
        "asr_first_token_s": None if not asr else _finite(asr.get("first_token_s")),
        "prefill_bound": None if rp is None else rp.bound,
        "decode_bound": None if rd is None else rd.bound,
        "sla_ok": sla_ok,
        "warnings": ([] if rd is None else list(rd.warnings))
                    + ([] if rp is None else [w for w in rp.warnings if rd is None or w not in rd.warnings]),
    }


def _largest(pred, lo: int, hi: int) -> int | None:
    if lo > hi or not pred(lo):
        return None
    if pred(hi):
        return hi
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _smallest(pred, lo: int, hi: int) -> int | None:
    if lo > hi or not pred(hi):
        return None
    if pred(lo):
        return lo
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _split_at(ev: _Eval, model_id: str, batch: int, prompt: int, out_len: int,
              images: int, image_w: int, image_h: int, videos: int, video_frames: int,
              audio_s: float):
    rp, err = ev.run(model_id, "prefill", batch, prompt, out_len, images, image_w,
                     image_h, videos, video_frames, audio_s)
    if rp is None or err is not None:
        return None
    return _split(rp)


def _crossovers(ev: _Eval, model_id: str, batch: int, prompt: int, out_len: int,
                image_w: int, image_h: int, videos: int, video_frames: int,
                audio_s: float, max_tpot_ms: float | None, max_ttft_ms: float | None,
                has_vision: bool) -> dict:
    hi = _IMAGE_MAX
    tower_x = visual_x = None
    if has_vision:
        def tower_pred(n: int) -> bool:
            sp = _split_at(ev, model_id, batch, prompt, out_len, n, image_w, image_h,
                           videos, video_frames, audio_s)
            return sp is not None and sp["vision_s"] > sp["llm_s"]

        def visual_pred(n: int) -> bool:
            sp = _split_at(ev, model_id, batch, prompt, out_len, n, image_w, image_h,
                           videos, video_frames, audio_s)
            if sp is None or sp["ttft_s"] <= 0.0:
                return False
            visual_llm = sp["llm_s"] if sp["image_tokens"] > sp["text_prompt"] else 0.0
            return visual_llm > sp["vision_s"] and visual_llm >= 0.5 * sp["ttft_s"]

        tower_x = _smallest(tower_pred, 0, hi)
        visual_x = _smallest(visual_pred, 0, hi)

    def fit_pred(n: int) -> bool:
        return _fits_pair(ev, model_id, batch, prompt, out_len, n, image_w, image_h,
                          videos, video_frames, audio_s)

    max_fit = _largest(fit_pred, 0, hi) if has_vision else None
    max_sla = None
    if has_vision and (max_tpot_ms is not None or max_ttft_ms is not None):
        def sla_pred(n: int) -> bool:
            if not fit_pred(n):
                return False
            rd, rp, err_d, err_p = _pair(ev, model_id, batch, prompt, out_len, n, image_w,
                                         image_h, videos, video_frames, audio_s)
            if rd is None or rp is None or err_d or err_p:
                return False
            if max_tpot_ms is not None and rd.tpot * 1e3 > max_tpot_ms:
                return False
            if max_ttft_ms is not None and rp.ttft * 1e3 > max_ttft_ms:
                return False
            return True
        max_sla = _largest(sla_pred, 0, hi)
    cross_n = None
    kind = None
    cands = []
    if tower_x is not None:
        cands.append((tower_x, "vision_tower"))
    if visual_x is not None:
        cands.append((visual_x, "visual_token_prefill"))
    if cands:
        cands.sort()
        cross_n, kind = cands[0]
    return {
        "vision_tower_crossover_images": tower_x,
        "visual_token_crossover_images": visual_x,
        "vision_vs_llm_crossover_images": cross_n,
        "vision_vs_llm_crossover_kind": kind,
        "max_fit_images": max_fit,
        "max_sla_images": max_sla,
        "search_hi_images": hi,
    }


def _first_wall(base: dict, cross: dict) -> str:
    if not base.get("fits_hbm"):
        return "hbm_capacity"
    vis = base.get("vision_tower_ms") or 0.0
    aud = base.get("audio_encoder_ms") or 0.0
    llm = base.get("llm_prefill_ms") or 0.0
    if vis > llm and vis >= aud:
        return "vision_encoder"
    if aud > llm and aud > vis:
        return "audio_encoder"
    img_tok = base.get("image_tokens") or 0
    text = base.get("text_prompt") or 0
    if img_tok > text:
        return "visual_token_prefill"
    if (base.get("hbm_util_pct") or 0.0) >= 90.0:
        return "hbm_capacity"
    return "llm_prefill"


def _summary(base: dict, sweep: list[dict] | None, cross: dict, meta: dict,
             model_id: str, chip: str, batch: int) -> dict:
    wall = _first_wall(base, cross)
    last = None if not sweep else sweep[-1]
    headline = (
        f"{model_id} on {chip} batch {batch}: TTFT {_fmt(base['ttft_ms'])} ms, "
        f"vision {_fmt(base['vision_tower_ms'])} ms, LLM prefill {_fmt(base['llm_prefill_ms'])} ms, "
        f"first wall {wall}."
    )
    bits = [
        f"当前 {model_id} / {chip}，batch {batch}，图像 {base['images']} 张 "
        f"{base['image_w']}x{base['image_h']}，音频 {_fmt(base['audio_s'])} s："
        f"TTFT {_fmt(base['ttft_ms'])} ms，视觉塔 {_fmt(base['vision_tower_ms'])} ms"
        f"（份额 {_fmt(base['vision_share_pct'])}%），"
        f"音频编码器 {_fmt(base['audio_encoder_ms'])} ms"
        f"（份额 {_fmt(base['audio_share_pct'])}%），"
        f"LLM prefill {_fmt(base['llm_prefill_ms'])} ms"
        f"（份额 {_fmt(base['llm_prefill_share_pct'])}%），"
        f"视觉 token {base['image_tokens']}，音频 token {base['audio_tokens']}，"
        f"decode TPOT {_fmt(base['tpot_ms'])} ms，KV {_fmt(base['kv_gib'])} GiB，"
        f"fits_hbm {base['fits_hbm']}。",
    ]
    if meta.get("has_vision"):
        bits.append(
            f"视觉塔 {meta.get('vision_label') or meta.get('vision_family')}："
            f"depth {meta.get('vision_depth')}，hidden {meta.get('vision_hidden')}，"
            f"params {_fmt(meta.get('vision_params_B'))} B，dtype {meta.get('vision_dtype') or 'n/a'}。")
    else:
        bits.append("该模型没有视觉塔。")
    if meta.get("has_audio"):
        bits.append(
            f"音频编码器 {meta.get('audio_kind')}：params {_fmt(meta.get('audio_params_M'))} M，"
            f"dtype {meta.get('audio_dtype') or 'n/a'}。")
    else:
        bits.append("该模型没有音频编码器。")
    if cross["vision_tower_crossover_images"] is None:
        bits.append("扫描范围内视觉塔时间尚未超过 LLM prefill。")
    else:
        bits.append(f"视觉塔交叉点约 {cross['vision_tower_crossover_images']} 张图："
                    "此后视觉塔时间超过 LLM prefill。")
    if cross["visual_token_crossover_images"] is None:
        bits.append("扫描范围内视觉 token 注入后的 LLM prefill 尚未单独主导 TTFT。")
    else:
        bits.append(f"视觉 token LLM prefill 交叉点约 {cross['visual_token_crossover_images']} 张图："
                    "此后视觉 token 拉长的 LLM prefill 主导 TTFT。")
    if cross["max_fit_images"] is None:
        bits.append("当前分辨率下 0 张图已经放不进 HBM，或该模型没有视觉塔。")
    else:
        bits.append(f"当前分辨率与文本 prompt 下 HBM 可放下的最多图像约 {cross['max_fit_images']} 张。")
    if cross["max_sla_images"] is not None:
        bits.append(f"给定 TTFT/TPOT SLA 下最多图像约 {cross['max_sla_images']} 张。")
    if wall == "vision_encoder":
        bits.append("当前首先碰到视觉编码器墙：优先视觉塔分离部署、ViT cache、分辨率切片或 FP8 ViT。")
    elif wall == "audio_encoder":
        bits.append("当前首先碰到音频编码器墙：缩短音频窗、分离音频塔，或降低音频塔精度。")
    elif wall == "visual_token_prefill":
        bits.append("当前首先碰到视觉 token 的 LLM prefill 墙：降低分辨率 / merge 后 token，或对视觉前缀做 PD 分离。")
    elif wall == "hbm_capacity":
        bits.append("当前首先碰到 HBM 容量墙：减少图像数 / 分辨率，或换更大 HBM。")
    else:
        bits.append("当前 TTFT 仍由文本 LLM prefill 主导：增加图像前先核对视觉 token 预算。")
    if last is not None:
        bits.append(
            f"最长扫描点图像 {last['images']}：视觉塔 {_fmt(last['vision_tower_ms'])} ms，"
            f"LLM prefill {_fmt(last['llm_prefill_ms'])} ms，TTFT {_fmt(last['ttft_ms'])} ms，"
            f"KV {_fmt(last['kv_gib'])} GiB，HBM 利用率 {_fmt(last['hbm_util_pct'])}%，"
            f"fits_hbm {last['fits_hbm']}。")
    rec = "".join(bits)
    recs = [
        {"kind": "wall", "wall": wall, "text": bits[-2] if last is None else bits[-2]},
        {"kind": "vision_tower_crossover", "images": cross["vision_tower_crossover_images"],
         "text": bits[3] if meta.get("has_vision") else bits[1]},
        {"kind": "visual_token_crossover", "images": cross["visual_token_crossover_images"],
         "text": bits[4] if meta.get("has_vision") else bits[2]},
        {"kind": "hbm_ceiling", "images": cross["max_fit_images"],
         "text": bits[5] if meta.get("has_vision") else bits[3]},
    ]
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "first_wall": wall,
        "vision_tower_crossover_images": cross["vision_tower_crossover_images"],
        "visual_token_crossover_images": cross["visual_token_crossover_images"],
        "vision_vs_llm_crossover_images": cross["vision_vs_llm_crossover_images"],
        "vision_vs_llm_crossover_kind": cross["vision_vs_llm_crossover_kind"],
        "max_fit_images": cross["max_fit_images"],
        "max_sla_images": cross["max_sla_images"],
        "baseline_vision_share_pct": base["vision_share_pct"],
        "baseline_llm_prefill_share_pct": base["llm_prefill_share_pct"],
        "baseline_kv_gib": base["kv_gib"],
        "recommendations": recs,
    }


def _compare_row(ev: _Eval, model_id: str, batch: int, prompt: int, out_len: int,
                 images: int, image_w: int, image_h: int, videos: int, video_frames: int,
                 audio_s: float, max_tpot_ms, max_ttft_ms) -> dict:
    model = _load_model(model_id)
    _require_model(model)
    use_images = images if _has_vision(model) else 0
    use_videos = videos if _has_vision(model) else 0
    use_audio = audio_s if _has_audio(model) else 0.0
    row = _point(ev, model_id, batch, prompt, out_len, use_images, image_w, image_h,
                 use_videos, video_frames, use_audio, max_tpot_ms, max_ttft_ms)
    meta = _tower_meta(model)
    return {
        "model_id": model_id, "has_vision": meta["has_vision"], "has_audio": meta["has_audio"],
        "vision_label": meta["vision_label"], "audio_kind": meta["audio_kind"],
        "vision_tower_ms": row["vision_tower_ms"], "audio_encoder_ms": row["audio_encoder_ms"],
        "tower_ms": row["tower_ms"], "llm_prefill_ms": row["llm_prefill_ms"],
        "ttft_ms": row["ttft_ms"], "tpot_ms": row["tpot_ms"],
        "image_tokens": row["image_tokens"], "audio_tokens": row["audio_tokens"],
        "kv_gib": row["kv_gib"], "fits_hbm": row["fits_hbm"],
        "tower_share_pct": row["tower_share_pct"],
        "point": row,
    }


def compute_omni_insight(sc: Scenario, *, image_counts=None, n_images=None,
                         resolutions=None, audio_seconds=None, audio_s_list=None,
                         batch_size=None, prompt_len=None, gen_len=None, output_len=None,
                         images=None, image_w=None, image_h=None, videos=None,
                         video_frames=None, audio_s=None, max_tpot_ms=None,
                         max_ttft_ms=None, compare_models=None, compare=None) -> dict:
    """Vision / audio tower sweep, TTFT split and optional VLM / Omni comparison.

    Every reported TTFT, TPOT, tower time, token count, KV byte count and fits
    flag is evaluate() of the same scenario after replacing serving.images,
    image resolution, videos or serving.audio_s. Prefill and decode are separate
    evaluate() calls. Crossovers are bisections of those engine predicates.
    Pure-text, unknown and non-autoregressive models raise ValueError.
    """
    sc = _require_scenario(sc)
    model = _load_model(sc.model)
    _require_model(model)
    if sc.chip.name not in CHIPS:
        raise ValueError(f"unknown chip {sc.chip.name!r}")
    batch = None if batch_size is None else _pos_int(batch_size, "batch_size", 1, SERVING_MAX)
    prompt = None if prompt_len is None else _pos_int(prompt_len, "prompt_len", 1, SERVING_MAX)
    out_len = _alias_int(gen_len, output_len, "gen_len", "output_len", 1, SERVING_MAX)
    img = None if images is None else _pos_int(images, "images", 0, _IMAGE_MAX)
    iw = None if image_w is None else _pos_int(image_w, "image_w", 1, _SIDE_MAX)
    ih = None if image_h is None else _pos_int(image_h, "image_h", 1, _SIDE_MAX)
    vid = None if videos is None else _pos_int(videos, "videos", 0, _VIDEO_MAX)
    vframes = None if video_frames is None else _pos_int(video_frames, "video_frames", _FRAME_LO, _FRAME_HI)
    if audio_s is not None:
        if isinstance(audio_s, bool) or not isinstance(audio_s, (int, float)) or not math.isfinite(float(audio_s)):
            raise ValueError("audio_s must be a finite number in [0, 36000]")
        if not 0.0 <= float(audio_s) <= _AUDIO_MAX:
            raise ValueError("audio_s must be a finite number in [0, 36000]")
    tpot_cap = _opt_ms(max_tpot_ms, "max_tpot_ms")
    ttft_cap = _opt_ms(max_ttft_ms, "max_ttft_ms")
    compare_ids = _compare_ids(compare_models, compare)
    audio_raw = _alias_raw(audio_seconds, audio_s_list, "audio_seconds", "audio_s_list")
    sv = sc.serving
    if batch is not None:
        sv = replace(sv, batch=batch)
    if prompt is not None:
        sv = replace(sv, prompt=prompt, ctx=prompt)
    if out_len is not None:
        sv = replace(sv, out_len=out_len)
    if img is not None:
        sv = replace(sv, images=img)
    if iw is not None:
        sv = replace(sv, image_w=iw)
    if ih is not None:
        sv = replace(sv, image_h=ih)
    if vid is not None:
        sv = replace(sv, videos=vid)
    if vframes is not None:
        sv = replace(sv, video_frames=vframes)
    if audio_s is not None:
        sv = replace(sv, audio_s=float(audio_s))
    if sv.ctx < sv.prompt:
        sv = replace(sv, ctx=sv.prompt)
    if sv.prompt < 1:
        sv = replace(sv, prompt=sv.ctx)
    sv = replace(sv, image_tokens=0)
    sc = replace(sc.colocated(), serving=sv)
    _pos_int(int(sc.serving.batch), "batch", 1, SERVING_MAX)
    _pos_int(int(sc.serving.prompt), "prompt_len", 1, SERVING_MAX)
    _pos_int(int(sc.serving.out_len), "gen_len", 1, SERVING_MAX)
    _pos_int(int(sc.serving.ctx), "ctx", 1, SERVING_MAX)
    has_vision = _has_vision(model)
    has_audio = _has_audio(model)
    if sc.serving.images and not has_vision:
        raise ValueError("serving.images needs a vision tower")
    if sc.serving.videos and not has_vision:
        raise ValueError("serving.videos needs a vision tower")
    if sc.serving.audio_s and not has_audio:
        raise ValueError("serving.audio_s needs an audio encoder")
    ev = _Eval(sc)
    b0 = int(sc.serving.batch)
    p0 = int(sc.serving.prompt)
    o0 = int(sc.serving.out_len)
    i0 = int(sc.serving.images)
    w0 = int(sc.serving.image_w)
    h0 = int(sc.serving.image_h)
    v0 = int(sc.serving.videos)
    f0 = int(sc.serving.video_frames)
    a0 = float(sc.serving.audio_s)
    meta = _tower_meta(model)
    base = _point(ev, sc.model, b0, p0, o0, i0, w0, h0, v0, f0, a0, tpot_cap, ttft_cap)
    if base["error"]:
        raise ValueError(base["error"] or "baseline evaluate() failed")
    vision_sweep = None
    resolution_sweep = None
    image_grid = None
    res_grid = None
    if has_vision:
        image_grid = _image_grid(image_counts, n_images, i0)
        vision_sweep = [_point(ev, sc.model, b0, p0, o0, n, w0, h0, v0, f0, a0, tpot_cap, ttft_cap)
                        for n in image_grid]
        res_grid = _resolutions(resolutions, w0, h0)
        res_images = i0 if i0 > 0 else 1
        resolution_sweep = [_point(ev, sc.model, b0, p0, o0, res_images, w, h, v0, f0, a0,
                                   tpot_cap, ttft_cap) for w, h in res_grid]
    elif image_counts is not None or n_images is not None or resolutions is not None:
        raise ValueError("image_counts / resolutions need a vision tower")
    audio_sweep = None
    audio_grid = None
    if has_audio:
        audio_grid = _audio_grid(audio_raw, a0)
        audio_sweep = [_point(ev, sc.model, b0, p0, o0, i0, w0, h0, v0, f0, sec, tpot_cap, ttft_cap)
                       for sec in audio_grid]
    elif audio_raw is not None:
        raise ValueError("audio_seconds needs an audio encoder")
    cross = _crossovers(ev, sc.model, b0, p0, o0, w0, h0, v0, f0, a0, tpot_cap, ttft_cap,
                        has_vision)
    summary = _summary(base, vision_sweep, cross, meta, sc.model, sc.chip.name, b0)
    comparison = []
    if compare_ids is not None:
        for mid in compare_ids:
            comparison.append(_compare_row(ev, mid, b0, p0, o0, i0 if has_vision else 1,
                                           w0, h0, v0 if has_vision else 0, f0,
                                           a0 if has_audio else 0.0, tpot_cap, ttft_cap))
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "mapping": sc.mapping, "multimodal": True,
        "has_vision": has_vision, "has_audio": has_audio,
        "tower": meta,
        "batch": b0, "ctx": int(sc.serving.ctx), "prompt": p0, "prompt_len": p0,
        "output_len": o0, "gen_len": o0, "out_len": o0,
        "images": i0, "image_w": w0, "image_h": h0,
        "videos": v0, "video_frames": f0, "audio_s": a0,
        "layout": {"tp": int(sc.layout.tp), "pp": int(sc.layout.pp),
                   "ep": int(sc.layout.ep), "dp": int(sc.layout.dp)},
        "image_counts": None if image_grid is None else list(image_grid),
        "resolutions": None if res_grid is None else [{"w": w, "h": h} for w, h in res_grid],
        "audio_seconds": None if audio_grid is None else list(audio_grid),
        "max_tpot_ms": tpot_cap, "max_ttft_ms": ttft_cap,
        "compare_models": None if compare_ids is None else list(compare_ids),
        "baseline": base, "vision_sweep": vision_sweep, "resolution_sweep": resolution_sweep,
        "audio_sweep": audio_sweep, "crossovers": cross,
        "vision_tower_crossover_images": cross["vision_tower_crossover_images"],
        "visual_token_crossover_images": cross["visual_token_crossover_images"],
        "vision_vs_llm_crossover_images": cross["vision_vs_llm_crossover_images"],
        "max_fit_images": cross["max_fit_images"],
        "max_sla_images": cross["max_sla_images"],
        "model_comparison": comparison,
        "summary": summary, "summary_zh": summary["summary_zh"],
        "recommendations": summary["recommendations"],
        "evals": ev.n,
        "basis": ("evaluate() after serving.images / image_w / image_h / videos / "
                  "video_frames / audio_s replacement; tower time from Result.vision; "
                  "LLM prefill = TTFT - tower; visual tokens from expand_images; "
                  "KV bytes from MemPlan; no fitted vision or audio formula"),
        "chips": sorted(CHIPS),
    }


insight_omni = compute_omni_insight
omni_insight = compute_omni_insight

