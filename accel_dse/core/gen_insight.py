"""0.573: Diffusion / DiT image and video generation insight.

Every latency, step time, throughput, HBM byte count, fits flag, bound and
stage-time split is an evaluate() of the scenario after replacing
workload.steps, workload.cfg, serving.batch, layout.tp or the output
resolution / frame count. Nothing is fitted. Compute, memory and
communication times are StageTime of the heaviest stage of that evaluate().
Latent and sequence tokens come from Result.workload.info. Generation KPIs
come from Result.domain_summary(). SLA step ceilings are bisections of those
evaluate() predicates.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .evaluate import evaluate
from .hardware import CHIPS
from .parallel import Layout
from .scenario import SERVING_MAX, Scenario

DEFAULT_MODEL = "wan2.1-14b"
DEFAULT_STEPS = (4, 8, 12, 20, 30, 50)
DEFAULT_TP = (1, 2, 4, 8)
DEFAULT_CFG = (1, 2)
DEFAULT_BATCHES = (1, 2, 4, 8)
DEFAULT_COMPARE_MODELS = ("wan2.1-14b", "wan2.1-1.3b", "hunyuanvideo",
                          "lingbot-video-moe-dmd", "flux.2-klein-4b", "qwen-image")
_MAX_LIST = 64
_GIB = 1024.0 * 1024.0 * 1024.0
_STEPS_MAX = 1000
_FRAME_MAX = 1024
_SIDE_MAX = 4096
_TP_MAX = 64
_LAT_MAX = 1e7
_COMPUTE_BOUNDS = ("MAC", "VECTOR", "FEED")
_MEMORY_BOUNDS = ("DRAM", "SLC")


def _require_scenario(sc) -> Scenario:
    if not isinstance(sc, Scenario):
        raise ValueError("scenario must be a Scenario")
    return sc


def _load_model(model_id: str):
    try:
        return get_model(model_id)
    except KeyError as exc:
        raise ValueError(str(exc).strip("'\"")) from None


def _require_model(model) -> None:
    if model.domain != "gen":
        raise ValueError(f"gen insight needs a diffusion / DiT model (domain {model.domain!r})")
    params = int(model.params())
    if params <= 0:
        raise ValueError("gen insight needs a model with positive parameters")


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


def _opt_s(v, name: str) -> float | None:
    if v is None:
        return None
    return _pos_float(v, name, _LAT_MAX)


def _gib(n: float) -> float:
    return float(n) / _GIB


def _share(part: float, whole: float) -> float | None:
    if whole <= 0.0:
        return None
    return 100.0 * float(part) / float(whole)


def _cfg_int(v, name: str) -> int:
    x = _pos_int(v, name, 1, 2)
    return x


def _steps_grid(raw, alias, serving_steps: int) -> tuple[int, ...]:
    src_raw = _alias_raw(raw, alias, "steps_grid", "num_steps_grid")
    src = _int_list(src_raw, "steps_grid", 1, _STEPS_MAX, _MAX_LIST)
    vals = list(DEFAULT_STEPS if src is None else src)
    if 1 <= serving_steps <= _STEPS_MAX:
        vals.append(serving_steps)
    return tuple(sorted(set(vals)))


def _tp_grid(raw, serving_tp: int) -> tuple[int, ...]:
    src = _int_list(raw, "tp_grid", 1, _TP_MAX, _MAX_LIST)
    vals = list(DEFAULT_TP if src is None else src)
    if 1 <= serving_tp <= _TP_MAX:
        vals.append(serving_tp)
    return tuple(sorted(set(vals)))


def _cfg_grid(raw, serving_cfg: int) -> tuple[int, ...]:
    src = _int_list(raw, "cfg_grid", 1, 2, _MAX_LIST)
    vals = list(DEFAULT_CFG if src is None else src)
    if serving_cfg in (1, 2):
        vals.append(serving_cfg)
    return tuple(sorted(set(vals)))


def _batch_grid(raw, alias, serving_batch: int) -> tuple[int, ...]:
    src_raw = _alias_raw(raw, alias, "batches", "batch_sizes")
    src = _int_list(src_raw, "batches", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_BATCHES if src is None else src)
    if 1 <= serving_batch <= SERVING_MAX:
        vals.append(serving_batch)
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


def _resolutions(raw, serving_w: int, serving_h: int, image: bool) -> tuple[tuple[int, int], ...]:
    if raw is None:
        if image:
            out = [(512, 512), (768, 768), (1024, 1024)]
        else:
            out = [(832, 480), (1280, 720)]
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


def _is_image(model) -> bool:
    w = model.workload
    return w is not None and int(w.frames) == 1 and not int(w.fps)


def _layout_tp(sc: Scenario, tp: int) -> Layout:
    lay = sc.layout
    return Layout(pp=int(lay.pp), tp=int(tp), dp=int(lay.dp), ep=1, etp=1,
                  sp=int(lay.sp), cp=1)


def _gen_sc(sc: Scenario, model_id: str, steps: int, cfg: int, batch: int, tp: int,
            frames: int, height: int, width: int) -> Scenario:
    base = sc if model_id == sc.model else replace(sc, model=model_id)
    wl = replace(base.workload, steps=int(steps), cfg=int(cfg), frames=int(frames),
                 height=int(height), width=int(width))
    sv = replace(base.serving, batch=int(batch))
    return replace(base, workload=wl, serving=sv, layout=_layout_tp(base, tp))


class _Eval:
    """evaluate() cache keyed by model and gen serving / workload knobs."""

    def __init__(self, base: Scenario):
        self.base = base
        self.cache: dict = {}
        self.n = 0

    def run(self, model_id: str, steps: int, cfg: int, batch: int, tp: int,
            frames: int, height: int, width: int):
        key = (model_id, int(steps), int(cfg), int(batch), int(tp),
               int(frames), int(height), int(width))
        hit = self.cache.get(key)
        if hit is None:
            sc = _gen_sc(self.base, model_id, steps, cfg, batch, tp, frames, height, width)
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


def _bound_kind(bound: str | None) -> str | None:
    if bound is None:
        return None
    if bound == "LINK":
        return "comm"
    if bound in _MEMORY_BOUNDS:
        return "memory"
    if bound in _COMPUTE_BOUNDS:
        return "compute"
    return bound.lower()


def _split(r) -> dict:
    st = r.stages[r.heaviest_stage]
    t = st.time
    g = r.domain_summary()
    info = g.get("workload") or {}
    compute_s = float(t.t_compute)
    memory_s = max(float(t.t_dram), float(t.t_slc))
    comm_s = float(t.t_link)
    tick = float(t.total)
    ai = None
    if t.dram_bytes > 0.0:
        ai = float(t.flops) / float(t.dram_bytes)
    image = bool(info.get("image"))
    frames = int(info.get("frames") or 0)
    return {
        "total_s": float(r.latency),
        "denoise_s": float(g.get("denoise_s") or r.latency),
        "per_step_ms": float(g.get("step_ms") or 0.0),
        "forward_ms": float(g.get("forward_ms") or 0.0),
        "tick_s": tick,
        "compute_s": compute_s,
        "memory_s": memory_s,
        "comm_s": comm_s,
        "t_array_s": float(t.t_array),
        "t_vector_s": float(t.t_vector),
        "t_dram_s": float(t.t_dram),
        "t_link_s": float(t.t_link),
        "compute_share_pct": _share(compute_s, tick),
        "memory_share_pct": _share(memory_s, tick),
        "comm_share_pct": _share(comm_s, tick),
        "arithmetic_intensity": ai,
        "array_util": float(t.array_util),
        "flops": float(t.flops),
        "dram_bytes": float(t.dram_bytes),
        "image": image,
        "mode": "image" if image else "video",
        "frames": frames,
        "height": int(info.get("height") or 0),
        "width": int(info.get("width") or 0),
        "fps": info.get("fps"),
        "video_s": info.get("video_s"),
        "latent": info.get("latent"),
        "latent_tokens": int(info.get("video_tokens") or 0),
        "seq_tokens": int(info.get("seq_tokens") or 0),
        "text_tokens": int(info.get("text_tokens") or 0),
        "steps": int(info.get("steps") or 0),
        "cfg": int(info.get("cfg") or 0),
        "throughput": float(r.throughput),
        "per_card": float(r.per_card),
        "images_per_s": float(r.throughput) if image else None,
        "frames_per_s": float(r.throughput),
        "realtime_x": g.get("realtime_x"),
        "s_per_frame": g.get("s_per_frame"),
        "tflop_per_request": g.get("tflop_per_request"),
        "pipeline": g.get("pipeline"),
        "unit": g.get("unit"),
    }


def _point(ev: _Eval, model_id: str, steps: int, cfg: int, batch: int, tp: int,
           frames: int, height: int, width: int, target_latency_s: float | None,
           base_total_s: float | None = None) -> dict:
    r, err = ev.run(model_id, steps, cfg, batch, tp, frames, height, width)
    feasible = r is not None and err is None and bool(r.fits)
    split = None if r is None else _split(r)
    hbm_need = hbm_cap = hbm_util = None
    fits_hbm = False
    bound = None
    if r is not None:
        tight = _tight(r).mem
        hbm_need = _gib(tight.dram_need)
        hbm_cap = _gib(tight.dram_cap)
        hbm_util = _share(tight.dram_need, tight.dram_cap)
        fits_hbm = bool(r.fits)
        bound = r.bound
    total_s = None if split is None else split["total_s"]
    sla_ok = bool(feasible)
    if target_latency_s is not None and (total_s is None or total_s > target_latency_s):
        sla_ok = False
    speedup = None
    if base_total_s is not None and total_s is not None and total_s > 0.0:
        speedup = float(base_total_s) / float(total_s)
    scaling_eff = None
    if speedup is not None and tp > 0:
        scaling_eff = 100.0 * float(speedup) / float(tp)
    return {
        "steps": int(steps) if split is None else split["steps"],
        "cfg": int(cfg) if split is None else split["cfg"],
        "batch": int(batch), "tp": int(tp),
        "frames": int(frames) if split is None else split["frames"],
        "height": int(height) if split is None else split["height"],
        "width": int(width) if split is None else split["width"],
        "feasible": feasible, "fits_hbm": fits_hbm,
        "oom": r is not None and not r.fits,
        "error": err,
        "total_s": None if split is None else _finite(split["total_s"]),
        "total_ms": None if split is None else _finite(split["total_s"] * 1e3),
        "denoise_s": None if split is None else _finite(split["denoise_s"]),
        "per_step_ms": None if split is None else _finite(split["per_step_ms"]),
        "forward_ms": None if split is None else _finite(split["forward_ms"]),
        "compute_ms": None if split is None else _finite(split["compute_s"] * 1e3),
        "memory_ms": None if split is None else _finite(split["memory_s"] * 1e3),
        "comm_ms": None if split is None else _finite(split["comm_s"] * 1e3),
        "compute_share_pct": None if split is None else _finite(split["compute_share_pct"]),
        "memory_share_pct": None if split is None else _finite(split["memory_share_pct"]),
        "comm_share_pct": None if split is None else _finite(split["comm_share_pct"]),
        "arithmetic_intensity": None if split is None else _finite(split["arithmetic_intensity"]),
        "array_util": None if split is None else _finite(split["array_util"]),
        "hbm_need_gib": _finite(hbm_need), "hbm_cap_gib": _finite(hbm_cap),
        "hbm_util_pct": _finite(hbm_util),
        "throughput": None if split is None else _finite(split["throughput"]),
        "images_per_s": None if split is None else _finite(split["images_per_s"]),
        "frames_per_s": None if split is None else _finite(split["frames_per_s"]),
        "realtime_x": None if split is None else _finite(split["realtime_x"]),
        "latent_tokens": None if split is None else split["latent_tokens"],
        "seq_tokens": None if split is None else split["seq_tokens"],
        "text_tokens": None if split is None else split["text_tokens"],
        "latent": None if split is None else split["latent"],
        "image": None if split is None else split["image"],
        "mode": None if split is None else split["mode"],
        "bound": bound, "bound_kind": _bound_kind(bound),
        "speedup_vs_baseline": _finite(speedup),
        "scaling_efficiency_pct": _finite(scaling_eff),
        "sla_ok": sla_ok,
        "warnings": [] if r is None else list(r.warnings),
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


def _max_sla_steps(ev: _Eval, model_id: str, cfg: int, batch: int, tp: int,
                   frames: int, height: int, width: int,
                   target_latency_s: float | None) -> int | None:
    if target_latency_s is None:
        return None

    def pred(n: int) -> bool:
        r, err = ev.run(model_id, n, cfg, batch, tp, frames, height, width)
        return (r is not None and err is None and bool(r.fits)
                and float(r.latency) <= target_latency_s)

    return _largest(pred, 1, _STEPS_MAX)


def _best_tp(rows: list[dict]) -> dict | None:
    ok = [r for r in rows if r["total_s"] is not None]
    if not ok:
        return None
    fit = [r for r in ok if r["fits_hbm"]]
    pool = fit or ok
    return min(pool, key=lambda r: (r["total_s"], r["tp"]))


def _first_wall(base: dict) -> str:
    if not base.get("fits_hbm"):
        return "hbm_capacity"
    if base.get("bound") == "LINK":
        return "tp_allreduce"
    if base.get("bound") in _MEMORY_BOUNDS:
        return "hbm_bandwidth"
    if (base.get("hbm_util_pct") or 0.0) >= 90.0:
        return "hbm_capacity"
    return "compute"


def _summary(base: dict, steps_sweep: list[dict], tp_sweep: list[dict],
             model_id: str, chip: str, max_sla_steps: int | None,
             best_tp: dict | None) -> dict:
    wall = _first_wall(base)
    last = None if not steps_sweep else steps_sweep[-1]
    headline = (
        f"{model_id} on {chip} {base['mode']} {base['width']}x{base['height']} "
        f"steps {base['steps']} CFG {base['cfg']} TP {base['tp']}: "
        f"latency {_fmt(base['total_s'])} s, first wall {wall}."
    )
    bits = [
        f"当前 {model_id} / {chip}，{('图像' if base['image'] else '视频')} "
        f"{base['width']}x{base['height']}，{base['frames']} 帧，"
        f"steps {base['steps']}，CFG {base['cfg']}，batch {base['batch']}，TP {base['tp']}："
        f"总延迟 {_fmt(base['total_s'])} s，每步 {_fmt(base['per_step_ms'])} ms，"
        f"计算份额 {_fmt(base['compute_share_pct'])}%，"
        f"访存份额 {_fmt(base['memory_share_pct'])}%，"
        f"通信份额 {_fmt(base['comm_share_pct'])}%，"
        f"算术强度 {_fmt(base['arithmetic_intensity'])}，"
        f"阵列利用率 {_fmt(base['array_util'])}，"
        f"HBM {_fmt(base['hbm_need_gib'])} / {_fmt(base['hbm_cap_gib'])} GiB，"
        f"fits_hbm {base['fits_hbm']}。",
        f"潜空间 token {base['latent_tokens']}，序列 token {base['seq_tokens']}，"
        f"文本 token {base['text_tokens']}，"
        f"吞吐 {_fmt(base['images_per_s'] if base['image'] else base['frames_per_s'])} "
        f"{'images/s' if base['image'] else 'frames/s'}。",
    ]
    if max_sla_steps is None:
        bits.append("未给出生成延迟 SLA，因此没有步数上限。")
    else:
        bits.append(f"给定延迟 SLA 下最多去噪步数约 {max_sla_steps}。")
    if best_tp is None:
        bits.append("TP 扫描没有得到可用点。")
    else:
        bits.append(f"扫描范围内最佳 TP 为 {best_tp['tp']}，"
                    f"延迟 {_fmt(best_tp['total_s'])} s，"
                    f"相对基线加速 {_fmt(best_tp['speedup_vs_baseline'])}。")
    if wall == "compute":
        bits.append("当前首先碰到 DiT 计算墙：优先步数蒸馏 / DMD / TeaCache，"
                    "CFG folding，以及 FP8 / INT8 DiT 量化。")
    elif wall == "hbm_bandwidth":
        bits.append("当前首先碰到 HBM 带宽墙：降低激活与权重流量，"
                    "或改用 USP / Ring-Attention 分担序列。")
    elif wall == "tp_allreduce":
        bits.append("当前首先碰到 TP all-reduce 墙：对比 USP / Ring-Attention 与 TP，"
                    "或提高互连带宽。")
    else:
        bits.append("当前首先碰到 HBM 容量墙：提高 TP / FSDP 切分权重，或换更大 HBM。")
    if last is not None:
        bits.append(
            f"最长步数扫描点 steps {last['steps']}：总延迟 {_fmt(last['total_s'])} s，"
            f"相对基线加速 {_fmt(last['speedup_vs_baseline'])}，"
            f"fits_hbm {last['fits_hbm']}。")
    rec = "".join(bits)
    recs = [
        {"kind": "wall", "wall": wall, "text": bits[-2] if last is None else bits[-2]},
        {"kind": "max_sla_steps", "steps": max_sla_steps, "text": bits[2]},
        {"kind": "best_tp", "tp": None if best_tp is None else best_tp["tp"],
         "text": bits[3]},
        {"kind": "steps", "steps": base["steps"], "text": bits[0]},
    ]
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "first_wall": wall,
        "max_sla_steps": max_sla_steps,
        "best_tp": None if best_tp is None else best_tp["tp"],
        "baseline_total_s": base["total_s"],
        "baseline_per_step_ms": base["per_step_ms"],
        "recommendations": recs,
    }


def _compare_row(ev: _Eval, model_id: str, steps: int, cfg: int, batch: int, tp: int,
                 target_latency_s: float | None, force_geom: bool,
                 frames: int, height: int, width: int) -> dict:
    model = _load_model(model_id)
    _require_model(model)
    nw = model.workload
    use_frames = frames if force_geom else int(nw.frames)
    use_h = height if force_geom else int(nw.height)
    use_w = width if force_geom else int(nw.width)
    row = _point(ev, model_id, steps, cfg, batch, tp, use_frames, use_h, use_w,
                 target_latency_s)
    return {
        "model_id": model_id, "image": row["image"], "mode": row["mode"],
        "steps": row["steps"], "cfg": row["cfg"],
        "frames": row["frames"], "height": row["height"], "width": row["width"],
        "total_s": row["total_s"], "per_step_ms": row["per_step_ms"],
        "throughput": row["throughput"], "images_per_s": row["images_per_s"],
        "frames_per_s": row["frames_per_s"], "realtime_x": row["realtime_x"],
        "latent_tokens": row["latent_tokens"], "seq_tokens": row["seq_tokens"],
        "fits_hbm": row["fits_hbm"], "bound": row["bound"],
        "point": row,
    }


def compute_gen_insight(sc: Scenario, *, steps_grid=None, num_steps_grid=None,
                        tp_grid=None, cfg_grid=None, batches=None, batch_sizes=None,
                        resolutions=None, steps=None, num_steps=None, cfg=None,
                        batch_size=None, tp=None, frames=None, height=None, width=None,
                        target_latency_s=None, clip_slo_s=None,
                        compare_models=None, compare=None) -> dict:
    """Denoising-step, TP / CFG / batch / resolution sweeps from evaluate().

    Every reported latency, step time, throughput, HBM byte count, fits flag
    and bound is evaluate() of the same scenario after replacing workload.steps,
    workload.cfg, serving.batch, layout.tp or the output size. Non-gen, unknown
    and non-positive parameters raise ValueError.
    """
    sc = _require_scenario(sc)
    model = _load_model(sc.model)
    _require_model(model)
    if sc.chip.name not in CHIPS:
        raise ValueError(f"unknown chip {sc.chip.name!r}")
    steps_ov = _alias_int(steps, num_steps, "steps", "num_steps", 1, _STEPS_MAX)
    cfg_ov = None if cfg is None else _cfg_int(cfg, "cfg")
    batch = None if batch_size is None else _pos_int(batch_size, "batch_size", 1, SERVING_MAX)
    tp_ov = None if tp is None else _pos_int(tp, "tp", 1, _TP_MAX)
    frames_ov = None if frames is None else _pos_int(frames, "frames", 1, _FRAME_MAX)
    height_ov = None if height is None else _pos_int(height, "height", 1, _SIDE_MAX)
    width_ov = None if width is None else _pos_int(width, "width", 1, _SIDE_MAX)
    sla_raw = _alias_raw(target_latency_s, clip_slo_s, "target_latency_s", "clip_slo_s")
    sla = _opt_s(sla_raw, "target_latency_s")
    compare_ids = _compare_ids(compare_models, compare)
    sv = sc.serving
    wl = sc.workload
    if batch is not None:
        sv = replace(sv, batch=batch)
    if steps_ov is not None:
        wl = replace(wl, steps=steps_ov)
    if cfg_ov is not None:
        wl = replace(wl, cfg=cfg_ov)
    if frames_ov is not None:
        wl = replace(wl, frames=frames_ov)
    if height_ov is not None:
        wl = replace(wl, height=height_ov)
    if width_ov is not None:
        wl = replace(wl, width=width_ov)
    lay = sc.layout if tp_ov is None else _layout_tp(sc, tp_ov)
    sc = replace(sc, serving=sv, workload=wl, layout=lay)
    _pos_int(int(sc.serving.batch), "batch", 1, SERVING_MAX)
    nw = model.workload
    native_steps = int(nw.steps) if nw is not None else 50
    native_cfg = int(nw.cfg) if nw is not None else 2
    native_frames = int(nw.frames) if nw is not None else 1
    native_h = int(nw.height) if nw is not None else 0
    native_w = int(nw.width) if nw is not None else 0
    s0 = int(sc.workload.steps) or native_steps
    c0 = int(sc.workload.cfg) or native_cfg
    f0 = int(sc.workload.frames) or native_frames
    h0 = int(sc.workload.height) or native_h
    w0 = int(sc.workload.width) or native_w
    b0 = int(sc.serving.batch)
    tp0 = int(sc.layout.tp)
    _pos_int(s0, "steps", 1, _STEPS_MAX)
    _cfg_int(c0, "cfg")
    _pos_int(f0, "frames", 1, _FRAME_MAX)
    _pos_int(h0, "height", 1, _SIDE_MAX)
    _pos_int(w0, "width", 1, _SIDE_MAX)
    _pos_int(tp0, "tp", 1, _TP_MAX)
    image = _is_image(model)
    ev = _Eval(sc)
    base = _point(ev, sc.model, s0, c0, b0, tp0, f0, h0, w0, sla)
    if base["error"]:
        raise ValueError(base["error"] or "baseline evaluate() failed")
    # After resolve, report engine geometry rather than the unresolved request.
    s0 = int(base["steps"])
    c0 = int(base["cfg"])
    f0 = int(base["frames"])
    h0 = int(base["height"])
    w0 = int(base["width"])
    step_grid = _steps_grid(steps_grid, num_steps_grid, s0)
    tp_vals = _tp_grid(tp_grid, tp0)
    cfg_vals = _cfg_grid(cfg_grid, c0)
    batch_vals = _batch_grid(batches, batch_sizes, b0)
    res_grid = _resolutions(resolutions, w0, h0, image)
    base_s = base["total_s"]
    steps_sweep = [_point(ev, sc.model, n, c0, b0, tp0, f0, h0, w0, sla, base_s)
                   for n in step_grid]
    tp_sweep = [_point(ev, sc.model, s0, c0, b0, n, f0, h0, w0, sla, base_s)
                for n in tp_vals]
    cfg_sweep = [_point(ev, sc.model, s0, n, b0, tp0, f0, h0, w0, sla, base_s)
                 for n in cfg_vals]
    batch_sweep = [_point(ev, sc.model, s0, c0, n, tp0, f0, h0, w0, sla, base_s)
                   for n in batch_vals]
    res_frames = 1 if image else f0
    resolution_sweep = [_point(ev, sc.model, s0, c0, b0, tp0, res_frames, hh, ww, sla, base_s)
                        for ww, hh in res_grid]
    max_sla = _max_sla_steps(ev, sc.model, c0, b0, tp0, f0, h0, w0, sla)
    best = _best_tp(tp_sweep)
    summary = _summary(base, steps_sweep, tp_sweep, sc.model, sc.chip.name, max_sla, best)
    force_geom = any(v is not None for v in (frames_ov, height_ov, width_ov))
    comparison = []
    if compare_ids is not None:
        for mid in compare_ids:
            comparison.append(_compare_row(ev, mid, s0, c0, b0, tp0, sla, force_geom,
                                           f0, h0, w0))
    meta = {
        "image": image, "mode": "image" if image else "video",
        "params": int(model.params()), "params_B": float(model.params()) / 1e9,
        "n_layers": int(model.n_layers), "hidden": int(model.hidden),
        "moe": bool(model.is_moe),
        "act_fmt": model.act_fmt, "w_fmt": model.fmt("mlp").fmt,
        "native_steps": native_steps, "native_cfg": native_cfg,
        "native_frames": native_frames, "native_height": native_h, "native_width": native_w,
    }
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "mapping": sc.mapping, "gen": True,
        "image": image, "mode": meta["mode"], "model": meta,
        "batch": b0, "steps": s0, "num_steps": s0, "cfg": c0,
        "frames": f0, "height": h0, "width": w0,
        "tp": tp0, "dtype": model.act_fmt,
        "layout": {"tp": int(sc.layout.tp), "pp": int(sc.layout.pp),
                   "ep": int(sc.layout.ep), "dp": int(sc.layout.dp),
                   "sp": int(sc.layout.sp)},
        "steps_grid": list(step_grid), "tp_grid": list(tp_vals),
        "cfg_grid": list(cfg_vals), "batches": list(batch_vals),
        "resolutions": [{"w": ww, "h": hh} for ww, hh in res_grid],
        "target_latency_s": sla,
        "compare_models": None if compare_ids is None else list(compare_ids),
        "baseline": base, "steps_sweep": steps_sweep, "tp_sweep": tp_sweep,
        "cfg_sweep": cfg_sweep, "batch_sweep": batch_sweep,
        "resolution_sweep": resolution_sweep,
        "scaling_sweep": {"tp": tp_sweep, "cfg": cfg_sweep, "batch": batch_sweep,
                          "resolution": resolution_sweep},
        "max_sla_steps": max_sla,
        "best_tp": None if best is None else best["tp"],
        "model_comparison": comparison,
        "summary": summary, "summary_zh": summary["summary_zh"],
        "recommendations": summary["recommendations"],
        "evals": ev.n,
        "basis": ("evaluate() after workload.steps / workload.cfg / serving.batch / "
                  "layout.tp / frames / height / width replacement; compute, memory "
                  "and communication times from StageTime; latent tokens from "
                  "Result.workload.info; KPIs from Result.domain_summary(); "
                  "no fitted diffusion formula"),
        "chips": sorted(CHIPS),
    }


insight_gen = compute_gen_insight
gen_insight = compute_gen_insight
