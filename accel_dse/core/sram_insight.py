"""0.555: On-chip SRAM capacity, SRAM-port bandwidth and dataflow hierarchy.

Every TTFT, TPOT, token rate, DRAM byte count, SRAM residency, bound and
speedup is an evaluate() of the scenario after replacing chip.sram_mib or
chip.sram_port_Bpc. Nothing is fitted. SRAM capacity is MiB (2**20), the
unit of Chip.sram_mib. DRAM traffic is StageTime.dram_bytes of the
heaviest stage. The SRAM-port feed bound is StageTime.t_feed.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .evaluate import evaluate
from .hardware import System
from .scenario import SERVING_MAX, Scenario

DEFAULT_MODEL = "qwen3-8b"
DEFAULT_SRAM_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
DEFAULT_BW_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_BATCHES = (1, 4, 8, 16, 32)
DEFAULT_SEQ_LENS = (512, 2048, 8192)
_MAX_LIST = 64
_MIB = 2.0 ** 20
_SRAM_MAX_MIB = 1 << 20
_BW_SCALE_MAX = 64.0
_KNEE_REL = 0.01
_HELP_SPEEDUP = 1.01
_MEM_BOUNDS = ("DRAM", "SLC")
_COMPUTE_BOUNDS = ("MAC", "VECTOR")
_SRAM_BW_BOUNDS = ("FEED",)
_LIMITER = {
    "DRAM": "hbm_bandwidth",
    "SLC": "slc",
    "FEED": "sram_bandwidth",
    "MAC": "compute",
    "VECTOR": "compute",
    "LINK": "interconnect",
    "SYNC": "sync",
}


def _require_scenario(sc) -> Scenario:
    if not isinstance(sc, Scenario):
        raise ValueError("scenario must be a Scenario")
    return sc


def _require_model(model) -> None:
    if model.domain not in ("llm", "vlm") or not model.kv_cache:
        raise ValueError(f"sram insight needs an autoregressive LLM (domain {model.domain!r})")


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


def _float_list(raw, name: str, hi: float, nmax: int) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a sequence of numbers")
    if not raw or len(raw) > nmax:
        raise ValueError(f"{name} must have 1 to {nmax} entries")
    return [_pos_float(v, f"{name} entry", hi) for v in raw]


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


def _speedup(now, base) -> float | None:
    if now is None or base is None or float(base) <= 0.0:
        return None
    return float(now) / float(base)


def _ratio(now, base) -> float | None:
    if now is None or base is None or float(now) <= 0.0:
        return None
    return float(base) / float(now)


def _pct_drop(now, base) -> float | None:
    if now is None or base is None or float(base) <= 0.0:
        return None
    return (float(base) - float(now)) / float(base) * 100.0


def _regime(bound: str | None) -> str | None:
    if bound is None:
        return None
    if bound in _MEM_BOUNDS:
        return "memory_bound"
    if bound in _COMPUTE_BOUNDS:
        return "compute_bound"
    if bound in _SRAM_BW_BOUNDS:
        return "sram_bandwidth_bound"
    return bound


def _limiter(bound: str | None) -> str | None:
    if bound is None:
        return None
    return _LIMITER.get(bound, bound)


def _tight(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index))


def _working_set_mib(r) -> float | None:
    if r is None or not r.stages:
        return None
    mem = _tight(r).mem
    total = float(mem.staging) + float(mem.stored_w) + float(mem.kv_total) + float(mem.state_total)
    if total <= 0.0:
        return None
    return total / _MIB


def _with_chip(sc: Scenario, sram_mib: float, port_scale: float) -> Scenario:
    chip = sc.chip
    bpc = chip.port_Bpc * float(port_scale)
    chip = replace(chip, sram_mib=float(sram_mib), sram_port_Bpc=bpc,
                   sram_port_Bpc_per_engine=None)
    return replace(sc, chip=chip)


def _phase_sc(sc: Scenario, phase: str, batch: int, ctx: int, prompt: int, out_len: int) -> Scenario:
    ctx_use = ctx if ctx >= prompt else prompt
    return replace(sc, serving=replace(sc.serving, phase=phase, batch=batch, ctx=ctx_use,
                                       prompt=prompt, out_len=out_len))


class _Eval:
    """evaluate() cache keyed by SRAM, port scale, phase and serving shape."""

    def __init__(self, base: Scenario):
        self.base = base
        self.cache: dict = {}
        self.n = 0

    def run(self, sram_mib: float, port_scale: float, phase: str,
            batch: int, ctx: int, prompt: int, out_len: int):
        key = (float(sram_mib), float(port_scale), phase, int(batch), int(ctx),
               int(prompt), int(out_len))
        hit = self.cache.get(key)
        if hit is None:
            sc = _phase_sc(_with_chip(self.base, key[0], key[1]), phase, batch, ctx, prompt, out_len)
            try:
                r = evaluate(sc)
                hit = (None, "evaluate returned no stages") if not r.stages else (r, None)
            except ValueError as exc:
                hit = (None, str(exc))
            self.cache[key] = hit
            self.n += 1
        return hit


def _stage_view(r) -> dict:
    empty = {
        "hbm_bytes": None, "sram_port_bytes": None, "residency": None,
        "spill_frac": None, "pinned_hot_mib": None, "pinned_expert_mib": None,
        "kv_sram_mib": None, "staging_mib": None, "stored_w_mib": None,
        "kv_total_mib": None, "arithmetic_intensity": None,
        "t_compute_ms": None, "t_dram_ms": None, "t_feed_ms": None,
        "t_mac_ms": None, "t_vector_ms": None, "t_array_ms": None,
        "t_link_ms": None, "step_ms": None, "array_util": None,
        "dram_weights_bytes": None, "dram_kv_bytes": None, "dram_act_bytes": None,
    }
    if r is None or not r.stages:
        return empty
    st = r.stages[r.heaviest_stage]
    t = st.time
    mem = st.mem
    dram = st.dram if isinstance(st.dram, dict) else {}
    ai = (t.flops / t.dram_bytes) if t.dram_bytes > 0 else None
    res = float(mem.residency)
    kv_b = float(dram.get("kv_read", 0.0)) + float(dram.get("kv_write", 0.0)) + float(dram.get("state", 0.0))
    return {
        "hbm_bytes": float(t.dram_bytes),
        "sram_port_bytes": float(st.sram_bytes),
        "residency": res,
        "spill_frac": max(0.0, 1.0 - res),
        "pinned_hot_mib": float(mem.pinned_hot) / _MIB,
        "pinned_expert_mib": float(mem.pinned_expert) / _MIB,
        "kv_sram_mib": float(mem.kv_sram) / _MIB,
        "staging_mib": float(mem.staging) / _MIB,
        "stored_w_mib": float(mem.stored_w) / _MIB,
        "kv_total_mib": float(mem.kv_total) / _MIB,
        "arithmetic_intensity": ai,
        "t_compute_ms": t.t_compute * 1e3,
        "t_dram_ms": t.t_dram * 1e3,
        "t_feed_ms": t.t_feed * 1e3,
        "t_mac_ms": t.t_mac * 1e3,
        "t_vector_ms": t.t_vector * 1e3,
        "t_array_ms": t.t_array * 1e3,
        "t_link_ms": t.t_link * 1e3,
        "step_ms": float(r.step) * 1e3,
        "array_util": t.array_util,
        "dram_weights_bytes": None if "weights" not in dram else float(dram["weights"]),
        "dram_kv_bytes": kv_b,
        "dram_act_bytes": None if "act" not in dram else float(dram["act"]),
    }


def _point(ev: _Eval, sram_mib: float, port_scale: float, batch: int, ctx: int,
           prompt: int, out_len: int) -> dict:
    rd, err_d = ev.run(sram_mib, port_scale, "decode", batch, ctx, prompt, out_len)
    rp, err_p = ev.run(sram_mib, port_scale, "prefill", batch, ctx, prompt, out_len)
    dec = _stage_view(rd)
    pre = _stage_view(rp)
    feasible = (rd is not None and rp is not None and rd.fits and rp.fits
                and err_d is None and err_p is None)
    chip = _with_chip(ev.base, sram_mib, port_scale).chip
    sysm = System(chip, ev.base.mem_id, ev.base.mem_eff)
    bound_d = None if rd is None else rd.bound
    bound_p = None if rp is None else rp.bound
    return {
        "sram_mib": float(sram_mib),
        "sram_mb": float(sram_mib),
        "port_scale": float(port_scale),
        "sram_port_Bpc": float(chip.port_Bpc),
        "sram_port_GBps": float(chip.port_GBps),
        "hbm_GBps": float(sysm.dram_GBps),
        "sram_to_hbm_bw_ratio": (float(chip.port_GBps) / float(sysm.dram_GBps)
                                 if sysm.dram_GBps > 0 else None),
        "batch": int(batch), "ctx": int(ctx), "prompt": int(prompt), "out_len": int(out_len),
        "feasible": feasible,
        "oom": (rd is not None and not rd.fits) or (rp is not None and not rp.fits),
        "error": err_d is not None or err_p is not None,
        "tpot_ms": None if rd is None else float(rd.tpot) * 1e3,
        "ttft_ms": None if rp is None else float(rp.ttft) * 1e3,
        "decode_tok_s": None if rd is None else float(rd.throughput),
        "prefill_tok_s": None if rp is None else float(rp.throughput),
        "tok_s_per_chip": None if rd is None else float(rd.per_card),
        "decode_bound": bound_d, "prefill_bound": bound_p,
        "decode_regime": _regime(bound_d), "prefill_regime": _regime(bound_p),
        "decode_limiter": _limiter(bound_d), "prefill_limiter": _limiter(bound_p),
        "decode": dec, "prefill": pre,
        "hbm_bytes": dec["hbm_bytes"],
        "prefill_hbm_bytes": pre["hbm_bytes"],
        "residency": dec["residency"],
        "spill_frac": dec["spill_frac"],
        "warnings": ([] if rd is None else list(rd.warnings))
                    + ([] if rp is None else [w for w in rp.warnings if rd is None or w not in rd.warnings]),
    }


def _attach_vs(row: dict, base: dict) -> dict:
    row["speedup"] = _speedup(row["decode_tok_s"], base["decode_tok_s"])
    row["tpot_speedup"] = _ratio(row["tpot_ms"], base["tpot_ms"])
    row["ttft_speedup"] = _ratio(row["ttft_ms"], base["ttft_ms"])
    row["hbm_reduction_pct"] = _pct_drop(row["hbm_bytes"], base["hbm_bytes"])
    row["prefill_hbm_reduction_pct"] = _pct_drop(row["prefill_hbm_bytes"], base["prefill_hbm_bytes"])
    row["beats_baseline"] = bool(
        row["feasible"] and base["feasible"] and row["speedup"] is not None
        and row["speedup"] > 1.0)
    return row


def _marginal(rows: list[dict]) -> None:
    prev = None
    for row in rows:
        row["marginal_tok_s_per_mib"] = None
        row["marginal_hbm_bytes_per_mib"] = None
        row["marginal_tpot_ms_per_mib"] = None
        if prev is not None:
            d_mib = float(row["sram_mib"]) - float(prev["sram_mib"])
            if d_mib > 0.0:
                if row["decode_tok_s"] is not None and prev["decode_tok_s"] is not None:
                    row["marginal_tok_s_per_mib"] = (
                        float(row["decode_tok_s"]) - float(prev["decode_tok_s"])) / d_mib
                if row["hbm_bytes"] is not None and prev["hbm_bytes"] is not None:
                    row["marginal_hbm_bytes_per_mib"] = (
                        float(prev["hbm_bytes"]) - float(row["hbm_bytes"])) / d_mib
                if row["tpot_ms"] is not None and prev["tpot_ms"] is not None:
                    row["marginal_tpot_ms_per_mib"] = (
                        float(prev["tpot_ms"]) - float(row["tpot_ms"])) / d_mib
        prev = row


def _knee(rows: list[dict]) -> dict:
    feas = [r for r in rows if r["feasible"] and r["hbm_bytes"] is not None]
    if not feas:
        return {"knee_sram_mib": None, "saturation_sram_mib": None,
                "saturated": False, "hbm_floor_bytes": None}
    floor = min(float(r["hbm_bytes"]) for r in feas)
    knee = None
    sat = None
    for row in feas:
        hbm = float(row["hbm_bytes"])
        close = hbm <= floor * (1.0 + _KNEE_REL) + 1.0
        if knee is None and close:
            knee = row["sram_mib"]
        res = row["residency"]
        if sat is None and ((res is not None and res >= 1.0 - 1e-9) or close):
            sat = row["sram_mib"]
    last = feas[-1]
    still_falling = float(last["hbm_bytes"]) > floor * (1.0 + _KNEE_REL) + 1.0
    if still_falling:
        knee = None
    saturated = bool(sat is not None and not still_falling)
    return {
        "knee_sram_mib": knee,
        "saturation_sram_mib": sat if saturated else None,
        "saturated": saturated,
        "hbm_floor_bytes": floor,
    }


def _sram_grid(sram_mib_list, sram_mb_list, sram_scales, baseline_mib: float,
               working_set_mib: float | None) -> tuple[float, ...]:
    explicit = _alias_raw(sram_mib_list, sram_mb_list, "sram_mib_list", "sram_mb_list")
    if explicit is not None and sram_scales is not None:
        raise ValueError("sram_mib_list and sram_scales are alternatives -- set one")
    vals: list[float] = []
    if explicit is not None:
        parsed = _float_list(explicit, "sram_mib_list", float(_SRAM_MAX_MIB), _MAX_LIST)
        vals.extend(parsed)
    else:
        scales = _float_list(sram_scales, "sram_scales", 64.0, _MAX_LIST)
        use = DEFAULT_SRAM_SCALES if scales is None else tuple(scales)
        for scale in use:
            mib = baseline_mib * float(scale)
            if not 0.0 < mib <= float(_SRAM_MAX_MIB):
                raise ValueError("sram_scales produce an SRAM capacity outside (0, 1048576] MiB")
            vals.append(mib)
        if scales is None and working_set_mib is not None:
            cover = min(float(_SRAM_MAX_MIB), float(working_set_mib))
            if cover > max(vals):
                vals.append(cover)
                twice = min(float(_SRAM_MAX_MIB), cover * 2.0)
                if twice > cover:
                    vals.append(twice)
    vals.append(float(baseline_mib))
    out = tuple(sorted({round(v, 9) for v in vals}))
    if not out:
        raise ValueError("sram sweep must have at least one capacity")
    return out


def _bw_grid(bw_scales, sram_bw_scales) -> tuple[float, ...]:
    raw = _alias_raw(bw_scales, sram_bw_scales, "bw_scales", "sram_bw_scales")
    parsed = _float_list(raw, "bw_scales", _BW_SCALE_MAX, _MAX_LIST)
    use = DEFAULT_BW_SCALES if parsed is None else tuple(parsed)
    vals = list(use)
    if 1.0 not in vals:
        vals.append(1.0)
    return tuple(sorted(set(vals)))


def _seq_grid(seq_lens, prompt_lens, ctx_points, serving_ctx: int, serving_prompt: int) -> tuple[int, ...]:
    a = _alias_raw(seq_lens, prompt_lens, "seq_lens", "prompt_lens")
    raw = _alias_raw(a, ctx_points, "seq_lens", "ctx_points")
    src = _int_list(raw, "seq_lens", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_SEQ_LENS if src is None else src)
    if 1 <= serving_ctx <= SERVING_MAX:
        vals.append(serving_ctx)
    if 1 <= serving_prompt <= SERVING_MAX:
        vals.append(serving_prompt)
    return tuple(sorted(set(vals)))


def _batch_grid(batches, batch_sizes, serving_batch: int) -> tuple[int, ...]:
    raw = _alias_raw(batches, batch_sizes, "batches", "batch_sizes")
    src = _int_list(raw, "batches", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_BATCHES if src is None else src)
    if 1 <= serving_batch <= SERVING_MAX:
        vals.append(serving_batch)
    return tuple(sorted(set(vals)))


def _bw_row(pt: dict, base: dict, sram_mib: float) -> dict:
    row = {
        "sram_mib": float(sram_mib),
        "port_scale": pt["port_scale"],
        "sram_port_Bpc": pt["sram_port_Bpc"],
        "sram_port_GBps": pt["sram_port_GBps"],
        "hbm_GBps": pt["hbm_GBps"],
        "sram_to_hbm_bw_ratio": pt["sram_to_hbm_bw_ratio"],
        "feasible": pt["feasible"],
        "tpot_ms": pt["tpot_ms"], "ttft_ms": pt["ttft_ms"],
        "decode_tok_s": pt["decode_tok_s"], "prefill_tok_s": pt["prefill_tok_s"],
        "hbm_bytes": pt["hbm_bytes"], "prefill_hbm_bytes": pt["prefill_hbm_bytes"],
        "decode_bound": pt["decode_bound"], "prefill_bound": pt["prefill_bound"],
        "decode_limiter": pt["decode_limiter"], "prefill_limiter": pt["prefill_limiter"],
        "decode_regime": pt["decode_regime"], "prefill_regime": pt["prefill_regime"],
        "t_feed_ms": pt["decode"]["t_feed_ms"],
        "t_dram_ms": pt["decode"]["t_dram_ms"],
        "t_mac_ms": pt["decode"]["t_mac_ms"],
        "prefill_t_feed_ms": pt["prefill"]["t_feed_ms"],
        "prefill_t_dram_ms": pt["prefill"]["t_dram_ms"],
        "prefill_t_mac_ms": pt["prefill"]["t_mac_ms"],
        "residency": pt["residency"],
    }
    return _attach_vs(row, base)


def _cross_row(batch: int, seq: int, base_pt: dict, hi_pt: dict) -> dict:
    spd = _speedup(hi_pt["decode_tok_s"], base_pt["decode_tok_s"])
    hbm_pct = _pct_drop(hi_pt["hbm_bytes"], base_pt["hbm_bytes"])
    helps = bool(base_pt["feasible"] and hi_pt["feasible"] and (
        (spd is not None and spd >= _HELP_SPEEDUP)
        or (hbm_pct is not None and hbm_pct >= 1.0)))
    stays_dram = hi_pt["decode_bound"] == "DRAM"
    return {
        "batch": batch, "seq_len": seq, "ctx": seq, "prompt": seq,
        "baseline_sram_mib": base_pt["sram_mib"],
        "scaled_sram_mib": hi_pt["sram_mib"],
        "baseline_tpot_ms": base_pt["tpot_ms"], "scaled_tpot_ms": hi_pt["tpot_ms"],
        "baseline_ttft_ms": base_pt["ttft_ms"], "scaled_ttft_ms": hi_pt["ttft_ms"],
        "baseline_tok_s": base_pt["decode_tok_s"], "scaled_tok_s": hi_pt["decode_tok_s"],
        "baseline_hbm_bytes": base_pt["hbm_bytes"], "scaled_hbm_bytes": hi_pt["hbm_bytes"],
        "baseline_bound": base_pt["decode_bound"], "scaled_bound": hi_pt["decode_bound"],
        "baseline_limiter": base_pt["decode_limiter"], "scaled_limiter": hi_pt["decode_limiter"],
        "baseline_residency": base_pt["residency"], "scaled_residency": hi_pt["residency"],
        "speedup": spd, "hbm_reduction_pct": hbm_pct,
        "sram_helps": helps, "stays_hbm_bound": stays_dram,
        "feasible": bool(base_pt["feasible"] and hi_pt["feasible"]),
    }


def _crossover(curve: list[dict]) -> dict:
    first_seq = None
    first_batch = None
    first_stay = None
    for row in curve:
        if first_seq is None and not row["sram_helps"]:
            first_seq = row["seq_len"]
        if first_batch is None and not row["sram_helps"]:
            first_batch = row["batch"]
        if first_stay is None and row["stays_hbm_bound"]:
            first_stay = {"batch": row["batch"], "seq_len": row["seq_len"]}
    helps_any = any(r["sram_helps"] for r in curve)
    helps_all = bool(curve) and all(r["sram_helps"] for r in curve)
    return {
        "sram_helps_any": helps_any,
        "sram_helps_all": helps_all,
        "first_unhelpful_seq_len": first_seq,
        "first_unhelpful_batch": first_batch,
        "first_hbm_bound_after_scale": first_stay,
    }


def _active_limiter(base: dict, knee: dict, bw_rows: list[dict], hi_sram: float) -> str:
    if base["decode_bound"] == "DRAM":
        hi_base_port = [r for r in bw_rows if r["sram_mib"] == hi_sram and r["port_scale"] == 1.0]
        if hi_base_port and hi_base_port[0]["decode_bound"] == "FEED":
            return "sram_capacity_then_sram_bandwidth"
        if hi_base_port and hi_base_port[0]["decode_bound"] in _COMPUTE_BOUNDS:
            return "sram_capacity_then_compute"
        if knee["saturated"]:
            return "sram_capacity"
        return "hbm_bandwidth"
    if base["decode_bound"] == "FEED":
        return "sram_bandwidth"
    if base["decode_bound"] in _COMPUTE_BOUNDS:
        return "compute"
    return _limiter(base["decode_bound"]) or "unknown"


def _summary(base: dict, sweep: list[dict], knee: dict, bw_rows: list[dict],
             cross: dict, limiter: str, working_set_mib: float | None,
             hi_sram: float) -> dict:
    best = None
    feas = [r for r in sweep if r["feasible"] and r["decode_tok_s"] is not None]
    if feas:
        best = max(feas, key=lambda r: (r["decode_tok_s"], -r["sram_mib"]))
    max_spd = None if best is None else best.get("speedup")
    hbm_pct = None if best is None else best.get("hbm_reduction_pct")
    headline = (
        f"Baseline SRAM {_fmt(base['sram_mib'])} MiB is {base['decode_limiter']}-limited "
        f"({base['decode_bound']}); max SRAM speedup {_fmt(max_spd)}x, "
        f"HBM traffic reduction {_fmt(hbm_pct)}%."
    )
    bits = [
        f"基线片上 SRAM {_fmt(base['sram_mib'])} MiB，decode 瓶颈是 {base['decode_bound']}，"
        f"限制因素是 {base['decode_limiter']}。",
        f"当前工作负载 TTFT {_fmt(base['ttft_ms'])} ms、TPOT {_fmt(base['tpot_ms'])} ms、"
        f"{_fmt(base['decode_tok_s'])} tok/s，decode HBM 流量 {_fmt(base['hbm_bytes'])} B。",
    ]
    if working_set_mib is not None:
        bits.append(f"引擎内存规划给出的权重+KV+staging 工作集约 {_fmt(working_set_mib)} MiB。")
    if best is not None:
        bits.append(
            f"扫描到 {_fmt(best['sram_mib'])} MiB 时 decode 吞吐 {_fmt(best['decode_tok_s'])} tok/s，"
            f"相对基线加速 {_fmt(max_spd)}x，HBM 流量下降 {_fmt(hbm_pct)}%。")
    if knee["knee_sram_mib"] is not None:
        bits.append(f"SRAM 膝点约 {_fmt(knee['knee_sram_mib'])} MiB：再加大容量几乎不再降低 HBM 流量。")
    else:
        bits.append("当前扫描范围内加大 SRAM 仍在降低 HBM 流量，尚未到达饱和膝点。")
    if limiter == "hbm_bandwidth":
        bits.append("目标点仍是 HBM 带宽受限：优先加大能钉住权重/KV 的 SRAM，或提高 HBM 带宽。")
    elif limiter == "sram_capacity_then_compute":
        bits.append("容量跨过工作集后瓶颈转到算力：继续堆 SRAM 收益有限，应看 MAC / 向量。")
    elif limiter == "sram_capacity_then_sram_bandwidth":
        bits.append("容量跨过工作集后瓶颈转到 SRAM 端口：下一步应加宽 SRAM ↔ 数据通路端口。")
    elif limiter == "sram_bandwidth":
        bits.append("当前已是 SRAM 端口（FEED）受限：加容量不如加端口带宽。")
    elif limiter == "compute":
        bits.append("当前已是算力受限：加大 SRAM 容量或端口带宽都很难再换延迟。")
    else:
        bits.append(f"当前活跃限制因素是 {limiter}。")
    if cross["sram_helps_all"]:
        bits.append("扫描的 batch / 序列长度上，放大 SRAM 都还能降低 HBM 流量或提高吞吐。")
    elif cross["sram_helps_any"]:
        bits.append("SRAM 放大只在部分 batch / 序列长度上仍有收益，长上下文或大 batch 更容易重新变成 HBM 受限。")
    else:
        bits.append("在扫描的 batch / 序列长度上，放大 SRAM 几乎换不来吞吐，应先处理当前瓶颈。")
    rec = "".join(bits)
    recs = [
        {"kind": "capacity", "sram_mib": knee["knee_sram_mib"],
         "text": bits[4] if len(bits) > 4 else rec},
        {"kind": "limiter", "limiter": limiter, "text": bits[-2] if len(bits) > 2 else rec},
        {"kind": "workload", "sram_helps_any": cross["sram_helps_any"],
         "text": bits[-1]},
    ]
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "baseline_sram_mib": base["sram_mib"],
        "baseline_bound": base["decode_bound"],
        "baseline_limiter": base["decode_limiter"],
        "baseline_regime": base["decode_regime"],
        "knee_sram_mib": knee["knee_sram_mib"],
        "saturation_sram_mib": knee["saturation_sram_mib"],
        "saturated": knee["saturated"],
        "max_speedup": max_spd,
        "max_hbm_reduction_pct": hbm_pct,
        "best_sram_mib": None if best is None else best["sram_mib"],
        "best_decode_tok_s": None if best is None else best["decode_tok_s"],
        "working_set_mib": working_set_mib,
        "scaled_sram_mib": hi_sram,
        "active_limiter": limiter,
        "sram_helps_any": cross["sram_helps_any"],
        "recommendations": recs,
    }


def compute_sram_insight(sc: Scenario, *, sram_scales=None, sram_mib_list=None,
                         sram_mb_list=None, bw_scales=None, sram_bw_scales=None,
                         batches=None, batch_sizes=None, seq_lens=None,
                         prompt_lens=None, ctx_points=None, batch_size=None,
                         prompt_len=None, seq_len=None, gen_len=None,
                         output_len=None) -> dict:
    """SRAM capacity sweep, SRAM-port bandwidth sweep and batch/seq crossover.

    Every reported TTFT, TPOT, tok/s, HBM byte count, residency and bound is
    evaluate() of the same scenario with chip.sram_mib or chip.sram_port_Bpc
    replaced. Prefill and decode are separate evaluate() calls.
    """
    sc = _require_scenario(sc)
    model = get_model(sc.model)
    _require_model(model)
    batch = _alias_int(batch_size, None, "batch_size", "batch_size", 1, SERVING_MAX)
    prompt = _alias_int(prompt_len, None, "prompt_len", "prompt_len", 1, SERVING_MAX)
    seq = _alias_int(seq_len, None, "seq_len", "seq_len", 1, SERVING_MAX)
    out_len = _alias_int(gen_len, output_len, "gen_len", "output_len", 1, SERVING_MAX)
    sv = sc.serving
    if batch is not None:
        sv = replace(sv, batch=batch)
    if prompt is not None:
        sv = replace(sv, prompt=prompt)
    if seq is not None:
        sv = replace(sv, ctx=seq)
    if out_len is not None:
        sv = replace(sv, out_len=out_len)
    if sv.ctx < sv.prompt:
        sv = replace(sv, ctx=sv.prompt)
    sc = replace(sc.colocated(), serving=sv)
    _pos_int(int(sc.serving.batch), "batch", 1, SERVING_MAX)
    _pos_int(int(sc.serving.prompt), "prompt_len", 1, SERVING_MAX)
    _pos_int(int(sc.serving.out_len), "gen_len", 1, SERVING_MAX)
    _pos_int(int(sc.serving.ctx), "seq_len", 1, SERVING_MAX)
    baseline_mib = float(sc.chip.sram_mib)
    _pos_float(baseline_mib, "chip.sram_mib", float(_SRAM_MAX_MIB))
    ev = _Eval(sc)
    b0, c0, p0, o0 = (int(sc.serving.batch), int(sc.serving.ctx),
                      int(sc.serving.prompt), int(sc.serving.out_len))
    base_pt = _point(ev, baseline_mib, 1.0, b0, c0, p0, o0)
    if base_pt["error"]:
        raise ValueError("baseline evaluate() failed")
    rd, _ = ev.run(baseline_mib, 1.0, "decode", b0, c0, p0, o0)
    working = _working_set_mib(rd)
    grid = _sram_grid(sram_mib_list, sram_mb_list, sram_scales, baseline_mib, working)
    ports = _bw_grid(bw_scales, sram_bw_scales)
    batch_grid = _batch_grid(batches, batch_sizes, b0)
    seq_grid = _seq_grid(seq_lens, prompt_lens, ctx_points, c0, p0)
    sweep = []
    for mib in grid:
        pt = _point(ev, mib, 1.0, b0, c0, p0, o0)
        row = {
            "sram_mib": pt["sram_mib"], "sram_mb": pt["sram_mb"],
            "sram_scale": (pt["sram_mib"] / baseline_mib) if baseline_mib > 0 else None,
            "feasible": pt["feasible"], "oom": pt["oom"],
            "tpot_ms": pt["tpot_ms"], "ttft_ms": pt["ttft_ms"],
            "decode_tok_s": pt["decode_tok_s"], "prefill_tok_s": pt["prefill_tok_s"],
            "tok_s_per_chip": pt["tok_s_per_chip"],
            "hbm_bytes": pt["hbm_bytes"], "prefill_hbm_bytes": pt["prefill_hbm_bytes"],
            "sram_port_bytes": pt["decode"]["sram_port_bytes"],
            "residency": pt["residency"], "spill_frac": pt["spill_frac"],
            "pinned_hot_mib": pt["decode"]["pinned_hot_mib"],
            "pinned_expert_mib": pt["decode"]["pinned_expert_mib"],
            "kv_sram_mib": pt["decode"]["kv_sram_mib"],
            "decode_bound": pt["decode_bound"], "prefill_bound": pt["prefill_bound"],
            "decode_regime": pt["decode_regime"], "prefill_regime": pt["prefill_regime"],
            "decode_limiter": pt["decode_limiter"], "prefill_limiter": pt["prefill_limiter"],
            "arithmetic_intensity": pt["decode"]["arithmetic_intensity"],
            "t_dram_ms": pt["decode"]["t_dram_ms"], "t_feed_ms": pt["decode"]["t_feed_ms"],
            "t_mac_ms": pt["decode"]["t_mac_ms"], "t_vector_ms": pt["decode"]["t_vector_ms"],
            "prefill_t_dram_ms": pt["prefill"]["t_dram_ms"],
            "prefill_t_feed_ms": pt["prefill"]["t_feed_ms"],
            "dram_weights_bytes": pt["decode"]["dram_weights_bytes"],
            "dram_kv_bytes": pt["decode"]["dram_kv_bytes"],
            "dram_act_bytes": pt["decode"]["dram_act_bytes"],
        }
        sweep.append(_attach_vs(row, base_pt))
    _marginal(sweep)
    knee = _knee(sweep)
    hi_sram = max(grid)
    bw_rows = []
    for cap in (baseline_mib, hi_sram):
        cap_base = _point(ev, cap, 1.0, b0, c0, p0, o0)
        for scale in ports:
            pt = _point(ev, cap, scale, b0, c0, p0, o0)
            bw_rows.append(_bw_row(pt, cap_base, cap))
    curve = []
    for batch_i in batch_grid:
        for seq_i in seq_grid:
            ctx_i = seq_i
            prompt_i = seq_i
            lo = _point(ev, baseline_mib, 1.0, batch_i, ctx_i, prompt_i, o0)
            hi = _point(ev, hi_sram, 1.0, batch_i, ctx_i, prompt_i, o0)
            curve.append(_cross_row(batch_i, seq_i, lo, hi))
    cross = _crossover(curve)
    limiter = _active_limiter(base_pt, knee, bw_rows, hi_sram)
    summary = _summary(base_pt, sweep, knee, bw_rows, cross, limiter, working, hi_sram)
    baseline = {
        "sram_mib": base_pt["sram_mib"], "sram_mb": base_pt["sram_mb"],
        "sram_port_Bpc": base_pt["sram_port_Bpc"],
        "sram_port_GBps": base_pt["sram_port_GBps"],
        "hbm_GBps": base_pt["hbm_GBps"],
        "sram_to_hbm_bw_ratio": base_pt["sram_to_hbm_bw_ratio"],
        "mapping": sc.mapping,
        "fits": base_pt["feasible"],
        "tpot_ms": base_pt["tpot_ms"], "ttft_ms": base_pt["ttft_ms"],
        "decode_tok_s": base_pt["decode_tok_s"], "prefill_tok_s": base_pt["prefill_tok_s"],
        "tok_s_per_chip": base_pt["tok_s_per_chip"],
        "hbm_bytes": base_pt["hbm_bytes"], "prefill_hbm_bytes": base_pt["prefill_hbm_bytes"],
        "residency": base_pt["residency"], "spill_frac": base_pt["spill_frac"],
        "decode_bound": base_pt["decode_bound"], "prefill_bound": base_pt["prefill_bound"],
        "decode_regime": base_pt["decode_regime"], "prefill_regime": base_pt["prefill_regime"],
        "decode_limiter": base_pt["decode_limiter"], "prefill_limiter": base_pt["prefill_limiter"],
        "working_set_mib": working,
        "decode": base_pt["decode"], "prefill": base_pt["prefill"],
    }
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "mapping": sc.mapping,
        "batch": b0, "ctx": c0, "seq_len": c0, "prompt": p0, "prompt_len": p0,
        "output_len": o0, "gen_len": o0, "out_len": o0,
        "moe": bool(model.is_moe),
        "requested_phase": sc.serving.phase,
        "layout": {"tp": int(sc.layout.tp), "pp": int(sc.layout.pp),
                   "ep": int(sc.layout.ep), "dp": int(sc.layout.dp)},
        "baseline_sram_mib": baseline_mib,
        "sram_mib_list": list(grid), "sram_scales": None if sram_mib_list or sram_mb_list else
        list(DEFAULT_SRAM_SCALES if sram_scales is None else sram_scales),
        "bw_scales": list(ports),
        "batches": list(batch_grid), "seq_lens": list(seq_grid),
        "working_set_mib": working,
        "baseline": baseline, "sram_sweep": sweep, "bw_sweep": bw_rows,
        "knee": knee, "workload_crossover": {"curve": curve, **cross},
        "summary": summary, "recommendations": summary["recommendations"],
        "evals": ev.n,
        "basis": "evaluate() after chip.sram_mib / chip.sram_port_Bpc replacement; no fitted traffic",
    }


insight_sram = compute_sram_insight
sram_insight = compute_sram_insight

