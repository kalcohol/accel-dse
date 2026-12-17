"""0.527: Vector ALU and SFU sizing for one scenario.

Every latency is an evaluate() of the scenario. Nothing is fitted. The active
step is prefill TTFT or decode TPOT (Result.step). Vector-ALU sweeps pin
dequant to the baseline lane rate so only Vector ALU throughput moves; the
infinite-ALU limit uses the same pin. SFU sweeps change only sfu_per_cycle.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import replace

from .catalog import get_model
from .evaluate import evaluate
from .mapping import vector_seconds
from .memo import model_cache
from .scenario import Scenario

SCALES = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
FAMILIES = ("norm", "mlp_mul", "act", "softmax", "rope", "quant_cast", "other")
HUGE_LANES = 1 << 30
HUGE_SFU = 1e12
SFU_FLOOR = 1e-6
_KNEE_PCTS = (0.05, 0.10)
_ROW = "_vec_rows"
_ACT = ("act", "gelu", "silu", "relu")


def _family(name: str) -> str:
    """Semantic family of one IR op name. Fused qk_norm_rope counts as rope."""
    n = name.lower()
    if "softmax" in n:
        return "softmax"
    if "mlp_mul" in n:
        return "mlp_mul"
    if "rope" in n:
        return "rope"
    leaf = n.rsplit(".", 1)[-1]
    if leaf in _ACT or n.endswith("_act"):
        return "act"
    if "norm" in n or "rms" in n or "_ln" in n or n.startswith("ln"):
        return "norm"
    if "cast" in n or "quant" in n or "dequant" in n:
        return "quant_cast"
    return "other"


def _with_lanes(ch, lanes: int):
    """Vector ALU width, with dequant held at the baseline lane rate."""
    n = max(1, int(lanes))
    fmt = ch.formats
    if not fmt.dequant_elems_per_cycle:
        fmt = replace(fmt, dequant_elems_per_cycle=float(ch.lanes))
    return replace(ch, vector_lanes=n, formats=fmt)


def _with_sfu(ch, rate: float):
    return replace(ch, sfu_per_cycle=float(rate))


def _apply(scn: Scenario, ch) -> Scenario:
    return scn.replace("chip", ch)


def _gops(per_cycle: float, freq_ghz: float) -> float:
    return float(per_cycle) * float(freq_ghz)


def _clear_memos(scn: Scenario) -> None:
    """Drop op-sum memos so the hooked pass rebuilds per-op rows."""
    seen: list = []
    try:
        seen.append(get_model(scn.model))
    except (KeyError, ValueError):
        return
    i = 0
    while i < len(seen):
        m = seen[i]
        i += 1
        mc = model_cache(m)
        mc.pop("layer_sums", None)
        mc.pop("vision", None)
        mc.pop("pipeline", None)
        for alt in (mc.get("what_if") or {}).values():
            if alt not in seen:
                seen.append(alt)
        for alt in (mc.get("loops") or {}).values():
            if alt not in seen:
                seen.append(alt)


@contextmanager
def _collecting(scn: Scenario):
    """Capture per-op vector rows for the outermost evaluate() of ``scn``.

    Result.stages does not keep the op list, and layer sums are memoised, so
    one pass patches the summer, the accumulator and stage construction, then
    restores them. Nested draft evaluates are ignored.
    """
    import accel_dse.core.evaluate as ev

    if getattr(ev._sum_ops, "_vec_hook", False):
        raise RuntimeError("vector insight collector is already active")
    _clear_memos(scn)
    st: dict = {"depth": 1, "trail": [], "snaps": [], "components": []}
    orig = (ev._sum_ops, ev._acc, ev.StageResult, ev._component_bill, ev.evaluate)

    def _sum(ops, sys, org, model, memos=None):
        d = orig[0](ops, sys, org, model, memos)
        om = memos[0] if memos is not None else None
        ch = sys.chip
        freq = ch.freq_ghz * 1e9
        rows = []
        for o in ops:
            if o.kind == "comm":
                continue
            r_ = om.get(o) if om is not None else None
            if r_ is None:
                r_ = ev._op_seconds(o, sys, org, model)
            charged = r_[3]
            lane = vector_seconds(ch, o.vec)
            sfu_t = 0.0
            if ch.sfu_per_cycle and o.sfu:
                sfu_t = o.sfu / (ch.sfu_per_cycle * freq)
            elem = max(lane, sfu_t) if (ch.sfu_per_cycle and o.sfu) else lane
            if charged + 1e-15 < elem:
                elem = charged
                conv = 0.0
            else:
                conv = charged - elem
            rows.append((o.name, float(o.count), float(o.vec), float(o.sfu), elem, conv))
        d[_ROW] = rows
        return d

    def _acc(a, b, n=1):
        orig[1](a, b, n)
        src = b.get(_ROW)
        if src:
            dest = a.setdefault(_ROW, [])
            if n == 1:
                dest.extend(src)
            else:
                nf = float(n)
                dest.extend((name, c * nf, v * nf, s * nf, e * nf, cv * nf)
                            for name, c, v, s, e, cv in src)
        if st["depth"] == 1:
            st["trail"].append((float(a.get("t_vec", 0.0)), list(a.get(_ROW, ()))))

    def _stage(*a, **k):
        obj = orig[2](*a, **k)
        if st["depth"] == 1:
            tv = float(obj.time.t_vector)
            rows: list = []
            tol = 1e-6 * max(1.0, abs(tv)) + 1e-12
            for t, rs in reversed(st["trail"]):
                if abs(t - tv) <= tol:
                    rows = rs
                    break
            if not rows and st["trail"]:
                rows = st["trail"][-1][1]
            st["snaps"].append({"index": obj.index, "layers": obj.layers, "t_vector": tv,
                                "time_id": id(obj.time), "rows": rows})
        return obj

    def _comp(*a, **k):
        n0 = len(st["trail"])
        out = orig[3](*a, **k)
        if st["depth"] == 1 and len(st["trail"]) > n0:
            st["components"].append(st["trail"][-1][1])
        return out

    def _eval(*a, **k):
        st["depth"] += 1
        try:
            return orig[4](*a, **k)
        finally:
            st["depth"] -= 1

    _sum._vec_hook = True  # type: ignore[attr-defined]
    ev._sum_ops, ev._acc, ev.StageResult = _sum, _acc, _stage
    ev._component_bill, ev.evaluate = _comp, _eval
    try:
        yield st
    finally:
        ev._sum_ops, ev._acc, ev.StageResult, ev._component_bill, ev.evaluate = orig


def _evaluate_rows(scn: Scenario):
    with _collecting(scn) as st:
        r = evaluate(scn)
    stage_rows = _match_stages(r, st["snaps"])
    return r, stage_rows, list(st["components"])


def _match_stages(r, snaps: list) -> list:
    used = [False] * len(snaps)
    out = []
    for stage in r.stages:
        hit = None
        tv = float(stage.time.t_vector)
        tol = 1e-6 * max(1.0, abs(tv)) + 1e-12
        for i, s in enumerate(snaps):
            if used[i]:
                continue
            if s["time_id"] == id(stage.time):
                hit = i
                break
        if hit is None:
            for i in range(len(snaps) - 1, -1, -1):
                if used[i]:
                    continue
                s = snaps[i]
                if (s["index"] == stage.index and s["layers"] == stage.layers
                        and abs(s["t_vector"] - tv) <= tol):
                    hit = i
                    break
        if hit is None:
            out.append([])
        else:
            used[hit] = True
            out.append(snaps[hit]["rows"])
    return out


def _repeat(r) -> float:
    serial = 0.0
    if isinstance(r.vision, dict):
        serial += float(r.vision.get("s") or 0.0)
    if isinstance(r.draft, dict):
        serial += float(r.draft.get("s") or 0.0)
    device = r.step
    if isinstance(r.host, dict) and r.host.get("device_s") is not None:
        device = float(r.host["device_s"])
    if not r.tick:
        return 1.0
    rep = (device - serial) / r.tick
    nearest = round(rep)
    if abs(rep - nearest) <= 1e-6:
        return float(nearest)
    return float(rep)


def _scale(rows, k: float):
    if k == 1.0:
        return rows
    return [(n, c * k, v * k, s * k, e * k, cv * k) for n, c, v, s, e, cv in rows]


def _blank():
    return {k: {"count": 0, "vec_ops": 0.0, "sfu_ops": 0.0, "vec_s": 0.0} for k in FAMILIES}


def _add(fam, name, count, vec_ops, sfu_ops, seconds):
    row = fam[name]
    row["count"] += count
    row["vec_ops"] += vec_ops
    row["sfu_ops"] += sfu_ops
    row["vec_s"] += seconds


def _families(rows, freq_ghz: float) -> dict:
    fam = _blank()
    for name, count, vec_ops, sfu_ops, elem, conv in rows:
        key = _family(name)
        if key == "quant_cast":
            _add(fam, key, count, vec_ops, sfu_ops, elem + conv)
        else:
            _add(fam, key, count, vec_ops, sfu_ops, elem)
            if conv > 0.0:
                _add(fam, "quant_cast", 0.0, 0.0, 0.0, conv)
    cyc = freq_ghz * 1e9
    out = {}
    for name in FAMILIES:
        row = fam[name]
        count = row["count"]
        count_out = int(round(count)) if abs(count - round(count)) < 1e-6 else count
        out[name] = {"count": count_out, "vec_ops": row["vec_ops"], "sfu_ops": row["sfu_ops"],
                     "vec_ms": row["vec_s"] * 1e3, "cycles": row["vec_s"] * cyc}
    return out


def _dominant(families: dict) -> str:
    return min(FAMILIES, key=lambda k: (-families[k]["vec_ms"], k))


def _overhead(step: float, limit: float) -> tuple[float, bool]:
    if not step or step <= 0.0:
        return 0.0, False
    frac = (step - limit) / step
    if frac < 1e-9:
        frac = 0.0
    return 100.0 * frac, frac > 1e-6


def _charged(rows) -> float:
    return sum(e + cv for _, _, _, _, e, cv in rows)


def _baseline_rates(ch) -> dict:
    lanes = int(ch.lanes)
    sfu = None if not ch.sfu_per_cycle else float(ch.sfu_per_cycle)
    return {"vector_lanes": lanes, "vector_gops": _gops(lanes, ch.freq_ghz),
            "sfu_per_cycle": sfu, "sfu_gops": None if sfu is None else _gops(sfu, ch.freq_ghz),
            "freq_ghz": float(ch.freq_ghz)}


def _step_s(scn: Scenario, cache: dict, axis: str, rate: float) -> float:
    key = (axis, int(rate) if axis == "vec" else float(rate))
    hit = cache.get(key)
    if hit is None:
        ch = scn.chip
        alt = _with_lanes(ch, key[1]) if axis == "vec" else _with_sfu(ch, key[1])
        hit = evaluate(_apply(scn, alt)).step
        cache[key] = hit
    return hit


def _within(step: float, target: float) -> bool:
    return step <= target * (1.0 + 1e-9) + 1e-12


def _knee_vec(scn, cache, limit_s: float, pct: float):
    target = limit_s * (1.0 + pct)
    if _within(_step_s(scn, cache, "vec", 1), target):
        return None
    if not _within(_step_s(scn, cache, "vec", HUGE_LANES), target):
        return None
    lo, hi = 1, HUGE_LANES
    for scale in SCALES:
        n = max(1, int(round(scn.chip.lanes * scale)))
        if _within(_step_s(scn, cache, "vec", n), target):
            hi = min(hi, n)
        else:
            lo = max(lo, n)
    if _within(_step_s(scn, cache, "vec", lo), target):
        return None
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _within(_step_s(scn, cache, "vec", mid), target):
            hi = mid
        else:
            lo = mid
    return _point(scn, "vec", hi, _step_s(scn, cache, "vec", hi), target, limit_s, pct)


def _knee_sfu(scn, cache, limit_s: float, pct: float):
    target = limit_s * (1.0 + pct)
    if _within(_step_s(scn, cache, "sfu", SFU_FLOOR), target):
        return None
    if not _within(_step_s(scn, cache, "sfu", HUGE_SFU), target):
        return None
    base = scn.chip.sfu_per_cycle or float(scn.chip.lanes)
    lo, hi = SFU_FLOOR, HUGE_SFU
    for scale in SCALES:
        rate = max(SFU_FLOOR, float(base) * scale)
        if _within(_step_s(scn, cache, "sfu", rate), target):
            hi = min(hi, rate)
        else:
            lo = max(lo, rate)
    if _within(_step_s(scn, cache, "sfu", lo), target):
        return None
    for _ in range(48):
        if hi <= lo * (1.0 + 1e-5):
            break
        mid = math.sqrt(lo * hi)
        if _within(_step_s(scn, cache, "sfu", mid), target):
            hi = mid
        else:
            lo = mid
    return _point(scn, "sfu", hi, _step_s(scn, cache, "sfu", hi), target, limit_s, pct)


def _point(scn, axis: str, per_cycle: float, step: float, target: float, limit_s: float, pct: float) -> dict:
    ch = scn.chip
    if axis == "vec":
        basis, base = "vector_lanes", float(ch.lanes)
        per = int(per_cycle)
    else:
        if ch.sfu_per_cycle:
            basis, base = "sfu_per_cycle", float(ch.sfu_per_cycle)
        else:
            basis, base = "lanes", float(ch.lanes)
        per = float(per_cycle)
    ratio = None if not base else float(per) / base
    return {"per_cycle": per, "gops": _gops(per, ch.freq_ghz), "ratio": ratio, "ratio_basis": basis,
            "step_ms": step * 1e3, "target_ms": target * 1e3, "limit_ms": limit_s * 1e3, "pct": pct * 100.0}


def _sweep(scn, cache, axis: str) -> list:
    ch = scn.chip
    base = float(ch.lanes) if axis == "vec" else float(ch.sfu_per_cycle or ch.lanes)
    rows = []
    for scale in SCALES:
        if axis == "vec":
            per = max(1, int(round(base * scale)))
        else:
            per = max(SFU_FLOOR, base * scale)
        step = _step_s(scn, cache, axis, per)
        rows.append({"scale": scale, "per_cycle": per, "gops": _gops(per, ch.freq_ghz),
                     "step_ms": step * 1e3, "limit": False})
    huge = HUGE_LANES if axis == "vec" else HUGE_SFU
    step = _step_s(scn, cache, axis, huge)
    rows.append({"scale": None, "per_cycle": huge, "gops": _gops(huge, ch.freq_ghz),
                 "step_ms": step * 1e3, "limit": True})
    return rows


def vec_sizing(scn: Scenario, r0=None) -> dict:
    """Sweep Vector ALU and SFU throughput, then bisect the +5% / +10% knees.

    A knee is the smallest throughput whose step stays within the band of that
    axis's infinite-throughput limit. None means the floor (1 lane, or a tiny
    SFU rate) is already inside the band, or no finite rate reaches it.
    ``r0`` reuses a baseline evaluate of ``scn``.
    """
    base_step = r0.step if r0 is not None else evaluate(scn).step
    cache: dict = {}
    limit_vec = _step_s(scn, cache, "vec", HUGE_LANES)
    limit_sfu = _step_s(scn, cache, "sfu", HUGE_SFU)
    vec_sweep = _sweep(scn, cache, "vec")
    sfu_sweep = _sweep(scn, cache, "sfu")
    knees = {}
    for pct, tag in ((_KNEE_PCTS[0], "5pct"), (_KNEE_PCTS[1], "10pct")):
        knees["vec_" + tag] = _knee_vec(scn, cache, limit_vec, pct)
        knees["sfu_" + tag] = _knee_sfu(scn, cache, limit_sfu, pct)
    return {"phase": scn.serving.phase, "model": scn.model, "scales": list(SCALES),
            "step_ms": float(base_step) * 1e3, "limit_vec_ms": limit_vec * 1e3,
            "limit_sfu_ms": limit_sfu * 1e3, "vec_sweep": vec_sweep, "sfu_sweep": sfu_sweep,
            "baseline": _baseline_rates(scn.chip), "evals": len(cache) + (0 if r0 is not None else 1),
            **knees}


def _phase(scn: Scenario, phase: str) -> Scenario:
    if scn.serving.phase == phase:
        return scn
    return replace(scn, serving=replace(scn.serving, phase=phase))


def _compact(bd: dict, sz: dict) -> dict:
    def gops(key):
        row = sz.get(key)
        return None if not row else row["gops"]

    def ratio(key):
        row = sz.get(key)
        return None if not row else row["ratio"]

    return {"step_ms": bd["step_ms"], "vec_overhead_pct": bd["vec_overhead_pct"],
            "sfu_overhead_pct": bd["sfu_overhead_pct"], "vec_critical": bd["vec_critical"],
            "sfu_critical": bd["sfu_critical"], "dominant_family": bd["dominant_family"],
            "vec_10pct_gops": gops("vec_10pct"), "sfu_10pct_gops": gops("sfu_10pct"),
            "vec_10pct_ratio": ratio("vec_10pct"), "sfu_10pct_ratio": ratio("sfu_10pct")}


def _floor(phases: dict, key: str):
    best, best_g = None, -1.0
    for phase, row in phases.items():
        if not isinstance(row, dict) or row.get("error"):
            continue
        g = row.get(key)
        if g is None:
            continue
        if g > best_g:
            best, best_g = phase, g
    return best


def _one(scn: Scenario):
    r, stage_rows, comp_rows = _evaluate_rows(scn)
    bd = _breakdown_from(scn, r, stage_rows, comp_rows)
    sz = vec_sizing(scn, r0=r)
    return bd, sz


def _breakdown_from(scn, r, stage_rows, comp_rows) -> dict:
    if not r.stages:
        raise ValueError("evaluate returned no stages")
    heavy_i = max(range(len(r.stages)), key=lambda i: r.stages[i].time.total)
    heavy = r.stages[heavy_i]
    raw = stage_rows[heavy_i] if heavy_i < len(stage_rows) else []
    rep = _repeat(r)
    rows = _scale(raw, rep)
    for extra in comp_rows:
        rows.extend(extra)
    freq = scn.chip.freq_ghz
    families = _families(rows, freq)
    step = float(r.step)
    no_vec = evaluate(_apply(scn, _with_lanes(scn.chip, HUGE_LANES))).step
    no_sfu = evaluate(_apply(scn, _with_sfu(scn.chip, HUGE_SFU))).step
    vec_pct, vec_on = _overhead(step, no_vec)
    sfu_pct, sfu_on = _overhead(step, no_sfu)
    if vec_on and sfu_on:
        critical = "both"
    elif vec_on:
        critical = "vector"
    elif sfu_on:
        critical = "sfu"
    else:
        critical = "neither"
    return {
        "phase": scn.serving.phase, "model": scn.model, "step_ms": step * 1e3,
        "tick_ms": float(r.tick) * 1e3, "bound": r.bound,
        "step_no_vec_ms": float(no_vec) * 1e3, "step_no_sfu_ms": float(no_sfu) * 1e3,
        "vec_overhead_pct": vec_pct, "sfu_overhead_pct": sfu_pct,
        "vec_critical": vec_on, "sfu_critical": sfu_on, "critical_path": critical,
        "dominant_family": _dominant(families), "families": families,
        "heavy_index": heavy_i, "repeat": rep,
        "stage_vec_s": float(heavy.time.t_vector), "rows_vec_s": _charged(raw),
        "baseline": _baseline_rates(scn.chip),
        "limit": "infinite Vector ALU with dequant pinned to the baseline lane rate; infinite SFU rate",
    }


def vec_breakdown(scn: Scenario, r0=None) -> dict:
    """Op-level Vector ALU and SFU breakdown of the active step.

    One hooked evaluate() collects op rows (Result does not keep them). When
    ``r0`` is an evaluate of the same scenario its step is checked against that
    pass; the reported step is the hooked pass. Two more runs, huge Vector ALU
    and huge SFU, are the infinite-throughput limits.
    """
    r, stage_rows, comp_rows = _evaluate_rows(scn)
    if r0 is not None and abs(float(r0.step) - float(r.step)) > 1e-6 * max(1.0, abs(float(r.step))):
        raise ValueError("r0 is not an evaluate() of this scenario")
    return _breakdown_from(scn, r, stage_rows, comp_rows)


def vec_insight(scn: Scenario, phases: bool = True) -> dict:
    """Breakdown plus sizing for the requested phase, and a compact prefill/decode floor.

    The floor phase is the one whose +10% knee needs the larger throughput.
    A phase that cannot be evaluated is reported as an error on that phase
    only; the requested phase still raises.
    """
    if not isinstance(phases, bool):
        raise ValueError("phases must be true or false")
    r, stage_rows, comp_rows = _evaluate_rows(scn)
    bd = _breakdown_from(scn, r, stage_rows, comp_rows)
    sz = vec_sizing(scn, r0=r)
    out = {"model": scn.model, "phase": scn.serving.phase, "breakdown": bd, "sizing": sz}
    if not phases:
        return out
    summary = {scn.serving.phase: _compact(bd, sz)}
    other = "prefill" if scn.serving.phase == "decode" else "decode"
    try:
        ob, osz = _one(_phase(scn, other))
        summary[other] = _compact(ob, osz)
    except (KeyError, ValueError) as exc:
        summary[other] = {"error": str(exc)}
    out["phases"] = summary
    out["vec_floor_phase"] = _floor(summary, "vec_10pct_gops")
    out["sfu_floor_phase"] = _floor(summary, "sfu_10pct_gops")
    return out
