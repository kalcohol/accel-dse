"""0.535: Multi-chip parallelism (TP / PP / EP) and interconnect bandwidth.

Every latency and every byte is an evaluate() of the scenario. Nothing is
fitted. A candidate is a Layout from parallel.enumerate_layouts whose
tp * pp * ep equals the chip count (dense: ep = 1; MoE: dp = ep and
etp = tp, so ep * etp = tp * dp and the layout stays valid_for). Decode
and prefill are separate evaluate() calls. The bandwidth sweep scales
Scenario.link.GBps, the in-node scale-up tier fabric.py charges for
collectives. Die-to-die (Scenario.d2d) is a different tier and is left
unchanged.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .evaluate import evaluate
from .parallel import Layout, enumerate_layouts
from .scenario import Scenario

DEFAULT_N_CHIPS = 8
DEFAULT_MAX_CHIPS = 16
DEFAULT_CHIP_COUNTS = (1, 2, 4, 8, 16)
DEFAULT_BW_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
_MAX_CHIPS = 64
_MAX_POINTS = 16
_GB = 1e9


def _require_scenario(scn) -> Scenario:
    if not isinstance(scn, Scenario):
        raise ValueError("scenario must be a Scenario")
    return scn


def _require_model(model) -> None:
    if model.domain not in ("llm", "vlm") or not model.kv_cache:
        raise ValueError(f"parallel insight needs an autoregressive LLM (domain {model.domain!r})")


def _pos_int(n, name: str, lo: int, hi: int) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or not lo <= n <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return n


def _max_chips(n) -> int:
    return _pos_int(DEFAULT_MAX_CHIPS if n is None else n, "max_chips", 1, _MAX_CHIPS)


def _n_chips(n, scn: Scenario, max_chips: int) -> int:
    """Explicit n_chips, else the scenario's replica size when it is parallel, else 8."""
    if n is None:
        cards = scn.layout.cards
        n = cards if cards > 1 else DEFAULT_N_CHIPS
    n = _pos_int(n, "n_chips", 1, _MAX_CHIPS)
    if n > max_chips:
        raise ValueError(f"n_chips ({n}) must be <= max_chips ({max_chips})")
    return n


def _chip_counts(counts, n_chips: int, max_chips: int) -> tuple[int, ...]:
    if counts is None:
        raw = [c for c in DEFAULT_CHIP_COUNTS if c <= max_chips]
        if n_chips not in raw:
            raw.append(n_chips)
    else:
        if isinstance(counts, (str, bytes)) or not isinstance(counts, (tuple, list)):
            raise ValueError("chip_counts must be a sequence of chip counts")
        if not counts or len(counts) > _MAX_POINTS:
            raise ValueError(f"chip_counts must have 1 to {_MAX_POINTS} entries")
        raw = []
        for c in counts:
            raw.append(_pos_int(c, "chip_counts entry", 1, max_chips))
    return tuple(sorted(set(raw)))


def _bw_scales(scales) -> tuple[float, ...]:
    if scales is None:
        return DEFAULT_BW_SCALES
    if isinstance(scales, (str, bytes)) or not isinstance(scales, (tuple, list)):
        raise ValueError("bw_scales must be a sequence of bandwidth multipliers")
    if not scales or len(scales) > _MAX_POINTS:
        raise ValueError(f"bw_scales must have 1 to {_MAX_POINTS} multipliers")
    out = []
    for s in scales:
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(float(s)) or not 0.0 < float(s) <= 64.0:
            raise ValueError("bw_scales entries must be finite numbers in (0, 64]")
        out.append(float(s))
    return tuple(sorted(set(out)))


def _topology_spec(topology) -> tuple[int, int, int] | None:
    if topology is None:
        return None
    if isinstance(topology, dict):
        if set(topology) != {"tp", "pp", "ep"}:
            raise ValueError("topology must contain tp, pp and ep")
        triple = (topology["tp"], topology["pp"], topology["ep"])
    elif isinstance(topology, (list, tuple)) and len(topology) == 3:
        triple = (topology[0], topology[1], topology[2])
    else:
        raise ValueError("topology must be {tp, pp, ep} or [tp, pp, ep]")
    out = []
    for name, v in zip(("tp", "pp", "ep"), triple):
        out.append(_pos_int(v, f"topology.{name}", 1, _MAX_CHIPS))
    return (out[0], out[1], out[2])


def layouts_for(n_chips: int, n_layers: int, moe: bool) -> list[Layout]:
    """Valid enumerate_layouts rows with tp * pp * ep == n_chips.

    That product is the chip count only for the MoE subset dp = ep, etp = tp
    (ep * etp = tp * dp and cards = pp * tp * dp). Dense rows already have
    ep = dp = etp = 1, so every dense layout of n_chips cards is kept.
    """
    out = []
    for lay in enumerate_layouts(n_chips, n_layers, moe):
        if lay.sp != 1 or lay.cp != 1:
            continue
        if lay.tp * lay.pp * lay.ep != n_chips or lay.cards != n_chips:
            continue
        if not moe and lay.ep != 1:
            continue
        out.append(lay)
    out.sort(key=lambda lay: (lay.pp, lay.tp, lay.ep, lay.dp, lay.etp))
    return out


def _gb(n: float) -> float:
    """Decimal GB (1e9), the unit of Scenario.mem_cap_GB and Link.GBps."""
    return float(n) / _GB


def _link_share(r) -> float:
    """Link time over the critical stage. Result.bound is that stage's bound."""
    t = r.stages[r.heaviest_stage].time
    tot = t.total
    if tot <= 0.0:
        return 0.0
    return t.t_link / tot


def _tight(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem


def _cap_reason(r) -> str | None:
    if r is None or r.fits:
        return None
    for w in r.warnings:
        if w.startswith("容量不足"):
            return w
    return "capacity"


class _Cache:
    def __init__(self, base: Scenario):
        self.base = base
        self.cache: dict = {}
        self.n = 0

    def at(self, lay: Layout, phase: str, scale: float):
        bw = self.base.link.GBps if scale == 1.0 else self.base.link.GBps * scale
        key = (lay.pp, lay.tp, lay.dp, lay.ep, lay.etp, phase, bw)
        hit = self.cache.get(key)
        if hit is None:
            scn = replace(self.base, layout=lay, serving=replace(self.base.serving, phase=phase))
            if scale != 1.0:
                scn = replace(scn, link=replace(self.base.link, GBps=bw))
            try:
                r = evaluate(scn)
                hit = (None, "evaluate returned no stages") if not r.stages else (r, None)
            except ValueError as exc:
                hit = (None, str(exc))
            self.cache[key] = hit
            self.n += 1
        return hit


def _row(lay: Layout, n_chips: int, dec, dec_err, pre, pre_err) -> dict:
    mem_r = dec if dec is not None else pre
    mem = _tight(mem_r) if mem_r is not None else None
    oom = (dec is not None and not dec.fits) or (pre is not None and not pre.fits)
    error = dec_err is not None or pre_err is not None
    feasible = dec is not None and pre is not None and dec.fits and pre.fits and not error
    if dec_err:
        reason = dec_err
    elif pre_err:
        reason = pre_err
    elif oom:
        reason = _cap_reason(dec) or _cap_reason(pre)
    else:
        reason = None
    return {
        "tp": lay.tp, "pp": lay.pp, "ep": lay.ep, "dp": lay.dp, "etp": lay.etp,
        "n_chips": n_chips, "layout": lay.label,
        "feasible": feasible, "oom": oom, "error": error, "reason": reason,
        "ttft_ms": None if pre is None else float(pre.ttft) * 1e3,
        "tpot_ms": None if dec is None else float(dec.tpot) * 1e3,
        "throughput_tok_s": None if dec is None else float(dec.throughput),
        "tok_s_per_chip": None if dec is None else float(dec.per_card),
        "hbm_used_GB": None if mem is None else _gb(mem.dram_need),
        "hbm_headroom_GB": None if mem is None else _gb(mem.dram_cap - mem.dram_need),
        "comm_share": None if dec is None else _link_share(dec),
        "comm_share_prefill": None if pre is None else _link_share(pre),
        "bottleneck": None if dec is None else dec.bound,
        "bottleneck_prefill": None if pre is None else pre.bound,
        "scaling_efficiency": None,
    }


def _eval_layout(cache: _Cache, lay: Layout, n_chips: int, scale: float = 1.0) -> dict:
    dec, dec_err = cache.at(lay, "decode", scale)
    pre, pre_err = cache.at(lay, "prefill", scale)
    return _row(lay, n_chips, dec, dec_err, pre, pre_err)


def _best(rows: list[dict], kind: str) -> dict | None:
    feas = [r for r in rows if r["feasible"]]
    if not feas:
        return None
    if kind == "tpot":
        return min(feas, key=lambda r: (r["tpot_ms"], -r["throughput_tok_s"], r["pp"], r["tp"], r["ep"]))
    if kind == "throughput":
        return max(feas, key=lambda r: (r["throughput_tok_s"], -r["tpot_ms"], -r["pp"], -r["tp"], -r["ep"]))
    return min(feas, key=lambda r: (r["ttft_ms"], r["pp"], r["tp"], r["ep"]))


def _pareto(rows: list[dict]) -> list[dict]:
    """Feasible points not dominated on (lower TPOT, higher tok/s)."""
    feas = [r for r in rows if r["feasible"]]
    out = []
    for r in feas:
        dominated = False
        for o in feas:
            if o is r:
                continue
            le_t = o["tpot_ms"] <= r["tpot_ms"]
            ge_thr = o["throughput_tok_s"] >= r["throughput_tok_s"]
            strict = o["tpot_ms"] < r["tpot_ms"] or o["throughput_tok_s"] > r["throughput_tok_s"]
            if le_t and ge_thr and strict:
                dominated = True
                break
        if not dominated:
            out.append(r)
    out.sort(key=lambda r: (r["tpot_ms"], -r["throughput_tok_s"], r["pp"], r["tp"], r["ep"]))
    return out


def _apply_efficiency(groups: dict[int, list[dict]]) -> tuple[int | None, float | None]:
    feasible_counts = sorted(c for c, rows in groups.items() if any(r["feasible"] for r in rows))
    if not feasible_counts:
        return None, None
    smallest = feasible_counts[0]
    base = _best(groups[smallest], "throughput")
    baseline = None if base is None else base["tok_s_per_chip"]
    if baseline is None or baseline <= 0.0:
        return smallest, None
    for c, rows in groups.items():
        for r in rows:
            if not r["feasible"] or r["tok_s_per_chip"] is None:
                continue
            if c == smallest:
                continue
            r["scaling_efficiency"] = r["tok_s_per_chip"] / baseline
    return smallest, baseline


def _chip_row(c: int, rows: list[dict], smallest: int | None, baseline: float | None) -> dict:
    best_thr = _best(rows, "throughput")
    best_tpot = _best(rows, "tpot")
    feas = [r for r in rows if r["feasible"]]
    oom_only = bool(rows) and not feas and all(r["oom"] and not r["error"] for r in rows)
    if best_thr is None or baseline is None or baseline <= 0.0 or smallest is None:
        eff = None
    elif c == smallest:
        eff = 1.0
    else:
        eff = None if best_thr["tok_s_per_chip"] is None else best_thr["tok_s_per_chip"] / baseline
    return {
        "n_chips": c, "n_topologies": len(rows), "n_feasible": len(feas), "oom_only": oom_only,
        "best_tpot": best_tpot, "best_throughput": best_thr,
        "tok_s_per_chip": None if best_thr is None else best_thr["tok_s_per_chip"],
        "scaling_efficiency": eff,
        "comm_share": None if best_thr is None else best_thr["comm_share"],
        "comm_share_prefill": None if best_thr is None else best_thr["comm_share_prefill"],
        "bottleneck": None if best_thr is None else best_thr["bottleneck"],
    }


def _pick_bw_layout(rows: list[dict], spec: tuple[int, int, int] | None) -> dict:
    if spec is not None:
        tp, pp, ep = spec
        for r in rows:
            if r["tp"] == tp and r["pp"] == pp and r["ep"] == ep:
                return r
        raise ValueError(f"topology TP{tp} PP{pp} EP{ep} is not a valid factorization of {rows[0]['n_chips']} chips")
    best = _best(rows, "throughput")
    if best is not None:
        return best
    scored = [r for r in rows if r["throughput_tok_s"] is not None]
    if scored:
        return max(scored, key=lambda r: (r["throughput_tok_s"], -r["pp"], -r["tp"], -r["ep"]))
    return rows[0]


def _bw_point(cache: _Cache, src: dict, scale: float, ref_thr: float | None) -> dict:
    lay = Layout(src["pp"], src["tp"], src["dp"], src["ep"], src["etp"])
    row = _eval_layout(cache, lay, src["n_chips"], scale)
    thr = row["throughput_tok_s"]
    speed = None if thr is None or ref_thr is None or ref_thr <= 0.0 else thr / ref_thr
    bw = cache.base.link.GBps if scale == 1.0 else cache.base.link.GBps * scale
    return {
        "scale": scale, "link_GBps": bw, "link_field": "link.GBps",
        "tp": row["tp"], "pp": row["pp"], "ep": row["ep"], "dp": row["dp"], "etp": row["etp"],
        "n_chips": row["n_chips"], "layout": row["layout"],
        "feasible": row["feasible"], "oom": row["oom"], "error": row["error"], "reason": row["reason"],
        "ttft_ms": row["ttft_ms"], "tpot_ms": row["tpot_ms"],
        "throughput_tok_s": thr, "tok_s_per_chip": row["tok_s_per_chip"],
        "hbm_used_GB": row["hbm_used_GB"], "hbm_headroom_GB": row["hbm_headroom_GB"],
        "comm_share": row["comm_share"], "comm_share_prefill": row["comm_share_prefill"],
        "bottleneck": row["bottleneck"], "comm_bound": row["bottleneck"] == "LINK",
        "speedup_vs_1x": speed,
    }


def _moves(points: list[dict]) -> bool:
    speeds = [p["speedup_vs_1x"] for p in points if isinstance(p["speedup_vs_1x"], float)]
    if len(speeds) < 2:
        return False
    return max(speeds) > min(speeds) * (1.0 + 1e-4)


def _summary(n_chips: int, best: dict | None, pinned: dict, points: list[dict], min_chips) -> dict:
    # is_comm_bound follows the bandwidth-sweep topology at 1x link.GBps (the best
    # throughput topology, unless the caller pinned one) and whether bw_sweep moves tok/s.
    comm = pinned.get("bottleneck") == "LINK" or _moves(points)
    if best is None:
        headline = f"No feasible TP/PP/EP topology at {n_chips} chips."
        if min_chips is None:
            recommendation = "Every swept chip count is infeasible. Raise HBM capacity before adding chips or link bandwidth."
        else:
            recommendation = f"This chip count does not fit. The smallest chip count that fits is {min_chips}."
    else:
        headline = (f"{n_chips} chips, PP{best['pp']} TP{best['tp']} EP{best['ep']} delivers "
                    f"{best['throughput_tok_s']:.4g} tok/s at {best['tpot_ms']:.4g} ms TPOT ({best['bottleneck']}).")
        if comm:
            recommendation = ("Decode communication is on the critical path at this link. "
                              "A faster scale-up link (link.GBps) reduces TPOT; read bw_sweep before adding chips.")
        else:
            recommendation = (f"Decode is {best['bottleneck']}-bound at the current link. "
                              "Raising inter-chip bandwidth does not move tok/s.")
    return {
        "headline": headline, "recommendation": recommendation,
        "min_chips_no_oom": min_chips, "best_topology_at_n": best, "is_comm_bound": comm,
        "bw_topology": {"tp": pinned["tp"], "pp": pinned["pp"], "ep": pinned["ep"]},
    }


def insight_parallel(scn: Scenario, *, n_chips: int | None = None, max_chips: int | None = None,
                     chip_counts=None, bw_scales=None, topology=None) -> dict:
    """TP/PP/EP topologies, a chip-count sweep, and a scale-up bandwidth sweep.

    ``n_chips`` defaults to the scenario layout's card count when that count
    is greater than 1, otherwise 8. ``chip_counts`` defaults to 1, 2, 4, 8, 16
    capped by ``max_chips``, plus ``n_chips``. ``bw_scales`` multiplies
    ``Scenario.link.GBps``. ``topology`` is an optional ``(tp, pp, ep)`` (or
    a dict with those keys) used for the bandwidth sweep; the default is the
    best feasible throughput at ``n_chips``. Infeasible layouts are recorded
    (``feasible``, ``oom``, ``reason``) instead of failing the sweep. A
    non-autoregressive model raises ValueError.
    """
    scn = _require_scenario(scn)
    model = get_model(scn.model)
    _require_model(model)
    cap = _max_chips(max_chips)
    n = _n_chips(n_chips, scn, cap)
    counts = _chip_counts(chip_counts, n, cap)
    scales = _bw_scales(bw_scales)
    spec = _topology_spec(topology)
    base = scn.colocated()
    cache = _Cache(base)
    if not layouts_for(n, model.n_layers, model.is_moe):
        raise ValueError(f"no TP/PP/EP topology uses {n} chips on {model.n_layers} layers")
    groups: dict[int, list[dict]] = {}
    for c in counts:
        groups[c] = [_eval_layout(cache, lay, c) for lay in layouts_for(c, model.n_layers, model.is_moe)]
    if n not in groups:
        groups[n] = [_eval_layout(cache, lay, n) for lay in layouts_for(n, model.n_layers, model.is_moe)]
    smallest, baseline = _apply_efficiency(groups)
    topologies = groups[n]
    pinned = _pick_bw_layout(topologies, spec)
    ref_lay = Layout(pinned["pp"], pinned["tp"], pinned["dp"], pinned["ep"], pinned["etp"])
    ref, _ref_err = cache.at(ref_lay, "decode", 1.0)
    ref_thr = None if ref is None else float(ref.throughput)
    bw = [_bw_point(cache, pinned, s, ref_thr) for s in scales]
    chip_sweep = [_chip_row(c, groups[c], smallest, baseline) for c in counts]
    best_thr = _best(topologies, "throughput")
    return {
        "model_id": scn.model, "n_chips": n, "max_chips": cap, "moe": bool(model.is_moe),
        "n_layers": int(model.n_layers), "chip": scn.chip.name,
        "link_GBps": float(base.link.GBps), "link_field": "link.GBps",
        "requested_phase": scn.serving.phase, "batch": scn.serving.batch,
        "ctx": scn.serving.ctx, "prompt": scn.serving.prompt,
        "chip_counts": list(counts), "bw_scales": list(scales),
        "summary": _summary(n, best_thr, pinned, bw, smallest),
        "topologies": topologies,
        "best_tpot": _best(topologies, "tpot"),
        "best_throughput": best_thr,
        "best_ttft": _best(topologies, "ttft"),
        "pareto_front": _pareto(topologies),
        "chip_sweep": chip_sweep,
        "bw_sweep": bw,
        "evals": cache.n,
    }
