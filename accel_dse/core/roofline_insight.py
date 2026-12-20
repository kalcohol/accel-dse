"""0.579: Hardware spec sensitivity and operator roofline insight.

Every TTFT, TPOT, token rate, FLOP count, DRAM byte count, arithmetic
intensity, bound and speedup is an evaluate() of the scenario after
replacing one hardware axis: chip.freq_ghz (tensor peak), mem_id pin
rate (HBM bandwidth), link.GBps (scale-up interconnect), chip.vector_lanes
/ sfu_per_cycle (vector / SFU), or chip.sram_mib + sram_port_Bpc (on-chip
SRAM capacity and port). Nothing is fitted. Prefill TTFT is Result.ttft.
Decode TPOT is Result.tpot. Throughput is Result.throughput of that decode
evaluate(). Operator rows rebuild the heaviest stage with stage_ops() and
cost each op with the same _op_seconds() / collective_seconds() the engine
uses. Chip registry instances are never mutated: every what-if is a
dataclasses.replace of the scenario Chip / Link / mem_id.
"""
from __future__ import annotations

import math
from dataclasses import replace

from ..mem_catalog import parse_mem_id
from .catalog import get_model
from .chip_insight import FLEET_CHIPS
from .evaluate import _op_seconds, evaluate, stage_ops
from .hardware import CHIPS, System
from .ir import Phase, _cdiv
from .parallel import Layout
from .scenario import SERVING_MAX, Scenario
from .schedule import collective_seconds

DEFAULT_MODEL = "qwen3-32b"
DEFAULT_MULTIPLIERS = (0.5, 1.0, 1.5, 2.0, 4.0)
AXES = ("compute", "hbm_bw", "interconnect", "vector", "sram")
_AXIS_ALIAS = {
    "compute": "compute", "tensor": "compute", "tflops": "compute",
    "hbm_bw": "hbm_bw", "hbm": "hbm_bw", "dram": "hbm_bw",
    "interconnect": "interconnect", "link": "interconnect", "nvlink": "interconnect",
    "vector": "vector", "sfu": "vector", "vector_sfu": "vector",
    "sram": "sram", "sram_bw": "sram",
}
_CHIP_ALIAS = {
    "h100-sxm": "H100-SXM", "h100": "H100-SXM", "h100_sxm": "H100-SXM",
    "h200-sxm": "H200-SXM", "h200": "H200-SXM",
    "h800-sxm": "H800-SXM", "h800": "H800-SXM",
    "b200": "B200", "b200-sxm": "B200",
    "mi300x": "MI300X", "mi325x": "MI325X", "mi355x": "MI355X",
    "h100-like": "H100-like", "100t": "100T", "1p": "1P",
    "tpu-v6e": "TPU-v6e", "ascend-910c": "Ascend-910C",
    "trainium2": "Trainium2", "rubin": "Rubin",
}
_MAX_LIST = 16
_MULT_MAX = 16.0
_TP_MAX = 64
_LAT_MAX = 1e7
_GIB = 1024.0 * 1024.0 * 1024.0
_SAT_REL = 0.10
_COMPUTE_BOUNDS = ("MAC", "FEED")
_MEMORY_BOUNDS = ("DRAM", "SLC")
_VECTOR_BOUNDS = ("VECTOR",)
_COMM_BOUNDS = ("LINK",)
_OVERHEAD_BOUNDS = ("SYNC",)
_DTYPES = ("bf16", "fp16", "fp8", "int8", "int4", "nvfp4", "mxfp4")
_REGIME = {
    "MAC": "compute", "FEED": "compute", "VECTOR": "vector",
    "DRAM": "memory", "SLC": "memory", "LINK": "comm", "SYNC": "overhead",
}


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
    if model.domain not in ("llm", "vlm") or not model.kv_cache:
        raise ValueError(
            f"roofline insight needs an autoregressive LLM (domain {model.domain!r})")
    params = int(model.params())
    if params <= 0:
        raise ValueError("roofline insight needs a model with positive parameters")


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


def _gib(n: float) -> float:
    return float(n) / _GIB


def _share(part: float, whole: float) -> float | None:
    if whole <= 0.0:
        return None
    return 100.0 * float(part) / float(whole)


def _dtype_name(raw) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw:
        raise ValueError("dtype must be a format name")
    name = raw.lower()
    if name not in _DTYPES:
        raise ValueError(f"dtype must be one of {list(_DTYPES)}")
    return name


def _apply_dtype(sc: Scenario, dtype: str | None) -> Scenario:
    if dtype is None:
        return sc
    model = _load_model(sc.model)
    fo = dict(sc.formats_override)
    for key, _rf in model.formats:
        if key in ("act", "kv", "state") or key.startswith("act_"):
            continue
        fo[key] = dtype
    fo["act"] = dtype
    fo["kv"] = dtype
    for key, _rf in model.formats:
        if key.startswith("act_"):
            fo[key] = dtype
    return replace(sc, formats_override=tuple(sorted(fo.items())))


def _chip_key(raw: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise ValueError("chip must be a chip id")
    if raw in CHIPS or raw in FLEET_CHIPS:
        return raw
    alias = _CHIP_ALIAS.get(raw.lower().replace("_", "-"))
    if alias is not None and (alias in CHIPS or alias in FLEET_CHIPS):
        return alias
    raise ValueError(f"unknown chip {raw!r}")


def _bind_chip(sc: Scenario, chip_id: str | None) -> Scenario:
    if chip_id is None:
        return sc
    key = _chip_key(chip_id)
    if key in FLEET_CHIPS:
        entry = FLEET_CHIPS[key]
        kw = {"chip": entry.chip}
        if entry.mem_id is not None:
            kw["mem_id"] = entry.mem_id
        if entry.link is not None:
            kw["link"] = entry.link
        if entry.mapping is not None:
            kw["mapping"] = entry.mapping
        return replace(sc, **kw)
    chip = CHIPS[key]
    return replace(sc, chip=chip)


def _layout_tp(sc: Scenario, tp: int, moe: bool) -> Layout:
    lay = sc.layout
    if moe:
        return Layout(pp=int(lay.pp), tp=int(tp), dp=int(lay.dp), ep=int(tp),
                      etp=1, sp=1, cp=int(lay.cp))
    return Layout(pp=int(lay.pp), tp=int(tp), dp=1, ep=1, etp=1, sp=1, cp=int(lay.cp))


def _phase_sc(sc: Scenario, phase: str, batch: int, prompt: int, out_len: int) -> Scenario:
    ctx = prompt if sc.serving.ctx < prompt else max(int(sc.serving.ctx), prompt)
    return replace(sc, serving=replace(sc.serving, phase=phase, batch=batch, ctx=ctx,
                                       prompt=prompt, out_len=out_len))


def _mult_grid(raw) -> tuple[float, ...]:
    src = _float_list(raw, "multipliers", _MULT_MAX, _MAX_LIST)
    vals = list(DEFAULT_MULTIPLIERS if src is None else src)
    if 1.0 not in vals:
        vals.append(1.0)
    return tuple(sorted(set(vals)))


def _axis_ids(raw) -> tuple[str, ...]:
    if raw is None:
        return AXES
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
        raise ValueError("axes must be a sequence of axis ids")
    if not raw or len(raw) > _MAX_LIST:
        raise ValueError(f"axes must have 1 to {_MAX_LIST} entries")
    out = []
    seen = set()
    for item in raw:
        if not isinstance(item, str) or not item:
            raise ValueError("axes entries must be axis ids")
        key = _AXIS_ALIAS.get(item.lower())
        if key is None:
            raise ValueError(f"unknown axis {item!r}")
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return tuple(out)


def _scale_mem_id(mem_id: str, multiplier: float) -> str:
    spec = parse_mem_id(mem_id)
    rate = max(1, int(round(float(spec.rate_MTps) * float(multiplier))))
    return replace(spec, rate_MTps=rate).id


def _apply_axis(sc: Scenario, axis: str, multiplier: float) -> Scenario:
    m = float(multiplier)
    if m == 1.0:
        return sc
    chip = sc.chip
    if axis == "compute":
        return replace(sc, chip=replace(chip, freq_ghz=float(chip.freq_ghz) * m))
    if axis == "hbm_bw":
        return replace(sc, mem_id=_scale_mem_id(sc.mem_id, m))
    if axis == "interconnect":
        link = replace(sc.link, GBps=float(sc.link.GBps) * m)
        net = sc.net
        if sc.node_cards:
            net = replace(sc.net, GBps=float(sc.net.GBps) * m)
        return replace(sc, link=link, net=net)
    if axis == "vector":
        lanes = float(chip.lanes) * m
        kw = {"vector_lanes": max(1, int(round(lanes)))}
        if chip.sfu_per_cycle is not None:
            kw["sfu_per_cycle"] = float(chip.sfu_per_cycle) * m
        return replace(sc, chip=replace(chip, **kw))
    if axis == "sram":
        bpc = float(chip.port_Bpc) * m
        return replace(sc, chip=replace(chip, sram_mib=float(chip.sram_mib) * m,
                                        sram_port_Bpc=bpc,
                                        sram_port_Bpc_per_engine=None))
    raise ValueError(f"unknown axis {axis!r}")


def _apply_axes(sc: Scenario, scales: dict[str, float]) -> Scenario:
    out = sc
    for axis in AXES:
        if axis in scales:
            out = _apply_axis(out, axis, scales[axis])
    return out


class _Eval:
    """evaluate() cache keyed by axis scales, phase and serving shape."""

    def __init__(self, base: Scenario):
        self.base = base
        self.cache: dict = {}
        self.n = 0

    def run(self, scales: tuple, phase: str, batch: int, prompt: int, out_len: int):
        key = (scales, phase, int(batch), int(prompt), int(out_len))
        hit = self.cache.get(key)
        if hit is None:
            sc = _apply_axes(self.base, dict(scales))
            sc = _phase_sc(sc, phase, batch, prompt, out_len)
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


def _sys_of(sc: Scenario) -> System:
    return System(sc.chip, sc.mem_id, sc.mem_eff, sc.link, sc.d2d_link, sc.package_eff,
                  sc.net, sc.node_cards, sc.fabric, sc.layout.cards, sc.mem_cap_GB,
                  sc.kv_mem_frac, sc.kv_mem_eff)


def _dtype_peak_tflops(chip, dtype: str) -> float:
    rate = chip.formats.rate(dtype)
    mul = 1.0 if rate is None else float(rate)
    return float(chip.peak_tflops_bf16) * mul


def _bound_regime(bound: str | None) -> str | None:
    if bound is None:
        return None
    return _REGIME.get(bound, bound.lower())


def _bound_kind(bound: str | None, fits: bool) -> str:
    if not fits:
        return "OOM"
    if bound in _COMM_BOUNDS:
        return "comm"
    if bound in _MEMORY_BOUNDS:
        return "HBM-BW"
    if bound in _VECTOR_BOUNDS:
        return "vector"
    if bound in _OVERHEAD_BOUNDS:
        return "overhead"
    if bound in _COMPUTE_BOUNDS:
        return "compute"
    return "compute" if bound is None else bound.lower()


def _op_bytes(op) -> float:
    return (float(op.w_bytes) + float(op.kv_read) + float(op.kv_write)
            + float(op.state_rw) + float(op.act_bytes) + float(op.comm_bytes))


def _op_regime(kind: str, t_arr: float, t_mac: float, t_feed: float, t_vec: float) -> str:
    if kind == "comm":
        return "comm"
    if kind == "vector" or (t_vec > t_arr and t_vec > 0.0):
        return "vector"
    if t_feed > t_mac and t_feed > 0.0:
        return "compute"
    if t_arr > 0.0:
        return "compute"
    return "overhead"


def _phase_shard(r):
    scn = r.scenario
    sv, lay = scn.serving, scn.layout
    mb = max(1, int(r.microbatches or 1))
    if sv.phase == "decode":
        q = 1 + int(sv.spec_k or 0)
        ph = Phase("decode", _cdiv(sv.batch, mb), q, sv.ctx)
    else:
        q_new = max(1, int(sv.prompt) - int(sv.prefix_cached or 0))
        ph = Phase("prefill", _cdiv(sv.batch, mb), q_new, int(sv.prefix_cached or 0))
    return ph, lay.shard


def _operator_rows(r) -> list[dict]:
    if r is None or not r.stages:
        return []
    scn = r.scenario
    sysm = _sys_of(scn)
    if scn.chip.tile_io and not scn.chip.tile_io_Bpc:
        sysm = replace(sysm, chip=replace(scn.chip, tile_io_Bpc=sysm.dram_GBps / scn.chip.freq_ghz))
    heavy = r.stages[r.heaviest_stage]
    first, last = heavy.layers
    n_st = len(r.stages)
    ph, sh = _phase_shard(r)
    try:
        ops = stage_ops(r.model, first, last, heavy.index == 0, heavy.index == n_st - 1,
                        ph, sh, int(scn.serving.spec_k or 0))
    except (ValueError, KeyError, TypeError):
        return []
    grouped: dict[str, dict] = {}
    for op in ops:
        if op.kind == "comm":
            bw, lat = collective_seconds(op.comm_kind, op.comm_bytes, op.comm_group, sysm.link)
            t_arr = t_mac = t_feed = 0.0
            t_vec = 0.0
            latency = float(bw) + float(lat)
            flops = 0.0
        else:
            t_arr, t_mac, t_feed, t_vec, _ce, _idl, _sb, _vw, *_rest = _op_seconds(
                op, sysm, scn.mapping, r.model)
            latency = max(float(t_arr), float(t_vec))
            flops = float(op.flops)
        bytes_ = _op_bytes(op)
        row = grouped.get(op.name)
        if row is None:
            grouped[op.name] = {
                "name": op.name, "kind": op.kind, "count": int(op.count),
                "latency_s": latency, "flops": flops, "bytes": bytes_,
                "t_array_s": float(t_arr), "t_mac_s": float(t_mac),
                "t_feed_s": float(t_feed), "t_vector_s": float(t_vec),
            }
        else:
            row["count"] += int(op.count)
            row["latency_s"] += latency
            row["flops"] += flops
            row["bytes"] += bytes_
            row["t_array_s"] += float(t_arr)
            row["t_mac_s"] += float(t_mac)
            row["t_feed_s"] += float(t_feed)
            row["t_vector_s"] += float(t_vec)
    total = sum(v["latency_s"] for v in grouped.values())
    out = []
    for row in grouped.values():
        ai = None if row["bytes"] <= 0.0 else row["flops"] / row["bytes"]
        out.append({
            "name": row["name"], "kind": row["kind"], "count": row["count"],
            "latency_ms": _finite(row["latency_s"] * 1e3),
            "share_pct": _finite(_share(row["latency_s"], total)),
            "flops": _finite(row["flops"]), "bytes": _finite(row["bytes"]),
            "arithmetic_intensity": _finite(ai),
            "bound_regime": _op_regime(row["kind"], row["t_array_s"], row["t_mac_s"],
                                       row["t_feed_s"], row["t_vector_s"]),
        })
    out.sort(key=lambda x: (-(x["latency_ms"] or 0.0), x["name"]))
    return out


def _stage_rows(r) -> list[dict]:
    if r is None or not r.stages:
        return []
    total = sum(float(st.time.total) for st in r.stages)
    rows = []
    for st in r.stages:
        t = st.time
        ai = None if t.dram_bytes <= 0.0 else float(t.flops) / float(t.dram_bytes)
        rows.append({
            "index": int(st.index), "layers": [int(st.layers[0]), int(st.layers[1])],
            "latency_ms": _finite(float(t.total) * 1e3),
            "share_pct": _finite(_share(t.total, total)),
            "flops": _finite(t.flops), "bytes": _finite(t.dram_bytes),
            "arithmetic_intensity": _finite(ai),
            "bound": t.bound, "bound_regime": _bound_regime(t.bound),
            "t_compute_ms": _finite(float(t.t_compute) * 1e3),
            "t_dram_ms": _finite(float(t.t_dram) * 1e3),
            "t_vector_ms": _finite(float(t.t_vector) * 1e3),
            "t_link_ms": _finite(float(t.t_link) * 1e3),
            "t_sync_ms": _finite(float(t.t_sync) * 1e3),
        })
    return rows


def _phase_view(r, err, latency_s: float | None) -> dict:
    empty = {
        "latency_s": None, "latency_ms": None, "ttft_s": None, "tpot_ms": None,
        "tok_per_s": None, "fits_hbm": False, "bound": None, "bound_regime": None,
        "dominant_bottleneck": "OOM", "flops": None, "dram_bytes": None,
        "arithmetic_intensity": None, "achieved_tflops": None,
        "hbm_bw_util_pct": None, "hbm_need_gib": None, "hbm_cap_gib": None,
        "error": err, "stages": [], "operators": [],
    }
    if r is None:
        return empty
    heavy = r.stages[r.heaviest_stage]
    t = heavy.time
    sysm = _sys_of(r.scenario)
    lat = float(r.latency if latency_s is None else latency_s)
    ai = None if t.dram_bytes <= 0.0 else float(t.flops) / float(t.dram_bytes)
    achieved = None if lat <= 0.0 else float(t.flops) / lat / 1e12
    util = None
    if lat > 0.0 and sysm.dram_GBps > 0.0:
        util = 100.0 * (float(t.dram_bytes) / lat) / (float(sysm.dram_GBps) * 1e9)
    tight = _tight(r).mem
    return {
        "latency_s": _finite(lat),
        "latency_ms": _finite(lat * 1e3),
        "ttft_s": _finite(r.ttft) if r.scenario.serving.phase == "prefill" else None,
        "tpot_ms": _finite(r.tpot * 1e3) if r.scenario.serving.phase == "decode" else None,
        "tok_per_s": _finite(r.throughput),
        "fits_hbm": bool(r.fits),
        "bound": r.bound, "bound_regime": _bound_regime(r.bound),
        "dominant_bottleneck": _bound_kind(r.bound, bool(r.fits)),
        "flops": _finite(t.flops), "dram_bytes": _finite(t.dram_bytes),
        "arithmetic_intensity": _finite(ai),
        "achieved_tflops": _finite(achieved),
        "hbm_bw_util_pct": _finite(util),
        "hbm_need_gib": _finite(_gib(tight.dram_need)),
        "hbm_cap_gib": _finite(_gib(tight.dram_cap)),
        "error": err,
        "stages": _stage_rows(r),
        "operators": _operator_rows(r),
        "warnings": list(r.warnings),
    }


def _speedup(base, now) -> float | None:
    if base is None or now is None or float(now) <= 0.0:
        return None
    return float(base) / float(now)


def _point_at(ev: _Eval, scales: dict[str, float], batch: int, prompt: int, out_len: int,
              base_p: float | None, base_d: float | None) -> dict:
    key = tuple(sorted((k, float(v)) for k, v in scales.items()))
    rp, err_p = ev.run(key, "prefill", batch, prompt, out_len)
    rd, err_d = ev.run(key, "decode", batch, prompt, out_len)
    pre = None if rp is None else float(rp.ttft)
    dec = None if rd is None else float(rd.tpot)
    return {
        "prefill_s": _finite(pre), "decode_s": _finite(dec),
        "prefill_ms": None if pre is None else _finite(pre * 1e3),
        "decode_ms": None if dec is None else _finite(dec * 1e3),
        "prefill_speedup": _finite(_speedup(base_p, pre)),
        "decode_speedup": _finite(_speedup(base_d, dec)),
        "prefill_bound": None if rp is None else rp.bound,
        "decode_bound": None if rd is None else rd.bound,
        "fits_hbm": bool(rp is not None and rd is not None and rp.fits and rd.fits),
        "error": err_p or err_d,
        "prefill": rp, "decode": rd,
    }


def _nearest(grid: tuple[float, ...], target: float) -> float | None:
    if not grid:
        return None
    return min(grid, key=lambda x: (abs(x - target), x))


def _elasticity(base, now, m: float) -> float | None:
    if base is None or now is None or float(base) <= 0.0 or m == 1.0:
        return None
    d_perf = (float(base) - float(now)) / float(base)
    d_spec = float(m) - 1.0
    if d_spec == 0.0:
        return None
    return d_perf / d_spec


def _sat(speedup_2, speedup_4) -> bool | None:
    if speedup_2 is None or speedup_4 is None or float(speedup_2) <= 0.0:
        return None
    extra = float(speedup_4) / float(speedup_2) - 1.0
    return extra < _SAT_REL


def _axis_sweep(ev: _Eval, axis: str, grid: tuple[float, ...], batch: int, prompt: int,
                out_len: int, base_p: float, base_d: float) -> dict:
    rows = []
    by_m = {}
    for m in grid:
        scales = {} if m == 1.0 else {axis: m}
        pt = _point_at(ev, scales, batch, prompt, out_len, base_p, base_d)
        row = {
            "multiplier": float(m),
            "prefill_s": pt["prefill_s"], "decode_s": pt["decode_s"],
            "prefill_ms": pt["prefill_ms"], "decode_ms": pt["decode_ms"],
            "prefill_speedup": 1.0 if m == 1.0 else pt["prefill_speedup"],
            "decode_speedup": 1.0 if m == 1.0 else pt["decode_speedup"],
            "prefill_bound": pt["prefill_bound"], "decode_bound": pt["decode_bound"],
            "fits_hbm": pt["fits_hbm"], "error": pt["error"],
        }
        rows.append(row)
        by_m[float(m)] = row
    m15 = 1.5 if 1.5 in by_m else _nearest(grid, 1.5)
    m20 = 2.0 if 2.0 in by_m else _nearest(grid, 2.0)
    m40 = 4.0 if 4.0 in by_m else _nearest(grid, 4.0)
    r15 = None if m15 is None else by_m.get(float(m15))
    r20 = None if m20 is None else by_m.get(float(m20))
    r40 = None if m40 is None else by_m.get(float(m40))
    p_el = None if r15 is None or m15 is None else _elasticity(
        base_p, r15["prefill_s"], float(m15))
    d_el = None if r15 is None or m15 is None else _elasticity(
        base_d, r15["decode_s"], float(m15))
    if p_el is None and r20 is not None and m20 is not None:
        p_el = _elasticity(base_p, r20["prefill_s"], float(m20))
    if d_el is None and r20 is not None and m20 is not None:
        d_el = _elasticity(base_d, r20["decode_s"], float(m20))
    sp2 = None if r20 is None else r20["prefill_speedup"]
    sd2 = None if r20 is None else r20["decode_speedup"]
    sp4 = None if r40 is None else r40["prefill_speedup"]
    sd4 = None if r40 is None else r40["decode_speedup"]
    return {
        "axis": axis,
        "points": rows,
        "prefill_elasticity": _finite(p_el),
        "decode_elasticity": _finite(d_el),
        "elasticity_from": 1.0,
        "elasticity_to": None if m15 is None else float(m15),
        "prefill_speedup_at_2x": _finite(sp2),
        "decode_speedup_at_2x": _finite(sd2),
        "prefill_speedup_at_4x": _finite(sp4),
        "decode_speedup_at_4x": _finite(sd4),
        "speedup_at_2x": _finite(None if sp2 is None or sd2 is None else 0.5 * (sp2 + sd2)),
        "speedup_at_4x": _finite(None if sp4 is None or sd4 is None else 0.5 * (sp4 + sd4)),
        "prefill_saturated": _sat(sp2, sp4),
        "decode_saturated": _sat(sd2, sd4),
        "saturated": _sat(
            None if sp2 is None or sd2 is None else 0.5 * (sp2 + sd2),
            None if sp4 is None or sd4 is None else 0.5 * (sp4 + sd4)),
    }


def _rank_rows(sweeps: list[dict], key: str) -> list[dict]:
    rows = []
    for sw in sweeps:
        val = sw.get(key)
        rows.append({
            "axis": sw["axis"],
            "speedup_at_2x": sw.get(key),
            "speedup_at_4x": (sw["prefill_speedup_at_4x"] if key.startswith("prefill")
                              else sw["decode_speedup_at_4x"] if key.startswith("decode")
                              else sw["speedup_at_4x"]),
            "elasticity": (sw["prefill_elasticity"] if key.startswith("prefill")
                           else sw["decode_elasticity"] if key.startswith("decode")
                           else None),
            "saturated": (sw["prefill_saturated"] if key.startswith("prefill")
                          else sw["decode_saturated"] if key.startswith("decode")
                          else sw["saturated"]),
            "score": val,
        })
    rows.sort(key=lambda r: (-(r["score"] or 0.0), r["axis"]))
    for i, row in enumerate(rows, 1):
        row["rank"] = i
    return rows


def _co_scale(ev: _Eval, top: list[str], batch: int, prompt: int, out_len: int,
              base_p: float, base_d: float) -> dict | None:
    if len(top) < 2:
        return None
    a, b = top[0], top[1]
    alone_a = _point_at(ev, {a: 2.0}, batch, prompt, out_len, base_p, base_d)
    alone_b = _point_at(ev, {b: 2.0}, batch, prompt, out_len, base_p, base_d)
    both = _point_at(ev, {a: 2.0, b: 2.0}, batch, prompt, out_len, base_p, base_d)

    def pack(pt, phase: str) -> dict:
        sp = pt["prefill_speedup"] if phase == "prefill" else pt["decode_speedup"]
        return {"speedup": sp, "latency_s": pt["prefill_s"] if phase == "prefill" else pt["decode_s"]}

    def synergy(phase: str) -> dict:
        sa = pack(alone_a, phase)["speedup"]
        sb = pack(alone_b, phase)["speedup"]
        st = pack(both, phase)["speedup"]
        additive = None if sa is None or sb is None else float(sa) + float(sb) - 1.0
        gap = None if st is None or additive is None else float(st) - float(additive)
        return {
            "axis_a": a, "axis_b": b,
            "speedup_a": _finite(sa), "speedup_b": _finite(sb),
            "speedup_both": _finite(st),
            "additive_speedup": _finite(additive),
            "synergy": _finite(gap),
            "super_additive": bool(gap is not None and gap > 1e-9),
        }

    return {
        "axes": [a, b], "multiplier": 2.0,
        "prefill": synergy("prefill"),
        "decode": synergy("decode"),
        "alone": {
            a: {"prefill_speedup": alone_a["prefill_speedup"],
                "decode_speedup": alone_a["decode_speedup"]},
            b: {"prefill_speedup": alone_b["prefill_speedup"],
                "decode_speedup": alone_b["decode_speedup"]},
        },
        "both": {"prefill_speedup": both["prefill_speedup"],
                 "decode_speedup": both["decode_speedup"]},
    }


def _hw_snapshot(sc: Scenario, dtype: str) -> dict:
    sysm = _sys_of(sc)
    chip = sc.chip
    peak = _dtype_peak_tflops(chip, dtype)
    ridge = None if sysm.dram_GBps <= 0.0 else (peak * 1e12) / (sysm.dram_GBps * 1e9)
    vec = float(chip.lanes) * float(chip.freq_ghz) / 1e3
    return {
        "chip": chip.name,
        "freq_ghz": float(chip.freq_ghz),
        "peak_bf16_tflops": float(chip.peak_tflops_bf16),
        "peak_dtype_tflops": float(peak),
        "dtype": dtype,
        "hbm_GBps": float(sysm.dram_GBps),
        "hbm_raw_GBps": float(sysm.mem.raw_GBps),
        "mem_id": sc.mem_id,
        "link_GBps": float(sc.link.GBps),
        "vector_lanes": int(chip.lanes),
        "vector_gops": float(vec),
        "sfu_per_cycle": None if chip.sfu_per_cycle is None else float(chip.sfu_per_cycle),
        "sram_mib": float(chip.sram_mib),
        "sram_port_Bpc": float(chip.port_Bpc),
        "sram_port_GBps": float(chip.port_GBps),
        "ridge_flop_per_byte": _finite(ridge),
    }


def _summary(base: dict, ranking: dict, co: dict | None, hw: dict, model_id: str,
             batch: int, prompt: int, out_len: int, tp: int) -> dict:
    pre = base["prefill"]
    dec = base["decode"]
    top_p = ranking["prefill"][0]["axis"] if ranking["prefill"] else None
    top_d = ranking["decode"][0]["axis"] if ranking["decode"] else None
    top_c = ranking["combined"][0]["axis"] if ranking["combined"] else None
    ridge = hw.get("ridge_flop_per_byte")
    ai_p = pre.get("arithmetic_intensity")
    ai_d = dec.get("arithmetic_intensity")
    headline = (
        f"{model_id} on {hw['chip']} batch {batch}: prefill {pre.get('dominant_bottleneck')}, "
        f"decode {dec.get('dominant_bottleneck')}, top upgrade {top_c or 'n/a'}."
    )
    bits = [
        f"当前 {model_id}，芯片 {hw['chip']}，batch {batch}，prompt {prompt}，"
        f"gen {out_len}，TP {tp}。",
        f"芯片 ridge 点约 {_fmt(ridge)} FLOP/B（{hw['dtype']} 峰值 "
        f"{_fmt(hw['peak_dtype_tflops'])} TFLOPs / HBM {_fmt(hw['hbm_GBps'])} GB/s）。",
        f"Prefill 算术强度 {_fmt(ai_p)} FLOP/B，主导瓶颈 {pre.get('dominant_bottleneck')}；"
        f"decode 算术强度 {_fmt(ai_d)} FLOP/B，主导瓶颈 {dec.get('dominant_bottleneck')}。",
    ]
    if ai_p is not None and ridge is not None:
        if ai_p < ridge:
            bits.append(
                f"Prefill 强度低于 ridge，HBM 带宽仍有 {_fmt(ridge / ai_p)}x 余量空间；"
                "优先核对权重 / 激活流量。")
        else:
            bits.append(
                f"Prefill 强度高于 ridge，算力墙更紧，ridge 余量约 "
                f"{_fmt(ai_p / ridge)}x。")
    if ai_d is not None and ridge is not None:
        if ai_d < ridge:
            bits.append(
                f"Decode 强度低于 ridge，属于带宽墙；提高 HBM 带宽比加算力更有效。")
        else:
            bits.append("Decode 强度已越过 ridge，继续加算力才能缩短 TPOT。")
    if top_d:
        bits.append(f"Decode 2x 升级收益最高的轴是 {top_d}。")
    if top_p:
        bits.append(f"Prefill 2x 升级收益最高的轴是 {top_p}。")
    if top_c:
        bits.append(
            f"面向该负载的下一代加速器，综合 ROI 最高的规格升级是 {top_c}。")
    if co is not None:
        bits.append(
            f"协同放大 {co['axes'][0]} 与 {co['axes'][1]} 各 2x："
            f"prefill 同时加速 {_fmt(co['prefill']['speedup_both'])}，"
            f"相对单独升级的超加性余量 {_fmt(co['prefill']['synergy'])}；"
            f"decode 同时加速 {_fmt(co['decode']['speedup_both'])}，"
            f"超加性余量 {_fmt(co['decode']['synergy'])}。")
        if co["decode"]["super_additive"] or co["prefill"]["super_additive"]:
            bits.append("两道墙一起抬升出现超加性协同，下一代规格不宜只加单一轴。")
        else:
            bits.append("当前两点协同接近可加，优先做排名第一的单轴升级。")
    rec = "".join(bits)
    recs = [
        {"kind": "ridge", "text": bits[1]},
        {"kind": "decode_upgrade", "axis": top_d,
         "text": next((b for b in bits if b.startswith("Decode 2x")), bits[0])},
        {"kind": "prefill_upgrade", "axis": top_p,
         "text": next((b for b in bits if b.startswith("Prefill 2x")), bits[0])},
        {"kind": "roi", "axis": top_c,
         "text": next((b for b in bits if "综合 ROI" in b), bits[0])},
    ]
    if co is not None:
        recs.append({"kind": "co_scaling", "axes": list(co["axes"]),
                     "text": next((b for b in bits if b.startswith("协同放大")), bits[0])})
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "top_prefill_axis": top_p, "top_decode_axis": top_d, "top_combined_axis": top_c,
        "ridge_flop_per_byte": ridge,
        "prefill_bottleneck": pre.get("dominant_bottleneck"),
        "decode_bottleneck": dec.get("dominant_bottleneck"),
        "recommendations": recs,
    }


def compute_roofline_insight(sc: Scenario, *, model=None, chip=None, dtype=None,
                             tp=None, prompt_len=None, gen_len=None, output_len=None,
                             batch=None, batch_size=None, multipliers=None,
                             axes=None) -> dict:
    """Hardware-axis sensitivity, operator roofline and upgrade ranking.

    Every reported TTFT, TPOT, token rate, FLOP, byte count, intensity and
    speedup is evaluate() of the same scenario after replacing one hardware
    axis. Prefill and decode are separate evaluate() calls. Unknown models,
    unknown chips and non-positive parameters raise ValueError.
    """
    sc = _require_scenario(sc)
    if model is not None:
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a model id")
        sc = replace(sc, model=model)
    loaded = _load_model(sc.model)
    _require_model(loaded)
    sc = _bind_chip(sc, chip)
    batch_v = _alias_int(batch, batch_size, "batch", "batch_size", 1, SERVING_MAX)
    prompt = None if prompt_len is None else _pos_int(prompt_len, "prompt_len", 1, SERVING_MAX)
    out_len = _alias_int(gen_len, output_len, "gen_len", "output_len", 1, SERVING_MAX)
    dtype_v = _dtype_name(dtype)
    tp_v = None if tp is None else _pos_int(tp, "tp", 1, _TP_MAX)
    grid = _mult_grid(multipliers)
    axis_ids = _axis_ids(axes)
    sv = sc.serving
    if batch_v is not None:
        sv = replace(sv, batch=batch_v)
    if prompt is not None:
        sv = replace(sv, prompt=prompt, ctx=prompt)
    if out_len is not None:
        sv = replace(sv, out_len=out_len)
    if sv.ctx < sv.prompt:
        sv = replace(sv, ctx=sv.prompt)
    if sv.prompt < 1:
        sv = replace(sv, prompt=sv.ctx)
    sc = replace(sc.colocated(), serving=sv)
    if tp_v is not None:
        sc = replace(sc, layout=_layout_tp(sc, tp_v, bool(loaded.is_moe)))
    sc = _apply_dtype(sc, dtype_v)
    _pos_int(int(sc.serving.batch), "batch", 1, SERVING_MAX)
    _pos_int(int(sc.serving.prompt), "prompt_len", 1, SERVING_MAX)
    _pos_int(int(sc.serving.out_len), "gen_len", 1, SERVING_MAX)
    _pos_int(int(sc.layout.tp), "tp", 1, _TP_MAX)
    ev = _Eval(sc)
    b0 = int(sc.serving.batch)
    p0 = int(sc.serving.prompt)
    o0 = int(sc.serving.out_len)
    base_pt = _point_at(ev, {}, b0, p0, o0, None, None)
    if base_pt["error"] or base_pt["prefill"] is None or base_pt["decode"] is None:
        raise ValueError(base_pt["error"] or "baseline evaluate() failed")
    rp, rd = base_pt["prefill"], base_pt["decode"]
    base_p, base_d = float(rp.ttft), float(rd.tpot)
    dtype_used = dtype_v or loaded.act_fmt
    hw = _hw_snapshot(sc, dtype_used)
    pre_view = _phase_view(rp, None, rp.ttft)
    dec_view = _phase_view(rd, None, rd.tpot)
    fits = bool(rp.fits and rd.fits)
    tight_p, tight_d = _tight(rp).mem, _tight(rd).mem
    tight = tight_p if (tight_p.dram_cap - tight_p.dram_need) < (
        tight_d.dram_cap - tight_d.dram_need) else tight_d
    baseline = {
        "ttft_s": _finite(rp.ttft), "ttft_ms": _finite(rp.ttft * 1e3),
        "tpot_ms": _finite(rd.tpot * 1e3), "tpot_s": _finite(rd.tpot),
        "tok_per_s": _finite(rd.throughput),
        "tok_per_s_per_chip": _finite(rd.per_card),
        "fits_hbm": fits,
        "hbm_need_gib": _finite(_gib(tight.dram_need)),
        "hbm_cap_gib": _finite(_gib(tight.dram_cap)),
        "ridge_flop_per_byte": hw["ridge_flop_per_byte"],
        "peak_dtype_tflops": hw["peak_dtype_tflops"],
        "prefill_achieved_tflops": pre_view["achieved_tflops"],
        "decode_achieved_tflops": dec_view["achieved_tflops"],
        "prefill_hbm_bw_util_pct": pre_view["hbm_bw_util_pct"],
        "decode_hbm_bw_util_pct": dec_view["hbm_bw_util_pct"],
        "prefill_arithmetic_intensity": pre_view["arithmetic_intensity"],
        "decode_arithmetic_intensity": dec_view["arithmetic_intensity"],
        "prefill_bottleneck": pre_view["dominant_bottleneck"],
        "decode_bottleneck": dec_view["dominant_bottleneck"],
        "prefill_bound": rp.bound, "decode_bound": rd.bound,
        "hardware": hw,
        "prefill": pre_view, "decode": dec_view,
    }
    operators = {
        "prefill": {"stages": pre_view["stages"], "operators": pre_view["operators"],
                    "bound": rp.bound, "bound_regime": pre_view["bound_regime"]},
        "decode": {"stages": dec_view["stages"], "operators": dec_view["operators"],
                   "bound": rd.bound, "bound_regime": dec_view["bound_regime"]},
    }
    sweeps = [_axis_sweep(ev, axis, grid, b0, p0, o0, base_p, base_d) for axis in axis_ids]
    ranking = {
        "prefill": _rank_rows(sweeps, "prefill_speedup_at_2x"),
        "decode": _rank_rows(sweeps, "decode_speedup_at_2x"),
        "combined": _rank_rows(sweeps, "speedup_at_2x"),
        "question": ("For next-gen AI accelerator design on this workload, "
                     "which spec upgrade yields the highest ROI?"),
    }
    top_axes = [row["axis"] for row in ranking["combined"][:2]]
    co = _co_scale(ev, top_axes, b0, p0, o0, base_p, base_d)
    summary = _summary(baseline, ranking, co, hw, sc.model, b0, p0, o0, int(sc.layout.tp))
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "mapping": sc.mapping, "roofline": True,
        "batch": b0, "ctx": int(sc.serving.ctx), "prompt": p0, "prompt_len": p0,
        "output_len": o0, "gen_len": o0, "out_len": o0,
        "dtype": dtype_used, "tp": int(sc.layout.tp),
        "layout": {"tp": int(sc.layout.tp), "pp": int(sc.layout.pp),
                   "ep": int(sc.layout.ep), "dp": int(sc.layout.dp)},
        "multipliers": list(grid), "axes": list(axis_ids),
        "baseline": baseline, "operators": operators,
        "sensitivity": sweeps, "upgrade_ranking": ranking,
        "co_scaling": co,
        "summary": summary, "summary_zh": summary["summary_zh"],
        "recommendations": summary["recommendations"],
        "evals": ev.n,
        "basis": ("evaluate() after chip.freq_ghz / mem_id rate / link.GBps / "
                  "chip.vector_lanes / chip.sram_mib+sram_port_Bpc replacement; "
                  "TTFT from prefill Result.ttft; TPOT from decode Result.tpot; "
                  "operator rows from stage_ops() + _op_seconds(); ridge from "
                  "dtype peak FLOP/s over System.dram_GBps; no fitted roofline"),
        "chips": sorted(set(CHIPS) | set(FLEET_CHIPS)),
    }


insight_roofline = compute_roofline_insight
roofline_insight = compute_roofline_insight

