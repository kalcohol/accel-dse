"""0.543: Quantization and precision tradeoff for one scenario.

Every latency, byte and token rate is an evaluate() of the scenario.
Decode and prefill are separate evaluate() calls. Nothing is fitted.
A precision preset is a formats_override of the weight roles, act and kv.
A compute-ratio point scales the chip's native low-precision MAC rates.
A KV point is a formats_override of "kv" at a decode context.
Memory figures are decimal GB (1e9), the unit of Scenario.mem_cap_GB.
HBM used and headroom are the stage with the least DRAM headroom across
the decode result and the prefill result.
``energy_j_per_tok`` is set only when evaluate() itself reports joules.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .catalog import get_model
from .dtypes import fmt
from .evaluate import evaluate
from .model import with_formats
from .scenario import SERVING_MAX, Scenario

# Curated presets. accel_dse has no format named "fp4"; NVFP4 is the 4-bit
# float the engine stores and gemm_exec accepts (mxfp4 is also valid).
PRESETS = (
    ("BF16", "bf16", "bf16", "bf16"),
    ("W8A8-FP8", "fp8", "fp8", "fp8"),
    ("W8A8-INT8", "int8", "int8", "int8"),
    ("W8A16", "int8", "bf16", "bf16"),
    ("W4A16", "int4", "bf16", "bf16"),
    ("W4A8-FP8", "int4", "fp8", "fp8"),
    ("W4A4-FP4", "nvfp4", "nvfp4", "nvfp4"),
)
PRESET_BY_NAME = {name: (w, a, kv) for name, w, a, kv in PRESETS}
DEFAULT_COMPUTE_RATIOS = (1.0, 1.5, 2.0, 3.0, 4.0)
DEFAULT_KV_DTYPES = ("bf16", "fp8", "int8")
DEFAULT_CTX_POINTS = (4096, 16384, 32768, 65536, 131072)
DEFAULT_COMPUTE_PRESET = "W8A8-FP8"
DEFAULT_SPEEDUP_PCT = 10.0
_MAX_LIST = 64
_MAX_PRESETS = 16
_GB = 1e9
_J_KEYS = ("energy_j_per_tok", "j_per_tok", "J_per_tok", "J_per_unit", "j_per_unit")
_ALIAS = {"fp4": "nvfp4"}
_WIDE = ("bf16", "fp16", "fp32")
_WEIGHT_ROLES = ("attn", "mlp", "expert", "shared_expert", "router", "embed", "lm_head",
                 "mtp", "ngram", "other", "kv_a", "vision")
_GAIN = 0.05


@dataclass(frozen=True)
class _Preset:
    name: str
    weight_dtype: str
    act_dtype: str
    kv_dtype: str


def _require_scenario(sc) -> Scenario:
    if not isinstance(sc, Scenario):
        raise ValueError("scenario must be a Scenario")
    return sc


def _require_model(model) -> None:
    if model.domain not in ("llm", "vlm") or not model.kv_cache:
        raise ValueError(f"quant insight needs an autoregressive LLM (domain {model.domain!r})")


def _canon(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("dtype must be a format name")
    key = _ALIAS.get(name, name)
    fmt(key)
    return key


def _pos_ratio(v, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0")
    return float(v)


def _pct(v, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return float(v)


def _int_list(raw, name: str, lo: int, hi: int, nmax: int) -> list[int] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a sequence of integers")
    if not raw or len(raw) > nmax:
        raise ValueError(f"{name} must have 1 to {nmax} entries")
    out = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            raise ValueError(f"{name} entries must be integers in [{lo}, {hi}]")
        out.append(v)
    return out


def _ratio_list(raw) -> tuple[float, ...]:
    if raw is None:
        return DEFAULT_COMPUTE_RATIOS
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError("compute_ratios must be a sequence of multipliers")
    if not raw or len(raw) > _MAX_LIST:
        raise ValueError(f"compute_ratios must have 1 to {_MAX_LIST} entries")
    return tuple(sorted({_pos_ratio(v, "compute_ratios entry") for v in raw}))


def _dtype_list(raw, name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None:
        return default
    if isinstance(raw, str) or not isinstance(raw, (tuple, list)) or not raw or len(raw) > 8:
        raise ValueError(f"{name} must be 1 to 8 format names")
    out = []
    for item in raw:
        out.append(_canon(item))
    return tuple(out)


def _preset_from_triple(name: str, w, a, kv) -> _Preset:
    if not isinstance(name, str) or not name:
        raise ValueError("preset name must be a non-empty string")
    return _Preset(name, _canon(w), _canon(a), _canon(kv))


def _presets(raw) -> tuple[_Preset, ...]:
    if raw is None:
        return tuple(_Preset(n, w, a, kv) for n, w, a, kv in PRESETS)
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError("presets must be a sequence of names or objects")
    if not raw or len(raw) > _MAX_PRESETS:
        raise ValueError(f"presets must have 1 to {_MAX_PRESETS} entries")
    out = []
    seen = set()
    for item in raw:
        if isinstance(item, str):
            if item not in PRESET_BY_NAME:
                raise ValueError(f"unknown preset {item!r}; known: {sorted(PRESET_BY_NAME)}")
            w, a, kv = PRESET_BY_NAME[item]
            preset = _Preset(item, w, a, kv)
        elif isinstance(item, dict):
            extra = set(item) - {"name", "weight_dtype", "act_dtype", "kv_dtype"}
            if extra:
                raise ValueError(f"preset unknown keys {sorted(extra)}")
            if not all(k in item for k in ("name", "weight_dtype", "act_dtype", "kv_dtype")):
                raise ValueError("preset objects need name, weight_dtype, act_dtype and kv_dtype")
            preset = _preset_from_triple(item["name"], item["weight_dtype"], item["act_dtype"], item["kv_dtype"])
        else:
            raise ValueError("presets entries must be names or objects")
        if preset.name in seen:
            raise ValueError(f"duplicate preset {preset.name!r}")
        seen.add(preset.name)
        out.append(preset)
    return tuple(out)


def _compute_preset(name, presets: tuple[_Preset, ...]) -> _Preset:
    if name is None:
        want = DEFAULT_COMPUTE_PRESET
    elif not isinstance(name, str) or not name:
        raise ValueError("compute_preset must be a preset name")
    else:
        want = name
    for p in presets:
        if p.name == want:
            return p
    if want in PRESET_BY_NAME:
        w, a, kv = PRESET_BY_NAME[want]
        return _Preset(want, w, a, kv)
    raise ValueError(f"unknown compute_preset {want!r}")


def _applied(scn: Scenario):
    model = get_model(scn.model)
    if scn.formats_override:
        model = with_formats(model, dict(scn.formats_override))
    return model


def _weight_roles(model) -> tuple[str, ...]:
    roles = []
    for key, _rf in model.formats:
        if key in ("act", "kv", "state") or key.startswith("act_"):
            continue
        roles.append(key)
    for role in _WEIGHT_ROLES:
        if role not in roles:
            roles.append(role)
    return tuple(roles)


def _act_roles(model) -> tuple[str, ...]:
    return tuple(key for key, _rf in model.formats if key.startswith("act_"))


def _apply_preset(scn: Scenario, preset: _Preset) -> Scenario:
    model = get_model(scn.model)
    fo = dict(scn.formats_override)
    for role in _weight_roles(model):
        fo[role] = preset.weight_dtype
    fo["act"] = preset.act_dtype
    fo["kv"] = preset.kv_dtype
    for role in _act_roles(model):
        fo[role] = preset.act_dtype
    return replace(scn, formats_override=tuple(sorted(fo.items())))


def _apply_kv(scn: Scenario, kv: str, ctx: int) -> Scenario:
    sv = scn.serving
    out = scn if sv.phase == "decode" and sv.ctx == ctx else replace(
        scn, serving=replace(sv, phase="decode", ctx=ctx))
    fo = dict(out.formats_override)
    fo["kv"] = kv
    return replace(out, formats_override=tuple(sorted(fo.items())))


def _native_lowp(chip, preset: _Preset) -> tuple[str, ...]:
    names = []
    for name, _rate in chip.formats.rates:
        if name in (preset.weight_dtype, preset.act_dtype) and name not in names:
            names.append(name)
    if names:
        return tuple(names)
    return tuple(name for name, _rate in chip.formats.rates if name not in _WIDE)


def _scale_chip(chip, formats: tuple[str, ...], ratio: float):
    if ratio == 1.0 or not formats:
        return chip
    want = set(formats)
    rates = tuple((n, (r * ratio if n in want else r)) for n, r in chip.formats.rates)
    mixed = tuple((w, a, (r * ratio if (w in want or a in want) else r))
                  for w, a, r in chip.formats.mixed)
    return replace(chip, formats=replace(chip.formats, rates=rates, mixed=mixed))


def _tight(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem


def _energy_j(r) -> float | None:
    """Joules per token when evaluate() reports them. Otherwise None."""
    if r is None:
        return None
    for name in _J_KEYS:
        v = getattr(r, name, None)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        x = float(v)
        if math.isfinite(x):
            return x
    box = getattr(r, "energy", None)
    if isinstance(box, dict):
        for name in _J_KEYS:
            v = box.get(name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            x = float(v)
            if math.isfinite(x):
                return x
    return None


def _hbm(dec, pre) -> tuple[float | None, float | None]:
    mems = []
    for r in (dec, pre):
        if r is not None and r.stages:
            mems.append(_tight(r))
    if not mems:
        return None, None
    mem = min(mems, key=lambda m: (m.dram_cap - m.dram_need))
    return mem.dram_need / _GB, (mem.dram_cap - mem.dram_need) / _GB


def _kv_bytes(r) -> float:
    return sum(stage.mem.kv_total for stage in r.stages)


def _weights_bytes(r) -> float:
    return _tight(r).stored_w


def _speedup(base, now) -> float | None:
    if base is None or now is None or float(now) <= 0.0:
        return None
    return float(base) / float(now)


def _tok_speedup(now, base) -> float | None:
    if base is None or now is None or base <= 0.0:
        return None
    return float(now) / float(base)


def _hbm_save(base, now) -> tuple[float | None, float | None]:
    if base is None or now is None:
        return None, None
    saved = float(base) - float(now)
    pct = None if base <= 0.0 else 100.0 * saved / float(base)
    return saved, pct


class _Eval:
    """evaluate() cache keyed by scenario identity fields that the sweeps change."""

    def __init__(self):
        self.cache: dict = {}
        self.n = 0

    def run(self, scn: Scenario):
        key = (scn.model, scn.chip, scn.formats_override, scn.serving, scn.layout,
               scn.mem_id, scn.mem_cap_GB, scn.mapping, scn.exec_overlap)
        hit = self.cache.get(key)
        if hit is None:
            try:
                r = evaluate(scn)
                hit = (None, "evaluate returned no stages") if not r.stages else (r, None)
            except ValueError as exc:
                hit = (None, str(exc))
            self.cache[key] = hit
            self.n += 1
        return hit

    def pair(self, scn: Scenario):
        base = scn.colocated()
        prompt = int(base.serving.prompt)
        batch = int(base.serving.batch)
        ctx = int(base.serving.ctx)
        dec_sc = replace(base, serving=replace(base.serving, phase="decode", batch=batch, ctx=ctx, prompt=prompt))
        pre_sc = replace(base, serving=replace(base.serving, phase="prefill", batch=batch, ctx=ctx, prompt=prompt))
        return self.run(dec_sc), self.run(pre_sc)


def _point(ev: _Eval, scn: Scenario) -> dict:
    (dec, dec_err), (pre, pre_err) = ev.pair(scn)
    used, head = _hbm(dec, pre)
    oom = (dec is not None and not dec.fits) or (pre is not None and not pre.fits)
    error = dec_err is not None or pre_err is not None
    feasible = dec is not None and pre is not None and dec.fits and pre.fits and not error
    weights = None if dec is None else _weights_bytes(dec) / _GB
    kv = None if dec is None else _kv_bytes(dec) / _GB
    return {
        "feasible": feasible, "oom": oom, "error": error,
        "tpot_ms": None if dec is None else float(dec.tpot) * 1e3,
        "ttft_ms": None if pre is None else float(pre.ttft) * 1e3,
        "decode_tok_s": None if dec is None else float(dec.throughput),
        "prefill_tok_s": None if pre is None else float(pre.throughput),
        "tok_s_per_chip": None if dec is None else float(dec.per_card),
        "weights_GB": weights, "kv_GB": kv,
        "hbm_used_GB": used, "hbm_headroom_GB": head,
        "bottleneck": None if dec is None else dec.bound,
        "prefill_bottleneck": None if pre is None else pre.bound,
        "energy_j_per_tok": _energy_j(dec),
        "decode_fits": None if dec is None else bool(dec.fits),
        "prefill_fits": None if pre is None else bool(pre.fits),
    }


def _attach_vs(row: dict, base: dict) -> dict:
    spd = _tok_speedup(row["decode_tok_s"], base["decode_tok_s"])
    saved, pct = _hbm_save(base["hbm_used_GB"], row["hbm_used_GB"])
    row["speedup_vs_baseline"] = spd
    row["hbm_reduction_GB"] = saved
    row["hbm_reduction_pct"] = pct
    return row


def _baseline_row(scn: Scenario, point: dict) -> dict:
    model = _applied(scn)
    return {
        "weight_dtype": model.fmt("attn").fmt,
        "act_dtype": model.act_fmt,
        "kv_dtype": model.kv_fmt,
        "feasible": point["feasible"], "oom": point["oom"],
        "tpot_ms": point["tpot_ms"], "ttft_ms": point["ttft_ms"],
        "decode_tok_s": point["decode_tok_s"], "prefill_tok_s": point["prefill_tok_s"],
        "tok_s_per_chip": point["tok_s_per_chip"],
        "weights_GB": point["weights_GB"], "kv_GB": point["kv_GB"],
        "hbm_used_GB": point["hbm_used_GB"], "hbm_headroom_GB": point["hbm_headroom_GB"],
        "bottleneck": point["bottleneck"], "limiting_factor": point["bottleneck"],
        "energy_j_per_tok": point["energy_j_per_tok"],
    }


def _preset_row(preset: _Preset, point: dict, base: dict) -> dict:
    row = {
        "name": preset.name,
        "weight_dtype": preset.weight_dtype, "act_dtype": preset.act_dtype, "kv_dtype": preset.kv_dtype,
        "feasible": point["feasible"], "oom": point["oom"],
        "tpot_ms": point["tpot_ms"], "ttft_ms": point["ttft_ms"],
        "decode_tok_s": point["decode_tok_s"], "prefill_tok_s": point["prefill_tok_s"],
        "tok_s_per_chip": point["tok_s_per_chip"],
        "weights_GB": point["weights_GB"], "kv_GB": point["kv_GB"],
        "hbm_used_GB": point["hbm_used_GB"], "hbm_headroom_GB": point["hbm_headroom_GB"],
        "bottleneck": point["bottleneck"],
        "energy_j_per_tok": point["energy_j_per_tok"],
    }
    return _attach_vs(row, base)


def _ratio_row(ratio: float, point: dict, one: dict) -> dict:
    return {
        "ratio": ratio, "feasible": point["feasible"], "oom": point["oom"],
        "tpot_ms": point["tpot_ms"], "ttft_ms": point["ttft_ms"],
        "decode_tok_s": point["decode_tok_s"], "prefill_tok_s": point["prefill_tok_s"],
        "hbm_used_GB": point["hbm_used_GB"], "hbm_headroom_GB": point["hbm_headroom_GB"],
        "bottleneck": point["bottleneck"], "prefill_bottleneck": point["prefill_bottleneck"],
        "tpot_speedup_vs_1x": _speedup(one["tpot_ms"], point["tpot_ms"]),
        "ttft_speedup_vs_1x": _speedup(one["ttft_ms"], point["ttft_ms"]),
        "decode_speedup_vs_1x": _tok_speedup(point["decode_tok_s"], one["decode_tok_s"]),
        "energy_j_per_tok": point["energy_j_per_tok"],
    }


def _kv_row(ctx: int, kv: str, point: dict, bf16: dict | None, base_fits: bool | None) -> dict:
    spd = None if bf16 is None else _tok_speedup(point["decode_tok_s"], bf16["decode_tok_s"])
    saved, pct = (None, None) if bf16 is None else _hbm_save(bf16["hbm_used_GB"], point["hbm_used_GB"])
    unlock = bool(point["feasible"] and bf16 is not None and not bf16["feasible"])
    return {
        "ctx": ctx, "kv_dtype": kv, "feasible": point["feasible"], "oom": point["oom"],
        "tpot_ms": point["tpot_ms"], "ttft_ms": point["ttft_ms"],
        "decode_tok_s": point["decode_tok_s"], "prefill_tok_s": point["prefill_tok_s"],
        "weights_GB": point["weights_GB"], "kv_GB": point["kv_GB"],
        "hbm_used_GB": point["hbm_used_GB"], "hbm_headroom_GB": point["hbm_headroom_GB"],
        "bottleneck": point["bottleneck"],
        "speedup_vs_bf16": spd, "hbm_reduction_GB": saved, "hbm_reduction_pct": pct,
        "capacity_unlock": unlock,
        "baseline_fits": base_fits,
        "energy_j_per_tok": point["energy_j_per_tok"],
    }


def _best_feasible(rows: list[dict], key: str, reverse: bool):
    good = [r for r in rows if r["feasible"] and r.get(key) is not None]
    if not good:
        return None
    return (max if reverse else min)(good, key=lambda r: r[key])


def _scaling_kind(rows: list[dict], speed_key: str, bound_key: str) -> str:
    if not rows:
        return "unknown"
    gains = [r[speed_key] for r in rows if r.get(speed_key) is not None]
    peak = max(gains) if gains else 1.0
    bound = rows[0].get(bound_key)
    if peak >= 1.0 + _GAIN:
        return "compute_bound"
    if bound in ("DRAM", "HBM", "dram"):
        return "memory_bound"
    if bound in ("MAC", "mac", "ARRAY", "array"):
        return "compute_bound"
    return "memory_bound" if peak < 1.0 + _GAIN else "compute_bound"


def _knee(rows: list[dict]) -> float | None:
    ordered = sorted(rows, key=lambda r: r["ratio"])
    if not ordered:
        return None
    knee = ordered[0]["ratio"]
    prev = ordered[0]
    for row in ordered[1:]:
        a, b = prev.get("decode_tok_s"), row.get("decode_tok_s")
        if a is None or b is None or a <= 0.0:
            prev = row
            continue
        if (b / a) >= 1.0 + _GAIN:
            knee = row["ratio"]
        prev = row
    return knee


def _kv_findings(rows: list[dict], speedup_pct: float) -> tuple[int | None, int | None, str | None]:
    unlock_ctx = None
    speed_ctx = None
    speed_dtype = None
    thresh = 1.0 + speedup_pct / 100.0
    for row in sorted(rows, key=lambda r: (r["ctx"], r["kv_dtype"])):
        if row["kv_dtype"] == "bf16":
            continue
        if unlock_ctx is None and row["capacity_unlock"]:
            unlock_ctx = row["ctx"]
        spd = row.get("speedup_vs_bf16")
        if speed_ctx is None and spd is not None and spd >= thresh and row["feasible"]:
            speed_ctx = row["ctx"]
            speed_dtype = row["kv_dtype"]
    return unlock_ctx, speed_ctx, speed_dtype


def _summary(base: dict, presets: list[dict], ratios: list[dict], kv_rows: list[dict],
             speedup_pct: float, compute_name: str) -> dict:
    best = _best_feasible(presets, "decode_tok_s", True)
    lean = _best_feasible(presets, "hbm_used_GB", False)
    decode_kind = _scaling_kind(ratios, "decode_speedup_vs_1x", "bottleneck")
    prefill_kind = _scaling_kind(ratios, "ttft_speedup_vs_1x", "prefill_bottleneck")
    knee = _knee(ratios)
    unlock_ctx, speed_ctx, speed_dtype = _kv_findings(kv_rows, speedup_pct)
    if best is None:
        headline = "No quantization preset fits in HBM."
        recommendation = "Raise the HBM cap or keep the released dtypes."
    else:
        headline = (f"{best['name']} is the fastest feasible preset at "
                    f"{best['decode_tok_s']:.4g} tok/s ({best['bottleneck']}).")
        bits = []
        if lean is not None:
            bits.append(f"Lowest HBM among feasible presets is {lean['name']} "
                        f"at {lean['hbm_used_GB']:.4g} GB.")
        if decode_kind == "memory_bound":
            bits.append(f"Raising {compute_name} low-precision TOPS does not lift decode; "
                        "HBM bandwidth or dequant caps the gain.")
        else:
            bits.append(f"Raising {compute_name} low-precision TOPS still lifts decode "
                        f"through the {knee:g}x knee.")
        if prefill_kind == "compute_bound":
            bits.append("Prefill TTFT still moves with low-precision TOPS.")
        else:
            bits.append("Prefill TTFT is not compute-limited on this sweep.")
        if unlock_ctx is not None:
            bits.append(f"Quantized KV first unlocks capacity at ctx {unlock_ctx}.")
        if speed_ctx is not None:
            bits.append(f"{speed_dtype} KV first beats bf16 by {speedup_pct:g}% at ctx {speed_ctx}.")
        recommendation = " ".join(bits)
    return {
        "headline": headline, "recommendation": recommendation,
        "best_precision": None if best is None else best["name"],
        "best_decode_tok_s": None if best is None else best["decode_tok_s"],
        "lowest_hbm_precision": None if lean is None else lean["name"],
        "lowest_hbm_GB": None if lean is None else lean["hbm_used_GB"],
        "decode_scaling": decode_kind, "prefill_scaling": prefill_kind,
        "compute_knee_ratio": knee,
        "kv_unlock_ctx": unlock_ctx, "kv_speedup_ctx": speed_ctx,
        "kv_speedup_dtype": speed_dtype, "speedup_pct": speedup_pct,
        "baseline_decode_tok_s": base["decode_tok_s"],
        "baseline_hbm_GB": base["hbm_used_GB"],
        "baseline_bottleneck": base["bottleneck"],
    }


def _ctx_points(raw, serving_ctx: int) -> tuple[int, ...]:
    src = _int_list(raw, "ctx_points", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_CTX_POINTS if src is None else src)
    if 1 <= serving_ctx <= SERVING_MAX:
        vals.append(serving_ctx)
    return tuple(sorted(set(vals)))


def insight_quant(sc: Scenario, *, presets=None, compute_ratios=None, compute_preset=None,
                  kv_dtypes=None, ctx_points=None, speedup_pct: float = DEFAULT_SPEEDUP_PCT) -> dict:
    """Precision, low-precision TOPS and KV-dtype sweeps from evaluate().

    ``baseline`` is the scenario as configured. ``precision_sweep`` applies
    each curated (or user) preset through formats_override and re-evaluates.
    ``compute_ratio_sweep`` scales the chip MAC rates of the target preset's
    native low-precision formats. ``kv_precision_sweep`` varies KV dtype and
    decode context. A non-autoregressive model raises ValueError.
    """
    sc = _require_scenario(sc)
    model = get_model(sc.model)
    _require_model(model)
    chosen = _presets(presets)
    ratios = _ratio_list(compute_ratios)
    if 1.0 not in ratios:
        ratios = tuple(sorted(set(ratios) | {1.0}))
    target = _compute_preset(compute_preset, chosen)
    kvs = _dtype_list(kv_dtypes, "kv_dtypes", DEFAULT_KV_DTYPES)
    pct = _pct(speedup_pct, "speedup_pct")
    ctxs = _ctx_points(ctx_points, int(sc.serving.ctx))
    base_sc = sc.colocated()
    ev = _Eval()
    base_pt = _point(ev, base_sc)
    if base_pt["error"]:
        raise ValueError("baseline evaluate() failed")
    baseline = _baseline_row(base_sc, base_pt)
    sweep = []
    for preset in chosen:
        sweep.append(_preset_row(preset, _point(ev, _apply_preset(base_sc, preset)), baseline))
    target_sc = _apply_preset(base_sc, target)
    scaled = _native_lowp(base_sc.chip, target)
    ratio_pts = []
    one = None
    for ratio in ratios:
        chip = _scale_chip(base_sc.chip, scaled, ratio)
        pt = _point(ev, replace(target_sc, chip=chip))
        if ratio == 1.0 or one is None:
            one = pt
        ratio_pts.append((ratio, pt))
    if one is None:
        one = _point(ev, target_sc)
    ratio_rows = [_ratio_row(ratio, pt, one) for ratio, pt in ratio_pts]
    kv_rows = []
    for ctx in ctxs:
        bf16_pt = None
        ctx_rows = []
        for kv in kvs:
            pt = _point(ev, _apply_kv(base_sc, kv, ctx))
            ctx_rows.append((kv, pt))
            if kv == "bf16":
                bf16_pt = pt
        if bf16_pt is None:
            bf16_pt = _point(ev, _apply_kv(base_sc, "bf16", ctx))
        for kv, pt in ctx_rows:
            kv_rows.append(_kv_row(ctx, kv, pt, bf16_pt, bf16_pt["feasible"]))
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "batch": int(sc.serving.batch), "ctx": int(sc.serving.ctx),
        "prompt": int(sc.serving.prompt), "moe": bool(model.is_moe),
        "requested_phase": sc.serving.phase,
        "presets": [p.name for p in chosen],
        "compute_preset": target.name, "compute_ratios": list(ratios),
        "scaled_formats": list(scaled),
        "kv_dtypes": list(kvs), "ctx_points": list(ctxs), "speedup_pct": pct,
        "baseline": baseline, "precision_sweep": sweep,
        "compute_ratio_sweep": ratio_rows, "kv_precision_sweep": kv_rows,
        "summary": _summary(baseline, sweep, ratio_rows, kv_rows, pct, target.name),
        "evals": ev.n,
    }

