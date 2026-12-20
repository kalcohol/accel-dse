"""0.575: Cross-accelerator fleet benchmark and Pareto frontier insight.

Every TTFT, TPOT, token rate, HBM byte count and fits flag is an evaluate()
of the scenario after replacing chip, mem_id, link, mapping or layout.tp.
Nothing is fitted. Prefill TTFT is Result.ttft. Decode TPOT is Result.tpot.
Throughput is Result.throughput / Result.per_card of that decode evaluate().
HBM bytes are MemPlan.dram_need / dram_cap of the tighter stage. Auto TP is
the smallest power-of-two degree in {1, 2, 4, 8, 16, 32, 64} whose prefill
and decode evaluate() both fit. Energy uses energy_report() of the decode
evaluate(); $/1M tokens is eval_tco() of that same point, the power_tco
convention. Nameplate TDP is the published card TDP when the vendor prints
one; unpublished TDP stays null.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .budget import shoreline_report
from .catalog import get_model
from .dtypes import FormatSupport
from .energy import ENERGY_PRESETS, EnergyTable, apply_energy_preset, energy_report
from .energy_dse import COST_PRESETS
from .evaluate import evaluate
from .hardware import CHIPS, Chip, Link, default_mem
from .parallel import Layout
from .power_tco_insight import (DEFAULT_COST_PRESET, DEFAULT_ENERGY_PRESET,
                                DEFAULT_TCO_PRESET, DEFAULT_TDP_W)
from .refhw import REF_HW
from .scenario import SERVING_MAX, Scenario
from .tco import eval_tco

DEFAULT_MODEL = "qwen3-32b"
DEFAULT_FLEET = (
    "100T", "H100-like",
    "H100-SXM", "H200-SXM", "B200", "Rubin",
    "MI300X", "MI325X", "MI355X",
    "TPU-v6e", "Ascend-910C", "Trainium2",
)
TP_DEGREES = (1, 2, 4, 8, 16, 32, 64)
_MAX_CHIPS = 64
_TP_MAX = 64
_LAT_MAX = 1e7
_GIB = 1024.0 * 1024.0 * 1024.0
_COMPUTE_BOUNDS = ("MAC", "VECTOR", "FEED")
_MEMORY_BOUNDS = ("DRAM", "SLC")
_DTYPES = ("bf16", "fp16", "fp8", "int8", "int4", "nvfp4", "mxfp4")
_CDNA3 = FormatSupport(rates=(("bf16", 1.0), ("fp16", 1.0), ("fp8", 2.0), ("int8", 2.0)))
_CDNA4 = FormatSupport(rates=(("bf16", 1.0), ("fp16", 1.0), ("fp8", 2.0), ("int8", 2.0),
                              ("mxfp4", 4.0)))
_BLACKWELL = FormatSupport(rates=(("bf16", 1.0), ("fp16", 1.0), ("fp8", 2.0), ("int8", 2.0),
                                  ("nvfp4", 4.0), ("mxfp4", 4.0)))
_NPU = FormatSupport(rates=(("bf16", 1.0), ("fp16", 1.0), ("fp8", 2.0), ("int8", 2.0)))


@dataclass(frozen=True)
class FleetChip:
    name: str
    vendor: str
    chip: Chip
    mem_id: str | None
    link: Link | None
    mapping: str | None
    tdp_w: float | None
    tdp_src: str
    peak_bf16_tflops: float | None
    hbm_src: str
    note: str = ""


def _gpu_chip(name, sms, mac_per_sm, peak_tflops, fmts, l2_mib, lanes):
    rows, cols = 32, mac_per_sm // 32
    freq = peak_tflops * 1e12 / (2 * rows * cols * sms) / 1e9
    return Chip(name, freq, rows, cols, sms, formats=fmts, sram_mib=l2_mib,
                vector_lanes=lanes, instance_sched="cta", tile_io="dram",
                gemm_ceil_mul=True, gpu=True)


def _peak_chip(name, peak_tflops, engines, rows, cols, sram_mib, lanes, fmts):
    freq = peak_tflops * 1e12 / (2 * rows * cols * engines) / 1e9
    return Chip(name, freq, rows, cols, engines, formats=fmts, sram_mib=sram_mib,
                vector_lanes=lanes)


def _ref_entry(name: str, vendor: str, tdp_w: float | None, tdp_src: str) -> FleetChip:
    h = REF_HW[name]
    return FleetChip(name, vendor, h.chip, h.mem_id, h.link, "reconf", tdp_w, tdp_src,
                     h.peak_bf16_tflops, h.note, h.note)


def _preset_entry(name: str) -> FleetChip:
    chip = CHIPS[name]
    return FleetChip(name, "design", chip, default_mem(name), None, None, None,
                     "design preset: no published card TDP",
                     float(chip.peak_tflops_bf16),
                     "hardware.PRESET_MEM / default LPDDR pairing",
                     "catalog design preset")


# Extra fleet parts reuse the refhw peak-matching convention: MAC geometry is
# chosen so 2*R*C*E*f equals the cited dense BF16 peak. Unpublished TDP stays
# null (thermal.KNOWN_PARTS: third-party estimates are not used).
_MI325X = FleetChip(
    "MI325X", "AMD",
    _gpu_chip("MI325X", 304, 1024, 1307.4, _CDNA3, 32.0, 19456),
    "hbm3e_8s_8h32g_6000", Link(448.0, 3.0, ar_lat="rocm"), "reconf",
    1000.0, "AMD MI325X datasheet: 1000 W TBP",
    1307.4, "AMD MI325X datasheet: 256 GB HBM3E, 6 TB/s",
    "same 304 CU / BF16 1307.4 TFLOPS as MI300X; Infinity Cache not modelled")
_MI355X = FleetChip(
    "MI355X", "AMD",
    _gpu_chip("MI355X", 256, 1024, 2516.6, _CDNA4, 32.0, 16384),
    "hbm3e_8s_12h24g_7800", Link(537.6, 3.0, ar_lat="rocm"), "reconf",
    1400.0, "AMD MI355X datasheet: 1400 W TBP",
    2516.6, "AMD MI355X datasheet: 288 GB HBM3E, 8 TB/s",
    "256 CU, BF16 2.5166 PFLOPS dense; Infinity Cache not modelled")
_RUBIN = FleetChip(
    "Rubin", "NVIDIA",
    _gpu_chip("Rubin", 224, 4096, 4000.0, _BLACKWELL, 126.0, 28672),
    "hbm4_8s_12h24g_9400", Link(1500.0, 3.0, ar_lat="gpu"), "reconf",
    None, "NVIDIA Vera Rubin datasheet prints no per-GPU TDP",
    4000.0, "NVIDIA Vera Rubin NVL72: 288 GB HBM4, 19.2 TB/s; Superchip BF16 8 PF / 2",
    "SM count 224 is not on the NVIDIA datasheet; MAC geometry matches the 4000 TFLOPS peak")
_TPU_V6E = FleetChip(
    "TPU-v6e", "Google",
    _peak_chip("TPU-v6e", 918.0, 2, 256, 256, 64.0, 2048, _NPU),
    "hbm3_2s_8h16g_6400", Link(400.0, 3.0), "os",
    None, "Google publishes no TPU v6e card TDP",
    918.0, "Google Cloud TPU v6e: 32 GB HBM, 1638 GBps; HBM3 stand-in id",
    "2 MXU x 256x256 matched to 918 TFLOPS bf16")
_ASCEND_910C = FleetChip(
    "Ascend-910C", "Huawei",
    _peak_chip("Ascend-910C", 800.0, 32, 32, 32, 192.0, 4096, _NPU),
    "hbm3_4s_8h32g_6250", Link(196.0, 3.0), "os",
    None, "Huawei publishes no 910C datasheet TDP",
    800.0, "MODEL class table: Ascend 910C 800 TFLOPS / 3.2 TB/s; 128 GB HBM stand-in",
    "peak-matched NPU geometry; HBM2e modelled as HBM3 stand-in")
_TRAINIUM2 = FleetChip(
    "Trainium2", "AWS",
    _peak_chip("Trainium2", 667.0, 8, 64, 64, 224.0, 2048, _NPU),
    "hbm3_4s_8h24g_5800", Link(640.0, 3.0), "os",
    None, "AWS Neuron publishes no Trainium2 TDP",
    667.0, "AWS Neuron Trainium2: 667 BF16 TFLOPS, 96 GiB, 2.9 TB/s",
    "8 NeuronCore-v3; SBUF 224 MiB as sram_mib")

_EXTRA = {c.name: c for c in (_MI325X, _MI355X, _RUBIN, _TPU_V6E, _ASCEND_910C, _TRAINIUM2)}
_VENDOR_REF = {
    "H100-SXM": ("NVIDIA", 700.0, "NVIDIA H100 SXM 700 W"),
    "H200-SXM": ("NVIDIA", 700.0, "Dell XE9680: H200 SXM 700 W"),
    "H800-SXM": ("NVIDIA", 700.0, "H100-SXM die; 700 W class"),
    "B200": ("NVIDIA", 1000.0, "NVIDIA HGX B200 air 1000 W"),
    "MI300X": ("AMD", 750.0, "AMD MI300X 750 W TBP"),
    "A100-SXM-40GB": ("NVIDIA", 400.0, "NVIDIA A100 SXM 400 W"),
    "A100-SXM-80GB": ("NVIDIA", 400.0, "NVIDIA A100 SXM 400 W"),
}


def _build_registry() -> dict[str, FleetChip]:
    out: dict[str, FleetChip] = {}
    for name in CHIPS:
        out[name] = _preset_entry(name)
    for name, (vendor, tdp, src) in _VENDOR_REF.items():
        out[name] = _ref_entry(name, vendor, tdp, src)
    out.update(_EXTRA)
    return out


FLEET_CHIPS = _build_registry()
ALL_FLEET = tuple(sorted(FLEET_CHIPS))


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
            f"chip insight needs an autoregressive LLM (domain {model.domain!r})")
    params = int(model.params())
    if params <= 0:
        raise ValueError("chip insight needs a model with positive parameters")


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


def _alias_raw(a, b, name_a: str, name_b: str):
    if a is not None and b is not None and a != b:
        raise ValueError(f"{name_a} and {name_b} must match when both are set")
    return a if a is not None else b


def _alias_int(a, b, name_a: str, name_b: str, lo: int, hi: int) -> int | None:
    raw = _alias_raw(a, b, name_a, name_b)
    if raw is None:
        return None
    return _pos_int(raw, name_a, lo, hi)


def _opt_s(v, name: str) -> float | None:
    if v is None:
        return None
    return _pos_float(v, name, _LAT_MAX)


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


def _chip_ids(raw, fleet) -> tuple[str, ...]:
    if raw is not None and fleet is not None:
        raise ValueError("chips and fleet are alternatives -- set one")
    if fleet is not None:
        if not isinstance(fleet, str) or fleet not in ("all", "default"):
            raise ValueError("fleet must be 'all' or 'default'")
        return ALL_FLEET if fleet == "all" else DEFAULT_FLEET
    if raw is None:
        return DEFAULT_FLEET
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
        raise ValueError("chips must be a sequence of chip ids")
    if not raw or len(raw) > _MAX_CHIPS:
        raise ValueError(f"chips must have 1 to {_MAX_CHIPS} entries")
    out = []
    seen = set()
    for cid in raw:
        if not isinstance(cid, str) or not cid:
            raise ValueError("chips entries must be chip ids")
        if cid not in FLEET_CHIPS:
            raise ValueError(f"unknown chip {cid!r}")
        if cid in seen:
            continue
        seen.add(cid)
        out.append(cid)
    return tuple(out)


def _tp_spec(raw):
    if raw is None or raw == "auto":
        return "auto"
    if isinstance(raw, str):
        raise ValueError("tp must be 'auto' or an integer in [1, 64]")
    return _pos_int(raw, "tp", 1, _TP_MAX)


def _layout_tp(tp: int, moe: bool) -> Layout:
    if moe:
        return Layout(pp=1, tp=int(tp), dp=1, ep=int(tp), etp=1, sp=1, cp=1)
    return Layout(pp=1, tp=int(tp), dp=1, ep=1, etp=1, sp=1, cp=1)


def _bind_chip(sc: Scenario, entry: FleetChip, tp: int, moe: bool) -> Scenario:
    kw = {"chip": entry.chip, "layout": _layout_tp(tp, moe)}
    if entry.mem_id is not None:
        kw["mem_id"] = entry.mem_id
    if entry.link is not None:
        kw["link"] = entry.link
    if entry.mapping is not None:
        kw["mapping"] = entry.mapping
    return replace(sc, **kw)


def _phase_sc(sc: Scenario, phase: str, batch: int, prompt: int, out_len: int) -> Scenario:
    ctx = prompt if sc.serving.ctx < prompt else max(int(sc.serving.ctx), prompt)
    return replace(sc, serving=replace(sc.serving, phase=phase, batch=batch, ctx=ctx,
                                       prompt=prompt, out_len=out_len))


class _Eval:
    """evaluate() cache keyed by chip, TP and serving phase."""

    def __init__(self, base: Scenario, moe: bool):
        self.base = base
        self.moe = moe
        self.cache: dict = {}
        self.n = 0

    def run(self, entry: FleetChip, phase: str, batch: int, prompt: int, out_len: int,
            tp: int):
        key = (entry.name, phase, int(batch), int(prompt), int(out_len), int(tp))
        hit = self.cache.get(key)
        if hit is None:
            sc = _bind_chip(self.base, entry, tp, self.moe)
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


def _fits_pair(ev: _Eval, entry: FleetChip, batch: int, prompt: int, out_len: int,
               tp: int) -> bool:
    rd, err_d = ev.run(entry, "decode", batch, prompt, out_len, tp)
    rp, err_p = ev.run(entry, "prefill", batch, prompt, out_len, tp)
    return (rd is not None and rp is not None and err_d is None and err_p is None
            and bool(rd.fits) and bool(rp.fits))


def _auto_tp(ev: _Eval, entry: FleetChip, batch: int, prompt: int, out_len: int) -> int:
    last = TP_DEGREES[-1]
    for tp in TP_DEGREES:
        last = tp
        if _fits_pair(ev, entry, batch, prompt, out_len, tp):
            return tp
    return last


def _bound_kind(bound: str | None, fits: bool) -> str:
    if not fits:
        return "OOM"
    if bound == "LINK":
        return "comm"
    if bound in _MEMORY_BOUNDS:
        return "HBM-BW"
    if bound in _COMPUTE_BOUNDS:
        return "compute"
    return "compute" if bound is None else bound.lower()


def _energy_table(tdp_w: float | None) -> EnergyTable:
    tdp = DEFAULT_TDP_W if tdp_w is None else float(tdp_w)
    return EnergyTable.from_dict(apply_energy_preset(
        {"energy_preset": DEFAULT_ENERGY_PRESET, "tdp_W": tdp}))


def _tco_of(rd, table: EnergyTable) -> tuple[float | None, dict | None]:
    try:
        ed = energy_report(rd, table)
    except (ValueError, KeyError, TypeError):
        return None, None
    die = None
    try:
        die = shoreline_report(rd.scenario).get("die_mm2")
    except (ValueError, KeyError, TypeError):
        die = None
    spec = {"preset": DEFAULT_TCO_PRESET, "cost": DEFAULT_COST_PRESET}
    if spec["cost"] not in COST_PRESETS or DEFAULT_ENERGY_PRESET not in ENERGY_PRESETS:
        return None, ed
    try:
        tco = eval_tco(spec, scn=rd.scenario, r=rd, energy=ed, die_mm2=die,
                       unit=ed.get("unit") or "token")
    except ValueError:
        return None, ed
    usd = None if tco is None else _finite(tco.get("usd_per_Munit"))
    return usd, ed


def _point(ev: _Eval, entry: FleetChip, batch: int, prompt: int, out_len: int, tp: int,
           ttft_sla_s: float | None, tpot_sla_ms: float | None) -> dict:
    rd, err_d = ev.run(entry, "decode", batch, prompt, out_len, tp)
    rp, err_p = ev.run(entry, "prefill", batch, prompt, out_len, tp)
    err = err_d or err_p
    fits = (rd is not None and rp is not None and err is None
            and bool(rd.fits) and bool(rp.fits))
    hbm_need = hbm_cap = hbm_util = None
    if rd is not None:
        mem_d = _tight(rd).mem
        mem_p = _tight(rp).mem if rp is not None else mem_d
        tight = mem_p if (mem_p.dram_cap - mem_p.dram_need) < (mem_d.dram_cap - mem_d.dram_need) else mem_d
        hbm_need = _gib(tight.dram_need)
        hbm_cap = _gib(tight.dram_cap)
        hbm_util = _share(tight.dram_need, tight.dram_cap)
    tpot_ms = None if rd is None else _finite(rd.tpot * 1e3)
    ttft_s = None if rp is None else _finite(rp.ttft)
    tok_total = None if rd is None else _finite(rd.throughput)
    tok_chip = None if rd is None else _finite(rd.per_card)
    tdp = entry.tdp_w
    tdp_fleet = None if tdp is None else float(tdp) * float(tp)
    usd = None
    avg_w = None
    tok_w = None
    if rd is not None and err is None:
        table = _energy_table(tdp)
        usd, ed = _tco_of(rd, table)
        if ed is not None:
            avg_w = _finite(ed.get("avg_W_per_card"))
        watts = tdp if tdp is not None else avg_w
        if tok_chip is not None and watts is not None and watts > 0.0:
            tok_w = tok_chip / float(watts)
    if tdp is None:
        usd = None
    meets = None
    if ttft_sla_s is not None or tpot_sla_ms is not None:
        meets = bool(fits)
        if tpot_sla_ms is not None and (tpot_ms is None or tpot_ms > tpot_sla_ms):
            meets = False
        if ttft_sla_s is not None and (ttft_s is None or ttft_s > ttft_sla_s):
            meets = False
    bound = None if rd is None else rd.bound
    return {
        "chip": entry.name, "vendor": entry.vendor, "tp_used": int(tp),
        "n_chips": int(tp),
        "fits_hbm": fits, "feasible": fits, "oom": (rd is not None and not rd.fits)
        or (rp is not None and not rp.fits),
        "error": err,
        "hbm_used_gib": _finite(hbm_need), "hbm_need_gib": _finite(hbm_need),
        "hbm_cap_gib": _finite(hbm_cap), "hbm_util_pct": _finite(hbm_util),
        "ttft_s": ttft_s, "ttft_ms": None if ttft_s is None else ttft_s * 1e3,
        "tpot_ms": tpot_ms,
        "tok_per_s_total": tok_total, "tok_per_s_per_chip": tok_chip,
        "tdp_w": None if tdp is None else float(tdp),
        "tdp_w_fleet": _finite(tdp_fleet),
        "avg_W": avg_w,
        "tok_per_s_per_watt": _finite(tok_w),
        "cost_per_m_tok_usd": usd,
        "meets_sla": meets,
        "decode_bound": bound,
        "prefill_bound": None if rp is None else rp.bound,
        "dominant_bottleneck": _bound_kind(bound, fits),
        "peak_bf16_tflops": entry.peak_bf16_tflops,
        "tdp_src": entry.tdp_src, "hbm_src": entry.hbm_src,
        "warnings": ([] if rd is None else list(rd.warnings))
                    + ([] if rp is None else [w for w in rp.warnings
                                              if rd is None or w not in rd.warnings]),
    }


def _dominates_lat_thr(a: dict, b: dict) -> bool:
    if a["tpot_ms"] is None or b["tpot_ms"] is None:
        return False
    if a["tok_per_s_per_chip"] is None or b["tok_per_s_per_chip"] is None:
        return False
    better_or_eq = (a["tpot_ms"] <= b["tpot_ms"] + 1e-15
                    and a["tok_per_s_per_chip"] >= b["tok_per_s_per_chip"] - 1e-15)
    strict = (a["tpot_ms"] < b["tpot_ms"] - 1e-15
              or a["tok_per_s_per_chip"] > b["tok_per_s_per_chip"] + 1e-15)
    return better_or_eq and strict


def _cost_axis(row: dict) -> tuple[str, float | None, bool]:
    if row.get("cost_per_m_tok_usd") is not None:
        return "cost_per_m_tok_usd", row["cost_per_m_tok_usd"], False
    return "tok_per_s_per_watt", row.get("tok_per_s_per_watt"), True


def _dominates_lat_cost(a: dict, b: dict) -> bool:
    if a["tpot_ms"] is None or b["tpot_ms"] is None:
        return False
    _ka, va, max_a = _cost_axis(a)
    _kb, vb, max_b = _cost_axis(b)
    if va is None or vb is None or max_a != max_b:
        return False
    if max_a:
        better_or_eq = (a["tpot_ms"] <= b["tpot_ms"] + 1e-15 and va >= vb - 1e-15)
        strict = a["tpot_ms"] < b["tpot_ms"] - 1e-15 or va > vb + 1e-15
    else:
        better_or_eq = (a["tpot_ms"] <= b["tpot_ms"] + 1e-15 and va <= vb + 1e-15)
        strict = a["tpot_ms"] < b["tpot_ms"] - 1e-15 or va < vb - 1e-15
    return better_or_eq and strict


def _pareto(rows: list[dict], dominate) -> list[str]:
    feas = [r for r in rows if r.get("fits_hbm") and r.get("tpot_ms") is not None]
    front = []
    for a in feas:
        if any(dominate(b, a) for b in feas if b is not a):
            continue
        front.append(a["chip"])
    return front


def _winner(rows: list[dict], key: str, reverse: bool, pred=None) -> str | None:
    pool = [r for r in rows if r.get("fits_hbm") and r.get(key) is not None]
    if pred is not None:
        pool = [r for r in pool if pred(r)]
    if not pool:
        return None
    best = max(pool, key=lambda r: r[key]) if reverse else min(pool, key=lambda r: r[key])
    return best["chip"]


def _best_sla(rows: list[dict]) -> str | None:
    pool = [r for r in rows if r.get("meets_sla") and r.get("tpot_ms") is not None]
    if not pool:
        return None
    return min(pool, key=lambda r: (r["tpot_ms"], -float(r["tok_per_s_per_chip"] or 0.0),
                                    r["chip"]))["chip"]


def _ratio(num, den):
    if num is None or den is None or den == 0:
        return None
    return float(num) / float(den)


def _reference(rows: list[dict], ref_name: str | None) -> dict | None:
    if ref_name is None:
        return None
    ref = next((r for r in rows if r["chip"] == ref_name), None)
    if ref is None:
        return None
    comps = []
    for row in rows:
        comps.append({
            "chip": row["chip"],
            "tpot_speedup": _ratio(ref["tpot_ms"], row["tpot_ms"]),
            "throughput_ratio": _ratio(row["tok_per_s_per_chip"], ref["tok_per_s_per_chip"]),
            "tp_ratio": _ratio(row["tp_used"], ref["tp_used"]),
            "energy_ratio": _ratio(row["tok_per_s_per_watt"], ref["tok_per_s_per_watt"]),
            "cost_ratio": _ratio(row["cost_per_m_tok_usd"], ref["cost_per_m_tok_usd"]),
        })
    return {"chip": ref_name, "point": ref, "comparisons": comps}


def _summary(rows: list[dict], winners: dict, pareto_lt: list[str], pareto_lc: list[str],
             model_id: str, batch: int, prompt: int, out_len: int, tp_mode,
             ref_name: str | None) -> dict:
    feas = [r for r in rows if r.get("fits_hbm")]
    headline = (
        f"{model_id} fleet {len(rows)} chips batch {batch}: "
        f"{len(feas)} fit HBM, fastest TPOT {winners['fastest_tpot_chip'] or 'n/a'}, "
        f"Pareto latency/throughput {len(pareto_lt)}."
    )
    bits = [
        f"当前 {model_id}，batch {batch}，prompt {prompt}，gen {out_len}，"
        f"TP 模式 {tp_mode}，舰队 {len(rows)} 颗芯片，其中 {len(feas)} 颗 HBM 放得下。",
    ]
    if winners["fastest_tpot_chip"]:
        bits.append(f"最低 TPOT 芯片是 {winners['fastest_tpot_chip']}。")
    if winners["highest_throughput_per_chip"]:
        bits.append(f"单芯片吞吐最高的是 {winners['highest_throughput_per_chip']}。")
    if winners["most_energy_efficient_chip"]:
        bits.append(f"能效最高的是 {winners['most_energy_efficient_chip']}。")
    if winners["lowest_cost_chip"]:
        bits.append(f"每百万 token 成本最低的是 {winners['lowest_cost_chip']}。")
    else:
        bits.append("当前舰队没有可用的 TCO 成本（缺公开 TDP 或封装成本）。")
    if winners["best_sla_chip"]:
        bits.append(f"满足 SLA 且 TPOT 最低的是 {winners['best_sla_chip']}。")
    elif any(r.get("meets_sla") is not None for r in rows):
        bits.append("给定 SLA 下没有芯片同时满足 TTFT / TPOT 与 HBM 容量。")
    else:
        bits.append("未给出 TTFT / TPOT SLA。")
    bits.append(
        f"延迟-吞吐 Pareto 前沿：{', '.join(pareto_lt) or '无'}。"
        f"延迟-成本 Pareto 前沿：{', '.join(pareto_lc) or '无'}。")
    oom = [r["chip"] for r in rows if not r.get("fits_hbm")]
    if oom:
        bits.append(f"HBM 放不下的芯片：{', '.join(oom)}。可提高 TP 或换更大 HBM。")
    comm = [r["chip"] for r in feas if r.get("dominant_bottleneck") == "comm"]
    if comm:
        bits.append(f"通信主导的芯片：{', '.join(comm)}。可核对 TP 互连或降低 TP。")
    mem = [r["chip"] for r in feas if r.get("dominant_bottleneck") == "HBM-BW"]
    if mem:
        bits.append(f"HBM 带宽主导的芯片：{', '.join(mem)}。可降低 KV / 权重流量或换更高带宽 HBM。")
    if ref_name:
        bits.append(f"对照芯片为 {ref_name}，相对加速、TP、能效与成本比见 reference_chip。")
    rec = "".join(bits)
    recs = [
        {"kind": "fastest_tpot", "chip": winners["fastest_tpot_chip"], "text": bits[1]
         if winners["fastest_tpot_chip"] else bits[0]},
        {"kind": "throughput", "chip": winners["highest_throughput_per_chip"],
         "text": next((b for b in bits if "单芯片吞吐" in b), bits[0])},
        {"kind": "energy", "chip": winners["most_energy_efficient_chip"],
         "text": next((b for b in bits if "能效最高" in b), bits[0])},
        {"kind": "cost", "chip": winners["lowest_cost_chip"],
         "text": next((b for b in bits if "成本" in b), bits[0])},
        {"kind": "pareto", "chips": list(pareto_lt),
         "text": next((b for b in bits if "Pareto" in b), bits[0])},
    ]
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "feasible_chips": len(feas), "fleet_chips": len(rows),
        "fastest_tpot_chip": winners["fastest_tpot_chip"],
        "highest_throughput_per_chip": winners["highest_throughput_per_chip"],
        "most_energy_efficient_chip": winners["most_energy_efficient_chip"],
        "lowest_cost_chip": winners["lowest_cost_chip"],
        "best_sla_chip": winners["best_sla_chip"],
        "pareto_latency_vs_throughput": list(pareto_lt),
        "pareto_latency_vs_cost": list(pareto_lc),
        "recommendations": recs,
    }


def compute_chip_insight(sc: Scenario, *, chips=None, fleet=None, tp=None,
                         dtype=None, batch=None, batch_size=None,
                         prompt_len=None, gen_len=None, output_len=None,
                         ttft_sla_s=None, tpot_sla_ms=None, max_ttft_ms=None,
                         max_tpot_ms=None, reference_chip=None) -> dict:
    """Cross-accelerator fleet sweep, auto TP and Pareto fronts from evaluate().

    Every reported TTFT, TPOT, token rate, HBM byte count and fits flag is
    evaluate() of the same scenario after replacing chip / memory / link /
    layout.tp. Prefill and decode are separate evaluate() calls. Unknown
    models, non-autoregressive models, unknown chips and non-positive
    parameters raise ValueError.
    """
    sc = _require_scenario(sc)
    model = _load_model(sc.model)
    _require_model(model)
    batch_v = _alias_int(batch, batch_size, "batch", "batch_size", 1, SERVING_MAX)
    prompt = None if prompt_len is None else _pos_int(prompt_len, "prompt_len", 1, SERVING_MAX)
    out_len = _alias_int(gen_len, output_len, "gen_len", "output_len", 1, SERVING_MAX)
    dtype_v = _dtype_name(dtype)
    tp_mode = _tp_spec(tp)
    chip_ids = _chip_ids(chips, fleet)
    sla_ttft = _opt_s(ttft_sla_s, "ttft_sla_s")
    sla_tpot = _opt_ms(_alias_raw(tpot_sla_ms, max_tpot_ms, "tpot_sla_ms", "max_tpot_ms"),
                       "tpot_sla_ms")
    if max_ttft_ms is not None:
        alt = _opt_ms(max_ttft_ms, "max_ttft_ms")
        if sla_ttft is not None and abs(sla_ttft * 1e3 - alt) > 1e-9:
            raise ValueError("ttft_sla_s and max_ttft_ms must match when both are set")
        if sla_ttft is None:
            sla_ttft = alt / 1e3
    if reference_chip is not None:
        if not isinstance(reference_chip, str) or reference_chip not in FLEET_CHIPS:
            raise ValueError(f"unknown chip {reference_chip!r}")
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
    sc = _apply_dtype(sc, dtype_v)
    _pos_int(int(sc.serving.batch), "batch", 1, SERVING_MAX)
    _pos_int(int(sc.serving.prompt), "prompt_len", 1, SERVING_MAX)
    _pos_int(int(sc.serving.out_len), "gen_len", 1, SERVING_MAX)
    moe = bool(model.is_moe)
    ev = _Eval(sc, moe)
    b0 = int(sc.serving.batch)
    p0 = int(sc.serving.prompt)
    o0 = int(sc.serving.out_len)
    rows = []
    for cid in chip_ids:
        entry = FLEET_CHIPS[cid]
        tp_used = _auto_tp(ev, entry, b0, p0, o0) if tp_mode == "auto" else int(tp_mode)
        rows.append(_point(ev, entry, b0, p0, o0, tp_used, sla_ttft, sla_tpot))
    pareto_lt = _pareto(rows, _dominates_lat_thr)
    pareto_lc = _pareto(rows, _dominates_lat_cost)
    winners = {
        "fastest_tpot_chip": _winner(rows, "tpot_ms", False),
        "highest_throughput_per_chip": _winner(rows, "tok_per_s_per_chip", True),
        "most_energy_efficient_chip": _winner(rows, "tok_per_s_per_watt", True),
        "lowest_cost_chip": _winner(rows, "cost_per_m_tok_usd", False),
        "best_sla_chip": _best_sla(rows),
    }
    ref_name = reference_chip
    if ref_name is None:
        if sc.chip.name in chip_ids:
            ref_name = sc.chip.name
        elif sc.chip.name in FLEET_CHIPS:
            ref_name = sc.chip.name
        else:
            ref_name = chip_ids[0]
    if ref_name not in {r["chip"] for r in rows}:
        entry = FLEET_CHIPS[ref_name]
        tp_used = _auto_tp(ev, entry, b0, p0, o0) if tp_mode == "auto" else int(tp_mode)
        ref_row = _point(ev, entry, b0, p0, o0, tp_used, sla_ttft, sla_tpot)
        ref_rows = rows + [ref_row]
    else:
        ref_rows = rows
    reference = _reference(ref_rows, ref_name)
    summary = _summary(rows, winners, pareto_lt, pareto_lc, sc.model, b0, p0, o0,
                       tp_mode, ref_name)
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "mapping": sc.mapping, "fleet": True,
        "batch": b0, "ctx": int(sc.serving.ctx), "prompt": p0, "prompt_len": p0,
        "output_len": o0, "gen_len": o0, "out_len": o0,
        "dtype": dtype_v or model.act_fmt, "tp": tp_mode,
        "chips": list(chip_ids),
        "fleet_mode": "all" if fleet == "all" else ("default" if chips is None else "custom"),
        "ttft_sla_s": sla_ttft, "tpot_sla_ms": sla_tpot,
        "reference_chip": reference,
        "results": rows, "fleet_results": rows,
        "pareto_latency_vs_throughput": pareto_lt,
        "pareto_latency_vs_cost": pareto_lc,
        "fastest_tpot_chip": winners["fastest_tpot_chip"],
        "highest_throughput_per_chip": winners["highest_throughput_per_chip"],
        "most_energy_efficient_chip": winners["most_energy_efficient_chip"],
        "lowest_cost_chip": winners["lowest_cost_chip"],
        "best_sla_chip": winners["best_sla_chip"],
        "summary": summary, "summary_zh": summary["summary_zh"],
        "recommendations": summary["recommendations"],
        "evals": ev.n,
        "basis": ("evaluate() after chip / mem_id / link / mapping / layout.tp "
                  "replacement; TTFT from prefill Result.ttft; TPOT from decode "
                  "Result.tpot; HBM from MemPlan; auto TP is the minimum fitting "
                  "power-of-two evaluate() predicate; energy_report() + eval_tco() "
                  "for tok/s/W and $/1M tok; no fitted fleet formula"),
        "catalog_chips": list(ALL_FLEET),
        "chips_available": list(ALL_FLEET),
    }


insight_chip = compute_chip_insight
chip_insight = compute_chip_insight

