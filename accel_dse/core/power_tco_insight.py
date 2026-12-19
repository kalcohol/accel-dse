"""0.559: Power, energy efficiency (J/tok, tok/s/W) and TCO cost insight.

Every latency, token rate, watt, joule and dollar is an evaluate() plus the
engine energy_report() / eval_tco() of that same point. Nothing is fitted.
Decode J/tok and W/card are energy_report() of the decode evaluate().
Prefill J/prompt-token is energy_report() of the prefill evaluate().
$/1M tokens is eval_tco() at the decode operating point. TDP utilisation
is avg_W_per_card / tdp_W of that energy report. Frequency points replace
chip.freq_ghz and re-run the same three engine calls.
"""
from __future__ import annotations

import math
from dataclasses import fields, replace

from .budget import shoreline_report
from .catalog import get_model
from .energy import ENERGY_PRESETS, EnergyTable, apply_energy_preset, energy_report
from .energy_dse import COST_PRESETS
from .evaluate import evaluate
from .hardware import CHIPS
from .scenario import SERVING_MAX, Scenario
from .tco import EVAL_KEYS, TCO_PRESETS, eval_tco, tco_params

DEFAULT_MODEL = "qwen3-8b"
DEFAULT_BATCHES = (1, 2, 4, 8, 16, 32, 64)
DEFAULT_FREQ_SCALES = (0.5, 0.75, 1.0, 1.25)
DEFAULT_ENERGY_PRESET = "tpuv4i_7nm"
DEFAULT_TDP_W = 700.0
DEFAULT_TCO_PRESET = "accel_2026"
DEFAULT_COST_PRESET = "n5_cowos_s"
DEFAULT_ELECTRICITY = (0.0546, 0.0891, 0.1385)
DEFAULT_UTILS = (0.5, 0.75, 1.0)
DEFAULT_LIFE_YEARS = (4.0, 5.0, 6.0)
_MAX_LIST = 64
_FREQ_SCALE_MAX = 8.0
_TDP_MAX = 1e5
_KWH_MAX = 10.0
_LIFE_MAX = 30.0
_TDP_SRC = ("700 W: H100 SXM TDP cited by the tpuv4i_7nm idle_frac_tdp preset "
            "(energy.py); a product choice, override with tdp_W")


def _require_scenario(sc) -> Scenario:
    if not isinstance(sc, Scenario):
        raise ValueError("scenario must be a Scenario")
    return sc


def _require_model(model) -> None:
    if model.domain not in ("llm", "vlm") or not model.kv_cache:
        raise ValueError(f"power tco insight needs an autoregressive LLM (domain {model.domain!r})")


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


def _opt_ms(v, name: str) -> float | None:
    if v is None:
        return None
    return _pos_float(v, name, 1e9)


def _util(v, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be a finite number in (0, 1]")
    x = float(v)
    if not 0.0 < x <= 1.0:
        raise ValueError(f"{name} must be a finite number in (0, 1]")
    return x


def _batch_grid(batches, batch_sizes, serving_batch: int) -> tuple[int, ...]:
    raw = _alias_raw(batches, batch_sizes, "batches", "batch_sizes")
    src = _int_list(raw, "batches", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_BATCHES if src is None else src)
    if 1 <= serving_batch <= SERVING_MAX:
        vals.append(serving_batch)
    return tuple(sorted(set(vals)))


def _freq_grid(freq_scales, freq_ghz_list, baseline_ghz: float) -> tuple[float, ...]:
    if freq_scales is not None and freq_ghz_list is not None:
        raise ValueError("freq_scales and freq_ghz_list are alternatives -- set one")
    vals: list[float] = []
    if freq_ghz_list is not None:
        parsed = _float_list(freq_ghz_list, "freq_ghz_list", 64.0, _MAX_LIST)
        vals.extend(parsed)
    else:
        scales = _float_list(freq_scales, "freq_scales", _FREQ_SCALE_MAX, _MAX_LIST)
        use = DEFAULT_FREQ_SCALES if scales is None else tuple(scales)
        for scale in use:
            ghz = baseline_ghz * float(scale)
            if not 0.0 < ghz <= 64.0:
                raise ValueError("freq_scales produce a clock outside (0, 64] GHz")
            vals.append(ghz)
    vals.append(float(baseline_ghz))
    out = tuple(sorted({round(v, 9) for v in vals}))
    if not out:
        raise ValueError("freq sweep must have at least one clock")
    return out


def _power_caps(raw) -> tuple[float, ...] | None:
    parsed = _float_list(raw, "power_caps", _TDP_MAX, _MAX_LIST)
    if parsed is None:
        return None
    return tuple(sorted(set(parsed)))


def _kwh_grid(raw) -> tuple[float, ...]:
    parsed = _float_list(raw, "electricity_prices", _KWH_MAX, _MAX_LIST)
    use = DEFAULT_ELECTRICITY if parsed is None else tuple(parsed)
    return tuple(sorted(set(use)))


def _util_grid(raw) -> tuple[float, ...]:
    if raw is None:
        return DEFAULT_UTILS
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError("utils must be a sequence of numbers")
    if not raw or len(raw) > _MAX_LIST:
        raise ValueError(f"utils must have 1 to {_MAX_LIST} entries")
    return tuple(sorted({_util(v, "utils entry") for v in raw}))


def _life_grid(raw) -> tuple[float, ...]:
    parsed = _float_list(raw, "life_years_list", _LIFE_MAX, _MAX_LIST)
    use = DEFAULT_LIFE_YEARS if parsed is None else tuple(parsed)
    return tuple(sorted(set(use)))


def _resolve_table(energy_table, energy_preset, tdp_W) -> tuple[EnergyTable, str, float]:
    tdp = DEFAULT_TDP_W if tdp_W is None else _pos_float(tdp_W, "tdp_W", _TDP_MAX)
    preset = DEFAULT_ENERGY_PRESET if energy_preset is None else energy_preset
    if not isinstance(preset, str) or preset not in ENERGY_PRESETS:
        raise ValueError(f"energy_preset must be one of {sorted(ENERGY_PRESETS)}")
    if energy_table is None:
        table = EnergyTable.from_dict(apply_energy_preset({"energy_preset": preset, "tdp_W": tdp}))
        return table, preset, tdp
    if isinstance(energy_table, EnergyTable):
        d = {f.name: getattr(energy_table, f.name) for f in fields(EnergyTable)
             if getattr(energy_table, f.name) is not None}
        if energy_table.pJ_mac is None:
            d["energy_preset"] = preset
        if d.get("tdp_W") is None:
            d["tdp_W"] = tdp
        if "energy_preset" in d:
            d = apply_energy_preset(d)
        table = EnergyTable.from_dict({k: v for k, v in d.items() if k != "energy_preset"})
        used_tdp = float(table.tdp_W) if table.tdp_W is not None else tdp
        return table, preset, used_tdp
    if isinstance(energy_table, dict):
        d = dict(energy_table)
        if "energy_preset" not in d and (energy_preset is not None or d.get("pJ_mac") is None):
            d["energy_preset"] = preset
        if d.get("tdp_W") is None:
            d["tdp_W"] = tdp
        pid = d.get("energy_preset", preset)
        if "energy_preset" in d:
            d = apply_energy_preset(d)
        table = EnergyTable.from_dict(d)
        used_tdp = float(table.tdp_W) if table.tdp_W is not None else tdp
        return table, pid, used_tdp
    raise ValueError("energy_table must be an EnergyTable, an object, or null")


def _resolve_tco(tco, usd_per_kWh, util, life_years, pkg_usd, cost) -> dict:
    spec: dict = {}
    if tco is None:
        spec["preset"] = DEFAULT_TCO_PRESET
    elif isinstance(tco, str):
        spec["preset"] = tco
    elif isinstance(tco, dict):
        spec.update(tco)
    else:
        raise ValueError("tco must be a preset name or an object")
    if usd_per_kWh is not None:
        spec["usd_per_kWh"] = _pos_float(usd_per_kWh, "usd_per_kWh", _KWH_MAX)
    if util is not None:
        spec["util"] = _util(util, "util")
    if life_years is not None:
        spec["life_years"] = _pos_float(life_years, "life_years", _LIFE_MAX)
    if pkg_usd is not None:
        if isinstance(pkg_usd, bool) or not isinstance(pkg_usd, (int, float)) or not math.isfinite(float(pkg_usd)):
            raise ValueError("pkg_usd must be a finite number >= 0")
        if not 0.0 <= float(pkg_usd) < 1e8:
            raise ValueError("pkg_usd must be a finite number in [0, 1e8)")
        spec["pkg_usd"] = float(pkg_usd)
    if cost is not None:
        spec["cost"] = cost
    if spec.get("pkg_usd") is None and spec.get("cost") is None:
        spec["cost"] = DEFAULT_COST_PRESET
    if isinstance(spec.get("cost"), str) and spec["cost"] not in COST_PRESETS:
        raise ValueError(f"cost must be a preset name ({sorted(COST_PRESETS)}) or an object")
    tco_params({k: v for k, v in spec.items() if k not in EVAL_KEYS})
    return spec


def _phase_sc(sc: Scenario, phase: str, batch: int, ctx: int, prompt: int, out_len: int,
              freq_ghz: float | None = None) -> Scenario:
    ctx_use = ctx if ctx >= prompt else prompt
    chip = sc.chip if freq_ghz is None else replace(sc.chip, freq_ghz=float(freq_ghz))
    return replace(sc, chip=chip, serving=replace(sc.serving, phase=phase, batch=batch, ctx=ctx_use,
                                                  prompt=prompt, out_len=out_len))


class _Eval:
    """evaluate() + energy_report() + eval_tco() cache."""

    def __init__(self, base: Scenario, table: EnergyTable, tco_spec: dict, tdp_W: float):
        self.base = base
        self.table = table
        self.tco_spec = tco_spec
        self.tdp_W = tdp_W
        self.cache: dict = {}
        self.n = 0

    def run(self, batch: int, ctx: int, prompt: int, out_len: int, freq_ghz: float,
            tco_over: dict | None = None, cap_W: float | None = None):
        over_key = None if tco_over is None else tuple(sorted(tco_over.items()))
        key = (int(batch), int(ctx), int(prompt), int(out_len), float(freq_ghz), over_key,
               None if cap_W is None else float(cap_W))
        hit = self.cache.get(key)
        if hit is None:
            hit = self._compute(batch, ctx, prompt, out_len, freq_ghz, tco_over, cap_W)
            self.cache[key] = hit
            self.n += 2
        return hit

    def _compute(self, batch, ctx, prompt, out_len, freq_ghz, tco_over, cap_W):
        try:
            sc_d = _phase_sc(self.base, "decode", batch, ctx, prompt, out_len, freq_ghz)
            sc_p = _phase_sc(self.base, "prefill", batch, ctx, prompt, out_len, freq_ghz)
            rd = evaluate(sc_d)
            rp = evaluate(sc_p)
        except ValueError as exc:
            return {"error": str(exc), "feasible": False}
        table = self.table
        power_cap = cap_W is not None
        ed = energy_report(rd, table, power_cap=power_cap, cap_W=cap_W)
        ep = energy_report(rp, table, power_cap=power_cap, cap_W=cap_W)
        spec = dict(self.tco_spec)
        if tco_over:
            spec.update(tco_over)
        die = None
        try:
            die = shoreline_report(sc_d).get("die_mm2")
        except (ValueError, KeyError, TypeError):
            die = rd.shoreline.get("die_mm2")
        tco = None
        tco_err = None
        if ed.get("J_per_unit") is not None:
            try:
                tco = eval_tco(spec, scn=sc_d, r=rd, energy=ed, die_mm2=die,
                               unit=ed.get("unit") or "token")
            except ValueError as exc:
                tco_err = str(exc)
        feasible = bool(rd.fits and rp.fits and rd.stages and rp.stages)
        return {
            "error": None, "feasible": feasible, "rd": rd, "rp": rp,
            "ed": ed, "ep": ep, "tco": tco, "tco_err": tco_err, "die_mm2": die,
            "scn": sc_d,
        }


def _share_split(tco: dict | None) -> dict:
    empty = {"capex_share": None, "opex_share": None, "usd_per_M_capex": None,
             "usd_per_M_opex": None, "share": None}
    if not tco or tco.get("usd_per_Munit") is None:
        return empty
    share = tco.get("share") or {}
    capex = float(share.get("package", 0.0)) + float(share.get("memory", 0.0)) + float(share.get("system", 0.0))
    opex = float(share.get("energy", 0.0))
    usd = float(tco["usd_per_Munit"])
    return {
        "capex_share": capex, "opex_share": opex,
        "usd_per_M_capex": usd * capex, "usd_per_M_opex": usd * opex,
        "share": share,
    }


def _breakdown(ed: dict | None) -> dict | None:
    if not ed:
        return None
    br = ed.get("breakdown")
    if not isinstance(br, dict):
        return None
    groups = br.get("J") or {}
    return {
        "J": dict(groups),
        "share": dict(br.get("share") or {}),
        "total": br.get("total"),
        "mac": groups.get("mac"),
        "vec": groups.get("vec"),
        "sram": groups.get("sram"),
        "dram": groups.get("dram"),
        "io": groups.get("io"),
        "clock": groups.get("clock"),
        "static": groups.get("static"),
        "compute": (None if groups.get("mac") is None else
                    float(groups.get("mac") or 0.0) + float(groups.get("vec") or 0.0)),
        "hbm": groups.get("dram"),
        "interconnect": (None if groups.get("io") is None else
                         float(groups.get("io") or 0.0) + float(groups.get("noc") or 0.0)
                         + float(groups.get("wire") or 0.0)),
        "static_clock": (None if groups.get("static") is None else
                         float(groups.get("static") or 0.0) + float(groups.get("clock") or 0.0)),
    }


def _point_row(hit: dict, batch: int, ctx: int, prompt: int, out_len: int, freq_ghz: float,
               tdp_W: float, max_tpot_ms: float | None, max_ttft_ms: float | None) -> dict:
    if hit.get("error") or hit.get("rd") is None:
        return {
            "batch": batch, "ctx": ctx, "prompt": prompt, "out_len": out_len,
            "freq_ghz": freq_ghz, "feasible": False, "error": hit.get("error"),
            "tpot_ms": None, "ttft_ms": None, "decode_tok_s": None, "prefill_tok_s": None,
            "avg_W": None, "tdp_util_pct": None, "energy_j_per_tok": None,
            "energy_mJ_per_tok": None, "tok_s_per_W": None, "usd_per_Mtok": None,
            "sla_ok": False,
        }
    rd, rp, ed, ep, tco = hit["rd"], hit["rp"], hit["ed"], hit["ep"], hit["tco"]
    cards = int(rd.scenario.layout.cards)
    watts = _finite(ed.get("avg_W_per_card"))
    j = _finite(ed.get("J_per_unit"))
    j_pre = _finite(ep.get("J_per_unit"))
    tok = _finite(rd.throughput)
    tok_w = None
    if tok is not None and watts is not None and watts > 0.0 and cards > 0:
        tok_w = tok / (watts * cards)
    tdp_pct = None
    if watts is not None and tdp_W > 0.0:
        tdp_pct = watts / tdp_W * 100.0
    tpot_ms = _finite(rd.tpot * 1e3)
    ttft_ms = _finite(rp.ttft * 1e3)
    sla_ok = bool(hit["feasible"])
    if max_tpot_ms is not None and (tpot_ms is None or tpot_ms > max_tpot_ms):
        sla_ok = False
    if max_ttft_ms is not None and (ttft_ms is None or ttft_ms > max_ttft_ms):
        sla_ok = False
    split = _share_split(tco)
    usd = None if tco is None else _finite(tco.get("usd_per_Munit"))
    req_j = None
    if j is not None and j_pre is not None and out_len > 0:
        req_j = (j_pre * prompt + j * out_len) / out_len
    pc = ed.get("power_cap") if isinstance(ed.get("power_cap"), dict) else None
    return {
        "batch": int(batch), "ctx": int(ctx), "prompt": int(prompt), "out_len": int(out_len),
        "freq_ghz": float(freq_ghz),
        "freq_scale": None,
        "feasible": bool(hit["feasible"]),
        "oom": (not rd.fits) or (not rp.fits),
        "error": None,
        "tpot_ms": tpot_ms, "ttft_ms": ttft_ms,
        "decode_tok_s": tok, "prefill_tok_s": _finite(rp.throughput),
        "tok_s_per_chip": _finite(rd.per_card),
        "decode_bound": rd.bound, "prefill_bound": rp.bound,
        "avg_W": watts, "prefill_avg_W": _finite(ep.get("avg_W_per_card")),
        "tdp_W": tdp_W, "tdp_util_pct": _finite(tdp_pct),
        "energy_j_per_tok": j, "energy_mJ_per_tok": None if j is None else j * 1e3,
        "prefill_j_per_prompt_tok": j_pre,
        "request_j_per_out_tok": _finite(req_j),
        "tok_s_per_W": _finite(tok_w),
        "tok_s_per_pkg_W": None if tco is None else _finite(tco.get("units_per_s_per_W")),
        "usd_per_Mtok": usd,
        "usd_per_M_capex": split["usd_per_M_capex"],
        "usd_per_M_opex": split["usd_per_M_opex"],
        "capex_share": split["capex_share"], "opex_share": split["opex_share"],
        "tco_share": split["share"],
        "pkg_W": None if tco is None else _finite(tco.get("pkg_W")),
        "breakdown": _breakdown(ed),
        "prefill_breakdown": _breakdown(ep),
        "sla_ok": sla_ok,
        "power_cap": None if pc is None else {
            "capped": pc.get("capped"), "P_needed_W": pc.get("P_needed_W"),
            "tdp_W": pc.get("tdp_W"), "throughput_factor": pc.get("throughput_factor"),
            "feasible": pc.get("feasible"), "error": pc.get("error"),
        },
        "tco_missing": None if tco is None else tco.get("missing"),
        "tco_error": hit.get("tco_err"),
    }


def _sla_pool(rows: list[dict]) -> list[dict]:
    ok = [r for r in rows if r.get("feasible") and r.get("sla_ok")
          and r.get("energy_j_per_tok") is not None]
    if ok:
        return ok
    return [r for r in rows if r.get("feasible") and r.get("energy_j_per_tok") is not None]


def _best_energy(rows: list[dict]) -> dict | None:
    pool = _sla_pool(rows)
    if not pool:
        return None
    return min(pool, key=lambda r: (r["energy_j_per_tok"], -float(r["decode_tok_s"] or 0.0), r["batch"]))


def _best_cost(rows: list[dict]) -> dict | None:
    pool = [r for r in _sla_pool(rows) if r.get("usd_per_Mtok") is not None]
    if not pool:
        return None
    return min(pool, key=lambda r: (r["usd_per_Mtok"], r["energy_j_per_tok"], r["batch"]))


def _pareto(rows: list[dict]) -> None:
    feas = [r for r in rows if r.get("feasible") and r.get("tpot_ms") is not None
            and r.get("tok_s_per_W") is not None and r.get("usd_per_Mtok") is not None]
    for row in rows:
        row["pareto_optimal"] = False
    for a in feas:
        dominated = False
        for b in feas:
            if b is a:
                continue
            better_or_eq = (b["tpot_ms"] <= a["tpot_ms"] + 1e-15
                            and b["tok_s_per_W"] >= a["tok_s_per_W"] - 1e-15
                            and b["usd_per_Mtok"] <= a["usd_per_Mtok"] + 1e-15)
            strict = (b["tpot_ms"] < a["tpot_ms"] - 1e-15
                      or b["tok_s_per_W"] > a["tok_s_per_W"] + 1e-15
                      or b["usd_per_Mtok"] < a["usd_per_Mtok"] - 1e-15)
            if better_or_eq and strict:
                dominated = True
                break
        a["pareto_optimal"] = not dominated


def _sens_row(kind: str, value: float, hit: dict, tdp_W: float, batch: int, ctx: int,
              prompt: int, out_len: int, freq: float, max_tpot, max_ttft) -> dict:
    row = _point_row(hit, batch, ctx, prompt, out_len, freq, tdp_W, max_tpot, max_ttft)
    return {
        "kind": kind, "value": value,
        "usd_per_Mtok": row["usd_per_Mtok"],
        "usd_per_M_capex": row["usd_per_M_capex"],
        "usd_per_M_opex": row["usd_per_M_opex"],
        "capex_share": row["capex_share"], "opex_share": row["opex_share"],
        "avg_W": row["avg_W"], "energy_j_per_tok": row["energy_j_per_tok"],
        "decode_tok_s": row["decode_tok_s"], "tok_s_per_W": row["tok_s_per_W"],
        "tco_share": row["tco_share"],
    }


def _summary(base: dict, batch_rows: list[dict], freq_rows: list[dict],
             energy_knee: dict | None, cost_knee: dict | None, tdp_W: float) -> dict:
    headline = (
        f"Decode {_fmt(base['decode_tok_s'])} tok/s at {_fmt(base['avg_W'])} W "
        f"({_fmt(base['tdp_util_pct'])}% of { _fmt(tdp_W)} W TDP), "
        f"{_fmt(base['energy_j_per_tok'])} J/tok, {_fmt(base['usd_per_Mtok'])} $/1M tok."
    )
    bits = [
        f"当前 decode 吞吐 {_fmt(base['decode_tok_s'])} tok/s，平均功耗 {_fmt(base['avg_W'])} W，"
        f"TDP 利用率 {_fmt(base['tdp_util_pct'])}%，能耗 {_fmt(base['energy_j_per_tok'])} J/tok，"
        f"能效 {_fmt(base['tok_s_per_W'])} tok/s/W。",
        f"TCO {_fmt(base['usd_per_Mtok'])} $/1M tok，其中 CapEx {_fmt(base['usd_per_M_capex'])}、"
        f"OpEx {_fmt(base['usd_per_M_opex'])}。",
    ]
    if energy_knee is not None:
        bits.append(
            f"能耗最优 batch 约 {energy_knee['batch']}："
            f"{_fmt(energy_knee['energy_j_per_tok'])} J/tok，"
            f"{_fmt(energy_knee['tok_s_per_W'])} tok/s/W。")
    if cost_knee is not None:
        bits.append(
            f"成本最优 batch 约 {cost_knee['batch']}："
            f"{_fmt(cost_knee['usd_per_Mtok'])} $/1M tok。")
    if energy_knee is not None and cost_knee is not None and energy_knee["batch"] != cost_knee["batch"]:
        bits.append("能耗最优与成本最优 batch 不一致：静态功耗摊销和 CapEx 摊销的拐点不同，需按 SLA 再选。")
    elif energy_knee is not None:
        bits.append("在扫描范围内，加大 batch 同时摊薄静态能耗与封装 CapEx，直到 SLA 或容量先碰到上限。")
    feas_f = [r for r in freq_rows if r.get("feasible") and r.get("usd_per_Mtok") is not None]
    if len(feas_f) >= 2:
        lo = min(feas_f, key=lambda r: r["freq_ghz"])
        hi = max(feas_f, key=lambda r: r["freq_ghz"])
        if (lo["avg_W"] is not None and hi["avg_W"] is not None and lo["avg_W"] < hi["avg_W"]
                and lo["usd_per_M_opex"] is not None and hi["usd_per_M_opex"] is not None
                and lo["usd_per_M_opex"] < hi["usd_per_M_opex"]):
            bits.append(
                f"降频到 {_fmt(lo['freq_ghz'])} GHz 把功耗从 {_fmt(hi['avg_W'])} W 降到 "
                f"{_fmt(lo['avg_W'])} W，OpEx 下降；若吞吐同步下降，CapEx 摊销会抬高 $/1M tok。")
        else:
            bits.append("频率扫描上功耗与吞吐一起变化，需对照 Pareto 前沿上的 TPOT、tok/s/W 和 $/1M tok。")
    br = base.get("breakdown") or {}
    if br.get("static") is not None and br.get("total"):
        share = float(br["static"]) / float(br["total"]) if br["total"] else None
        if share is not None and share > 0.5:
            bits.append("decode 能耗以静态 / 空闲为主：提高 batch 或利用率比继续堆峰值算力更能降 J/tok。")
        elif br.get("dram") is not None and br.get("mac") is not None and br["dram"] > br["mac"]:
            bits.append("decode 能耗以 HBM / DRAM 为主：优先降访存或提高驻留，而不是只加 MAC。")
        else:
            bits.append("decode 能耗由动态计算与时钟主导：频率与电压策略会直接改 tok/s/W。")
    rec = "".join(bits)
    recs = [
        {"kind": "batch_energy", "batch": None if energy_knee is None else energy_knee["batch"],
         "text": bits[2] if len(bits) > 2 else rec},
        {"kind": "batch_cost", "batch": None if cost_knee is None else cost_knee["batch"],
         "text": bits[3] if len(bits) > 3 else rec},
        {"kind": "frequency", "text": bits[-2] if len(bits) > 2 else rec},
        {"kind": "breakdown", "text": bits[-1]},
    ]
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "baseline_avg_W": base["avg_W"],
        "baseline_tdp_util_pct": base["tdp_util_pct"],
        "baseline_j_per_tok": base["energy_j_per_tok"],
        "baseline_tok_s_per_W": base["tok_s_per_W"],
        "baseline_usd_per_Mtok": base["usd_per_Mtok"],
        "energy_optimal_batch": None if energy_knee is None else energy_knee["batch"],
        "cost_optimal_batch": None if cost_knee is None else cost_knee["batch"],
        "energy_optimal_j_per_tok": None if energy_knee is None else energy_knee["energy_j_per_tok"],
        "cost_optimal_usd_per_Mtok": None if cost_knee is None else cost_knee["usd_per_Mtok"],
        "recommendations": recs,
    }


def compute_power_tco_insight(sc: Scenario, *, batches=None, batch_sizes=None,
                              freq_scales=None, freq_ghz_list=None, power_caps=None,
                              batch_size=None, prompt_len=None, gen_len=None,
                              output_len=None, max_tpot_ms=None, max_ttft_ms=None,
                              energy_table=None, energy_preset=None, tdp_W=None,
                              tco=None, usd_per_kWh=None, util=None, life_years=None,
                              electricity_prices=None, utils=None, life_years_list=None,
                              pkg_usd=None, cost=None) -> dict:
    """Batch efficiency frontier, frequency / DVFS sweep, energy breakdown and TCO sensitivity.

    Every reported tok/s, W, J/tok, tok/s/W and $/1M tokens is evaluate() +
    energy_report() + eval_tco() of the same scenario after replacing serving
    batch or chip.freq_ghz. Prefill and decode are separate evaluate() calls.
    """
    sc = _require_scenario(sc)
    model = get_model(sc.model)
    _require_model(model)
    batch = None if batch_size is None else _pos_int(batch_size, "batch_size", 1, SERVING_MAX)
    prompt = None if prompt_len is None else _pos_int(prompt_len, "prompt_len", 1, SERVING_MAX)
    out_len = _alias_int(gen_len, output_len, "gen_len", "output_len", 1, SERVING_MAX)
    tpot_cap = _opt_ms(max_tpot_ms, "max_tpot_ms")
    ttft_cap = _opt_ms(max_ttft_ms, "max_ttft_ms")
    sv = sc.serving
    if batch is not None:
        sv = replace(sv, batch=batch)
    if prompt is not None:
        sv = replace(sv, prompt=prompt)
    if out_len is not None:
        sv = replace(sv, out_len=out_len)
    if sv.ctx < sv.prompt:
        sv = replace(sv, ctx=sv.prompt)
    sc = replace(sc.colocated(), serving=sv)
    _pos_int(int(sc.serving.batch), "batch", 1, SERVING_MAX)
    _pos_int(int(sc.serving.prompt), "prompt_len", 1, SERVING_MAX)
    _pos_int(int(sc.serving.out_len), "gen_len", 1, SERVING_MAX)
    table, preset, tdp = _resolve_table(energy_table, energy_preset, tdp_W)
    spec = _resolve_tco(tco, usd_per_kWh, util, life_years, pkg_usd, cost)
    ev = _Eval(sc, table, spec, tdp)
    b0, c0, p0, o0 = (int(sc.serving.batch), int(sc.serving.ctx),
                      int(sc.serving.prompt), int(sc.serving.out_len))
    f0 = float(sc.chip.freq_ghz)
    base_hit = ev.run(b0, c0, p0, o0, f0)
    if base_hit.get("error"):
        raise ValueError(base_hit["error"] or "baseline evaluate() failed")
    if base_hit.get("rd") is None:
        raise ValueError("baseline evaluate() failed")
    base = _point_row(base_hit, b0, c0, p0, o0, f0, tdp, tpot_cap, ttft_cap)
    base["freq_scale"] = 1.0
    batch_grid = _batch_grid(batches, batch_sizes, b0)
    freq_grid = _freq_grid(freq_scales, freq_ghz_list, f0)
    caps = _power_caps(power_caps)
    batch_rows = []
    for b in batch_grid:
        hit = ev.run(b, c0, p0, o0, f0)
        row = _point_row(hit, b, c0, p0, o0, f0, tdp, tpot_cap, ttft_cap)
        row["freq_scale"] = 1.0
        batch_rows.append(row)
    energy_knee = _best_energy(batch_rows)
    cost_knee = _best_cost(batch_rows)
    freq_rows = []
    for ghz in freq_grid:
        hit = ev.run(b0, c0, p0, o0, ghz)
        row = _point_row(hit, b0, c0, p0, o0, ghz, tdp, tpot_cap, ttft_cap)
        row["freq_scale"] = ghz / f0 if f0 > 0 else None
        freq_rows.append(row)
    _pareto(freq_rows)
    power_rows = []
    if caps is not None:
        for cap in caps:
            hit = ev.run(b0, c0, p0, o0, f0, cap_W=cap)
            row = _point_row(hit, b0, c0, p0, o0, f0, tdp, tpot_cap, ttft_cap)
            row["power_cap_W"] = cap
            power_rows.append(row)
    kwhs = _kwh_grid(electricity_prices)
    util_grid = _util_grid(utils)
    lives = _life_grid(life_years_list)
    sens = {"electricity": [], "util": [], "life_years": []}
    for kwh in kwhs:
        hit = ev.run(b0, c0, p0, o0, f0, tco_over={"usd_per_kWh": kwh})
        sens["electricity"].append(_sens_row("usd_per_kWh", kwh, hit, tdp, b0, c0, p0, o0, f0,
                                             tpot_cap, ttft_cap))
    for u in util_grid:
        hit = ev.run(b0, c0, p0, o0, f0, tco_over={"util": u})
        sens["util"].append(_sens_row("util", u, hit, tdp, b0, c0, p0, o0, f0, tpot_cap, ttft_cap))
    for life in lives:
        hit = ev.run(b0, c0, p0, o0, f0, tco_over={"life_years": life})
        sens["life_years"].append(_sens_row("life_years", life, hit, tdp, b0, c0, p0, o0, f0,
                                            tpot_cap, ttft_cap))
    summary = _summary(base, batch_rows, freq_rows, energy_knee, cost_knee, tdp)
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "mapping": sc.mapping,
        "batch": b0, "ctx": c0, "prompt": p0, "prompt_len": p0,
        "output_len": o0, "gen_len": o0, "out_len": o0,
        "moe": bool(model.is_moe),
        "freq_ghz": f0, "tdp_W": tdp, "tdp_src": _TDP_SRC if tdp_W is None else "user tdp_W",
        "energy_preset": preset,
        "tco_preset": spec.get("preset", DEFAULT_TCO_PRESET),
        "cost": spec.get("cost"), "pkg_usd": spec.get("pkg_usd"),
        "usd_per_kWh": spec.get("usd_per_kWh", TCO_PRESETS[spec.get("preset", DEFAULT_TCO_PRESET)]["usd_per_kWh"]
                                if spec.get("preset", DEFAULT_TCO_PRESET) in TCO_PRESETS else None),
        "util": spec.get("util", TCO_PRESETS[spec.get("preset", DEFAULT_TCO_PRESET)]["util"]
                         if spec.get("preset", DEFAULT_TCO_PRESET) in TCO_PRESETS else None),
        "life_years": spec.get("life_years", TCO_PRESETS[spec.get("preset", DEFAULT_TCO_PRESET)]["life_years"]
                               if spec.get("preset", DEFAULT_TCO_PRESET) in TCO_PRESETS else None),
        "max_tpot_ms": tpot_cap, "max_ttft_ms": ttft_cap,
        "layout": {"tp": int(sc.layout.tp), "pp": int(sc.layout.pp),
                   "ep": int(sc.layout.ep), "dp": int(sc.layout.dp)},
        "batches": list(batch_grid), "freq_ghz_list": list(freq_grid),
        "freq_scales": None if freq_ghz_list is not None else
        list(DEFAULT_FREQ_SCALES if freq_scales is None else freq_scales),
        "power_caps": None if caps is None else list(caps),
        "baseline": base, "breakdown": base.get("breakdown"),
        "batch_sweep": batch_rows, "freq_sweep": freq_rows, "power_sweep": power_rows,
        "energy_optimal": energy_knee, "cost_optimal": cost_knee,
        "tco_sensitivity": sens,
        "summary": summary, "recommendations": summary["recommendations"],
        "evals": ev.n,
        "basis": ("evaluate() + energy_report() + eval_tco(); frequency replaces chip.freq_ghz; "
                  "no fitted power or cost"),
        "chips": sorted(CHIPS),
    }


insight_power_tco = compute_power_tco_insight
power_tco_insight = compute_power_tco_insight

