"""0.551: Prefill-decode disaggregation ratio sizing for one scenario.

Every TTFT, TPOT, request rate and token rate is a disagg_report() or
evaluate() / goodput() of the scenario. Colocated serving is the same
total card budget with PD off. A PD point enables pd and sets
prefill_cards / decode_cards. KV bandwidth is pd.kv_GBps. Nothing is
fitted. Memory figures are decimal GB (1e9), the unit of
Scenario.mem_cap_GB. ``energy_j_per_tok`` is set only when evaluate()
itself reports joules, or when an EnergyTable is supplied.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .disagg import disagg_report
from .energy import EnergyTable, energy_report
from .evaluate import evaluate
from .scenario import SERVING_MAX, Scenario
from .serving import goodput

DEFAULT_MODEL = "qwen3-8b"
DEFAULT_TOTAL_CHIPS = 8
DEFAULT_KV_BW_GBPS = (25.0, 50.0, 100.0, 200.0, 400.0)
DEFAULT_PROMPT_LENS = (512, 2048, 8192, 32768)
_MAX_LIST = 64
_MAX_CHIPS = 256
_KV_TTFT_SHARE = 0.10
_GB = 1e9
_J_KEYS = ("energy_j_per_tok", "j_per_tok", "J_per_tok", "J_per_unit", "j_per_unit")
_BOTTLENECK = {"prefill": "prefill", "decode": "decode", "kv": "kv_transfer",
               "host": "host", "host_write": "host_write"}


def _require_scenario(sc) -> Scenario:
    if not isinstance(sc, Scenario):
        raise ValueError("scenario must be a Scenario")
    return sc


def _require_model(model) -> None:
    if model.domain not in ("llm", "vlm") or not model.kv_cache:
        raise ValueError(f"pd insight needs an autoregressive LLM (domain {model.domain!r})")


def _pos_int(v, name: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return v


def _pos_bw(v, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be a finite number > 0")
    x = float(v)
    if not 0.0 < x < 1e7:
        raise ValueError(f"{name} must be a finite number > 0")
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


def _bw_list(raw) -> tuple[float, ...]:
    if raw is None:
        return DEFAULT_KV_BW_GBPS
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError("kv_bw_gbps_list must be a sequence of numbers")
    if not raw or len(raw) > _MAX_LIST:
        raise ValueError(f"kv_bw_gbps_list must have 1 to {_MAX_LIST} entries")
    return tuple(sorted({_pos_bw(v, "kv_bw_gbps_list entry") for v in raw}))


def _alias_int(a, b, name_a: str, name_b: str, lo: int, hi: int) -> int | None:
    if a is not None and b is not None and a != b:
        raise ValueError(f"{name_a} and {name_b} must match when both are set")
    raw = a if a is not None else b
    if raw is None:
        return None
    return _pos_int(raw, name_a, lo, hi)


def _fmt(v, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{digits}g}"


def _energy_j(r, table: EnergyTable | None) -> float | None:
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
    if table is not None and table.provided:
        rep = energy_report(r, table)
        v = rep.get("J_per_unit")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return float(v)
    return None


def _speedup(now, base) -> float | None:
    if now is None or base is None or float(base) <= 0.0:
        return None
    return float(now) / float(base)


def _ratio(now, base) -> float | None:
    if now is None or base is None or float(now) <= 0.0:
        return None
    return float(base) / float(now)


def _replica_cards(scn: Scenario) -> tuple[int, int]:
    pd = scn.pd
    c_p = pd.prefill_layout.cards if pd.prefill_layout.cards else scn.layout.cards
    return int(c_p), int(scn.layout.cards)


def _default_total(scn: Scenario) -> int:
    c_p, c_d = _replica_cards(scn)
    step = math.lcm(c_p, c_d)
    n = DEFAULT_TOTAL_CHIPS
    if scn.pd.enabled and (scn.pd.prefill_cards or scn.pd.decode_cards):
        n_p = scn.pd.prefill_cards or c_p
        n_d = scn.pd.decode_cards or c_d
        n = n_p + n_d
    if n < 2 * min(c_p, c_d) or n < step:
        n = max(2 * min(c_p, c_d), step if step >= 2 else 2 * step)
    if n % step:
        n = ((n + step - 1) // step) * step
    return n


def _total_chips(total_chips, total_instances, scn: Scenario) -> int:
    c_p, c_d = _replica_cards(scn)
    if total_chips is not None and total_instances is not None:
        chips = _pos_int(total_chips, "total_chips", 2, _MAX_CHIPS)
        inst = _pos_int(total_instances, "total_instances", 2, _MAX_CHIPS)
        if chips != inst * c_d and chips != inst * c_p:
            raise ValueError("total_chips and total_instances must describe the same pool")
        return chips
    if total_chips is not None:
        return _pos_int(total_chips, "total_chips", 2, _MAX_CHIPS)
    if total_instances is not None:
        inst = _pos_int(total_instances, "total_instances", 2, _MAX_CHIPS)
        chips = inst * c_d
        if chips > _MAX_CHIPS:
            raise ValueError(f"total_instances * replica cards must be <= {_MAX_CHIPS}")
        return chips
    return _default_total(scn)


def _parse_ratio_entry(item, total_inst_p: int, total_inst_d: int, c_p: int, c_d: int):
    if isinstance(item, dict):
        p = item.get("n_prefill_instances", item.get("n_prefill", item.get("prefill")))
        d = item.get("n_decode_instances", item.get("n_decode", item.get("decode")))
        if p is None or d is None:
            raise ValueError("pd_ratios entries must name prefill and decode counts")
        p = _pos_int(p, "pd_ratios prefill", 1, total_inst_p)
        d = _pos_int(d, "pd_ratios decode", 1, total_inst_d)
        return p, d
    if isinstance(item, (list, tuple)) and len(item) == 2:
        p = _pos_int(item[0], "pd_ratios prefill", 1, total_inst_p)
        d = _pos_int(item[1], "pd_ratios decode", 1, total_inst_d)
        return p, d
    if isinstance(item, int) and not isinstance(item, bool):
        p = _pos_int(item, "pd_ratios entry", 1, total_inst_p - 1)
        d = (total_inst_p * c_p - p * c_p) // c_d
        if d < 1:
            raise ValueError("pd_ratios entry leaves no decode instance")
        return p, d
    raise ValueError("pd_ratios entries must be [prefill, decode], a prefill count, or an object")


def _splits(pd_ratios, prefill_shares, total: int, c_p: int, c_d: int) -> list[tuple[int, int]]:
    if pd_ratios is not None and prefill_shares is not None:
        raise ValueError("pd_ratios and prefill_shares are alternatives -- set one")
    total_inst_p = total // c_p
    total_inst_d = total // c_d
    pairs: list[tuple[int, int]] = []
    if pd_ratios is not None:
        if isinstance(pd_ratios, (str, bytes)) or not isinstance(pd_ratios, (list, tuple)):
            raise ValueError("pd_ratios must be a sequence of splits")
        if not pd_ratios or len(pd_ratios) > _MAX_LIST:
            raise ValueError(f"pd_ratios must have 1 to {_MAX_LIST} entries")
        for item in pd_ratios:
            p, d = _parse_ratio_entry(item, total_inst_p, total_inst_d, c_p, c_d)
            np_, nd_ = p * c_p, d * c_d
            if np_ + nd_ != total:
                raise ValueError("each pd_ratios split must sum to the total pool")
            pairs.append((p, d))
    elif prefill_shares is not None:
        if isinstance(prefill_shares, (str, bytes)) or not isinstance(prefill_shares, (list, tuple)):
            raise ValueError("prefill_shares must be a sequence of numbers")
        if not prefill_shares or len(prefill_shares) > _MAX_LIST:
            raise ValueError(f"prefill_shares must have 1 to {_MAX_LIST} entries")
        n_inst = total // c_p if c_p == c_d else None
        if n_inst is None:
            raise ValueError("prefill_shares needs matching prefill and decode replica sizes")
        for v in prefill_shares:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError("prefill_shares entries must be finite numbers in (0, 1)")
            share = float(v)
            if not 0.0 < share < 1.0:
                raise ValueError("prefill_shares entries must be finite numbers in (0, 1)")
            p = int(round(share * n_inst))
            p = min(max(p, 1), n_inst - 1)
            pairs.append((p, n_inst - p))
    else:
        for k in range(1, total // c_p + 1):
            np_ = k * c_p
            nd_ = total - np_
            if nd_ < c_d or nd_ % c_d:
                continue
            pairs.append((np_ // c_p, nd_ // c_d))
    if not pairs:
        raise ValueError("no feasible (prefill, decode) split for this pool")
    seen = []
    for pair in pairs:
        if pair not in seen:
            seen.append(pair)
    return seen


def _prompt_lens(raw, io_ratios, serving_prompt: int, out_len: int) -> tuple[int, ...]:
    if raw is not None and io_ratios is not None:
        raise ValueError("prompt_lens and io_ratios are alternatives -- set one")
    vals: list[int] = []
    if io_ratios is not None:
        if isinstance(io_ratios, (str, bytes)) or not isinstance(io_ratios, (list, tuple)):
            raise ValueError("io_ratios must be a sequence of numbers")
        if not io_ratios or len(io_ratios) > _MAX_LIST:
            raise ValueError(f"io_ratios must have 1 to {_MAX_LIST} entries")
        for v in io_ratios:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError("io_ratios entries must be finite numbers > 0")
            if float(v) <= 0.0:
                raise ValueError("io_ratios entries must be finite numbers > 0")
            prompt = int(round(float(v) * out_len))
            vals.append(_pos_int(prompt, "io_ratios prompt", 1, SERVING_MAX))
    else:
        src = _int_list(raw, "prompt_lens", 1, SERVING_MAX, _MAX_LIST)
        vals = list(DEFAULT_PROMPT_LENS if src is None else src)
    if 1 <= serving_prompt <= SERVING_MAX:
        vals.append(serving_prompt)
    return tuple(sorted(set(vals)))


def _with_prompt(scn: Scenario, prompt: int, out_len: int | None = None) -> Scenario:
    sv = scn.serving
    ctx = sv.ctx if sv.ctx >= prompt else prompt
    out = sv.out_len if out_len is None else out_len
    return replace(scn, serving=replace(sv, prompt=prompt, ctx=ctx, out_len=out, phase="decode"))


def _pd_scn(scn: Scenario, n_p_inst: int, n_d_inst: int, kv_bw: float | None) -> Scenario:
    c_p, c_d = _replica_cards(scn)
    pd = scn.pd
    layout_p = pd.prefill_layout if pd.prefill_layout.cards else scn.layout
    cfg = replace(
        pd, enabled=True, simulate=False, search_layouts=False,
        prefill_layout=layout_p,
        prefill_cards=n_p_inst * c_p, decode_cards=n_d_inst * c_d,
        kv_GBps=pd.kv_GBps if kv_bw is None else kv_bw,
    )
    return replace(scn.colocated(), pd=cfg, serving=replace(scn.serving, phase="decode"))


def _report(scn: Scenario) -> dict:
    try:
        return disagg_report(scn, queue=False)
    except ValueError as exc:
        raise ValueError(str(exc)) from None


def _bottleneck(name: str | None) -> str | None:
    if name is None:
        return None
    return _BOTTLENECK.get(name, name)


def _colocated(scn: Scenario, total: int, table: EnergyTable | None) -> dict:
    base = scn.colocated()
    if base.serving.phase != "decode":
        base = replace(base, serving=replace(base.serving, phase="decode"))
    dec = evaluate(base)
    g = goodput(dec)
    pb = g.prefill_batch or 1
    pre = evaluate(base.replace("serving.phase", "prefill").replace("serving.batch", pb))
    c_d = base.layout.cards
    reps = total // c_d
    idle = total - reps * c_d
    tok_s = reps * g.goodput_tok_s
    out_len = max(int(base.serving.out_len), 1)
    tpot_eff = (dec.tpot * 1e3 / g.decode_share) if g.decode_share > 0 else None
    j_dec = _energy_j(dec, table)
    j_pre = _energy_j(pre, table)
    return {
        "cards": total, "replicas": reps, "idle_cards": idle,
        "layout": base.layout.label, "batch": int(base.serving.batch),
        "prefill_batch": pb, "fits": bool(dec.fits and pre.fits),
        "ttft_ms": _finite(g.ttft_ms), "tpot_ms": _finite(dec.tpot * 1e3),
        "tpot_eff_ms": _finite(tpot_eff),
        "decode_share": _finite(g.decode_share),
        "prefill_util": _finite(1.0 - g.decode_share) if g.decode_share is not None else None,
        "decode_util": _finite(g.decode_share),
        "throughput_tok_s": _finite(tok_s),
        "throughput_req_s": _finite(tok_s / out_len) if out_len else None,
        "goodput_tok_s": _finite(tok_s),
        "goodput_per_card": _finite(tok_s / total) if total else None,
        "decode_tok_s_replica": _finite(dec.throughput),
        "prefill_tok_s_replica": _finite(g.prefill_tok_s),
        "prefill_bound": pre.bound, "decode_bound": dec.bound,
        "energy_j_per_tok": j_dec,
        "prefill_energy_j_per_tok": j_pre,
        "ttft_ok": bool(g.ttft_ok),
    }


def _pd_row(rep: dict, n_p: int, n_d: int, c_p: int, c_d: int, coloc: dict) -> dict:
    kv = rep["kv"]
    ttft = _finite(rep["ttft_ms"])
    exposed = _finite(kv.get("exposed_ms"))
    share = None
    if ttft is not None and ttft > 0.0 and exposed is not None:
        share = exposed / ttft
    tok = _finite(rep["goodput_tok_s"])
    tpot = _finite(rep["tpot_ms"])
    cap = rep.get("cap_req_s") or {}
    util = rep.get("util") or {}
    feasible = bool(rep["prefill"]["fits"] and rep["decode"]["fits"] and tok and tok > 0.0)
    row = {
        "n_prefill_instances": n_p, "n_decode_instances": n_d,
        "prefill_cards": n_p * c_p, "decode_cards": n_d * c_d,
        "prefill_share": (n_p * c_p) / (n_p * c_p + n_d * c_d),
        "feasible": feasible,
        "prefill_cap_req_s": _finite(cap.get("prefill")),
        "decode_cap_req_s": _finite(cap.get("decode")),
        "kv_cap_req_s": _finite(cap.get("kv")),
        "req_s": _finite(rep["req_s"]),
        "throughput_tok_s": tok, "throughput_req_s": _finite(rep["req_s"]),
        "goodput_tok_s": tok,
        "goodput_per_card": _finite(rep["goodput_per_card"]),
        "ttft_ms": ttft, "tpot_ms": tpot,
        "prefill_ttft_ms": _finite(rep["prefill"]["ttft_ms"]),
        "kv_transfer_ms": _finite(kv.get("t_ms")),
        "kv_exposed_ms": exposed,
        "kv_share_of_ttft": _finite(share),
        "kv_GBps": _finite(kv.get("GBps_req")),
        "prefill_util": _finite(util.get("prefill")),
        "decode_util": _finite(util.get("decode")),
        "kv_util": _finite(util.get("kv")),
        "prefill_batch": rep["prefill"]["batch"],
        "prefill_bound": rep["prefill"]["bound"],
        "decode_bound": rep["decode"]["bound"],
        "bottleneck": _bottleneck(rep["bottleneck"]),
        "engine_bottleneck": rep["bottleneck"],
        "speedup_vs_colocated": _speedup(tok, coloc["throughput_tok_s"]),
        "ttft_speedup": _ratio(ttft, coloc["ttft_ms"]),
        "tpot_speedup": _ratio(tpot, coloc["tpot_eff_ms"]),
        "beats_colocated_throughput": bool(
            feasible and tok is not None and coloc["throughput_tok_s"] is not None
            and tok > coloc["throughput_tok_s"]),
        "beats_colocated_ttft": bool(
            feasible and ttft is not None and coloc["ttft_ms"] is not None
            and ttft < coloc["ttft_ms"]),
        "beats_colocated_tpot": bool(
            feasible and tpot is not None and coloc["tpot_eff_ms"] is not None
            and tpot < coloc["tpot_eff_ms"]),
    }
    row["pd_wins"] = bool(row["beats_colocated_throughput"] or row["beats_colocated_ttft"]
                          or row["beats_colocated_tpot"])
    return row


def _best_row(rows: list[dict]) -> dict | None:
    cand = [r for r in rows if r["feasible"] and r["throughput_tok_s"] is not None]
    if not cand:
        return None
    return max(cand, key=lambda r: (r["throughput_tok_s"],
                                    -abs((r["prefill_cap_req_s"] or 0.0) - (r["decode_cap_req_s"] or 0.0)),
                                    -(r["ttft_ms"] or 0.0)))


def _kv_row(rep: dict, bw: float, coloc: dict) -> dict:
    kv = rep["kv"]
    ttft = _finite(rep["ttft_ms"])
    exposed = _finite(kv.get("exposed_ms"))
    share = None if ttft is None or ttft <= 0.0 or exposed is None else exposed / ttft
    bott = _bottleneck(rep["bottleneck"])
    stops = bool(share is not None and share < _KV_TTFT_SHARE and bott != "kv_transfer")
    tok = _finite(rep["goodput_tok_s"])
    return {
        "kv_bw_gbps": bw,
        "kv_transfer_ms": _finite(kv.get("t_ms")),
        "kv_exposed_ms": exposed,
        "ttft_ms": ttft, "tpot_ms": _finite(rep["tpot_ms"]),
        "kv_share_of_ttft": _finite(share),
        "throughput_tok_s": tok, "req_s": _finite(rep["req_s"]),
        "kv_cap_req_s": _finite((rep.get("cap_req_s") or {}).get("kv")),
        "bottleneck": bott, "engine_bottleneck": rep["bottleneck"],
        "kv_stops_dominating": stops,
        "speedup_vs_colocated": _speedup(tok, coloc["throughput_tok_s"]),
    }


def _kv_floor(rows: list[dict]) -> float | None:
    for row in rows:
        if row["kv_stops_dominating"]:
            return row["kv_bw_gbps"]
    return None


def _workload_row(prompt: int, out_len: int, coloc: dict, best: dict | None) -> dict:
    io = prompt / out_len if out_len else None
    return {
        "prompt_len": prompt, "output_len": out_len, "io_ratio": io,
        "colocated_tok_s": coloc["throughput_tok_s"],
        "colocated_ttft_ms": coloc["ttft_ms"],
        "colocated_tpot_ms": coloc["tpot_ms"],
        "colocated_tpot_eff_ms": coloc["tpot_eff_ms"],
        "colocated_decode_share": coloc["decode_share"],
        "pd_tok_s": None if best is None else best["throughput_tok_s"],
        "pd_ttft_ms": None if best is None else best["ttft_ms"],
        "pd_tpot_ms": None if best is None else best["tpot_ms"],
        "n_prefill_instances": None if best is None else best["n_prefill_instances"],
        "n_decode_instances": None if best is None else best["n_decode_instances"],
        "bottleneck": None if best is None else best["bottleneck"],
        "speedup_vs_colocated": None if best is None else best["speedup_vs_colocated"],
        "ttft_speedup": None if best is None else best["ttft_speedup"],
        "tpot_speedup": None if best is None else best["tpot_speedup"],
        "beats_colocated_throughput": False if best is None else best["beats_colocated_throughput"],
        "beats_colocated_ttft": False if best is None else best["beats_colocated_ttft"],
        "beats_colocated_tpot": False if best is None else best["beats_colocated_tpot"],
        "pd_wins": False if best is None else best["pd_wins"],
        "feasible": False if best is None else best["feasible"],
    }


def _crossover(curve: list[dict]) -> dict:
    first_win = None
    first_tok = None
    first_iso = None
    for row in curve:
        if first_win is None and row["pd_wins"]:
            first_win = row["prompt_len"]
        if first_tok is None and row["beats_colocated_throughput"]:
            first_tok = row["prompt_len"]
        if first_iso is None and (row["beats_colocated_ttft"] or row["beats_colocated_tpot"]):
            first_iso = row["prompt_len"]
    return {
        "crossover_prompt_len": first_win,
        "throughput_crossover_prompt_len": first_tok,
        "isolation_crossover_prompt_len": first_iso,
        "pd_wins_any": first_win is not None,
        "pd_wins_throughput_any": first_tok is not None,
        "pd_wins_isolation_any": first_iso is not None,
    }


def _summary(coloc: dict, best: dict | None, kv_floor: float | None, kv_rows: list[dict],
             cross: dict, total: int) -> dict:
    if best is None:
        headline = "No feasible PD split at this card budget."
        rec = ("当前卡数下没有可行的 PD 切分。先保证 prefill 与 decode 池都能放下模型，"
               "并且总卡数至少能放下两个副本。")
        return {
            "headline": headline, "recommendation": rec, "summary_zh": rec,
            "best_n_prefill_instances": None, "best_n_decode_instances": None,
            "best_speedup": None, "best_ttft_ms": None, "best_tpot_ms": None,
            "best_throughput_tok_s": None, "bottleneck": None,
            "kv_bw_floor_gbps": kv_floor, "colocated_tok_s": coloc["throughput_tok_s"],
            "crossover_prompt_len": cross["crossover_prompt_len"],
        }
    headline = (f"Best split {best['n_prefill_instances']}+{best['n_decode_instances']} "
                f"on {total} chips: {_fmt(best['throughput_tok_s'])} tok/s, "
                f"speedup {_fmt(best['speedup_vs_colocated'])}x vs colocated, "
                f"bottleneck {best['bottleneck']}.")
    bits = [
        f"同 {total} 卡预算下，最优 PD 切分是 prefill {best['n_prefill_instances']} 实例 + "
        f"decode {best['n_decode_instances']} 实例，系统吞吐 {_fmt(best['throughput_tok_s'])} tok/s，"
        f"相对合并部署加速 {_fmt(best['speedup_vs_colocated'])}x。",
        f"PD 的 TTFT {_fmt(best['ttft_ms'])} ms、TPOT {_fmt(best['tpot_ms'])} ms；"
        f"合并部署 TTFT {_fmt(coloc['ttft_ms'])} ms、有效 TPOT {_fmt(coloc['tpot_eff_ms'])} ms。",
        f"瓶颈池是 {best['bottleneck']}。",
    ]
    if best["beats_colocated_throughput"]:
        bits.append("该切分的流体吞吐已经高于合并部署，适合作为集群切分起点。")
    elif best["beats_colocated_ttft"] or best["beats_colocated_tpot"]:
        bits.append("吞吐未必高于合并部署，但 TTFT / TPOT 隔离更好：decode 不再被 chunked prefill 打断。")
    else:
        bits.append("当前工作负载下合并部署更合适；只有在需要隔离 TTFT / TPOT 时才值得拆池。")
    if kv_floor is not None:
        bits.append(f"KV 传输带宽下限约 {_fmt(kv_floor)} GB/s："
                    f"达到后 KV 暴露时间低于 TTFT 的 {_KV_TTFT_SHARE:.0%}，且不再是瓶颈。")
    elif kv_rows:
        bits.append("扫描范围内 KV 传输仍占 TTFT 的较大份额，需要提高池间链路带宽或打开按层传输。")
    if cross["crossover_prompt_len"] is not None:
        bits.append(f"prompt 长度从 {cross['crossover_prompt_len']} 起，PD 在吞吐或 TTFT/TPOT 隔离上开始占优。")
    rec = "".join(bits)
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "best_n_prefill_instances": best["n_prefill_instances"],
        "best_n_decode_instances": best["n_decode_instances"],
        "best_prefill_cards": best["prefill_cards"],
        "best_decode_cards": best["decode_cards"],
        "best_speedup": best["speedup_vs_colocated"],
        "best_ttft_ms": best["ttft_ms"], "best_tpot_ms": best["tpot_ms"],
        "best_ttft_speedup": best["ttft_speedup"],
        "best_tpot_speedup": best["tpot_speedup"],
        "best_throughput_tok_s": best["throughput_tok_s"],
        "bottleneck": best["bottleneck"],
        "kv_bw_floor_gbps": kv_floor,
        "colocated_tok_s": coloc["throughput_tok_s"],
        "colocated_ttft_ms": coloc["ttft_ms"],
        "colocated_tpot_eff_ms": coloc["tpot_eff_ms"],
        "crossover_prompt_len": cross["crossover_prompt_len"],
        "throughput_crossover_prompt_len": cross["throughput_crossover_prompt_len"],
        "isolation_crossover_prompt_len": cross["isolation_crossover_prompt_len"],
        "pd_wins_throughput": best["beats_colocated_throughput"],
        "pd_wins_isolation": bool(best["beats_colocated_ttft"] or best["beats_colocated_tpot"]),
    }


def compute_pd_insight(sc: Scenario, *, total_chips=None, total_instances=None,
                       pd_ratios=None, prefill_shares=None, kv_bw_gbps_list=None,
                       kv_bw_gbps=None, prompt_lens=None, io_ratios=None,
                       prompt_len=None, S_in=None, output_len=None, S_out=None,
                       batch_size=None, energy_table=None) -> dict:
    """Colocated baseline, PD ratio sweep, KV bandwidth sweep, prompt crossover.

    Every reported TTFT, TPOT, req/s and tok/s is disagg_report() or
    evaluate() / goodput(). Queueing and DES stay off: this insight is the
    fluid PD model already used by /api/eval.
    """
    sc = _require_scenario(sc)
    model = get_model(sc.model)
    _require_model(model)
    prompt = _alias_int(prompt_len, S_in, "prompt_len", "S_in", 1, SERVING_MAX)
    out_len = _alias_int(output_len, S_out, "output_len", "S_out", 1, SERVING_MAX)
    if batch_size is not None:
        sc = replace(sc, serving=replace(sc.serving, batch=_pos_int(batch_size, "batch_size", 1, SERVING_MAX)))
    if prompt is not None or out_len is not None:
        sc = _with_prompt(sc, sc.serving.prompt if prompt is None else prompt,
                          sc.serving.out_len if out_len is None else out_len)
    elif sc.serving.ctx < sc.serving.prompt:
        sc = _with_prompt(sc, sc.serving.prompt)
    if sc.serving.phase != "decode":
        sc = replace(sc, serving=replace(sc.serving, phase="decode"))
    total = _total_chips(total_chips, total_instances, sc)
    c_p, c_d = _replica_cards(sc)
    if total % math.lcm(c_p, c_d):
        raise ValueError("total_chips must be a multiple of both replica sizes")
    if total < c_p + c_d:
        raise ValueError("total_chips must hold at least one prefill replica and one decode replica")
    splits = _splits(pd_ratios, prefill_shares, total, c_p, c_d)
    kv_list = list(_bw_list(kv_bw_gbps_list))
    op_bw = None if kv_bw_gbps is None else _pos_bw(kv_bw_gbps, "kv_bw_gbps")
    if op_bw is None:
        if sc.pd.kv_GBps is not None:
            op_bw = float(sc.pd.kv_GBps)
        else:
            link = sc.net if sc.node_cards > 0 else sc.link
            op_bw = float(link.GBps)
    if op_bw not in kv_list:
        kv_list.append(op_bw)
        kv_list = sorted(set(kv_list))
    prompts = _prompt_lens(prompt_lens, io_ratios, int(sc.serving.prompt), int(sc.serving.out_len))
    table = energy_table if isinstance(energy_table, EnergyTable) else None
    if energy_table is not None and table is None:
        raise ValueError("energy_table must be an EnergyTable or null")
    coloc = _colocated(sc, total, table)
    sweep = []
    evals = 2
    for n_p, n_d in splits:
        rep = _report(_pd_scn(sc, n_p, n_d, op_bw))
        evals += 1
        sweep.append(_pd_row(rep, n_p, n_d, c_p, c_d, coloc))
    best = _best_row(sweep)
    kv_rows = []
    if best is not None:
        for bw in kv_list:
            rep = _report(_pd_scn(sc, best["n_prefill_instances"], best["n_decode_instances"], bw))
            evals += 1
            kv_rows.append(_kv_row(rep, bw, coloc))
    kv_floor = _kv_floor(kv_rows)
    curve = []
    for prompt_i in prompts:
        sc_i = _with_prompt(sc, prompt_i)
        coloc_i = _colocated(sc_i, total, table)
        evals += 2
        rows_i = []
        for n_p, n_d in splits:
            rep = _report(_pd_scn(sc_i, n_p, n_d, op_bw))
            evals += 1
            rows_i.append(_pd_row(rep, n_p, n_d, c_p, c_d, coloc_i))
        curve.append(_workload_row(prompt_i, int(sc_i.serving.out_len), coloc_i, _best_row(rows_i)))
    cross = _crossover(curve)
    summary = _summary(coloc, best, kv_floor, kv_rows, cross, total)
    n_p_tot = total // c_p
    n_d_tot = total // c_d
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": total,
        "total_chips": total, "total_instances": min(n_p_tot, n_d_tot) if c_p == c_d else None,
        "batch": int(sc.serving.batch), "ctx": int(sc.serving.ctx),
        "prompt": int(sc.serving.prompt), "prompt_len": int(sc.serving.prompt),
        "output_len": int(sc.serving.out_len), "out_len": int(sc.serving.out_len),
        "moe": bool(model.is_moe),
        "layout": {"tp": int(sc.layout.tp), "pp": int(sc.layout.pp),
                   "ep": int(sc.layout.ep), "dp": int(sc.layout.dp)},
        "prefill_layout": {"tp": int((sc.pd.prefill_layout if sc.pd.prefill_layout.cards else sc.layout).tp),
                           "pp": int((sc.pd.prefill_layout if sc.pd.prefill_layout.cards else sc.layout).pp),
                           "ep": int((sc.pd.prefill_layout if sc.pd.prefill_layout.cards else sc.layout).ep),
                           "dp": int((sc.pd.prefill_layout if sc.pd.prefill_layout.cards else sc.layout).dp)},
        "replica_cards": {"prefill": c_p, "decode": c_d},
        "kv_bw_gbps": op_bw, "kv_bw_gbps_list": kv_list,
        "prompt_lens": list(prompts),
        "splits": [{"n_prefill_instances": p, "n_decode_instances": d} for p, d in splits],
        "baseline": coloc, "ratio_sweep": sweep, "optimal": best,
        "kv_sweep": kv_rows, "kv_bw_floor_gbps": kv_floor,
        "workload_crossover": {"curve": curve, **cross},
        "summary": summary, "evals": evals,
        "basis": "colocated goodput() and PD disagg_report() fluid model; queueing / DES off",
    }


insight_pd = compute_pd_insight
pd_insight = compute_pd_insight

