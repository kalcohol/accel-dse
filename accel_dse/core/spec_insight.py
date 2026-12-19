"""0.547: Speculative decoding and MTP acceleration for one scenario.

Every latency, token rate, bound and arithmetic intensity is an evaluate()
of the scenario. Baseline decode sets serving.spec_k to 0. A speculative
point sets serving.spec_k, serving.spec_accept and the engine acceptance
model. Draft cost is the target MTP / DSpark module or an independent
serving.draft_model; there is no extra cost ratio. Nothing is fitted.
``alpha_breakeven`` is a bisection of evaluate() on serving.spec_accept.
Memory figures are decimal GB (1e9), the unit of Scenario.mem_cap_GB.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .evaluate import evaluate
from .hardware import System
from .scenario import SERVING_MAX, Scenario
from .schedule import TREE_ACCEPT_MODELS

DEFAULT_MODEL = "qwen3.8-27b"
DEFAULT_DRAFT_LENGTHS = (1, 2, 3, 4, 6, 8)
DEFAULT_ACCEPTANCE_RATES = (0.4, 0.55, 0.7, 0.85)
DEFAULT_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128)
DEFAULT_ACCEPT_MODEL = "chain"
_MAX_LIST = 64
_MAX_K = 16
_GB = 1e9
_BISECT_STEPS = 40
_ACCEPT_EPS = 1e-6
_ALIAS = {"iid": "chain", "i.i.d": "chain", "i.i.d.": "chain"}
_TREE_ALIAS = {"tree": "indep"}
_MEM_BOUNDS = ("DRAM", "SLC")
_COMPUTE_BOUNDS = ("MAC", "FEED", "VECTOR")


def _require_scenario(sc) -> Scenario:
    if not isinstance(sc, Scenario):
        raise ValueError("scenario must be a Scenario")
    return sc


def _require_model(model) -> None:
    if model.domain not in ("llm", "vlm") or not model.kv_cache:
        raise ValueError(f"spec insight needs an autoregressive LLM (domain {model.domain!r})")


def _can_speculate(model, draft_model: str) -> bool:
    return bool(model.mtp_layers) or bool(draft_model) or model.draft == "dspark"


def _pos_int(v, name: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return v


def _accept_rate(v, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be a finite number in (0, 1]")
    x = float(v)
    if not 0.0 < x <= 1.0:
        raise ValueError(f"{name} must be a finite number in (0, 1]")
    return x


def _int_list(raw, name: str, lo: int, hi: int, nmax: int) -> list[int] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a sequence of integers")
    if not raw or len(raw) > nmax:
        raise ValueError(f"{name} must have 1 to {nmax} entries")
    out = []
    for v in raw:
        out.append(_pos_int(v, f"{name} entry", lo, hi))
    return out


def _rate_list(raw) -> tuple[float, ...]:
    if raw is None:
        return DEFAULT_ACCEPTANCE_RATES
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError("acceptance_rates must be a sequence of numbers")
    if not raw or len(raw) > _MAX_LIST:
        raise ValueError(f"acceptance_rates must have 1 to {_MAX_LIST} entries")
    return tuple(sorted({_accept_rate(v, "acceptance_rates entry") for v in raw}))


def _draft_lengths(raw) -> tuple[int, ...]:
    src = _int_list(raw, "draft_lengths", 1, _MAX_K, _MAX_LIST)
    vals = list(DEFAULT_DRAFT_LENGTHS if src is None else src)
    return tuple(sorted(set(vals)))


def _batch_sizes(raw, serving_batch: int) -> tuple[int, ...]:
    src = _int_list(raw, "batch_sizes", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_BATCH_SIZES if src is None else src)
    if 1 <= serving_batch <= SERVING_MAX:
        vals.append(serving_batch)
    return tuple(sorted(set(vals)))


def _accept_model(raw, topk: int) -> str:
    if raw is None:
        return DEFAULT_ACCEPT_MODEL
    if not isinstance(raw, str) or not raw:
        raise ValueError("accept_model must be a non-empty string")
    key = raw.strip().lower()
    if key in _ALIAS:
        return _ALIAS[key]
    if key in _TREE_ALIAS:
        if topk <= 1:
            raise ValueError("accept_model tree needs spec_topk >= 2")
        return _TREE_ALIAS[key]
    if key not in TREE_ACCEPT_MODELS:
        raise ValueError("accept_model must be iid|chain|rank|indep|tree")
    return key


def _ctx_override(seq_len, context_len) -> int | None:
    if seq_len is not None and context_len is not None and seq_len != context_len:
        raise ValueError("seq_len and context_len must match when both are set")
    raw = seq_len if seq_len is not None else context_len
    if raw is None:
        return None
    return _pos_int(raw, "seq_len", 0, SERVING_MAX)


def _regime(bound: str | None) -> str | None:
    if bound is None:
        return None
    if bound in _MEM_BOUNDS:
        return "memory_bound"
    if bound in _COMPUTE_BOUNDS:
        return "compute_bound"
    return bound


def _tight(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem


def _hbm(r) -> tuple[float | None, float | None]:
    if r is None or not r.stages:
        return None, None
    mem = _tight(r)
    return mem.dram_need / _GB, (mem.dram_cap - mem.dram_need) / _GB


def _stage_metrics(r) -> dict:
    if r is None or not r.stages:
        return {
            "arithmetic_intensity": None, "compute_util": None, "memory_util": None,
            "array_util": None, "t_compute_ms": None, "t_dram_ms": None, "step_ms": None,
        }
    st = r.stages[r.heaviest_stage].time
    tot = st.total
    ai = (st.flops / st.dram_bytes) if st.dram_bytes > 0 else None
    return {
        "arithmetic_intensity": ai,
        "compute_util": (st.t_compute / tot) if tot > 0 else None,
        "memory_util": (st.t_dram / tot) if tot > 0 else None,
        "array_util": st.array_util,
        "t_compute_ms": st.t_compute * 1e3,
        "t_dram_ms": st.t_dram * 1e3,
        "step_ms": float(r.step) * 1e3,
    }


def _chip_balance(scn: Scenario) -> float | None:
    sysm = System(scn.chip, scn.mem_id, scn.mem_eff)
    peak = scn.chip.peak_tflops_bf16 * 1e12
    eff = sysm.dram_GBps * 1e9
    if eff <= 0.0:
        return None
    return peak / eff


class _Eval:
    """evaluate() cache keyed by the serving fields the sweeps change."""

    def __init__(self, base: Scenario):
        self.base = base
        self.cache: dict = {}
        self.n = 0

    def run(self, batch: int, spec_k: int, accept: float, accept_model: str,
            topk: int, draft_tokens: int, draft_model: str):
        key = (int(batch), int(spec_k), float(accept), accept_model, int(topk),
               int(draft_tokens), draft_model)
        hit = self.cache.get(key)
        if hit is None:
            sv = replace(
                self.base.serving, phase="decode", batch=key[0], spec_k=key[1],
                spec_accept=key[2], spec_tree_accept_model=accept_model,
                spec_topk=topk if spec_k else 1,
                spec_draft_tokens=draft_tokens if spec_k else 0,
                draft_model=draft_model if spec_k else "",
            )
            try:
                r = evaluate(replace(self.base, serving=sv))
                hit = (None, "evaluate returned no stages") if not r.stages else (r, None)
            except ValueError as exc:
                hit = (None, str(exc))
            self.cache[key] = hit
            self.n += 1
        return hit


def _point(ev: _Eval, batch: int, spec_k: int, accept: float, accept_model: str,
           topk: int, draft_tokens: int, draft_model: str) -> dict:
    r, err = ev.run(batch, spec_k, accept, accept_model, topk, draft_tokens, draft_model)
    used, head = _hbm(r)
    mets = _stage_metrics(r)
    feasible = r is not None and r.fits and err is None
    spec = None if r is None else r.spec
    tau = 1.0 if r is None else float(r.tokens_per_step)
    engine_k = 0 if spec is None else int(spec.get("k", spec_k))
    return {
        "batch": int(batch), "draft_length": int(spec_k), "engine_k": engine_k,
        "acceptance_rate": None if spec_k == 0 else float(accept),
        "accept_model": None if spec is None else spec.get("accept_model"),
        "feasible": feasible, "oom": r is not None and not r.fits, "error": err is not None,
        "tpot_ms": None if r is None else float(r.tpot) * 1e3,
        "decode_tok_s": None if r is None else float(r.throughput),
        "tok_s_per_chip": None if r is None else float(r.per_card),
        "expected_tokens_per_step": None if r is None else tau,
        "hbm_used_GB": used, "hbm_headroom_GB": head,
        "bottleneck": None if r is None else r.bound,
        "regime": None if r is None else _regime(r.bound),
        **mets,
        "warnings": [] if r is None else list(r.warnings),
    }


def _speedup(now, base) -> float | None:
    if now is None or base is None or float(base) <= 0.0:
        return None
    return float(now) / float(base)


def _attach_vs(row: dict, base: dict) -> dict:
    row["speedup"] = _speedup(row["decode_tok_s"], base["decode_tok_s"])
    row["tpot_speedup"] = None
    if row["tpot_ms"] is not None and base["tpot_ms"] is not None and row["tpot_ms"] > 0.0:
        row["tpot_speedup"] = float(base["tpot_ms"]) / float(row["tpot_ms"])
    base_mem = base.get("regime") == "memory_bound"
    now_comp = row.get("regime") == "compute_bound"
    row["regime_shift"] = bool(base_mem and now_comp)
    row["beats_baseline"] = bool(
        row["feasible"] and base["feasible"] and row["speedup"] is not None and row["speedup"] > 1.0)
    return row


def _sweep_row(pt: dict, base: dict) -> dict:
    row = {
        "draft_length": pt["draft_length"], "engine_k": pt["engine_k"],
        "acceptance_rate": pt["acceptance_rate"], "accept_model": pt["accept_model"],
        "expected_tokens_per_step": pt["expected_tokens_per_step"],
        "feasible": pt["feasible"], "oom": pt["oom"],
        "tpot_ms": pt["tpot_ms"], "decode_tok_s": pt["decode_tok_s"],
        "tok_s_per_chip": pt["tok_s_per_chip"],
        "step_ms": pt["step_ms"],
        "verify_bound": pt["bottleneck"], "verify_regime": pt["regime"],
        "verify_arithmetic_intensity": pt["arithmetic_intensity"],
        "compute_util": pt["compute_util"], "memory_util": pt["memory_util"],
        "array_util": pt["array_util"],
        "hbm_used_GB": pt["hbm_used_GB"], "hbm_headroom_GB": pt["hbm_headroom_GB"],
    }
    return _attach_vs(row, base)


def _batch_row(batch: int, base: dict, spec: dict) -> dict:
    row = {
        "batch": batch,
        "baseline_feasible": base["feasible"], "spec_feasible": spec["feasible"],
        "baseline_oom": base["oom"], "spec_oom": spec["oom"],
        "baseline_tpot_ms": base["tpot_ms"], "spec_tpot_ms": spec["tpot_ms"],
        "baseline_tok_s": base["decode_tok_s"], "spec_tok_s": spec["decode_tok_s"],
        "baseline_bound": base["bottleneck"], "spec_bound": spec["bottleneck"],
        "baseline_regime": base["regime"], "spec_regime": spec["regime"],
        "baseline_arithmetic_intensity": base["arithmetic_intensity"],
        "spec_arithmetic_intensity": spec["arithmetic_intensity"],
        "compute_util": spec["compute_util"], "memory_util": spec["memory_util"],
        "expected_tokens_per_step": spec["expected_tokens_per_step"],
        "feasible": bool(base["feasible"] and spec["feasible"]),
    }
    attached = _attach_vs({
        "decode_tok_s": spec["decode_tok_s"], "tpot_ms": spec["tpot_ms"],
        "regime": spec["regime"], "feasible": spec["feasible"],
    }, base)
    row["speedup"] = attached["speedup"]
    row["tpot_speedup"] = attached["tpot_speedup"]
    row["regime_shift"] = attached["regime_shift"]
    row["beats_baseline"] = bool(row["feasible"] and attached["speedup"] is not None
                                 and attached["speedup"] > 1.0)
    return row


def _crossover(curve: list[dict]) -> tuple[int | None, bool]:
    """First feasible batch where speculative decode stops beating baseline.

    Returns (crossover_batch, remains_faster). ``crossover_batch`` is None
    when every feasible point still beats baseline, or when no feasible
    point exists.
    """
    saw_win = False
    last_feas = None
    for row in curve:
        if not row["feasible"]:
            if saw_win:
                return row["batch"], False
            continue
        last_feas = row["batch"]
        if row["beats_baseline"]:
            saw_win = True
            continue
        if saw_win or row["speedup"] is not None:
            return row["batch"], False
    if saw_win:
        return None, True
    return last_feas, False


def _breakeven(ev: _Eval, batch: int, draft_k: int, accept_model: str, topk: int,
               draft_tokens: int, draft_model: str, base: dict) -> dict:
    hi_pt = _point(ev, batch, draft_k, 1.0, accept_model, topk, draft_tokens, draft_model)
    hi_spd = _speedup(hi_pt["decode_tok_s"], base["decode_tok_s"])
    if (not hi_pt["feasible"] or not base["feasible"] or hi_spd is None or hi_spd < 1.0):
        return {
            "draft_length": draft_k, "alpha_breakeven": None,
            "speedup_at_one": hi_spd, "feasible_at_one": hi_pt["feasible"],
            "tpot_ms_at_one": hi_pt["tpot_ms"],
            "expected_tokens_at_one": hi_pt["expected_tokens_per_step"],
        }
    lo_pt = _point(ev, batch, draft_k, _ACCEPT_EPS, accept_model, topk, draft_tokens, draft_model)
    lo_spd = _speedup(lo_pt["decode_tok_s"], base["decode_tok_s"])
    if lo_spd is not None and lo_spd >= 1.0:
        alpha = _ACCEPT_EPS
    else:
        lo, hi = _ACCEPT_EPS, 1.0
        for _ in range(_BISECT_STEPS):
            mid = 0.5 * (lo + hi)
            pt = _point(ev, batch, draft_k, mid, accept_model, topk, draft_tokens, draft_model)
            spd = _speedup(pt["decode_tok_s"], base["decode_tok_s"])
            if spd is not None and spd >= 1.0 and pt["feasible"]:
                hi = mid
            else:
                lo = mid
        alpha = hi
    return {
        "draft_length": draft_k, "alpha_breakeven": alpha,
        "speedup_at_one": hi_spd, "feasible_at_one": hi_pt["feasible"],
        "tpot_ms_at_one": hi_pt["tpot_ms"],
        "expected_tokens_at_one": hi_pt["expected_tokens_per_step"],
    }


def _best_at_accept(rows: list[dict], accept: float) -> dict | None:
    cand = [r for r in rows if r["acceptance_rate"] == accept and r["feasible"]
            and r["speedup"] is not None]
    if not cand:
        cand = [r for r in rows if r["feasible"] and r["speedup"] is not None]
    if not cand:
        return None
    return max(cand, key=lambda r: (r["speedup"], -r["draft_length"]))


def _fmt(v, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{digits}g}"


def _summary(base: dict, sweep: list[dict], curve: list[dict], breakeven: list[dict],
             best: dict | None, ref_accept: float, crossover_batch: int | None,
             remains_faster: bool, balance: float | None) -> dict:
    base_ai = base["arithmetic_intensity"]
    best_ai = None if best is None else best["verify_arithmetic_intensity"]
    shift = False if best is None else bool(best["regime_shift"])
    be_best = None
    if best is not None:
        for row in breakeven:
            if row["draft_length"] == best["draft_length"]:
                be_best = row["alpha_breakeven"]
                break
    if best is None:
        headline = "No feasible speculative point at the target batch."
        rec = ("当前 batch 下没有可行的投机解码点。先确认模型带 MTP / DSpark 或独立草稿，"
               "并保证验证步放得进 HBM。")
    else:
        headline = (f"Best draft_length {best['draft_length']} at accept {ref_accept:g}: "
                    f"speedup {_fmt(best['speedup'])}x, TPOT {_fmt(best['tpot_ms'])} ms, "
                    f"tau {_fmt(best['expected_tokens_per_step'])}.")
        bits = [
            f"参考接受率 {ref_accept:g} 下，最优草稿长度 {best['draft_length']}，"
            f"每步期望 {_fmt(best['expected_tokens_per_step'])} token，"
            f"相对非投机 decode 加速 {_fmt(best['speedup'])}x，"
            f"TPOT {_fmt(best['tpot_ms'])} ms。",
        ]
        if base["regime"] == "memory_bound" and best["speedup"] is not None and best["speedup"] > 1.0:
            bits.append("低 batch 的 decode 仍受 HBM / DRAM 限制，验证步一次读权重服务多个 token，"
                        "MTP / 投机解码能抬高算术强度。")
        if shift:
            bits.append("验证步已从 memory-bound 转到 compute-bound：继续加大草稿长度会先撞上算力，"
                        "而不是继续吃带宽红利。")
        elif best["verify_regime"] == "memory_bound":
            bits.append("验证步仍是 memory-bound，加长草稿或提高接受率还能继续换带宽。")
        if remains_faster:
            bits.append("在当前可行 batch 范围内，投机解码始终快于基线 decode。")
        elif crossover_batch is not None:
            bits.append(f"batch 升到 {crossover_batch} 后投机解码不再快于基线："
                        "高 batch 已经把 systolic / tensor 算力喂饱，验证 1+k 个 token 的额外计算开始亏本。")
        if be_best is not None:
            bits.append(f"该草稿长度的盈亏平衡接受率 alpha_breakeven = {_fmt(be_best)}。")
        elif best["speedup"] is not None and best["speedup"] < 1.0:
            bits.append("即使接受率为 1，当前草稿成本仍高于基线 decode，不宜打开投机。")
        rec = "".join(bits)
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "best_draft_length": None if best is None else best["draft_length"],
        "best_acceptance_rate": None if best is None else best["acceptance_rate"],
        "best_expected_tokens_per_step": None if best is None else best["expected_tokens_per_step"],
        "best_speedup": None if best is None else best["speedup"],
        "best_tpot_ms": None if best is None else best["tpot_ms"],
        "best_decode_tok_s": None if best is None else best["decode_tok_s"],
        "baseline_tpot_ms": base["tpot_ms"],
        "baseline_decode_tok_s": base["decode_tok_s"],
        "baseline_bottleneck": base["bottleneck"],
        "baseline_regime": base["regime"],
        "baseline_arithmetic_intensity": base_ai,
        "verify_regime": None if best is None else best["verify_regime"],
        "verify_arithmetic_intensity": best_ai,
        "regime_shift": shift,
        "crossover_batch": crossover_batch,
        "remains_faster": remains_faster,
        "alpha_breakeven": be_best,
        "chip_balance_flop_per_byte": balance,
        "reference_accept": ref_accept,
    }


def compute_spec_insight(sc: Scenario, *, draft_lengths=None, acceptance_rates=None,
                         accept_model=None, draft_cost_ratio=None, draft_model=None,
                         spec_topk=None, spec_draft_tokens=None, batch_sizes=None,
                         batches=None, reference_accept=None, seq_len=None,
                         context_len=None, batch_size=None) -> dict:
    """Baseline decode, draft-length x acceptance sweep, batch crossover, breakeven.

    Every reported TPOT, tok/s, bound and arithmetic intensity is evaluate().
    ``draft_cost_ratio`` is rejected: the engine prices MTP / DSpark / an
    independent draft model, not a scalar overhead. A model with no MTP
    module, no DSpark draft and no draft_model raises ValueError.
    """
    sc = _require_scenario(sc)
    if draft_cost_ratio is not None:
        raise ValueError("draft_cost_ratio is not an engine lever; use MTP / DSpark "
                         "or serving.draft_model for draft overhead")
    model = get_model(sc.model)
    _require_model(model)
    ctx = _ctx_override(seq_len, context_len)
    if batch_size is not None:
        sc = replace(sc, serving=replace(sc.serving, batch=_pos_int(batch_size, "batch_size", 1, SERVING_MAX)))
    if ctx is not None:
        sc = replace(sc, serving=replace(sc.serving, ctx=ctx, prompt=max(int(sc.serving.prompt), 1)))
    dm = sc.serving.draft_model if draft_model is None else draft_model
    if not isinstance(dm, str):
        raise ValueError("draft_model must be a model id string")
    if dm:
        draft = get_model(dm)
        if draft.domain != "llm":
            raise ValueError(f"draft_model {dm!r} must be a text LLM")
    if not _can_speculate(model, dm):
        raise ValueError("spec insight needs MTP / DSpark layers or serving.draft_model")
    topk = sc.serving.spec_topk if spec_topk is None else _pos_int(spec_topk, "spec_topk", 1, 10)
    n_draft = (sc.serving.spec_draft_tokens if spec_draft_tokens is None
               else _pos_int(spec_draft_tokens, "spec_draft_tokens", 0, 64))
    if n_draft == 1:
        raise ValueError("spec_draft_tokens must be 0 (auto) or >= 2")
    model_name = _accept_model(accept_model if accept_model is not None
                               else sc.serving.spec_tree_accept_model, topk)
    lengths = _draft_lengths(draft_lengths)
    rates = list(_rate_list(acceptance_rates))
    ref = sc.serving.spec_accept if reference_accept is None else _accept_rate(
        reference_accept, "reference_accept")
    if ref not in rates:
        rates.append(ref)
        rates = sorted(set(rates))
    if batch_sizes is not None and batches is not None and list(batch_sizes) != list(batches):
        raise ValueError("batch_sizes and batches must match when both are set")
    sweep_batches = _batch_sizes(batch_sizes if batch_sizes is not None else batches,
                                 int(sc.serving.batch))
    base_sc = sc.colocated()
    if base_sc.serving.phase != "decode":
        base_sc = replace(base_sc, serving=replace(base_sc.serving, phase="decode"))
    ev = _Eval(base_sc)
    target_batch = int(base_sc.serving.batch)
    base = _point(ev, target_batch, 0, ref, model_name, 1, 0, "")
    if base["error"]:
        raise ValueError("baseline evaluate() failed")
    sweep = []
    for k in lengths:
        for a in rates:
            pt = _point(ev, target_batch, k, a, model_name, topk, n_draft, dm)
            sweep.append(_sweep_row(pt, base))
    best = _best_at_accept(sweep, ref)
    curve_k = lengths[0] if best is None else int(best["draft_length"])
    curve = []
    kept_batches = []
    for b in sweep_batches:
        b_base = _point(ev, b, 0, ref, model_name, 1, 0, "")
        b_spec = _point(ev, b, curve_k, ref, model_name, topk, n_draft, dm)
        if not b_base["feasible"] and not b_spec["feasible"]:
            continue
        kept_batches.append(b)
        curve.append(_batch_row(b, b_base, b_spec))
    if not curve:
        for b in sweep_batches:
            b_base = _point(ev, b, 0, ref, model_name, 1, 0, "")
            b_spec = _point(ev, b, curve_k, ref, model_name, topk, n_draft, dm)
            kept_batches.append(b)
            curve.append(_batch_row(b, b_base, b_spec))
    crossover_batch, remains_faster = _crossover(curve)
    breakeven = [_breakeven(ev, target_batch, k, model_name, topk, n_draft, dm, base)
                 for k in lengths]
    balance = _chip_balance(base_sc)
    summary = _summary(base, sweep, curve, breakeven, best, ref, crossover_batch,
                       remains_faster, balance)
    baseline = {
        "tpot_ms": base["tpot_ms"], "decode_tok_s": base["decode_tok_s"],
        "tok_s_per_chip": base["tok_s_per_chip"], "step_ms": base["step_ms"],
        "bottleneck": base["bottleneck"], "regime": base["regime"],
        "limiting_factor": base["bottleneck"],
        "arithmetic_intensity": base["arithmetic_intensity"],
        "compute_util": base["compute_util"], "memory_util": base["memory_util"],
        "array_util": base["array_util"],
        "hbm_used_GB": base["hbm_used_GB"], "hbm_headroom_GB": base["hbm_headroom_GB"],
        "feasible": base["feasible"], "oom": base["oom"],
        "expected_tokens_per_step": 1.0,
        "chip_balance_flop_per_byte": balance,
    }
    optimal = None if best is None else {
        "draft_length": best["draft_length"],
        "acceptance_rate": best["acceptance_rate"],
        "expected_tokens_per_step": best["expected_tokens_per_step"],
        "speedup": best["speedup"], "tpot_ms": best["tpot_ms"],
        "decode_tok_s": best["decode_tok_s"],
        "verify_bound": best["verify_bound"], "verify_regime": best["verify_regime"],
        "regime_shift": best["regime_shift"],
    }
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "batch": target_batch, "ctx": int(base_sc.serving.ctx),
        "prompt": int(base_sc.serving.prompt), "moe": bool(model.is_moe),
        "requested_phase": sc.serving.phase,
        "mtp_layers": len(model.mtp_layers), "draft": model.draft or "",
        "draft_model": dm, "accept_model": model_name,
        "spec_topk": topk, "spec_draft_tokens": n_draft,
        "draft_lengths": list(lengths), "acceptance_rates": list(rates),
        "batch_sizes": list(kept_batches), "reference_accept": ref,
        "layout": {"tp": int(sc.layout.tp), "pp": int(sc.layout.pp),
                   "ep": int(sc.layout.ep), "dp": int(sc.layout.dp)},
        "baseline": baseline, "sweep": sweep,
        "batch_crossover": {
            "draft_length": curve_k, "acceptance_rate": ref,
            "curve": curve, "crossover_batch": crossover_batch,
            "remains_faster": remains_faster,
        },
        "breakeven": breakeven, "optimal": optimal, "summary": summary,
        "evals": ev.n,
    }


insight_spec = compute_spec_insight

