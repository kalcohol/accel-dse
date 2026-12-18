"""0.539: Serving SLA goodput frontier and batch size for one scenario.

Every latency, byte and token rate is an evaluate() of the scenario.
Decode and prefill are separate evaluate() calls. Nothing is fitted.
``max_batch_no_oom`` and ``max_batch_under_sla`` are exact bisections.
Goodput is the decode throughput at the largest batch that meets the SLA
(output tokens/s that satisfy the latency caps) and that throughput per chip.
``energy_j_per_tok`` is set only when evaluate() itself reports joules.
Memory figures are decimal GB (1e9), the unit of Scenario.mem_cap_GB.
HBM used and headroom are the stage with the least DRAM headroom across
the decode result and the prefill result.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .evaluate import evaluate
from .scenario import SERVING_MAX, Scenario

DEFAULT_BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
DEFAULT_TPOT_TARGETS_MS = (5.0, 10.0, 20.0, 35.0, 50.0, 100.0)
DEFAULT_PROMPT_REGIMES = (1024, 8192, 32768)
_MAX_LIST = 64
_GB = 1e9
_J_KEYS = ("energy_j_per_tok", "j_per_tok", "J_per_tok", "J_per_unit", "j_per_unit")


def _require_scenario(sc) -> Scenario:
    if not isinstance(sc, Scenario):
        raise ValueError("scenario must be a Scenario")
    return sc


def _require_model(model) -> None:
    if model.domain not in ("llm", "vlm") or not model.kv_cache:
        raise ValueError(f"sla insight needs an autoregressive LLM (domain {model.domain!r})")


def _pos_ms(v, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0")
    return float(v)


def _opt_ms(v, name: str) -> float | None:
    if v is None:
        return None
    return _pos_ms(v, name)


def _max_batch(n) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= SERVING_MAX:
        raise ValueError(f"max_batch must be an integer in [1, {SERVING_MAX}]")
    return n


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


def _ms_list(raw, name: str) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a sequence of millisecond targets")
    if not raw or len(raw) > _MAX_LIST:
        raise ValueError(f"{name} must have 1 to {_MAX_LIST} entries")
    return [_pos_ms(v, f"{name} entry") for v in raw]


def _largest(pred, lo: int, hi: int) -> int | None:
    """Largest n in [lo, hi] with pred(n), or None when pred(lo) is false."""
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


class _Eval:
    """evaluate() cache keyed by batch, phase and prompt length."""

    def __init__(self, base: Scenario):
        self.base = base
        self.cache: dict = {}
        self.n = 0

    def at(self, batch: int, phase: str, prompt: int):
        key = (int(batch), phase, int(prompt))
        hit = self.cache.get(key)
        if hit is None:
            try:
                sv = replace(self.base.serving, phase=phase, batch=key[0], prompt=key[2])
                r = evaluate(replace(self.base, serving=sv))
                hit = (None, "evaluate returned no stages") if not r.stages else (r, None)
            except ValueError as exc:
                hit = (None, str(exc))
            self.cache[key] = hit
            self.n += 1
        return hit

    def point(self, batch: int, prompt: int, tpot_max: float, ttft_max: float | None) -> dict:
        dec, dec_err = self.at(batch, "decode", prompt)
        pre, pre_err = self.at(batch, "prefill", prompt)
        used, head = _hbm(dec, pre)
        oom = (dec is not None and not dec.fits) or (pre is not None and not pre.fits)
        error = dec_err is not None or pre_err is not None
        feasible = dec is not None and pre is not None and dec.fits and pre.fits and not error
        tpot = None if dec is None else float(dec.tpot) * 1e3
        ttft = None if pre is None else float(pre.ttft) * 1e3
        meets = feasible and tpot is not None and tpot <= tpot_max and (
            ttft_max is None or (ttft is not None and ttft <= ttft_max))
        return {
            "batch": int(batch), "feasible": feasible, "oom": oom, "meets_sla": meets,
            "tpot_ms": tpot, "ttft_ms": ttft,
            "throughput_tok_s": None if dec is None else float(dec.throughput),
            "tok_s_per_chip": None if dec is None else float(dec.per_card),
            "hbm_used_GB": used, "hbm_headroom_GB": head,
            "bottleneck": None if dec is None else dec.bound,
            "energy_j_per_tok": _energy_j(dec),
            "error": error,
        }


def _fits(p: dict) -> bool:
    return p["feasible"]


def _sla_ok(p: dict) -> bool:
    return p["meets_sla"]


def _fail_reason(p: dict, tpot_max: float, ttft_max: float | None) -> str:
    """Why batch 1 misses the SLA. Memory first, then TPOT, then TTFT."""
    if not p["feasible"]:
        return "oom"
    if p["tpot_ms"] is None or p["tpot_ms"] > tpot_max:
        return "tpot_exceeded"
    if ttft_max is not None and (p["ttft_ms"] is None or p["ttft_ms"] > ttft_max):
        return "ttft_exceeded"
    return "oom"


def _limiting(ev: _Eval, under: int | None, no_oom: int | None, cap: int, prompt: int,
              tpot_max: float, ttft_max: float | None) -> str:
    if under is None:
        return "infeasible"
    if under >= cap:
        return "max_batch"
    if no_oom is not None and under >= no_oom:
        return "hbm_oom"
    nxt = ev.point(under + 1, prompt, tpot_max, ttft_max)
    if not nxt["feasible"]:
        return "hbm_oom"
    if nxt["tpot_ms"] is None or nxt["tpot_ms"] > tpot_max:
        return "sla_tpot"
    if ttft_max is not None and (nxt["ttft_ms"] is None or nxt["ttft_ms"] > ttft_max):
        return "sla_ttft"
    return "sla_tpot"


def _solve(ev: _Eval, prompt: int, tpot_max: float, ttft_max: float | None, cap: int):
    no_oom = _largest(lambda b: _fits(ev.point(b, prompt, tpot_max, ttft_max)), 1, cap)
    under = None if no_oom is None else _largest(
        lambda b: _sla_ok(ev.point(b, prompt, tpot_max, ttft_max)), 1, no_oom)
    limit = _limiting(ev, under, no_oom, cap, prompt, tpot_max, ttft_max)
    failed = None if under is not None else _fail_reason(ev.point(1, prompt, tpot_max, ttft_max), tpot_max, ttft_max)
    return no_oom, under, limit, failed


def _goodput(p: dict | None) -> tuple[float | None, float | None, float | None, float | None, float | None,
                                     float | None, str | None, float | None]:
    if p is None or not p["meets_sla"]:
        return (None, None, None, None, None, None, None, None)
    return (p["throughput_tok_s"], p["tok_s_per_chip"], p["tpot_ms"], p["ttft_ms"],
            p["hbm_used_GB"], p["hbm_headroom_GB"], p["bottleneck"], p["energy_j_per_tok"])


def _batches(raw, serving_batch: int, opt: int | None, cap: int) -> tuple[int, ...]:
    src = _int_list(raw, "batches", 1, cap, _MAX_LIST)
    if src is None:
        vals = [b for b in DEFAULT_BATCHES if b <= cap]
    else:
        vals = list(src)
    if 1 <= serving_batch <= cap:
        vals.append(serving_batch)
    if opt is not None:
        vals.append(opt)
    if not vals:
        raise ValueError("batches is empty after capping at max_batch")
    return tuple(sorted(set(vals)))


def _targets(raw, max_tpot_ms: float) -> tuple[float, ...]:
    src = _ms_list(raw, "tpot_targets_ms")
    vals = list(DEFAULT_TPOT_TARGETS_MS if src is None else src)
    vals.append(max_tpot_ms)
    return tuple(sorted(set(vals)))


def _prompts(raw, serving_prompt: int) -> tuple[int, ...]:
    src = _int_list(raw, "prompt_regimes", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_PROMPT_REGIMES if src is None else src)
    vals.append(serving_prompt)
    return tuple(sorted(set(vals)))


def _summary(no_oom, under, limit, failed, point, tpot_max: float, ttft_max: float | None, cap: int) -> dict:
    gp, gpc, tpot, ttft, used, head, bound, joules = _goodput(point)
    ttft_txt = "" if ttft_max is None else f" and {ttft_max:g} ms TTFT"
    if under is None:
        if failed == "tpot_exceeded":
            why = f"Batch 1 already exceeds {tpot_max:g} ms TPOT."
        elif failed == "ttft_exceeded":
            why = f"Batch 1 already exceeds {ttft_max:g} ms TTFT."
        else:
            why = "Batch 1 does not fit in HBM."
        headline = f"No batch in 1..{cap} meets {tpot_max:g} ms TPOT{ttft_txt}."
        recommendation = why + " Loosen the SLA or add HBM before raising the batch."
    else:
        headline = (f"Batch {under} meets {tpot_max:g} ms TPOT{ttft_txt} at {gp:.4g} tok/s "
                    f"({bound}, {limit}).")
        recommendation = {
            "sla_tpot": "TPOT binds before HBM. A faster decode step raises the SLA batch; more HBM does not.",
            "hbm_oom": "HBM is full before the latency SLA. More capacity or a smaller KV raises the batch.",
            "sla_ttft": "TTFT binds. Shorten the prompt or loosen the TTFT cap before raising the batch.",
            "max_batch": "The SLA still holds at max_batch. Raise max_batch to look for a larger batch.",
            "infeasible": "No batch meets the SLA.",
        }[limit]
    return {
        "headline": headline, "recommendation": recommendation,
        "max_batch_no_oom": no_oom, "max_batch_under_sla": under,
        "goodput_tok_s": gp, "goodput_per_chip": gpc, "limiting_factor": limit,
        "tpot_at_sla_ms": tpot, "ttft_at_sla_ms": ttft,
        "hbm_used_GB": used, "hbm_headroom_GB": head, "bottleneck": bound,
        "energy_j_per_tok": joules, "sla_failed": failed,
    }


def _sla_row(ev: _Eval, prompt: int, target: float, ttft_max: float | None, cap: int) -> dict:
    no_oom, under, limit, _failed = _solve(ev, prompt, target, ttft_max, cap)
    point = None if under is None else ev.point(under, prompt, target, ttft_max)
    gp, gpc, tpot, ttft, _used, _head, bound, _joules = _goodput(point)
    return {
        "tpot_target_ms": target, "feasible": under is not None, "opt_batch": under,
        "tpot_ms": tpot, "ttft_ms": ttft, "goodput_tok_s": gp, "goodput_per_chip": gpc,
        "bottleneck": bound, "limiting_factor": limit,
    }


def _regime_row(ev: _Eval, prompt: int, tpot_max: float, ttft_max: float | None, cap: int) -> dict:
    no_oom, under, limit, failed = _solve(ev, prompt, tpot_max, ttft_max, cap)
    point = None if under is None else ev.point(under, prompt, tpot_max, ttft_max)
    gp, gpc, tpot, ttft, _used, _head, _bound, _joules = _goodput(point)
    return {
        "prompt": prompt, "max_batch_no_oom": no_oom, "max_batch_under_sla": under,
        "goodput_tok_s": gp, "goodput_per_chip": gpc, "tpot_ms": tpot, "ttft_ms": ttft,
        "limiting_factor": limit, "sla_failed": failed,
    }


def _batch_row(p: dict) -> dict:
    return {
        "batch": p["batch"], "feasible": p["feasible"], "oom": p["oom"], "meets_sla": p["meets_sla"],
        "tpot_ms": p["tpot_ms"], "ttft_ms": p["ttft_ms"],
        "throughput_tok_s": p["throughput_tok_s"], "tok_s_per_chip": p["tok_s_per_chip"],
        "hbm_used_GB": p["hbm_used_GB"], "hbm_headroom_GB": p["hbm_headroom_GB"],
        "bottleneck": p["bottleneck"], "energy_j_per_tok": p["energy_j_per_tok"],
    }


def insight_sla(sc: Scenario, *, max_tpot_ms: float = 35.0, max_ttft_ms: float | None = None,
                batches: list[int] | None = None, tpot_targets_ms: list[float] | None = None,
                prompt_regimes: list[int] | None = None, max_batch: int = 1024) -> dict:
    """SLA goodput at the largest feasible batch, plus batch, TPOT and prompt sweeps.

    ``max_batch_no_oom`` is the largest integer batch in ``1..max_batch`` that
    fits in HBM on both decode and prefill. ``max_batch_under_sla`` is the
    largest batch in ``1..max_batch_no_oom`` whose decode TPOT is within
    ``max_tpot_ms`` and, when ``max_ttft_ms`` is set, whose prefill TTFT is
    within that cap. Both limits are exact bisections of evaluate(). A batch
    that does not meet the SLA is kept in ``batch_sweep`` with ``meets_sla``
    false. ``sla_failed`` is ``oom``, ``tpot_exceeded`` or ``ttft_exceeded``
    when no batch meets the SLA, and None when one does. A non-autoregressive
    model raises ValueError.
    """
    sc = _require_scenario(sc)
    model = get_model(sc.model)
    _require_model(model)
    tpot_max = _pos_ms(max_tpot_ms, "max_tpot_ms")
    ttft_max = _opt_ms(max_ttft_ms, "max_ttft_ms")
    cap = _max_batch(max_batch)
    # Validate list shapes before any evaluate(), including the max_batch cap on batches.
    _int_list(batches, "batches", 1, cap, _MAX_LIST)
    _ms_list(tpot_targets_ms, "tpot_targets_ms")
    _int_list(prompt_regimes, "prompt_regimes", 1, SERVING_MAX, _MAX_LIST)
    prompt = sc.serving.prompt
    base = sc.colocated()
    ev = _Eval(base)
    no_oom, under, limit, failed = _solve(ev, prompt, tpot_max, ttft_max, cap)
    point = None if under is None else ev.point(under, prompt, tpot_max, ttft_max)
    sweep_batches = _batches(batches, sc.serving.batch, under, cap)
    targets = _targets(tpot_targets_ms, tpot_max)
    regimes = _prompts(prompt_regimes, prompt)
    return {
        "model_id": sc.model, "max_tpot_ms": tpot_max, "max_ttft_ms": ttft_max,
        "n_chips": int(sc.layout.cards), "max_batch": cap, "batch": int(sc.serving.batch),
        "ctx": int(sc.serving.ctx), "prompt": int(prompt), "chip": sc.chip.name,
        "moe": bool(model.is_moe), "requested_phase": sc.serving.phase,
        "batches": list(sweep_batches), "tpot_targets_ms": list(targets),
        "prompt_regimes": list(regimes),
        "summary": _summary(no_oom, under, limit, failed, point, tpot_max, ttft_max, cap),
        "batch_sweep": [_batch_row(ev.point(b, prompt, tpot_max, ttft_max)) for b in sweep_batches],
        "sla_sweep": [_sla_row(ev, prompt, t, ttft_max, cap) for t in targets],
        "regime_sweep": [_regime_row(ev, p, tpot_max, ttft_max, cap) for p in regimes],
        "evals": ev.n,
    }
