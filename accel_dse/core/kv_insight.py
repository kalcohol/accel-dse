"""0.531: KV-cache and context-length scaling for one scenario.

Every byte and every latency is an evaluate() of the scenario. Nothing is
fitted. The active step is decode: context length and batch are Serving
replacements, and a KV dtype is a formats_override of "kv" (bf16, fp16, fp8,
int8, int4, or any other format the engine accepts). Memory figures are GiB
(2**30), the unit evaluate() uses for DRAM capacity. Per-token KV growth is
the difference of two neighbouring evaluate() calls.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .dtypes import fmt
from .evaluate import evaluate
from .scenario import SERVING_MAX, Scenario

DEFAULT_CTX_POINTS = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
KV_DTYPES = ("bf16", "fp16", "fp8", "int8", "int4")
_GIB = 1024.0 * 1024.0 * 1024.0
_CTX_CAP = 1 << 20


def _gib(n: float) -> float:
    return float(n) / _GIB


def _require(model) -> None:
    if model.domain not in ("llm", "vlm"):
        raise ValueError(f"kv insight needs an autoregressive LLM (domain {model.domain!r})")
    linear = any(layer.core is not None and layer.core.kind == "linear" for layer in model.layers)
    if not model.kv_cache and not linear:
        raise ValueError("kv insight needs a KV cache or recurrent state")


def _ctx_points(points) -> tuple[int, ...]:
    if points is None:
        return DEFAULT_CTX_POINTS
    if isinstance(points, (str, bytes)) or not isinstance(points, (tuple, list)):
        raise ValueError("ctx_points must be a sequence of context lengths")
    if len(points) > 64:
        raise ValueError("ctx_points must have at most 64 lengths")
    out = []
    for ctx in points:
        if isinstance(ctx, bool) or not isinstance(ctx, int) or not 0 <= ctx <= SERVING_MAX:
            raise ValueError(f"ctx_points entries must be integers in [0, {SERVING_MAX}]")
        out.append(ctx)
    return tuple(out)


def _dtypes(names) -> tuple[str, ...]:
    if names is None:
        return KV_DTYPES
    if isinstance(names, str) or not isinstance(names, (tuple, list)) or not names or len(names) > 8:
        raise ValueError("kv_dtypes must be 1 to 8 format names")
    out = []
    for name in names:
        if not isinstance(name, str):
            raise ValueError("kv_dtypes entries must be format names")
        fmt(name)
        out.append(name)
    return tuple(out)


def _seqs(scn: Scenario, batch: int) -> int:
    dp = max(1, int(scn.layout.dp))
    return max(1, math.ceil(batch / dp))


def _ctx_hi(model) -> tuple[int, str]:
    if model.max_ctx and model.max_ctx > 0:
        return min(int(model.max_ctx), SERVING_MAX), "model_max_ctx"
    return min(_CTX_CAP, SERVING_MAX), "search_cap"


class _Eval:
    """evaluate() cache keyed by decode context, batch and KV dtype."""

    def __init__(self, scn: Scenario, base_kv: str):
        self.scn = scn
        self.base_kv = base_kv
        self.cache: dict = {}
        self.n = 0

    def at(self, ctx: int, batch: int, kv: str):
        key = (int(ctx), int(batch), kv)
        hit = self.cache.get(key)
        if hit is None:
            scn = self.scn
            sv = scn.serving
            if sv.phase != "decode" or sv.ctx != key[0] or sv.batch != key[1]:
                scn = replace(scn, serving=replace(sv, phase="decode", ctx=key[0], batch=key[1]))
            if kv != self.base_kv:
                fo = dict(scn.formats_override)
                fo["kv"] = kv
                scn = replace(scn, formats_override=tuple(sorted(fo.items())))
            hit = evaluate(scn)
            if not hit.stages:
                raise ValueError("evaluate returned no stages")
            self.cache[key] = hit
            self.n += 1
        return hit


def _kv_bytes(r) -> float:
    return sum(stage.mem.kv_total for stage in r.stages)


def _state_bytes(r) -> float:
    return sum(stage.mem.state_total for stage in r.stages)


def _pick(r):
    """Card with the least DRAM headroom. One stage is the whole replica."""
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index)).mem


def _traffic(r) -> tuple[float, float, float]:
    kv = wt = st = 0.0
    for stage in r.stages:
        dram = stage.dram
        kv += dram.get("kv_read", 0.0) + dram.get("kv_write", 0.0)
        wt += dram.get("weights", 0.0)
        st += dram.get("state", 0.0)
    return kv, wt, st


def _share(part: float, whole: float) -> float:
    if whole <= 0.0:
        return 0.0
    return 100.0 * part / whole


def _per_token(ev: _Eval, ctx: int, batch: int, kv: str) -> float:
    """Bytes of KV added by one context token, from two evaluate() calls."""
    seqs = _seqs(ev.scn, batch)
    if ctx < SERVING_MAX:
        lo, hi = ev.at(ctx, batch, kv), ev.at(ctx + 1, batch, kv)
    else:
        lo, hi = ev.at(ctx - 1, batch, kv), ev.at(ctx, batch, kv)
    return (_kv_bytes(hi) - _kv_bytes(lo)) / seqs


def _memory(r, seqs: int, per_tok: float) -> dict:
    mem = _pick(r)
    weights = mem.stored_w
    kv = _kv_bytes(r)
    state = _state_bytes(r)
    act = mem.act_total
    total = mem.dram_need
    reserve = total - weights - kv - state - act
    return {
        "weights_gb": _gib(weights), "kv_gb": _gib(kv), "state_gb": _gib(state),
        "act_gb": _gib(act), "reserve_gb": _gib(reserve), "total_gb": _gib(total),
        "mem_cap_gb": _gib(mem.dram_cap), "headroom_gb": _gib(mem.dram_cap - total),
        "fits": bool(r.fits), "kv_share_of_mem_pct": _share(kv, total),
        "kv_bytes_per_tok": float(per_tok), "state_bytes_per_seq": float(state) / seqs,
    }


def _decode(r) -> dict:
    kv, wt, st = _traffic(r)
    return {
        "step_ms": float(r.step) * 1e3, "tok_per_s": float(r.throughput), "bound": r.bound,
        "kv_traffic_gb": _gib(kv), "weight_traffic_gb": _gib(wt), "state_traffic_gb": _gib(st),
        "kv_share_of_traffic_pct": _share(kv, kv + wt),
    }


def _crossed(r) -> bool:
    kv, wt, _st = _traffic(r)
    return kv >= wt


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


def _smallest(pred, lo: int, hi: int) -> int | None:
    """Smallest n in [lo, hi] with pred(n), or None when pred(hi) is false."""
    if lo > hi or not pred(hi):
        return None
    if pred(lo):
        return lo
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _max_ctx(ev: _Eval, batch: int, kv: str, hi: int, hi_kind: str):
    n = _largest(lambda c: ev.at(c, batch, kv).fits, 0, hi)
    if n is None:
        return None, None
    if n < hi:
        return n, "memory"
    return n, hi_kind


def _max_batch(ev: _Eval, ctx: int, kv: str):
    n = _largest(lambda b: ev.at(ctx, b, kv).fits, 1, SERVING_MAX)
    if n is None:
        return None, None
    if n < SERVING_MAX:
        return n, "memory"
    return n, "serving_max"


def _crossover(ev: _Eval, batch: int, kv: str, hi: int):
    """Smallest decode context where KV traffic catches weight traffic, else None."""
    if not _crossed(ev.at(hi, batch, kv)):
        return None
    return _smallest(lambda c: _crossed(ev.at(c, batch, kv)), 0, hi)


def _sweep_point(ev: _Eval, ctx: int, batch: int, kv: str, model) -> dict:
    r = ev.at(ctx, batch, kv)
    step = _decode(r)
    return {
        "ctx": ctx, "fits": bool(r.fits),
        "exceeds_model_max_ctx": bool(model.max_ctx) and ctx > model.max_ctx,
        "kv_gb": _gib(_kv_bytes(r)), "total_gb": _gib(_pick(r).dram_need),
        "step_ms": step["step_ms"], "tok_per_s": step["tok_per_s"], "bound": step["bound"],
        "kv_share_of_traffic_pct": step["kv_share_of_traffic_pct"],
    }


def _dtype_row(ev: _Eval, ctx: int, batch: int, kv: str, base_step: float, hi: int, hi_kind: str) -> dict:
    r = ev.at(ctx, batch, kv)
    max_ctx, _by = _max_ctx(ev, batch, kv, hi, hi_kind)
    max_batch, _bb = _max_batch(ev, ctx, kv)
    speed = None if r.step <= 0.0 else base_step / float(r.step)
    return {
        "kv_dtype": kv, "kv_gb": _gib(_kv_bytes(r)), "fits": bool(r.fits),
        "step_ms": float(r.step) * 1e3, "tok_per_s": float(r.throughput),
        "speedup_vs_baseline": speed, "max_ctx_at_batch": max_ctx,
        "max_batch_at_ctx": max_batch, "kv_crossover_ctx": _crossover(ev, batch, kv, hi),
    }


def kv_insight(scn: Scenario, *, ctx_points: tuple[int, ...] | None = None,
               kv_dtypes: tuple[str, ...] | None = None) -> dict:
    """Decode KV footprint, capacity limits, a context sweep and a KV-dtype sweep.

    Limits are exact bisections of evaluate().fits and of KV versus weight
    traffic. ``kv_crossover_ctx`` is None when KV traffic stays below weight
    traffic through the model's max context (sliding window, pure SSM, or a
    compressed cache). A context past ``max_ctx`` is still evaluated and
    flagged ``exceeds_model_max_ctx``. A non-autoregressive model raises
    ValueError.
    """
    if not isinstance(scn, Scenario):
        raise ValueError("scenario must be a Scenario")
    model = get_model(scn.model)
    _require(model)
    points = _ctx_points(ctx_points)
    base_kv = dict(scn.formats_override).get("kv", model.kv_fmt)
    dtypes = _dtypes(kv_dtypes)
    ev = _Eval(scn, base_kv)
    ctx, batch = scn.serving.ctx, scn.serving.batch
    base = ev.at(ctx, batch, base_kv)
    hi, hi_kind = _ctx_hi(model)
    max_ctx, ctx_by = _max_ctx(ev, batch, base_kv, hi, hi_kind)
    max_batch, batch_by = _max_batch(ev, ctx, base_kv)
    per_tok = _per_token(ev, ctx, batch, base_kv)
    return {
        "model": scn.model, "phase": "decode", "requested_phase": scn.serving.phase,
        "batch": batch, "ctx": ctx, "kv_dtype": base_kv,
        "model_max_ctx": int(model.max_ctx) if model.max_ctx else None,
        "memory": _memory(base, _seqs(scn, batch), per_tok), "decode": _decode(base),
        "max_ctx_at_batch": max_ctx, "max_ctx_bounded_by": ctx_by,
        "max_batch_at_ctx": max_batch, "max_batch_bounded_by": batch_by,
        "kv_crossover_ctx": _crossover(ev, batch, base_kv, hi),
        "ctx_sweep": [_sweep_point(ev, c, batch, base_kv, model) for c in points],
        "kv_dtype_sweep": [_dtype_row(ev, ctx, batch, kv, float(base.step), hi, hi_kind) for kv in dtypes],
        "evals": ev.n,
    }
