"""0.581: Batching, concurrency and continuous-batching goodput insight.

Every TTFT, TPOT, token rate, HBM byte count, fits flag and bound is an
evaluate() of the scenario after replacing serving.batch, serving.prompt,
serving.ctx or serving.phase. Nothing is fitted. Prefill TTFT is
Result.ttft. Decode TPOT is Result.tpot. Per-user decode rate is
1 / Result.tpot. System decode throughput is Result.throughput of that
decode evaluate(). Prefill token rate is Result.throughput of the prefill
evaluate(). HBM used / capacity / weights / KV come from MemPlan of the
tighter stage. Compute utilisation is StageTime.array_util of the heaviest
decode stage. HBM bandwidth utilisation is that stage's dram_bytes over
TPOT against System.dram_GBps. The HBM OOM ceiling is a bisection of the
evaluate() fits predicate. Chunked-prefill rows are prefill evaluate()
calls at each chunk length against the same decode TPOT.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .chip_insight import FLEET_CHIPS
from .dtypes import fmt
from .evaluate import evaluate
from .hardware import CHIPS, System
from .parallel import Layout
from .scenario import SERVING_MAX, Scenario

DEFAULT_MODEL = "qwen3-32b"
DEFAULT_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
DEFAULT_CHUNK_SIZES = (512, 1024, 2048, 4096)
DEFAULT_PROMPT_LEN = 2048
DEFAULT_DECODE_LEN = 512
DEFAULT_MAX_TTFT_MS = 2000.0
DEFAULT_MAX_TPOT_MS = 50.0
DEFAULT_TP = 1
_MAX_LIST = 32
_TP_MAX = 64
_LAT_MAX = 1e7
_GIB = 1024.0 * 1024.0 * 1024.0
_KNEE_GAIN = 1.35
_ITL_STALL_OK = 2.0
_CEILING_CAP = 8192
_DTYPES = ("bf16", "fp16", "fp8", "int8", "int4", "nvfp4", "mxfp4")
_KV_DTYPES = ("bf16", "fp16", "fp8", "int8", "int4")
_COMPUTE_BOUNDS = ("MAC", "FEED")
_MEMORY_BOUNDS = ("DRAM", "SLC")
_VECTOR_BOUNDS = ("VECTOR",)
_COMM_BOUNDS = ("LINK",)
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
    if model.domain not in ("llm", "vlm", "omni") or not model.kv_cache:
        raise ValueError(
            f"batch insight needs an autoregressive LLM (domain {model.domain!r})")
    params = int(model.params())
    if params <= 0:
        raise ValueError("batch insight needs a model with positive parameters")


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


def _dtype_name(raw, name: str = "dtype") -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{name} must be a format name")
    key = raw.lower()
    allowed = _KV_DTYPES if name == "kv_dtype" else _DTYPES
    if key not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)}")
    fmt(key)
    return key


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


def _apply_kv_dtype(sc: Scenario, kv_dtype: str | None) -> Scenario:
    if kv_dtype is None:
        return sc
    fo = dict(sc.formats_override)
    fo["kv"] = kv_dtype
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


def _phase_sc(sc: Scenario, phase: str, batch: int, prompt: int, ctx: int,
              out_len: int) -> Scenario:
    return replace(sc, serving=replace(sc.serving, phase=phase, batch=batch, ctx=ctx,
                                       prompt=prompt, out_len=out_len))


def _batch_grid(raw) -> tuple[int, ...]:
    src = _int_list(raw, "batch_sizes", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_BATCH_SIZES if src is None else src)
    return tuple(sorted(set(vals)))


def _chunk_grid(raw, prompt_len: int) -> tuple[int, ...]:
    src = _int_list(raw, "chunk_sizes", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_CHUNK_SIZES if src is None else src)
    capped = [min(int(v), int(prompt_len)) for v in vals]
    return tuple(sorted(set(capped)))


def _sys_of(sc: Scenario) -> System:
    return System(sc.chip, sc.mem_id, sc.mem_eff, sc.link, sc.d2d_link, sc.package_eff,
                  sc.net, sc.node_cards, sc.fabric, sc.layout.cards, sc.mem_cap_GB,
                  sc.kv_mem_frac, sc.kv_mem_eff)


def _tight(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index))


def _kv_bytes(r) -> float:
    return sum(float(stage.mem.kv_total) for stage in r.stages)


def _bound_kind(bound: str | None, fits: bool) -> str:
    if not fits:
        return "oom"
    if bound in _COMM_BOUNDS:
        return "interconnect"
    if bound in _MEMORY_BOUNDS:
        return "hbm_bw"
    if bound in _VECTOR_BOUNDS:
        return "vector"
    if bound in _COMPUTE_BOUNDS:
        return "compute"
    return "compute" if bound is None else bound.lower()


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


class _Eval:
    """evaluate() cache keyed by phase, batch, prompt and context."""

    def __init__(self, base: Scenario):
        self.base = base
        self.cache: dict = {}
        self.n = 0

    def run(self, phase: str, batch: int, prompt: int, ctx: int, out_len: int):
        key = (phase, int(batch), int(prompt), int(ctx), int(out_len))
        hit = self.cache.get(key)
        if hit is None:
            sc = _phase_sc(self.base, phase, batch, prompt, ctx, out_len)
            try:
                r = evaluate(sc)
                hit = (None, "evaluate returned no stages") if not r.stages else (r, None)
            except (ValueError, KeyError) as exc:
                hit = (None, str(exc))
            self.cache[key] = hit
            self.n += 1
        return hit


def _hbm_pair(rp, rd) -> tuple[float | None, float | None, float | None, float | None]:
    mems = []
    kv = 0.0
    weights = None
    for r in (rp, rd):
        if r is None or not r.stages:
            continue
        mems.append(_tight(r).mem)
        kv = max(kv, _kv_bytes(r))
        w = float(_tight(r).mem.stored_w)
        weights = w if weights is None else max(weights, w)
    if not mems:
        return None, None, None, None
    mem = min(mems, key=lambda m: (m.dram_cap - m.dram_need))
    return float(mem.dram_need), float(mem.dram_cap), weights, kv


def _point(ev: _Eval, batch: int, prompt: int, decode_len: int, max_ttft_ms: float,
           max_tpot_ms: float) -> dict:
    ctx_p = prompt
    ctx_d = prompt + decode_len
    rp, err_p = ev.run("prefill", batch, prompt, ctx_p, decode_len)
    rd, err_d = ev.run("decode", batch, prompt, ctx_d, decode_len)
    used, cap, weights, kv = _hbm_pair(rp, rd)
    fits = bool(rp is not None and rd is not None and rp.fits and rd.fits)
    ttft_ms = None if rp is None else float(rp.ttft) * 1e3
    tpot_ms = None if rd is None else float(rd.tpot) * 1e3
    per_user = None
    if rd is not None and rd.tpot > 0.0:
        per_user = 1.0 / float(rd.tpot)
    system = None if rd is None else float(rd.throughput)
    prefill_tok = None if rp is None else float(rp.throughput)
    compute_util = None
    hbm_bw_util = None
    bound = None if rd is None else rd.bound
    if rd is not None and rd.stages:
        heavy = rd.stages[rd.heaviest_stage]
        t = heavy.time
        compute_util = 100.0 * float(t.array_util)
        lat = float(rd.tpot)
        sysm = _sys_of(rd.scenario)
        if lat > 0.0 and sysm.dram_GBps > 0.0:
            hbm_bw_util = 100.0 * (float(t.dram_bytes) / lat) / (float(sysm.dram_GBps) * 1e9)
    meets_ttft = bool(fits and ttft_ms is not None and ttft_ms <= max_ttft_ms)
    meets_tpot = bool(fits and tpot_ms is not None and tpot_ms <= max_tpot_ms)
    meets_sla = bool(meets_ttft and meets_tpot)
    goodput = float(system) if (fits and meets_sla and system is not None) else 0.0
    return {
        "batch": int(batch),
        "fits_hbm": fits,
        "ttft_ms": _finite(ttft_ms),
        "tpot_ms": _finite(tpot_ms),
        "per_user_decode_tok_s": _finite(per_user),
        "system_decode_tok_s": _finite(system),
        "prefill_tok_s": _finite(prefill_tok),
        "hbm_used_gb": None if used is None else _finite(_gib(used)),
        "hbm_capacity_gb": None if cap is None else _finite(_gib(cap)),
        "hbm_util_pct": None if used is None or cap is None else _finite(_share(used, cap)),
        "kv_cache_gb": None if kv is None else _finite(_gib(kv)),
        "weights_gb": None if weights is None else _finite(_gib(weights)),
        "compute_util_pct": _finite(compute_util),
        "hbm_bw_util_pct": _finite(hbm_bw_util),
        "decode_bottleneck": _bound_kind(bound, fits),
        "decode_bound": bound,
        "prefill_bound": None if rp is None else rp.bound,
        "meets_ttft_sla": meets_ttft,
        "meets_tpot_sla": meets_tpot,
        "meets_sla": meets_sla,
        "goodput_tok_s": _finite(goodput),
        "error": err_p or err_d,
        "prefill": rp,
        "decode": rd,
    }


def _public_point(p: dict) -> dict:
    return {k: v for k, v in p.items() if k not in ("prefill", "decode")}


def _fits_batch(ev: _Eval, batch: int, prompt: int, decode_len: int) -> bool:
    rp, _err_p = ev.run("prefill", batch, prompt, prompt, decode_len)
    rd, _err_d = ev.run("decode", batch, prompt, prompt + decode_len, decode_len)
    return bool(rp is not None and rd is not None and rp.fits and rd.fits)


def _oom_driver(p1: dict | None, p_ceil: dict | None, ceiling: int | None) -> str:
    if p1 is None or not p1.get("fits_hbm"):
        return "weights"
    w = p1.get("weights_gb") or 0.0
    kv1 = p1.get("kv_cache_gb") or 0.0
    if ceiling is None:
        return "weights" if w >= kv1 else "kv_cache"
    if p_ceil is None:
        return "kv_cache" if kv1 > 0.0 else "weights"
    kv_c = p_ceil.get("kv_cache_gb") or 0.0
    used = p_ceil.get("hbm_used_gb") or 0.0
    cap = p_ceil.get("hbm_capacity_gb") or 0.0
    if w >= cap and w >= kv_c:
        return "weights"
    if kv_c > kv1 and (kv_c >= w or (used > 0.0 and kv_c / used >= 0.35)):
        return "kv_cache"
    return "weights" if w >= kv_c else "kv_cache"


def _knee(curve: list[dict]) -> tuple[dict | None, str]:
    feasible = [p for p in curve if p["fits_hbm"]]
    if not feasible:
        return None, "no feasible batch in the curve"
    prev_mem = False
    for p in feasible:
        kind = p["decode_bottleneck"]
        mem = kind == "hbm_bw"
        compute = kind == "compute"
        if prev_mem and compute:
            return p, (f"decode bottleneck transitions from hbm_bw to compute at batch "
                       f"{p['batch']}")
        if mem:
            prev_mem = True
    by_b = {int(p["batch"]): p for p in feasible}
    for p in feasible:
        b = int(p["batch"])
        b2 = b * 2
        nxt = by_b.get(b2)
        if nxt is None:
            continue
        a = p.get("system_decode_tok_s")
        c = nxt.get("system_decode_tok_s")
        if a is None or c is None or float(a) <= 0.0:
            continue
        gain = float(c) / float(a)
        if gain < _KNEE_GAIN:
            return nxt, (f"marginal throughput gain per 2x batch drops below "
                         f"{_KNEE_GAIN:g}x ({_fmt(gain)}x from batch {b} to {b2})")
    last = feasible[-1]
    return last, (f"no memory-to-compute transition and no 2x gain below "
                  f"{_KNEE_GAIN:g}x; knee falls back to the largest feasible batch "
                  f"{last['batch']}")


def _best(curve: list[dict], key: str, feasible_only: bool = True) -> dict | None:
    rows = [p for p in curve if (p["fits_hbm"] if feasible_only else True)
            and p.get(key) is not None]
    if not rows:
        return None
    return max(rows, key=lambda p: (float(p[key]), -int(p["batch"])))


def _op_batch(best_gp: dict | None, knee: dict | None, curve: list[dict]) -> int:
    if best_gp is not None and best_gp["fits_hbm"] and float(best_gp.get("goodput_tok_s") or 0.0) > 0.0:
        return int(best_gp["batch"])
    if knee is not None:
        return int(knee["batch"])
    for p in curve:
        if p["fits_hbm"]:
            return int(p["batch"])
    return 1


def _chunked(ev: _Eval, batch: int, prompt: int, decode_len: int, chunks: tuple[int, ...],
             max_tpot_ms: float) -> dict:
    rd, err_d = ev.run("decode", batch, prompt, prompt + decode_len, decode_len)
    tpot_ms = None if rd is None else float(rd.tpot) * 1e3
    full, err_f = ev.run("prefill", batch, prompt, prompt, decode_len)
    full_ms = None if full is None else float(full.ttft) * 1e3
    full_itl = None if full_ms is None or tpot_ms is None else full_ms + tpot_ms
    rows = []
    for chunk in chunks:
        rp, err_p = ev.run("prefill", batch, chunk, chunk, decode_len)
        chunk_ms = None if rp is None else float(rp.ttft) * 1e3
        n_chunks = int(math.ceil(float(prompt) / float(chunk)))
        worst = None if chunk_ms is None or tpot_ms is None else chunk_ms + tpot_ms
        stall = None if worst is None or tpot_ms is None or tpot_ms <= 0.0 else worst / tpot_ms
        meets = bool(worst is not None and worst <= max_tpot_ms)
        rows.append({
            "chunk_size": int(chunk),
            "chunks_per_prompt": n_chunks,
            "chunk_prefill_ms": _finite(chunk_ms),
            "decode_tpot_ms": _finite(tpot_ms),
            "worst_case_itl_ms": _finite(worst),
            "itl_stall_ratio": _finite(stall),
            "meets_itl_budget": meets,
            "fits_hbm": bool(rp is not None and rp.fits and rd is not None and rd.fits),
            "error": err_p or err_d,
        })
    rec = None
    reason = "no chunk size evaluated"
    ok = [r for r in rows if r["meets_itl_budget"] and r["fits_hbm"]]
    if ok:
        rec = max(ok, key=lambda r: r["chunk_size"])
        reason = (f"largest chunk whose worst-case ITL stays within {max_tpot_ms:g} ms")
    else:
        mild = [r for r in rows if r["fits_hbm"] and r["itl_stall_ratio"] is not None
                and r["itl_stall_ratio"] <= _ITL_STALL_OK]
        if mild:
            rec = max(mild, key=lambda r: r["chunk_size"])
            reason = (f"largest chunk whose ITL stall ratio stays within {_ITL_STALL_OK:g}x "
                      f"decode TPOT")
        elif rows:
            rec = min(rows, key=lambda r: (r["worst_case_itl_ms"] is None,
                                           r["worst_case_itl_ms"] or 0.0, r["chunk_size"]))
            reason = "no chunk meets the ITL budget; smallest worst-case ITL"
    stall_full = None if full_itl is None or tpot_ms is None or tpot_ms <= 0.0 else full_itl / tpot_ms
    return {
        "batch": int(batch),
        "prompt_len": int(prompt),
        "decode_tpot_ms": _finite(tpot_ms),
        "full_prompt_prefill_ms": _finite(full_ms),
        "full_prompt_itl_ms": _finite(full_itl),
        "full_prompt_stall_ratio": _finite(stall_full),
        "itl_budget_ms": float(max_tpot_ms),
        "points": rows,
        "recommended_chunk_size": None if rec is None else rec["chunk_size"],
        "recommended_reason": reason,
        "error": err_f or err_d,
    }


def _snap(p: dict | None) -> dict | None:
    if p is None:
        return None
    return {
        "batch": p["batch"],
        "fits_hbm": p["fits_hbm"],
        "ttft_ms": p["ttft_ms"],
        "tpot_ms": p["tpot_ms"],
        "system_decode_tok_s": p["system_decode_tok_s"],
        "goodput_tok_s": p["goodput_tok_s"],
        "decode_bottleneck": p["decode_bottleneck"],
        "meets_sla": p["meets_sla"],
        "hbm_used_gb": p["hbm_used_gb"],
    }


def _summary(model_id: str, chip: str, prompt: int, decode_len: int, tp: int,
             ops: dict, chunked: dict, max_ttft_ms: float, max_tpot_ms: float) -> dict:
    b_max = ops["b_max_feasible"]
    b_knee = ops["b_knee"]
    b_gp = ops["b_best_goodput"]
    b_pk = ops["b_peak_throughput"]
    driver = ops["oom_driver"]
    rec_chunk = chunked.get("recommended_chunk_size")
    headline = (
        f"{model_id} on {chip}: B_max {None if b_max is None else b_max['batch']}, "
        f"knee {None if b_knee is None else b_knee['batch']}, "
        f"best goodput B {None if b_gp is None else b_gp['batch']}."
    )
    bits = [
        f"当前 {model_id}，芯片 {chip}，prompt {prompt}，decode {decode_len}，TP {tp}。",
        f"SLA 上限 TTFT {max_ttft_ms:g} ms、TPOT {max_tpot_ms:g} ms。",
        f"HBM 可放下的最大 batch B_max 为 "
        f"{'无' if b_max is None else b_max['batch']}，"
        f"二分得到的 OOM 上限 b_oom_ceiling 为 {ops['b_oom_ceiling']}，"
        f"OOM 主因是 {driver}。",
        f"拐点 batch b_knee 为 {'无' if b_knee is None else b_knee['batch']} "
        f"（{ops['knee_reason']}）。",
        f"满足 SLA 的最佳 goodput batch 为 "
        f"{'无' if b_gp is None else b_gp['batch']}，"
        f"goodput {_fmt(None if b_gp is None else b_gp['goodput_tok_s'])} tok/s；"
        f"不计 SLA 的峰值吞吐 batch 为 "
        f"{'无' if b_pk is None else b_pk['batch']}，"
        f"相对 B=1 的吞吐增益 {_fmt(ops['batch_efficiency_gain'])}x。",
    ]
    if rec_chunk is not None:
        bits.append(
            f"Chunked-prefill 建议 chunk {rec_chunk}："
            f"{chunked.get('recommended_reason')}。"
            f"整段 prompt prefill 最坏 ITL "
            f"{_fmt(chunked.get('full_prompt_itl_ms'))} ms，"
            f"stall 比 {_fmt(chunked.get('full_prompt_stall_ratio'))}。")
    recs = []
    if driver == "kv_cache":
        recs.append({
            "kind": "kv_quant",
            "text": "KV cache 随 batch 增长并主导 HBM，优先把 KV 量化到 fp8 / int8 以抬高 B_max。",
        })
    if driver == "weights":
        recs.append({
            "kind": "raise_tp",
            "text": "权重占用主导 HBM，提高 TP 把权重分片到更多卡，才能放下更大 batch。",
        })
    stall = chunked.get("full_prompt_stall_ratio")
    if stall is not None and stall > _ITL_STALL_OK:
        recs.append({
            "kind": "chunked_prefill",
            "chunk_size": rec_chunk,
            "text": (f"整段 prompt prefill 会把 decode ITL 拉高到 "
                     f"{_fmt(chunked.get('full_prompt_itl_ms'))} ms，"
                     f"建议启用 chunked prefill，chunk 取 {rec_chunk}。"),
        })
    if b_gp is not None and b_pk is not None and b_gp["batch"] != b_pk["batch"]:
        recs.append({
            "kind": "sla_vs_peak",
            "text": (f"SLA 最佳 batch {b_gp['batch']} 低于峰值吞吐 batch {b_pk['batch']}，"
                     f"继续加大 batch 会先撞上 TTFT / TPOT 上限。"),
        })
    if b_knee is not None:
        recs.append({
            "kind": "knee",
            "batch": b_knee["batch"],
            "text": (f"连续 batching 宜靠近拐点 B={b_knee['batch']} 运行："
                     f"{ops['knee_reason']}。"),
        })
    if not recs:
        recs.append({
            "kind": "hold",
            "text": "当前曲线上 HBM、SLA 与拐点一致，保持推荐 batch 即可。",
        })
    rec = "".join(bits)
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "recommendations": recs,
    }


def analyze_batch_scaling(sc: Scenario, *, model=None, chip=None, tp=None, dtype=None,
                          prompt_len=None, decode_len=None, gen_len=None, output_len=None,
                          batch_sizes=None, batches=None, max_ttft_ms=None, max_tpot_ms=None,
                          chunk_sizes=None, kv_dtype=None) -> dict:
    """Batch-size scaling, SLA goodput and chunked-prefill ITL from evaluate().

    Every curve point is a prefill evaluate() plus a decode evaluate() at that
    batch. Prefill uses ctx = prompt_len. Decode uses ctx = prompt_len +
    decode_len so KV occupancy covers the generated tokens. Unknown models,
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
    prompt = DEFAULT_PROMPT_LEN if prompt_len is None else _pos_int(
        prompt_len, "prompt_len", 1, SERVING_MAX)
    out_len = _alias_int(decode_len, gen_len, "decode_len", "gen_len", 1, SERVING_MAX)
    out_len = _alias_int(out_len, output_len, "decode_len", "output_len", 1, SERVING_MAX)
    if out_len is None:
        out_len = DEFAULT_DECODE_LEN
    dtype_v = _dtype_name(dtype)
    kv_v = _dtype_name(kv_dtype, "kv_dtype")
    if tp is None:
        tp_v = int(sc.layout.tp) if int(sc.layout.tp) >= 1 else DEFAULT_TP
        tp_v = _pos_int(tp_v, "tp", 1, _TP_MAX)
    else:
        tp_v = _pos_int(tp, "tp", 1, _TP_MAX)
    ttft_max = DEFAULT_MAX_TTFT_MS if max_ttft_ms is None else _pos_float(
        max_ttft_ms, "max_ttft_ms", _LAT_MAX)
    tpot_max = DEFAULT_MAX_TPOT_MS if max_tpot_ms is None else _pos_float(
        max_tpot_ms, "max_tpot_ms", _LAT_MAX)
    grid_raw = _alias_raw(batch_sizes, batches, "batch_sizes", "batches")
    batches_g = _batch_grid(grid_raw)
    chunks = _chunk_grid(chunk_sizes, prompt)
    sc = sc.colocated()
    sc = replace(sc, layout=_layout_tp(sc, tp_v, bool(loaded.is_moe)))
    sc = _apply_dtype(sc, dtype_v)
    sc = _apply_kv_dtype(sc, kv_v)
    sv = replace(sc.serving, prompt=prompt, ctx=prompt, out_len=out_len,
                 ttft_slo_ms=ttft_max, tpot_slo_ms=tpot_max)
    sc = replace(sc, serving=sv)
    ev = _Eval(sc)
    raw_curve = [_point(ev, b, prompt, out_len, ttft_max, tpot_max) for b in batches_g]
    if raw_curve and raw_curve[0]["error"] and raw_curve[0]["prefill"] is None:
        raise ValueError(raw_curve[0]["error"] or "baseline evaluate() failed")
    curve = [_public_point(p) for p in raw_curve]
    feasible = [p for p in curve if p["fits_hbm"]]
    b_max = None if not feasible else max(feasible, key=lambda p: p["batch"])
    cap = min(SERVING_MAX, max(_CEILING_CAP, max(batches_g)))
    ceiling = _largest(lambda b: _fits_batch(ev, b, prompt, out_len), 1, cap)
    p1 = next((p for p in curve if p["batch"] == 1), None)
    if p1 is None:
        p1 = _public_point(_point(ev, 1, prompt, out_len, ttft_max, tpot_max))
    p_ceil = None
    if ceiling is not None:
        hit = next((p for p in curve if p["batch"] == ceiling), None)
        p_ceil = hit if hit is not None else _public_point(
            _point(ev, ceiling, prompt, out_len, ttft_max, tpot_max))
    driver = _oom_driver(p1, p_ceil, ceiling)
    knee, knee_reason = _knee(curve)
    sla_rows = [p for p in curve if p["fits_hbm"] and p["meets_sla"]]
    best_gp = None if not sla_rows else max(
        sla_rows, key=lambda p: (float(p["goodput_tok_s"] or 0.0), -int(p["batch"])))
    peak = _best(curve, "system_decode_tok_s", True)
    b1_sys = None if p1 is None else p1.get("system_decode_tok_s")
    gain = None
    if peak is not None and b1_sys is not None and float(b1_sys) > 0.0:
        gain = float(peak["system_decode_tok_s"]) / float(b1_sys)
    ops = {
        "b_max_feasible": _snap(b_max),
        "b_oom_ceiling": ceiling,
        "oom_driver": driver,
        "b_knee": _snap(knee),
        "knee_reason": knee_reason,
        "b_best_goodput": _snap(best_gp),
        "b_peak_throughput": _snap(peak),
        "batch_efficiency_gain": _finite(gain),
    }
    op_b = _op_batch(best_gp, knee, curve)
    chunked = _chunked(ev, op_b, prompt, out_len, chunks, tpot_max)
    dtype_used = dtype_v or loaded.act_fmt
    kv_used = kv_v or dict(sc.formats_override).get("kv") or loaded.kv_fmt
    summary = _summary(sc.model, sc.chip.name, prompt, out_len, tp_v, ops, chunked,
                       ttft_max, tpot_max)
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "mapping": sc.mapping, "batch_insight": True,
        "prompt_len": prompt, "decode_len": out_len, "gen_len": out_len,
        "output_len": out_len, "ctx_prefill": prompt, "ctx_decode": prompt + out_len,
        "dtype": dtype_used, "kv_dtype": kv_used, "tp": int(sc.layout.tp),
        "layout": {"tp": int(sc.layout.tp), "pp": int(sc.layout.pp),
                   "ep": int(sc.layout.ep), "dp": int(sc.layout.dp)},
        "batch_sizes": list(batches_g), "chunk_sizes": list(chunks),
        "max_ttft_ms": ttft_max, "max_tpot_ms": tpot_max,
        "curve": curve, "operating_points": ops, "chunked_prefill": chunked,
        "summary": summary, "summary_zh": summary["summary_zh"],
        "recommendations": summary["recommendations"],
        "evals": ev.n,
        "basis": ("evaluate() after serving.batch / prompt / ctx / phase replacement; "
                  "TTFT from prefill Result.ttft; TPOT from decode Result.tpot; "
                  "system decode tok/s from decode Result.throughput; HBM from MemPlan; "
                  "OOM ceiling from bisection of evaluate() fits; chunked-prefill ITL "
                  "from prefill evaluate() at each chunk length; no fitted batch formula"),
        "chips": sorted(set(CHIPS) | set(FLEET_CHIPS)),
    }


insight_batch = analyze_batch_scaling
compute_batch_insight = analyze_batch_scaling
batch_insight = analyze_batch_scaling

