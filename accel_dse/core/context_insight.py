"""0.563: Long-context and attention-architecture scaling insight.

Every TTFT, TPOT, token rate, attention / GEMM time, KV byte count, DRAM
traffic share and fits flag is an evaluate() of the scenario after replacing
serving.prompt / serving.ctx. Nothing is fitted. Attention time is
StageTime.t_arr_attn + t_vec_attn of the prefill evaluate(). GEMM / FFN time
is StageTime.t_array - t_arr_attn of that same stage. KV bytes and DRAM
traffic are MemPlan.kv_total and StageResult.dram of the decode evaluate().
Crossover and HBM ceilings are bisections of those evaluate() predicates.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .evaluate import evaluate
from .hardware import CHIPS
from .scenario import SERVING_MAX, Scenario

DEFAULT_MODEL = "qwen3-8b"
DEFAULT_PROMPT_LENS = (2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
DEFAULT_COMPARE_MODELS = ("qwen3-8b", "deepseek-v3", "qwen3-next-80b-a3b")
_MAX_LIST = 64
_GIB = 1024.0 * 1024.0 * 1024.0
_BATCH_SEARCH_MAX = 4096
_CTX_CAP = 1 << 20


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
    if model.domain not in ("llm", "vlm"):
        raise ValueError(f"context insight needs an autoregressive LLM (domain {model.domain!r})")
    linear = any(layer.core is not None and layer.core.kind == "linear" for layer in model.layers)
    if not model.kv_cache and not linear:
        raise ValueError("context insight needs a KV cache or recurrent state")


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


def _seqs(scn: Scenario, batch: int) -> int:
    dp = max(1, int(scn.layout.dp))
    return max(1, math.ceil(batch / dp))


def _arch_of(model) -> str:
    kinds = {layer.core.kind for layer in model.layers if layer.core is not None}
    has_lin = "linear" in kinds
    has_mla = "mla" in kinds
    has_gqa = "gqa" in kinds
    if has_lin and (has_mla or has_gqa):
        return "hybrid"
    if has_lin:
        return "linear"
    if has_mla:
        return "mla"
    if has_gqa:
        return "gqa"
    return "other"


def _prompt_grid(prompt_lens, ctx_points, context_lens, serving_prompt: int) -> tuple[int, ...]:
    a = _alias_raw(prompt_lens, ctx_points, "prompt_lens", "ctx_points")
    raw = _alias_raw(a, context_lens, "prompt_lens", "context_lens")
    src = _int_list(raw, "prompt_lens", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_PROMPT_LENS if src is None else src)
    if 1 <= serving_prompt <= SERVING_MAX:
        vals.append(serving_prompt)
    return tuple(sorted(set(vals)))


def _compare_ids(compare_models, compare) -> tuple[str, ...] | None:
    if compare_models is None and compare in (None, False):
        return None
    if compare_models is None and compare is True:
        return DEFAULT_COMPARE_MODELS
    if compare_models is True:
        return DEFAULT_COMPARE_MODELS
    if compare_models is False:
        if compare in (None, False):
            return None
        raise ValueError("compare_models and compare must match when both are set")
    if isinstance(compare_models, str) or not isinstance(compare_models, (list, tuple)):
        raise ValueError("compare_models must be a sequence of model ids")
    if not compare_models or len(compare_models) > 16:
        raise ValueError("compare_models must have 1 to 16 model ids")
    out = []
    seen = set()
    for mid in compare_models:
        if not isinstance(mid, str) or not mid:
            raise ValueError("compare_models entries must be model ids")
        if mid in seen:
            continue
        seen.add(mid)
        _require_model(_load_model(mid))
        out.append(mid)
    return tuple(out)


def _phase_sc(sc: Scenario, phase: str, batch: int, prompt: int, out_len: int) -> Scenario:
    return replace(sc, serving=replace(sc.serving, phase=phase, batch=batch, ctx=prompt,
                                       prompt=prompt, out_len=out_len))


class _Eval:
    """evaluate() cache keyed by model, phase, batch and context length."""

    def __init__(self, base: Scenario):
        self.base = base
        self.cache: dict = {}
        self.n = 0

    def run(self, model_id: str, phase: str, batch: int, prompt: int, out_len: int):
        key = (model_id, phase, int(batch), int(prompt), int(out_len))
        hit = self.cache.get(key)
        if hit is None:
            sc = self.base if model_id == self.base.model else replace(self.base, model=model_id)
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


def _kv_bytes(r) -> float:
    return sum(stage.mem.kv_total for stage in r.stages)


def _traffic(r) -> tuple[float, float, float]:
    kv = wt = total = 0.0
    for stage in r.stages:
        dram = stage.dram if isinstance(stage.dram, dict) else {}
        kv += float(dram.get("kv_read", 0.0)) + float(dram.get("kv_write", 0.0))
        wt += float(dram.get("weights", 0.0))
        total += float(stage.time.dram_bytes)
    return kv, wt, total


def _attn_gemm(r) -> tuple[float, float, float]:
    st = r.stages[r.heaviest_stage]
    t = st.time
    attn = float(t.t_arr_attn) + float(t.t_vec_attn)
    gemm = max(0.0, float(t.t_array) - float(t.t_arr_attn))
    return attn, gemm, float(t.total)


def _pair(ev: _Eval, model_id: str, batch: int, prompt: int, out_len: int):
    rd, err_d = ev.run(model_id, "decode", batch, prompt, out_len)
    rp, err_p = ev.run(model_id, "prefill", batch, prompt, out_len)
    return rd, rp, err_d, err_p


def _fits_pair(ev: _Eval, model_id: str, batch: int, prompt: int, out_len: int) -> bool:
    rd, rp, err_d, err_p = _pair(ev, model_id, batch, prompt, out_len)
    return (rd is not None and rp is not None and err_d is None and err_p is None
            and bool(rd.fits) and bool(rp.fits))


def _per_token(ev: _Eval, model_id: str, batch: int, prompt: int, out_len: int) -> float | None:
    seqs = _seqs(ev.base, batch)
    if prompt < SERVING_MAX:
        lo, _ = ev.run(model_id, "decode", batch, prompt, out_len)
        hi, _ = ev.run(model_id, "decode", batch, prompt + 1, out_len)
    elif prompt > 1:
        lo, _ = ev.run(model_id, "decode", batch, prompt - 1, out_len)
        hi, _ = ev.run(model_id, "decode", batch, prompt, out_len)
    else:
        return None
    if lo is None or hi is None:
        return None
    return (_kv_bytes(hi) - _kv_bytes(lo)) / seqs


def _point(ev: _Eval, model_id: str, batch: int, prompt: int, out_len: int,
           max_tpot_ms: float | None, max_ttft_ms: float | None) -> dict:
    rd, rp, err_d, err_p = _pair(ev, model_id, batch, prompt, out_len)
    err = err_d or err_p
    feasible = (rd is not None and rp is not None and err is None
                and bool(rd.fits) and bool(rp.fits))
    attn = gemm = stage_tot = None
    attn_share = gemm_share = None
    attn_dom = False
    if rp is not None:
        attn, gemm, stage_tot = _attn_gemm(rp)
        attn_share = _share(attn, stage_tot if stage_tot else float(rp.ttft))
        gemm_share = _share(gemm, stage_tot if stage_tot else float(rp.ttft))
        attn_dom = bool(attn > gemm)
    kv_b = kv_tok = kv_gib = None
    kv_traffic = wt_traffic = kv_share = None
    kv_dom = False
    hbm_need = hbm_cap = hbm_util = None
    fits_hbm = False
    if rd is not None:
        kv_b = _kv_bytes(rd)
        kv_gib = _gib(kv_b)
        kv_tok = _per_token(ev, model_id, batch, prompt, out_len)
        kv_traffic, wt_traffic, dram_tot = _traffic(rd)
        kv_share = _share(kv_traffic, kv_traffic + wt_traffic)
        kv_dom = bool(kv_traffic >= wt_traffic and (kv_traffic + wt_traffic) > 0.0)
        mem_d = _tight(rd).mem
        mem_p = _tight(rp).mem if rp is not None else mem_d
        tight = mem_p if (mem_p.dram_cap - mem_p.dram_need) < (mem_d.dram_cap - mem_d.dram_need) else mem_d
        hbm_need = _gib(tight.dram_need)
        hbm_cap = _gib(tight.dram_cap)
        hbm_util = _share(tight.dram_need, tight.dram_cap)
        fits_hbm = bool(rd.fits and (rp.fits if rp is not None else False))
    tpot_ms = None if rd is None else _finite(rd.tpot * 1e3)
    ttft_ms = None if rp is None else _finite(rp.ttft * 1e3)
    sla_ok = bool(feasible)
    if max_tpot_ms is not None and (tpot_ms is None or tpot_ms > max_tpot_ms):
        sla_ok = False
    if max_ttft_ms is not None and (ttft_ms is None or ttft_ms > max_ttft_ms):
        sla_ok = False
    model = _load_model(model_id)
    return {
        "prompt_len": int(prompt), "ctx": int(prompt), "batch": int(batch),
        "out_len": int(out_len), "gen_len": int(out_len),
        "feasible": feasible, "fits_hbm": fits_hbm,
        "oom": (rd is not None and not rd.fits) or (rp is not None and not rp.fits),
        "error": err,
        "exceeds_model_max_ctx": bool(model.max_ctx) and prompt > int(model.max_ctx),
        "ttft_ms": ttft_ms,
        "prefill_tok_s": None if rp is None else _finite(rp.throughput),
        "prefill_attn_ms": None if attn is None else attn * 1e3,
        "prefill_gemm_ms": None if gemm is None else gemm * 1e3,
        "prefill_attn_share_pct": _finite(attn_share),
        "prefill_ffn_share_pct": _finite(gemm_share),
        "prefill_gemm_share_pct": _finite(gemm_share),
        "attn_dominant": attn_dom,
        "prefill_bound": None if rp is None else rp.bound,
        "tpot_ms": tpot_ms,
        "decode_tok_s": None if rd is None else _finite(rd.throughput),
        "kv_bytes_per_tok": _finite(kv_tok),
        "kv_gib": _finite(kv_gib),
        "kv_bytes": _finite(kv_b),
        "kv_traffic_bytes": _finite(kv_traffic),
        "weight_traffic_bytes": _finite(wt_traffic),
        "kv_share_of_decode_traffic_pct": _finite(kv_share),
        "kv_dominant": kv_dom,
        "hbm_need_gib": _finite(hbm_need),
        "hbm_cap_gib": _finite(hbm_cap),
        "hbm_util_pct": _finite(hbm_util),
        "decode_bound": None if rd is None else rd.bound,
        "sla_ok": sla_ok,
        "warnings": ([] if rd is None else list(rd.warnings))
                    + ([] if rp is None else [w for w in rp.warnings if rd is None or w not in rd.warnings]),
    }


def _largest(pred, lo: int, hi: int) -> int | None:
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


def _search_hi(model, grid: tuple[int, ...], prompt: int) -> int:
    hi = max(grid) if grid else prompt
    hi = max(hi, prompt, _CTX_CAP)
    if model.max_ctx:
        hi = max(hi, min(int(model.max_ctx), SERVING_MAX))
    return min(int(hi), SERVING_MAX)


def _attn_pred(ev: _Eval, model_id: str, batch: int, out_len: int):
    def pred(n: int) -> bool:
        rp, err = ev.run(model_id, "prefill", batch, n, out_len)
        if rp is None or err is not None:
            return False
        attn, gemm, _tot = _attn_gemm(rp)
        return attn > gemm
    return pred


def _kv_pred(ev: _Eval, model_id: str, batch: int, out_len: int):
    def pred(n: int) -> bool:
        rd, err = ev.run(model_id, "decode", batch, n, out_len)
        if rd is None or err is not None:
            return False
        kv, wt, _tot = _traffic(rd)
        return kv >= wt and (kv + wt) > 0.0
    return pred


def _fit_pred(ev: _Eval, model_id: str, batch: int, out_len: int):
    def pred(n: int) -> bool:
        return _fits_pair(ev, model_id, batch, n, out_len)
    return pred


def _sla_pred(ev: _Eval, model_id: str, batch: int, out_len: int,
              max_tpot_ms: float | None, max_ttft_ms: float | None):
    def pred(n: int) -> bool:
        if not _fits_pair(ev, model_id, batch, n, out_len):
            return False
        rd, rp, err_d, err_p = _pair(ev, model_id, batch, n, out_len)
        if rd is None or rp is None or err_d or err_p:
            return False
        if max_tpot_ms is not None and rd.tpot * 1e3 > max_tpot_ms:
            return False
        if max_ttft_ms is not None and rp.ttft * 1e3 > max_ttft_ms:
            return False
        return True
    return pred


def _crossovers(ev: _Eval, model_id: str, batch: int, out_len: int, hi: int,
                max_tpot_ms: float | None, max_ttft_ms: float | None,
                longest: int) -> dict:
    attn_x = _smallest(_attn_pred(ev, model_id, batch, out_len), 1, hi)
    kv_x = _smallest(_kv_pred(ev, model_id, batch, out_len), 1, hi)
    max_fit = _largest(_fit_pred(ev, model_id, batch, out_len), 1, hi)
    max_batch = _largest(lambda b: _fits_pair(ev, model_id, b, longest, out_len),
                         1, min(SERVING_MAX, _BATCH_SEARCH_MAX))
    max_sla = None
    if max_tpot_ms is not None or max_ttft_ms is not None:
        max_sla = _largest(_sla_pred(ev, model_id, batch, out_len, max_tpot_ms, max_ttft_ms),
                           1, hi)
    return {
        "attn_crossover_tokens": attn_x,
        "kv_crossover_tokens": kv_x,
        "max_fit_context_tokens": max_fit,
        "max_batch_at_longest_context": max_batch,
        "max_sla_context_tokens": max_sla,
        "search_hi_tokens": hi,
        "longest_scanned_tokens": longest,
    }


def _first_wall(cross: dict, base: dict) -> str:
    cands = []
    if cross["attn_crossover_tokens"] is not None:
        cands.append((cross["attn_crossover_tokens"], "quadratic_attention"))
    if cross["kv_crossover_tokens"] is not None:
        cands.append((cross["kv_crossover_tokens"], "kv_bandwidth"))
    if cross["max_fit_context_tokens"] is not None:
        cands.append((cross["max_fit_context_tokens"] + 1, "hbm_capacity"))
    if not cands:
        if base.get("attn_dominant"):
            return "quadratic_attention"
        if base.get("kv_dominant"):
            return "kv_bandwidth"
        if not base.get("fits_hbm"):
            return "hbm_capacity"
        return "none"
    cands.sort()
    return cands[0][1]


def _lever(wall: str, arch: str) -> str:
    if wall == "hbm_capacity":
        if arch in ("mla", "hybrid", "linear"):
            return "larger_hbm"
        return "kv_quant_or_larger_hbm"
    if wall == "kv_bandwidth":
        if arch in ("mla", "hybrid", "linear"):
            return "kv_quant"
        return "kv_quant_fp8_int4"
    if wall == "quadratic_attention":
        if arch in ("hybrid", "linear"):
            return "context_parallel"
        return "mla_or_linear_or_cp"
    return "hold"


def _summary(base: dict, sweep: list[dict], cross: dict, arch: str, model_id: str,
             chip: str, batch: int) -> dict:
    wall = _first_wall(cross, base)
    lever = _lever(wall, arch)
    last = sweep[-1] if sweep else base
    headline = (
        f"{model_id} on {chip} batch {batch}: TTFT {_fmt(base['ttft_ms'])} ms, "
        f"attn share {_fmt(base['prefill_attn_share_pct'])}%, "
        f"KV {_fmt(base['kv_gib'])} GiB, first wall {wall}."
    )
    bits = [
        f"当前 {model_id} / {chip}，batch {batch}，prompt {base['prompt_len']}："
        f"TTFT {_fmt(base['ttft_ms'])} ms，注意力占 prefill {_fmt(base['prefill_attn_share_pct'])}%，"
        f"FFN/GEMM 占 {_fmt(base['prefill_ffn_share_pct'])}%，"
        f"decode TPOT {_fmt(base['tpot_ms'])} ms，KV {_fmt(base['kv_gib'])} GiB。",
    ]
    if cross["attn_crossover_tokens"] is None:
        bits.append("扫描范围内注意力时间尚未超过 FFN/GEMM。")
    else:
        bits.append(f"Prefill 注意力交叉点约 {cross['attn_crossover_tokens']} token："
                    "此后二次注意力时间超过线性 GEMM。")
    if cross["kv_crossover_tokens"] is None:
        bits.append("扫描范围内 decode KV 流量尚未超过权重读取。")
    else:
        bits.append(f"Decode KV 主导交叉点约 {cross['kv_crossover_tokens']} token："
                    "此后 KV-cache 流量超过权重读取。")
    if cross["max_fit_context_tokens"] is None:
        bits.append("当前 batch 下最短扫描上下文已经放不进 HBM。")
    else:
        bits.append(f"当前 batch 的 HBM 可放下的最长上下文约 {cross['max_fit_context_tokens']} token；"
                    f"最长扫描上下文上的最大可行 batch 约 {cross['max_batch_at_longest_context']}。")
    if cross["max_sla_context_tokens"] is not None:
        bits.append(f"给定 TTFT/TPOT SLA 下最长上下文约 {cross['max_sla_context_tokens']} token。")
    if wall == "quadratic_attention":
        bits.append("当前首先碰到的是二次注意力墙：优先 MLA / 线性或混合注意力，或加 context parallel。")
    elif wall == "kv_bandwidth":
        bits.append("当前首先碰到的是 KV 带宽墙：优先 KV 量化（FP8/INT4），MLA 已压缩 cache 时再考虑更大 HBM 带宽。")
    elif wall == "hbm_capacity":
        bits.append("当前首先碰到的是 HBM 容量墙：优先更大 HBM，或 KV 量化 / MLA 降低每 token 字节。")
    else:
        bits.append("扫描范围内尚未碰到注意力、KV 带宽或 HBM 容量墙。")
    bits.append(
        f"最长扫描点 prompt {last['prompt_len']}：注意力份额 {_fmt(last['prefill_attn_share_pct'])}%，"
        f"KV {_fmt(last['kv_gib'])} GiB，HBM 利用率 {_fmt(last['hbm_util_pct'])}%，"
        f"fits_hbm {last['fits_hbm']}。")
    rec = "".join(bits)
    recs = [
        {"kind": "wall", "wall": wall, "lever": lever, "text": bits[-2]},
        {"kind": "attn_crossover", "tokens": cross["attn_crossover_tokens"],
         "text": bits[1]},
        {"kind": "kv_crossover", "tokens": cross["kv_crossover_tokens"],
         "text": bits[2]},
        {"kind": "hbm_ceiling", "tokens": cross["max_fit_context_tokens"],
         "text": bits[3]},
    ]
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "arch": arch,
        "attn_crossover_tokens": cross["attn_crossover_tokens"],
        "kv_crossover_tokens": cross["kv_crossover_tokens"],
        "max_fit_context_tokens": cross["max_fit_context_tokens"],
        "max_batch_at_longest_context": cross["max_batch_at_longest_context"],
        "max_sla_context_tokens": cross["max_sla_context_tokens"],
        "first_wall": wall, "highest_leverage_lever": lever,
        "baseline_attn_share_pct": base["prefill_attn_share_pct"],
        "baseline_kv_gib": base["kv_gib"],
        "recommendations": recs,
    }


def _compare_row(ev: _Eval, model_id: str, batch: int, grid: tuple[int, ...],
                 out_len: int, max_tpot_ms, max_ttft_ms) -> dict:
    model = _load_model(model_id)
    _require_model(model)
    rows = [_point(ev, model_id, batch, p, out_len, max_tpot_ms, max_ttft_ms) for p in grid]
    hi = _search_hi(model, grid, grid[-1])
    cross = _crossovers(ev, model_id, batch, out_len, hi, max_tpot_ms, max_ttft_ms, grid[-1])
    marks = {}
    for mark in (32768, 131072, 262144):
        hit = next((r for r in rows if r["prompt_len"] == mark), None)
        if hit is None and mark in grid:
            hit = _point(ev, model_id, batch, mark, out_len, max_tpot_ms, max_ttft_ms)
        marks[str(mark)] = None if hit is None else {
            "ttft_ms": hit["ttft_ms"], "tpot_ms": hit["tpot_ms"],
            "prefill_attn_share_pct": hit["prefill_attn_share_pct"],
            "kv_gib": hit["kv_gib"], "fits_hbm": hit["fits_hbm"],
            "attn_dominant": hit["attn_dominant"], "kv_dominant": hit["kv_dominant"],
        }
    return {
        "model_id": model_id, "arch": _arch_of(model),
        "moe": bool(model.is_moe),
        "model_max_ctx": int(model.max_ctx) if model.max_ctx else None,
        "context_sweep": rows, "crossovers": cross, "marks": marks,
    }


def compute_context_insight(sc: Scenario, *, prompt_lens=None, ctx_points=None,
                            context_lens=None, batch_size=None, prompt_len=None,
                            gen_len=None, output_len=None, max_tpot_ms=None,
                            max_ttft_ms=None, compare_models=None, compare=None) -> dict:
    """Context-length sweep, attention / KV / HBM ceilings and optional arch comparison.

    Every reported TTFT, TPOT, tok/s, attention time, GEMM time, KV byte count,
    traffic share and fits flag is evaluate() of the same scenario after
    replacing serving.prompt and serving.ctx. Prefill and decode are separate
    evaluate() calls. Crossovers are bisections of those engine predicates.
    """
    sc = _require_scenario(sc)
    model = _load_model(sc.model)
    _require_model(model)
    if sc.chip.name not in CHIPS:
        raise ValueError(f"unknown chip {sc.chip.name!r}")
    batch = None if batch_size is None else _pos_int(batch_size, "batch_size", 1, SERVING_MAX)
    prompt = None if prompt_len is None else _pos_int(prompt_len, "prompt_len", 1, SERVING_MAX)
    out_len = _alias_int(gen_len, output_len, "gen_len", "output_len", 1, SERVING_MAX)
    tpot_cap = _opt_ms(max_tpot_ms, "max_tpot_ms")
    ttft_cap = _opt_ms(max_ttft_ms, "max_ttft_ms")
    compare_ids = _compare_ids(compare_models, compare)
    sv = sc.serving
    if batch is not None:
        sv = replace(sv, batch=batch)
    if prompt is not None:
        sv = replace(sv, prompt=prompt, ctx=prompt)
    if out_len is not None:
        sv = replace(sv, out_len=out_len)
    if sv.ctx < sv.prompt:
        sv = replace(sv, ctx=sv.prompt)
    if sv.prompt < 1:
        sv = replace(sv, prompt=sv.ctx)
    sc = replace(sc.colocated(), serving=sv)
    _pos_int(int(sc.serving.batch), "batch", 1, SERVING_MAX)
    _pos_int(int(sc.serving.prompt), "prompt_len", 1, SERVING_MAX)
    _pos_int(int(sc.serving.out_len), "gen_len", 1, SERVING_MAX)
    _pos_int(int(sc.serving.ctx), "ctx", 1, SERVING_MAX)
    ev = _Eval(sc)
    b0 = int(sc.serving.batch)
    p0 = int(sc.serving.prompt)
    o0 = int(sc.serving.out_len)
    grid = _prompt_grid(prompt_lens, ctx_points, context_lens, p0)
    base = _point(ev, sc.model, b0, p0, o0, tpot_cap, ttft_cap)
    if base["error"]:
        raise ValueError(base["error"] or "baseline evaluate() failed")
    sweep = [_point(ev, sc.model, b0, p, o0, tpot_cap, ttft_cap) for p in grid]
    hi = _search_hi(model, grid, p0)
    cross = _crossovers(ev, sc.model, b0, o0, hi, tpot_cap, ttft_cap, grid[-1])
    arch = _arch_of(model)
    summary = _summary(base, sweep, cross, arch, sc.model, sc.chip.name, b0)
    comparison = []
    if compare_ids is not None:
        for mid in compare_ids:
            comparison.append(_compare_row(ev, mid, b0, grid, o0, tpot_cap, ttft_cap))
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "mapping": sc.mapping, "arch": arch,
        "batch": b0, "ctx": int(sc.serving.ctx), "prompt": p0, "prompt_len": p0,
        "output_len": o0, "gen_len": o0, "out_len": o0,
        "moe": bool(model.is_moe),
        "model_max_ctx": int(model.max_ctx) if model.max_ctx else None,
        "layout": {"tp": int(sc.layout.tp), "pp": int(sc.layout.pp),
                   "ep": int(sc.layout.ep), "dp": int(sc.layout.dp)},
        "prompt_lens": list(grid), "context_lens": list(grid),
        "max_tpot_ms": tpot_cap, "max_ttft_ms": ttft_cap,
        "compare_models": None if compare_ids is None else list(compare_ids),
        "baseline": base, "context_sweep": sweep, "crossovers": cross,
        "attn_crossover_tokens": cross["attn_crossover_tokens"],
        "kv_crossover_tokens": cross["kv_crossover_tokens"],
        "max_fit_context_tokens": cross["max_fit_context_tokens"],
        "max_sla_context_tokens": cross["max_sla_context_tokens"],
        "arch_comparison": comparison,
        "summary": summary, "summary_zh": summary["summary_zh"],
        "recommendations": summary["recommendations"],
        "evals": ev.n,
        "basis": ("evaluate() after serving.prompt / serving.ctx replacement; "
                  "attention and GEMM times from StageTime; KV bytes from MemPlan; "
                  "no fitted attention or KV formula"),
        "chips": sorted(CHIPS),
    }


insight_context = compute_context_insight
context_insight = compute_context_insight

