"""0.577: Bio-AI protein folding and genomics sequence-length scaling insight.

Every latency, throughput, HBM byte count, fits flag, bound and stage-time
split is an evaluate() of the scenario after replacing workload.seq_len,
serving.batch, layout.tp / layout.sp, workload.recycles or the diffusion
step count. Nothing is fitted. Compute, memory and communication times are
StageTime of the heaviest stage of that evaluate(). Sequence / residue /
window geometry comes from Result.workload.info. Throughput KPIs come from
Result.domain_summary(). Empirical length-scaling exponents are
log(latency ratios) / log(length ratios) of consecutive evaluate() points.
HBM and SLA length ceilings are bisections of those evaluate() predicates.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .evaluate import evaluate
from .hardware import CHIPS
from .parallel import Layout
from .scenario import SERVING_MAX, Scenario

DEFAULT_MODEL = "boltz-1"
DEFAULT_PROTEIN_LENGTHS = (128, 256, 384, 512, 768, 1024)
DEFAULT_GENOMICS_LENGTHS = (2048, 4096, 8192, 16384, 32768)
DEFAULT_TP = (1, 2, 4, 8)
DEFAULT_SP = (1, 2, 4, 8)
DEFAULT_BATCHES = (1, 2, 4, 8)
DEFAULT_COMPARE_MODELS = ("alphafold2", "boltz-1", "protenix", "esmfold",
                          "esm2-3b", "carbon-a-1.2b")
_BIO_DOMAINS = ("protein", "genomics")
_PAIRFORMER = ("boltz-1", "protenix")
_MAX_LIST = 64
_GIB = 1024.0 * 1024.0 * 1024.0
_SEQ_MAX = 65536
_TP_MAX = 64
_SP_MAX = 64
_RECYCLE_MAX = 64
_STEP_MAX = 1000
_MSA_MAX = 65536
_SAMPLE_MAX = 64
_LAT_MAX = 1e7
_COMPUTE_BOUNDS = ("MAC", "VECTOR", "FEED")
_MEMORY_BOUNDS = ("DRAM", "SLC")
_DTYPES = ("bf16", "fp16", "fp8", "int8", "int4", "nvfp4", "mxfp4")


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
    if model.domain not in _BIO_DOMAINS:
        raise ValueError(
            f"bio insight needs a protein or genomics model (domain {model.domain!r})")
    params = int(model.params())
    if params <= 0:
        raise ValueError("bio insight needs a model with positive parameters")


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


def _opt_s(v, name: str) -> float | None:
    if v is None:
        return None
    return _pos_float(v, name, _LAT_MAX)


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


def _regime(model) -> str:
    if model.domain == "genomics":
        return "genomics_lm"
    if not model.is_pair:
        return "protein_lm"
    if model.id in _PAIRFORMER:
        return "pairformer"
    return "evoformer"


def _length_grid(raw, alias, serving_len: int, genomics: bool) -> tuple[int, ...]:
    src_raw = _alias_raw(raw, alias, "lengths", "seq_lens")
    src = _int_list(src_raw, "lengths", 1, _SEQ_MAX, _MAX_LIST)
    default = DEFAULT_GENOMICS_LENGTHS if genomics else DEFAULT_PROTEIN_LENGTHS
    vals = list(default if src is None else src)
    if 1 <= serving_len <= _SEQ_MAX:
        vals.append(serving_len)
    return tuple(sorted(set(vals)))


def _tp_grid(raw, serving_tp: int) -> tuple[int, ...]:
    src = _int_list(raw, "tp_grid", 1, _TP_MAX, _MAX_LIST)
    vals = list(DEFAULT_TP if src is None else src)
    if 1 <= serving_tp <= _TP_MAX:
        vals.append(serving_tp)
    return tuple(sorted(set(vals)))


def _sp_grid(raw, serving_sp: int) -> tuple[int, ...]:
    src = _int_list(raw, "sp_grid", 1, _SP_MAX, _MAX_LIST)
    vals = list(DEFAULT_SP if src is None else src)
    if 1 <= serving_sp <= _SP_MAX:
        vals.append(serving_sp)
    return tuple(sorted(set(vals)))


def _batch_grid(raw, alias, serving_batch: int) -> tuple[int, ...]:
    src_raw = _alias_raw(raw, alias, "batches", "batch_sizes")
    src = _int_list(src_raw, "batches", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_BATCHES if src is None else src)
    if 1 <= serving_batch <= SERVING_MAX:
        vals.append(serving_batch)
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


def _layout_of(sc: Scenario, tp: int, sp: int) -> Layout:
    lay = sc.layout
    return Layout(pp=int(lay.pp), tp=int(tp), dp=int(lay.dp), ep=1, etp=1,
                  sp=int(sp), cp=1)


def _bio_sc(sc: Scenario, model_id: str, seq_len: int, batch: int, tp: int, sp: int,
            recycles: int, steps: int, msa: int, samples: int) -> Scenario:
    base = sc if model_id == sc.model else replace(sc, model=model_id)
    wl = replace(base.workload, seq_len=int(seq_len), recycles=int(recycles),
                 steps=int(steps), msa=int(msa), samples=int(samples))
    sv = replace(base.serving, batch=int(batch))
    return replace(base, workload=wl, serving=sv, layout=_layout_of(base, tp, sp))


class _Eval:
    """evaluate() cache keyed by model and bio serving / workload knobs."""

    def __init__(self, base: Scenario):
        self.base = base
        self.cache: dict = {}
        self.n = 0

    def run(self, model_id: str, seq_len: int, batch: int, tp: int, sp: int,
            recycles: int, steps: int, msa: int, samples: int):
        key = (model_id, int(seq_len), int(batch), int(tp), int(sp),
               int(recycles), int(steps), int(msa), int(samples))
        hit = self.cache.get(key)
        if hit is None:
            sc = _bio_sc(self.base, model_id, seq_len, batch, tp, sp,
                         recycles, steps, msa, samples)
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


def _bound_kind(bound: str | None) -> str | None:
    if bound is None:
        return None
    if bound == "LINK":
        return "comm"
    if bound in _MEMORY_BOUNDS:
        return "memory"
    if bound in _COMPUTE_BOUNDS:
        return "compute"
    return bound.lower()


def _split(r) -> dict:
    st = r.stages[r.heaviest_stage]
    t = st.time
    g = r.domain_summary()
    info = g.get("workload") or {}
    compute_s = float(t.t_compute)
    memory_s = max(float(t.t_dram), float(t.t_slc))
    comm_s = float(t.t_link)
    tick = float(t.total)
    ai = None
    if t.dram_bytes > 0.0:
        ai = float(t.flops) / float(t.dram_bytes)
    genomics = r.model.domain == "genomics"
    seq_len = int(info.get("seq_len") or 0)
    return {
        "total_s": float(r.latency),
        "batch_ms": float(g.get("batch_ms") or (r.latency * 1e3)),
        "forward_ms": float(g.get("forward_ms") or 0.0),
        "tick_s": tick,
        "compute_s": compute_s,
        "memory_s": memory_s,
        "comm_s": comm_s,
        "t_array_s": float(t.t_array),
        "t_vector_s": float(t.t_vector),
        "t_dram_s": float(t.t_dram),
        "t_link_s": float(t.t_link),
        "compute_share_pct": _share(compute_s, tick),
        "memory_share_pct": _share(memory_s, tick),
        "comm_share_pct": _share(comm_s, tick),
        "arithmetic_intensity": ai,
        "array_util": float(t.array_util),
        "flops": float(t.flops),
        "dram_bytes": float(t.dram_bytes),
        "seq_len": seq_len,
        "tokens": int(info.get("tokens") or seq_len),
        "max_seq": info.get("max_seq"),
        "msa": info.get("msa"),
        "recycles": info.get("recycles"),
        "diff_steps": info.get("diff_steps"),
        "samples": info.get("samples"),
        "atoms": info.get("atoms"),
        "kmer": info.get("kmer"),
        "bp_per_window": info.get("bp_per_window"),
        "new_bp_per_window": info.get("new_bp_per_window"),
        "throughput": float(r.throughput),
        "per_card": float(r.per_card),
        "seq_per_s": float(g.get("seq_per_s_card") or r.per_card),
        "residues_per_s": None if genomics else g.get("residues_per_s_card"),
        "windows_per_s": g.get("windows_per_s_card") if genomics else None,
        "bp_per_s": g.get("bp_per_s_card") if genomics else None,
        "tokens_per_s": g.get("tokens_per_s_card") if genomics else None,
        "tflop_per_request": g.get("tflop_per_request"),
        "unit": g.get("unit"),
        "slo_ms": g.get("slo_ms"),
        "structure": bool(r.model.is_pair),
        "genomics": genomics,
    }


def _point(ev: _Eval, model_id: str, seq_len: int, batch: int, tp: int, sp: int,
           recycles: int, steps: int, msa: int, samples: int,
           target_latency_s: float | None, base_total_s: float | None = None,
           degree: int | None = None) -> dict:
    r, err = ev.run(model_id, seq_len, batch, tp, sp, recycles, steps, msa, samples)
    feasible = r is not None and err is None and bool(r.fits)
    split = None if r is None else _split(r)
    hbm_need = hbm_cap = hbm_util = None
    fits_hbm = False
    bound = None
    if r is not None:
        tight = _tight(r).mem
        hbm_need = _gib(tight.dram_need)
        hbm_cap = _gib(tight.dram_cap)
        hbm_util = _share(tight.dram_need, tight.dram_cap)
        fits_hbm = bool(r.fits)
        bound = r.bound
    total_s = None if split is None else split["total_s"]
    sla_ok = bool(feasible)
    if target_latency_s is not None and (total_s is None or total_s > target_latency_s):
        sla_ok = False
    speedup = None
    if base_total_s is not None and total_s is not None and total_s > 0.0:
        speedup = float(base_total_s) / float(total_s)
    scaling_eff = None
    if speedup is not None and degree is not None and degree > 0:
        scaling_eff = 100.0 * float(speedup) / float(degree)
    resolved_len = int(seq_len) if split is None else split["seq_len"]
    return {
        "seq_len": resolved_len, "length": resolved_len,
        "batch": int(batch), "tp": int(tp), "sp": int(sp),
        "recycles": None if split is None else split["recycles"],
        "diff_steps": None if split is None else split["diff_steps"],
        "msa": None if split is None else split["msa"],
        "samples": None if split is None else split["samples"],
        "feasible": feasible, "fits_hbm": fits_hbm,
        "oom": r is not None and not r.fits,
        "error": err,
        "total_s": None if split is None else _finite(split["total_s"]),
        "total_ms": None if split is None else _finite(split["total_s"] * 1e3),
        "batch_ms": None if split is None else _finite(split["batch_ms"]),
        "forward_ms": None if split is None else _finite(split["forward_ms"]),
        "compute_ms": None if split is None else _finite(split["compute_s"] * 1e3),
        "memory_ms": None if split is None else _finite(split["memory_s"] * 1e3),
        "comm_ms": None if split is None else _finite(split["comm_s"] * 1e3),
        "compute_share_pct": None if split is None else _finite(split["compute_share_pct"]),
        "memory_share_pct": None if split is None else _finite(split["memory_share_pct"]),
        "comm_share_pct": None if split is None else _finite(split["comm_share_pct"]),
        "arithmetic_intensity": None if split is None else _finite(split["arithmetic_intensity"]),
        "array_util": None if split is None else _finite(split["array_util"]),
        "hbm_need_gib": _finite(hbm_need), "hbm_cap_gib": _finite(hbm_cap),
        "hbm_util_pct": _finite(hbm_util),
        "throughput": None if split is None else _finite(split["throughput"]),
        "per_card": None if split is None else _finite(split["per_card"]),
        "seq_per_s": None if split is None else _finite(split["seq_per_s"]),
        "residues_per_s": None if split is None else _finite(split["residues_per_s"]),
        "windows_per_s": None if split is None else _finite(split["windows_per_s"]),
        "bp_per_s": None if split is None else _finite(split["bp_per_s"]),
        "tokens_per_s": None if split is None else _finite(split["tokens_per_s"]),
        "tflop_per_request": None if split is None else _finite(split["tflop_per_request"]),
        "tokens": None if split is None else split["tokens"],
        "atoms": None if split is None else split["atoms"],
        "kmer": None if split is None else split["kmer"],
        "bp_per_window": None if split is None else split["bp_per_window"],
        "new_bp_per_window": None if split is None else split["new_bp_per_window"],
        "unit": None if split is None else split["unit"],
        "bound": bound, "bound_kind": _bound_kind(bound),
        "speedup_vs_baseline": _finite(speedup),
        "scaling_efficiency_pct": _finite(scaling_eff),
        "sla_ok": sla_ok,
        "warnings": [] if r is None else list(r.warnings),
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


def _fits_len(ev: _Eval, model_id: str, n: int, batch: int, tp: int, sp: int,
              recycles: int, steps: int, msa: int, samples: int) -> bool:
    r, err = ev.run(model_id, n, batch, tp, sp, recycles, steps, msa, samples)
    return r is not None and err is None and bool(r.fits)


def _max_fit_len(ev: _Eval, model_id: str, batch: int, tp: int, sp: int,
                 recycles: int, steps: int, msa: int, samples: int) -> int | None:
    def pred(n: int) -> bool:
        return _fits_len(ev, model_id, n, batch, tp, sp, recycles, steps, msa, samples)

    return _largest(pred, 1, _SEQ_MAX)


def _max_sla_len(ev: _Eval, model_id: str, batch: int, tp: int, sp: int,
                 recycles: int, steps: int, msa: int, samples: int,
                 target_latency_s: float | None) -> int | None:
    if target_latency_s is None:
        return None

    def pred(n: int) -> bool:
        r, err = ev.run(model_id, n, batch, tp, sp, recycles, steps, msa, samples)
        return (r is not None and err is None and bool(r.fits)
                and float(r.latency) <= target_latency_s)

    return _largest(pred, 1, _SEQ_MAX)


def _exponent(prev: dict, row: dict) -> float | None:
    l0, l1 = prev.get("seq_len"), row.get("seq_len")
    t0, t1 = prev.get("total_s"), row.get("total_s")
    if (l0 is None or l1 is None or t0 is None or t1 is None
            or l0 <= 0 or l1 <= l0 or t0 <= 0.0 or t1 <= 0.0):
        return None
    return math.log(float(t1) / float(t0)) / math.log(float(l1) / float(l0))


def _exp_regime(exp: float | None) -> str | None:
    if exp is None:
        return None
    if exp >= 2.5:
        return "cubic"
    if exp >= 1.5:
        return "quadratic"
    if exp >= 0.75:
        return "near_linear"
    return "sublinear"


def _annotate_length_sweep(rows: list[dict]) -> list[dict]:
    out = []
    prev = None
    for row in rows:
        item = dict(row)
        exp = None if prev is None else _exponent(prev, row)
        item["scaling_exponent"] = _finite(exp)
        item["scaling_regime"] = _exp_regime(exp)
        out.append(item)
        if row.get("total_s") is not None:
            prev = row
    return out


def _median_exp(rows: list[dict]) -> float | None:
    vals = [r["scaling_exponent"] for r in rows if r.get("scaling_exponent") is not None]
    if not vals:
        return None
    vals = sorted(vals)
    mid = len(vals) // 2
    if len(vals) % 2:
        return float(vals[mid])
    return 0.5 * (float(vals[mid - 1]) + float(vals[mid]))


def _best_degree(rows: list[dict], key: str) -> dict | None:
    ok = [r for r in rows if r["total_s"] is not None]
    if not ok:
        return None
    fit = [r for r in ok if r["fits_hbm"]]
    pool = fit or ok
    return min(pool, key=lambda r: (r["total_s"], r[key]))


def _first_wall(base: dict) -> str:
    if not base.get("fits_hbm"):
        return "hbm_capacity"
    if base.get("bound") == "LINK":
        return "parallel_comm"
    if base.get("bound") in _MEMORY_BOUNDS:
        return "hbm_bandwidth"
    if (base.get("hbm_util_pct") or 0.0) >= 90.0:
        return "hbm_capacity"
    return "compute"


def _summary(base: dict, length_sweep: list[dict], tp_sweep: list[dict],
             sp_sweep: list[dict], model_id: str, chip: str, regime: str,
             max_fit: int | None, max_sla: int | None, best_tp: dict | None,
             best_sp: dict | None, pair: bool) -> dict:
    wall = _first_wall(base)
    last = None if not length_sweep else length_sweep[-1]
    med = _median_exp(length_sweep)
    headline = (
        f"{model_id} on {chip} {regime} L {base['seq_len']} batch {base['batch']} "
        f"TP {base['tp']} SP {base['sp']}: latency {_fmt(base['total_s'])} s, "
        f"first wall {wall}."
    )
    unit = "bp/s" if base.get("bp_per_s") is not None else "residues/s"
    rate = base.get("bp_per_s") if base.get("bp_per_s") is not None else base.get("residues_per_s")
    bits = [
        f"当前 {model_id} / {chip}，{regime}，序列长度 {base['seq_len']}，"
        f"batch {base['batch']}，TP {base['tp']}，SP {base['sp']}："
        f"总延迟 {_fmt(base['total_s'])} s，"
        f"计算份额 {_fmt(base['compute_share_pct'])}%，"
        f"访存份额 {_fmt(base['memory_share_pct'])}%，"
        f"通信份额 {_fmt(base['comm_share_pct'])}%，"
        f"算术强度 {_fmt(base['arithmetic_intensity'])}，"
        f"HBM {_fmt(base['hbm_need_gib'])} / {_fmt(base['hbm_cap_gib'])} GiB，"
        f"fits_hbm {base['fits_hbm']}。",
        f"吞吐 {_fmt(base['seq_per_s'])} seq/s，{_fmt(rate)} {unit}。",
    ]
    if med is None:
        bits.append("长度扫描点不足，没有经验缩放指数。")
    else:
        bits.append(
            f"相邻长度点的经验延迟缩放指数中位数约 {_fmt(med)} "
            f"（接近 2 为 O(L^2)，接近 3 为 O(L^3)）。")
    if max_fit is None:
        bits.append("当前配置下最短序列也放不进 HBM。")
    else:
        bits.append(f"HBM 放得下的最长序列约 {max_fit}。")
    if max_sla is None:
        bits.append("未给出折叠 / 窗口延迟 SLA，因此没有长度上限。")
    else:
        bits.append(f"给定延迟 SLA 下最长序列约 {max_sla}。")
    if pair:
        if best_sp is None:
            bits.append("DAP / SP 扫描没有得到可用点。结构模型的 pair stack 不做 TP，多卡请用 DAP (sp)。")
        else:
            bits.append(
                f"结构模型 pair stack 要求 TP = 1；扫描范围内最佳 DAP / SP 为 {best_sp['sp']}，"
                f"延迟 {_fmt(best_sp['total_s'])} s，"
                f"相对基线加速 {_fmt(best_sp['speedup_vs_baseline'])}。")
    elif best_tp is None:
        bits.append("TP 扫描没有得到可用点。")
    else:
        bits.append(
            f"扫描范围内最佳 TP 为 {best_tp['tp']}，"
            f"延迟 {_fmt(best_tp['total_s'])} s，"
            f"相对基线加速 {_fmt(best_tp['speedup_vs_baseline'])}。")
    if wall == "compute":
        bits.append("当前首先碰到计算墙：结构模型优先三角注意力 chunking / Flash 风格内核，"
                    "长复合体或基因组窗口可用 Ring / 序列并行，精度上可试 BF16 / FP8。")
    elif wall == "hbm_bandwidth":
        bits.append("当前首先碰到 HBM 带宽墙：降低 pair / 激活流量，"
                    "或对长序列启用 Flash / Ring attention 与 DAP 切分。")
    elif wall == "parallel_comm":
        bits.append("当前首先碰到并行通信墙：核对 TP 或 DAP 互连，或降低并行度。")
    else:
        bits.append("当前首先碰到 HBM 容量墙：缩短序列、提高 DAP / TP 切分激活，或换更大 HBM。")
    if last is not None:
        bits.append(
            f"最长扫描点 L {last['seq_len']}：总延迟 {_fmt(last['total_s'])} s，"
            f"经验指数 {_fmt(last.get('scaling_exponent'))}，"
            f"fits_hbm {last['fits_hbm']}。")
    rec = "".join(bits)
    recs = [
        {"kind": "wall", "wall": wall, "text": bits[-2] if last is None else bits[-2]},
        {"kind": "scaling", "exponent": med, "text": bits[2]},
        {"kind": "max_fit_seq_len", "seq_len": max_fit, "text": bits[3]},
        {"kind": "max_sla_seq_len", "seq_len": max_sla, "text": bits[4]},
        {"kind": "best_parallel",
         "tp": None if best_tp is None else best_tp["tp"],
         "sp": None if best_sp is None else best_sp["sp"],
         "text": bits[5]},
    ]
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "first_wall": wall,
        "empirical_scaling_exponent": _finite(med),
        "max_fit_seq_len": max_fit,
        "max_sla_seq_len": max_sla,
        "best_tp": None if best_tp is None else best_tp["tp"],
        "best_sp": None if best_sp is None else best_sp["sp"],
        "baseline_total_s": base["total_s"],
        "recommendations": recs,
    }


def _compare_row(ev: _Eval, model_id: str, seq_len: int, batch: int, tp: int, sp: int,
                 recycles: int, steps: int, msa: int, samples: int,
                 target_latency_s: float | None, force_len: bool) -> dict:
    model = _load_model(model_id)
    _require_model(model)
    native = model.workload
    use_len = seq_len if force_len else int(native.seq_len)
    use_tp = 1 if model.is_pair else tp
    use_rec = recycles if (force_len and model.is_pair) else 0
    use_steps = steps if (force_len and model.is_pair) else 0
    use_msa = msa if (force_len and model.is_pair) else 0
    use_smp = samples if (force_len and model.is_pair) else 0
    if not model.is_pair:
        use_rec = use_steps = use_msa = use_smp = 0
    row = _point(ev, model_id, use_len, batch, use_tp, sp, use_rec, use_steps,
                 use_msa, use_smp, target_latency_s)
    return {
        "model_id": model_id, "domain": model.domain, "regime": _regime(model),
        "structure": bool(model.is_pair),
        "seq_len": row["seq_len"], "batch": row["batch"],
        "tp": row["tp"], "sp": row["sp"],
        "total_s": row["total_s"], "throughput": row["throughput"],
        "seq_per_s": row["seq_per_s"], "residues_per_s": row["residues_per_s"],
        "bp_per_s": row["bp_per_s"], "fits_hbm": row["fits_hbm"],
        "bound": row["bound"], "hbm_need_gib": row["hbm_need_gib"],
        "point": row,
    }


def compute_bio_insight(sc: Scenario, *, lengths=None, seq_lens=None,
                        tp_grid=None, sp_grid=None, batches=None, batch_sizes=None,
                        seq_len=None, length=None, residues=None, bp=None,
                        batch_size=None, tp=None, sp=None, dtype=None,
                        recycles=None, diff_steps=None, steps=None,
                        msa=None, samples=None,
                        target_latency_s=None, fold_slo_s=None,
                        compare_models=None, compare=None) -> dict:
    """Sequence-length, TP / DAP / batch sweeps from evaluate().

    Every reported latency, throughput, HBM byte count, fits flag and bound
    is evaluate() of the same scenario after replacing workload.seq_len,
    serving.batch, layout.tp / layout.sp, recycles or diffusion steps.
    Non-bio, unknown and non-positive parameters raise ValueError.
    """
    sc = _require_scenario(sc)
    model = _load_model(sc.model)
    _require_model(model)
    if sc.chip.name not in CHIPS:
        raise ValueError(f"unknown chip {sc.chip.name!r}")
    len_ab = _alias_int(seq_len, length, "seq_len", "length", 1, _SEQ_MAX)
    len_cd = _alias_int(residues, bp, "residues", "bp", 1, _SEQ_MAX)
    len_ov = _alias_int(len_ab, len_cd, "seq_len", "residues", 1, _SEQ_MAX)
    batch = None if batch_size is None else _pos_int(batch_size, "batch_size", 1, SERVING_MAX)
    tp_ov = None if tp is None else _pos_int(tp, "tp", 1, _TP_MAX)
    sp_ov = None if sp is None else _pos_int(sp, "sp", 1, _SP_MAX)
    rec_ov = None if recycles is None else _pos_int(recycles, "recycles", 1, _RECYCLE_MAX)
    step_ov = _alias_int(diff_steps, steps, "diff_steps", "steps", 1, _STEP_MAX)
    msa_ov = None if msa is None else _pos_int(msa, "msa", 1, _MSA_MAX)
    smp_ov = None if samples is None else _pos_int(samples, "samples", 1, _SAMPLE_MAX)
    dtype_v = _dtype_name(dtype)
    sla_raw = _alias_raw(target_latency_s, fold_slo_s, "target_latency_s", "fold_slo_s")
    sla = _opt_s(sla_raw, "target_latency_s")
    compare_ids = _compare_ids(compare_models, compare)
    if not model.is_pair:
        if rec_ov is not None:
            raise ValueError("recycles is only valid for pair / structure models")
        if step_ov is not None:
            raise ValueError("diff_steps is only valid for structure models with a diffusion module")
        if msa_ov is not None:
            raise ValueError("msa is only valid for pair / structure models")
        if smp_ov is not None:
            raise ValueError("samples is only valid for structure models with a diffusion module")
    elif step_ov is not None:
        native_diff = 0 if model.workload is None else int(model.workload.diff_steps)
        if native_diff <= 0:
            raise ValueError("diff_steps is only valid for structure models with a diffusion module")
    if model.is_pair:
        tp_now = int(sc.layout.tp) if tp_ov is None else tp_ov
        if tp_now != 1:
            raise ValueError("structure models require tp = 1; use DAP (sp) / DP / PP")
    sv = sc.serving
    wl = sc.workload
    if batch is not None:
        sv = replace(sv, batch=batch)
    if len_ov is not None:
        wl = replace(wl, seq_len=len_ov)
    if rec_ov is not None:
        wl = replace(wl, recycles=rec_ov)
    if step_ov is not None:
        wl = replace(wl, steps=step_ov)
    if msa_ov is not None:
        wl = replace(wl, msa=msa_ov)
    if smp_ov is not None:
        wl = replace(wl, samples=smp_ov)
    lay = sc.layout
    if tp_ov is not None or sp_ov is not None:
        lay = _layout_of(sc, int(lay.tp) if tp_ov is None else tp_ov,
                         int(lay.sp) if sp_ov is None else sp_ov)
    sc = replace(sc, serving=sv, workload=wl, layout=lay)
    sc = _apply_dtype(sc, dtype_v)
    _pos_int(int(sc.serving.batch), "batch", 1, SERVING_MAX)
    nw = model.workload
    native_len = int(nw.seq_len) if nw is not None else 512
    native_rec = int(nw.recycles) if nw is not None else 0
    native_diff = int(nw.diff_steps) if nw is not None else 0
    native_msa = int(nw.msa) if nw is not None else 0
    native_smp = int(nw.samples) if nw is not None else 0
    l0 = int(sc.workload.seq_len) or native_len
    rec0 = int(sc.workload.recycles) or native_rec
    step0 = int(sc.workload.steps) or native_diff
    msa0 = int(sc.workload.msa) or native_msa
    smp0 = int(sc.workload.samples) or native_smp
    if not model.is_pair:
        rec0 = step0 = msa0 = smp0 = 0
    elif native_diff <= 0:
        step0 = 0
        smp0 = 0
    b0 = int(sc.serving.batch)
    tp0 = int(sc.layout.tp)
    sp0 = int(sc.layout.sp)
    _pos_int(l0, "seq_len", 1, _SEQ_MAX)
    _pos_int(tp0, "tp", 1, _TP_MAX)
    _pos_int(sp0, "sp", 1, _SP_MAX)
    if rec0:
        _pos_int(rec0, "recycles", 1, _RECYCLE_MAX)
    if step0:
        _pos_int(step0, "diff_steps", 1, _STEP_MAX)
    ev = _Eval(sc)
    base = _point(ev, sc.model, l0, b0, tp0, sp0, rec0, step0, msa0, smp0, sla)
    if base["error"]:
        raise ValueError(base["error"] or "baseline evaluate() failed")
    l0 = int(base["seq_len"])
    if base["recycles"]:
        rec0 = int(base["recycles"])
    if base["diff_steps"]:
        step0 = int(base["diff_steps"])
    if base["msa"]:
        msa0 = int(base["msa"])
    if base["samples"]:
        smp0 = int(base["samples"])
    genomics = model.domain == "genomics"
    len_grid = _length_grid(lengths, seq_lens, l0, genomics)
    tp_vals = _tp_grid(tp_grid, tp0)
    sp_vals = _sp_grid(sp_grid, sp0)
    batch_vals = _batch_grid(batches, batch_sizes, b0)
    base_s = base["total_s"]
    length_sweep = _annotate_length_sweep([
        _point(ev, sc.model, n, b0, tp0, sp0, rec0, step0, msa0, smp0, sla, base_s)
        for n in len_grid
    ])
    tp_sweep = [
        _point(ev, sc.model, l0, b0, n, sp0, rec0, step0, msa0, smp0, sla, base_s, n)
        for n in tp_vals
    ]
    sp_sweep = [
        _point(ev, sc.model, l0, b0, tp0, n, rec0, step0, msa0, smp0, sla, base_s, n)
        for n in sp_vals
    ]
    batch_sweep = [
        _point(ev, sc.model, l0, n, tp0, sp0, rec0, step0, msa0, smp0, sla, base_s, n)
        for n in batch_vals
    ]
    max_fit = _max_fit_len(ev, sc.model, b0, tp0, sp0, rec0, step0, msa0, smp0)
    max_sla = _max_sla_len(ev, sc.model, b0, tp0, sp0, rec0, step0, msa0, smp0, sla)
    best_tp = _best_degree(tp_sweep, "tp")
    best_sp = _best_degree(sp_sweep, "sp")
    regime = _regime(model)
    summary = _summary(base, length_sweep, tp_sweep, sp_sweep, sc.model, sc.chip.name,
                       regime, max_fit, max_sla, best_tp, best_sp, bool(model.is_pair))
    force_len = len_ov is not None or int(sc.workload.seq_len) > 0
    comparison = []
    if compare_ids is not None:
        for mid in compare_ids:
            comparison.append(_compare_row(
                ev, mid, l0, b0, tp0, sp0, rec0, step0, msa0, smp0, sla, force_len))
    meta = {
        "domain": model.domain, "regime": regime, "structure": bool(model.is_pair),
        "params": int(model.params()), "params_B": float(model.params()) / 1e9,
        "n_layers": int(model.n_layers), "hidden": int(model.hidden),
        "act_fmt": model.act_fmt, "w_fmt": model.fmt("mlp").fmt,
        "native_seq_len": native_len, "native_recycles": native_rec,
        "native_diff_steps": native_diff, "native_msa": native_msa,
        "native_samples": native_smp, "max_seq": None if nw is None else nw.max_seq,
    }
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "mapping": sc.mapping, "bio": True,
        "domain": model.domain, "regime": regime, "structure": bool(model.is_pair),
        "model": meta,
        "batch": b0, "seq_len": l0, "length": l0,
        "tp": tp0, "sp": sp0, "dtype": dtype_v or model.act_fmt,
        "recycles": rec0 or None, "diff_steps": step0 or None,
        "msa": msa0 or None, "samples": smp0 or None,
        "layout": {"tp": int(sc.layout.tp), "pp": int(sc.layout.pp),
                   "ep": int(sc.layout.ep), "dp": int(sc.layout.dp),
                   "sp": int(sc.layout.sp)},
        "lengths": list(len_grid), "seq_lens": list(len_grid),
        "tp_grid": list(tp_vals), "sp_grid": list(sp_vals),
        "batches": list(batch_vals),
        "target_latency_s": sla,
        "compare_models": None if compare_ids is None else list(compare_ids),
        "baseline": base, "length_sweep": length_sweep, "tp_sweep": tp_sweep,
        "sp_sweep": sp_sweep, "batch_sweep": batch_sweep,
        "scaling_sweep": {"length": length_sweep, "tp": tp_sweep, "sp": sp_sweep,
                          "batch": batch_sweep},
        "max_fit_seq_len": max_fit, "max_sla_seq_len": max_sla,
        "empirical_scaling_exponent": summary["empirical_scaling_exponent"],
        "best_tp": None if best_tp is None else best_tp["tp"],
        "best_sp": None if best_sp is None else best_sp["sp"],
        "model_comparison": comparison,
        "summary": summary, "summary_zh": summary["summary_zh"],
        "recommendations": summary["recommendations"],
        "evals": ev.n,
        "basis": ("evaluate() after workload.seq_len / serving.batch / layout.tp / "
                  "layout.sp / recycles / diffusion-step replacement; compute, memory "
                  "and communication times from StageTime; sequence geometry from "
                  "Result.workload.info; KPIs from Result.domain_summary(); "
                  "length-scaling exponents from consecutive evaluate() latencies; "
                  "HBM / SLA ceilings from evaluate() bisection; no fitted bio formula"),
        "chips": sorted(CHIPS),
    }


insight_bio = compute_bio_insight
bio_insight = compute_bio_insight

