"""0.567: MoE expert parallelism, All-to-All communication and load-imbalance insight.

Every TTFT, TPOT, token rate, HBM byte count, fits flag, bound and skew is an
evaluate() of the scenario after replacing layout (tp, ep), serving.batch,
link.GBps or serving.moe_skew. Nothing is fitted. All-to-All and TP collective
times are the same rank-op collectives evaluate() charges on the heaviest
stage, retimed with evaluate._comm. Expert / hot weight bytes are
stage_storage() of that layout, the same store MemPlan.stored_w uses.
Tokens per expert come from StageResult.exp_route and ir.moe_routing.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .catalog import get_model
from .evaluate import _comm, _tail_ops, evaluate
from .hardware import CHIPS, System
from .ir import (Phase, SkewSpec, build_rank_ops, embed_ops, hot_rank_probs,
                 moe_routing)
from .memplan import stage_storage
from .parallel import Layout
from .scenario import SERVING_MAX, Scenario

DEFAULT_MODEL = "qwen3-30b-a3b"
DEFAULT_N_CHIPS = 8
DEFAULT_MAX_CHIPS = 16
DEFAULT_BATCHES = (1, 4, 16, 32, 64, 128, 256)
DEFAULT_BW_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_SKEWS = (1.0, 1.25, 1.5, 2.0, 4.0)
_MAX_CHIPS = 64
_MAX_LIST = 64
_GIB = 1024.0 * 1024.0 * 1024.0
_BW_SCALE_MAX = 64.0
_SKEW_MAX = 64.0
_COMPUTE_BOUNDS = ("MAC", "VECTOR", "FEED")
_MEMORY_BOUNDS = ("DRAM", "SLC")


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
        raise ValueError(f"moe insight needs an autoregressive LLM (domain {model.domain!r})")
    if not model.is_moe:
        raise ValueError("moe insight needs a MoE model")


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


def _float_list(raw, name: str, hi: float, nmax: int, lo: float = 0.0) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a sequence of numbers")
    if not raw or len(raw) > nmax:
        raise ValueError(f"{name} must have 1 to {nmax} entries")
    out = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{name} entries must be finite numbers")
        x = float(v)
        if not lo <= x <= hi or (lo == 0.0 and x <= 0.0):
            raise ValueError(f"{name} entries must be finite numbers in ({lo:g}, {hi:g}]"
                             if lo == 0.0 else f"{name} entries must be finite numbers in [{lo:g}, {hi:g}]")
        out.append(x)
    return out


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


def _moe_geom(model) -> tuple[int, int]:
    layers = [layer.ffn for layer in model.layers if layer.ffn.kind == "moe"]
    if not layers:
        raise ValueError("moe insight needs a MoE model")
    n_experts = max(int(f.n_experts) for f in layers)
    top_k = int(layers[0].top_k)
    if n_experts < 1 or top_k < 1:
        raise ValueError("moe insight needs a MoE model with experts")
    return n_experts, top_k


def _max_chips(n) -> int:
    return _pos_int(DEFAULT_MAX_CHIPS if n is None else n, "max_chips", 1, _MAX_CHIPS)


def _n_chips(n, scn: Scenario, max_chips: int) -> int:
    if n is None:
        cards = scn.layout.cards
        n = cards if cards > 1 else DEFAULT_N_CHIPS
    n = _pos_int(n, "n_chips", 1, _MAX_CHIPS)
    if n > max_chips:
        raise ValueError(f"n_chips ({n}) must be <= max_chips ({max_chips})")
    return n


def _layout(tp: int, ep: int) -> Layout:
    return Layout(pp=1, tp=tp, dp=ep, ep=ep, etp=tp)


def _pair_of(item) -> tuple[int, int]:
    if isinstance(item, dict):
        if set(item) != {"tp", "ep"}:
            raise ValueError("tp_ep_grid entries must contain tp and ep")
        return (_pos_int(item["tp"], "tp_ep_grid.tp", 1, _MAX_CHIPS),
                _pos_int(item["ep"], "tp_ep_grid.ep", 1, _MAX_CHIPS))
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return (_pos_int(item[0], "tp_ep_grid.tp", 1, _MAX_CHIPS),
                _pos_int(item[1], "tp_ep_grid.ep", 1, _MAX_CHIPS))
    raise ValueError("tp_ep_grid entries must be [tp, ep] or {tp, ep}")


def _tp_ep_grid(raw, n_chips: int, n_experts: int) -> tuple[tuple[int, int], ...]:
    if raw is None:
        out = []
        for tp in range(1, n_chips + 1):
            if n_chips % tp:
                continue
            ep = n_chips // tp
            if ep > n_experts:
                continue
            out.append((tp, ep))
        if not out:
            raise ValueError(f"no (tp, ep) factorization uses {n_chips} chips with ep <= {n_experts}")
        out.sort(key=lambda p: (p[1], -p[0]))
        return tuple(out)
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError("tp_ep_grid must be a sequence of (tp, ep) pairs")
    if not raw or len(raw) > _MAX_LIST:
        raise ValueError(f"tp_ep_grid must have 1 to {_MAX_LIST} entries")
    seen = set()
    out = []
    for item in raw:
        tp, ep = _pair_of(item)
        if tp * ep != n_chips:
            raise ValueError(f"tp_ep_grid pair TP{tp} EP{ep} does not use {n_chips} chips")
        if ep > n_experts:
            raise ValueError(f"tp_ep_grid ep {ep} exceeds n_experts {n_experts}")
        if (tp, ep) in seen:
            continue
        seen.add((tp, ep))
        out.append((tp, ep))
    out.sort(key=lambda p: (p[1], -p[0]))
    return tuple(out)


def _batches(raw, batch_sizes, serving_batch: int) -> tuple[int, ...]:
    a = _alias_raw(raw, batch_sizes, "batches", "batch_sizes")
    src = _int_list(a, "batches", 1, SERVING_MAX, _MAX_LIST)
    vals = list(DEFAULT_BATCHES if src is None else src)
    if 1 <= serving_batch <= SERVING_MAX:
        vals.append(serving_batch)
    return tuple(sorted(set(vals)))


def _bw_scales(raw) -> tuple[float, ...]:
    src = _float_list(raw, "bw_scales", _BW_SCALE_MAX, _MAX_LIST)
    vals = list(DEFAULT_BW_SCALES if src is None else src)
    return tuple(sorted(set(vals)))


def _skews(raw, serving_skew: float, has_load: bool) -> tuple[float, ...]:
    if has_load:
        if raw is not None:
            raise ValueError("skews cannot be set together with serving.moe_expert_load")
        return (1.0,)
    src = _float_list(raw, "skews", _SKEW_MAX, _MAX_LIST, lo=1.0)
    vals = list(DEFAULT_SKEWS if src is None else src)
    if 1.0 <= serving_skew <= _SKEW_MAX:
        vals.append(float(serving_skew))
    return tuple(sorted(set(vals)))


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


def _tight(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index))


def _system(sc: Scenario, cards: int) -> System:
    sys = System(sc.chip, sc.mem_id, sc.mem_eff, sc.link, sc.d2d_link, sc.package_eff, sc.net,
                 sc.node_cards, sc.fabric, cards, sc.mem_cap_GB, sc.kv_mem_frac, sc.kv_mem_eff)
    if sc.chip.tile_io and not sc.chip.tile_io_Bpc:
        sys = replace(sys, chip=replace(sc.chip, tile_io_Bpc=sys.dram_GBps / sc.chip.freq_ghz))
    return sys


def _rskew(model, sc: Scenario, lay: Layout, skew: float):
    sv = sc.serving
    rskew = skew
    if skew != 1.0:
        f_ = next(layer.ffn for layer in model.layers if layer.ffn.kind == "moe")
        if sv.moe_expert_load:
            rskew = SkewSpec(skew, hot_rank_probs(tuple(sv.moe_expert_load), lay.ep, f_.top_k))
        elif sv.moe_skew_spread != "popular":
            rskew = SkewSpec(skew, (), sv.moe_skew_spread)
    if sv.moe_rank_max != "off" and lay.ep > 1 and model.is_moe:
        f_ = next(layer.ffn for layer in model.layers if layer.ffn.kind == "moe")
        hp = hot_rank_probs(tuple(sv.moe_expert_load), lay.ep, f_.top_k) if sv.moe_expert_load else ()
        sp = rskew.spread if isinstance(rskew, SkewSpec) else "popular"
        rskew = SkewSpec(float(skew), hp, sp, sv.moe_rank_max)
    return rskew


def _phase(model, sc: Scenario, lay: Layout, phase: str, skew: float) -> Phase:
    sv = sc.serving
    mb = sv.microbatches or min(lay.pp, sv.batch)
    mb = max(1, min(mb, sv.batch))
    rskew = _rskew(model, sc, lay, skew)
    if phase == "decode":
        return Phase("decode", math.ceil(sv.batch / mb), 1, sv.ctx, skew=rskew)
    return Phase("prefill", math.ceil(sv.batch / mb), sv.prompt - sv.prefix_cached,
                 sv.prefix_cached, skew=rskew)


def _comm_split(model, sc: Scenario, r, lay: Layout, phase: str) -> dict:
    """All-to-All vs TP vs other collective bandwidth time of the heaviest stage."""
    st = r.stages[r.heaviest_stage]
    sys = _system(sc, lay.cards)
    ph = _phase(model, sc, lay, phase, float(r.moe_skew))
    sh = lay.shard
    first, last = st.layers
    ops = []
    if st.index == 0:
        ops += embed_ops(model, ph, sh)
    for li in range(first, last):
        ops += build_rank_ops(model, li, ph, sh, glue=sc.chip.gpu_glue)
    ops += _tail_ops(model, last == model.n_layers or st.index == lay.pp - 1, ph, sh, 0,
                     sc.chip.gpu_glue)
    a2a = tp = other = 0.0
    a2a_b = tp_b = other_b = 0.0
    for op in ops:
        if op.kind != "comm":
            continue
        bw, _a, _fd, _fn = _comm(sys, op.comm_kind, op.comm_bytes, op.comm_group, op.comm_stride,
                                 net_scale=op.comm_net)
        if op.comm_kind == "alltoall" or op.name.startswith("moe_dispatch") or op.name.startswith("moe_combine"):
            a2a += bw
            a2a_b += float(op.comm_bytes)
        elif op.comm_kind == "allreduce":
            tp += bw
            tp_b += float(op.comm_bytes)
        else:
            other += bw
            other_b += float(op.comm_bytes)
    recon = a2a + tp + other
    t_link = float(st.time.t_link)
    if t_link > recon:
        other += t_link - recon
    tot = float(st.time.total)
    return {
        "a2a_s": a2a, "tp_s": tp, "other_s": other, "t_link_s": t_link,
        "a2a_bytes": a2a_b, "tp_bytes": tp_b, "other_bytes": other_b,
        "a2a_share_pct": _share(a2a, tot), "tp_share_pct": _share(tp, tot),
        "comm_share_pct": _share(t_link, tot),
    }


def _route_of(r, batch: int, n_experts: int, top_k: int) -> dict:
    st = r.stages[r.heaviest_stage]
    route = st.exp_route
    tokens = batch
    ep = int(r.scenario.layout.ep)
    skew = float(r.moe_skew)
    e_use, k_use = n_experts, top_k
    groups = ()
    if route and route[0] != "het":
        e_use, k_use, tokens, ep = int(route[0]), int(route[1]), int(route[2]), int(route[3])
        groups = route[5] if len(route) > 5 else ()
    elif route and route[0] == "het":
        tokens, ep = int(route[2]), int(route[3])
    spec = route[4] if route and route[0] != "het" and len(route) > 4 else skew
    rt = moe_routing(e_use, k_use, tokens, ep, spec, groups if isinstance(groups, tuple) else ())
    local = (rt.pairs_local / rt.n_local) if rt.n_local else None
    glob = (float(tokens) * float(k_use) / float(e_use)) if e_use else None
    return {
        "n_experts": e_use, "top_k": k_use, "tokens": tokens, "ep": ep,
        "tokens_per_expert": glob,
        "local_tokens_per_expert": local,
        "pairs_local": rt.pairs_local, "pairs_mean": rt.pairs_mean,
        "hit_experts": rt.hit, "n_local": rt.n_local, "m_e": rt.m_e,
        "moe_skew": skew,
    }


def _store_of(model, r, lay: Layout, ctx: int):
    st = r.stages[r.heaviest_stage]
    first, last = st.layers
    has_embed = first == 0
    has_head = last == model.n_layers
    return stage_storage(model, first, last, has_embed, has_head, lay.shard, ctx)


class _Eval:
    """evaluate() cache keyed by layout, phase, batch, link, skew and context."""

    def __init__(self, base: Scenario):
        self.base = base
        self.cache: dict = {}
        self.n = 0

    def run(self, lay: Layout, phase: str, batch: int, prompt: int, out_len: int,
            link_GBps: float | None = None, skew: float | None = None):
        bw = self.base.link.GBps if link_GBps is None else float(link_GBps)
        sk = self.base.serving.moe_skew if skew is None else float(skew)
        key = (lay.pp, lay.tp, lay.dp, lay.ep, lay.etp, phase, int(batch), int(prompt),
               int(out_len), bw, sk)
        hit = self.cache.get(key)
        if hit is None:
            sv = replace(self.base.serving, phase=phase, batch=batch, ctx=prompt,
                         prompt=prompt, out_len=out_len, moe_skew=sk)
            sc = replace(self.base, layout=lay, serving=sv)
            if bw != self.base.link.GBps:
                sc = replace(sc, link=replace(self.base.link, GBps=bw))
            try:
                r = evaluate(sc)
                hit = (None, "evaluate returned no stages") if not r.stages else (r, None)
            except (ValueError, KeyError) as exc:
                hit = (None, str(exc))
            self.cache[key] = hit
            self.n += 1
        return hit


def _point(ev: _Eval, model, lay: Layout, batch: int, prompt: int, out_len: int,
           n_experts: int, top_k: int, link_GBps: float | None = None,
           skew: float | None = None) -> dict:
    rd, err_d = ev.run(lay, "decode", batch, prompt, out_len, link_GBps, skew)
    rp, err_p = ev.run(lay, "prefill", batch, prompt, out_len, link_GBps, skew)
    err = err_d or err_p
    feasible = (rd is not None and rp is not None and err is None
                and bool(rd.fits) and bool(rp.fits))
    sc_d = None if rd is None else rd.scenario
    sc_p = None if rp is None else rp.scenario
    comm_d = None if rd is None else _comm_split(model, sc_d, rd, lay, "decode")
    comm_p = None if rp is None else _comm_split(model, sc_p, rp, lay, "prefill")
    route = None if rd is None else _route_of(rd, batch, n_experts, top_k)
    store = None
    wt = kv = need = cap = None
    expert_w = hot_w = None
    hbm_util = wt_util = kv_util = None
    fits_hbm = False
    ai = None
    if rd is not None:
        mem_d = _tight(rd).mem
        mem_p = _tight(rp).mem if rp is not None else mem_d
        tight = mem_p if (mem_p.dram_cap - mem_p.dram_need) < (mem_d.dram_cap - mem_d.dram_need) else mem_d
        store = _store_of(model, rd, lay, prompt)
        wt = _gib(tight.stored_w)
        kv = _gib(tight.kv_total)
        need = _gib(tight.dram_need)
        cap = _gib(tight.dram_cap)
        expert_w = _gib(store.expert_w)
        hot_w = _gib(store.hot_w)
        hbm_util = _share(tight.dram_need, tight.dram_cap)
        wt_util = _share(tight.stored_w, tight.dram_cap)
        kv_util = _share(tight.kv_total, tight.dram_cap)
        fits_hbm = bool(rd.fits and (rp.fits if rp is not None else False))
        st = rd.stages[rd.heaviest_stage].time
        if st.dram_bytes > 0.0:
            ai = float(st.flops) / float(st.dram_bytes)
    tpot_ms = None if rd is None else _finite(rd.tpot * 1e3)
    ttft_ms = None if rp is None else _finite(rp.ttft * 1e3)
    tok_s = None if rd is None else _finite(rd.throughput)
    tok_chip = None if rd is None else _finite(rd.per_card)
    bound_d = None if rd is None else rd.bound
    bound_p = None if rp is None else rp.bound
    return {
        "tp": int(lay.tp), "ep": int(lay.ep), "dp": int(lay.dp), "etp": int(lay.etp),
        "pp": int(lay.pp), "n_chips": int(lay.cards), "layout": lay.label,
        "batch": int(batch), "prompt_len": int(prompt), "out_len": int(out_len),
        "link_GBps": None if sc_d is None else float(sc_d.link.GBps),
        "moe_skew": None if rd is None else float(rd.moe_skew),
        "feasible": feasible, "fits_hbm": fits_hbm,
        "oom": (rd is not None and not rd.fits) or (rp is not None and not rp.fits),
        "error": err,
        "ttft_ms": ttft_ms, "tpot_ms": tpot_ms,
        "decode_tok_s": tok_s, "tok_s": tok_s, "tok_s_per_chip": tok_chip,
        "prefill_tok_s": None if rp is None else _finite(rp.throughput),
        "a2a_ms": None if comm_d is None else comm_d["a2a_s"] * 1e3,
        "tp_comm_ms": None if comm_d is None else comm_d["tp_s"] * 1e3,
        "other_comm_ms": None if comm_d is None else comm_d["other_s"] * 1e3,
        "comm_ms": None if comm_d is None else comm_d["t_link_s"] * 1e3,
        "a2a_share_pct": None if comm_d is None else _finite(comm_d["a2a_share_pct"]),
        "tp_comm_share_pct": None if comm_d is None else _finite(comm_d["tp_share_pct"]),
        "comm_share_pct": None if comm_d is None else _finite(comm_d["comm_share_pct"]),
        "a2a_bytes": None if comm_d is None else _finite(comm_d["a2a_bytes"]),
        "tp_comm_bytes": None if comm_d is None else _finite(comm_d["tp_bytes"]),
        "prefill_a2a_ms": None if comm_p is None else comm_p["a2a_s"] * 1e3,
        "prefill_tp_comm_ms": None if comm_p is None else comm_p["tp_s"] * 1e3,
        "prefill_comm_ms": None if comm_p is None else comm_p["t_link_s"] * 1e3,
        "prefill_a2a_share_pct": None if comm_p is None else _finite(comm_p["a2a_share_pct"]),
        "prefill_tp_comm_share_pct": None if comm_p is None else _finite(comm_p["tp_share_pct"]),
        "weight_gib": _finite(wt), "expert_weight_gib": _finite(expert_w),
        "hot_weight_gib": _finite(hot_w), "kv_gib": _finite(kv),
        "hbm_need_gib": _finite(need), "hbm_cap_gib": _finite(cap),
        "hbm_util_pct": _finite(hbm_util), "weight_hbm_util_pct": _finite(wt_util),
        "kv_hbm_util_pct": _finite(kv_util),
        "weight_bytes": None if rd is None else _finite(_tight(rd).mem.stored_w),
        "expert_weight_bytes": None if store is None else _finite(store.expert_w),
        "kv_bytes": None if rd is None else _finite(_tight(rd).mem.kv_total),
        "tokens_per_expert": None if route is None else _finite(route["tokens_per_expert"]),
        "local_tokens_per_expert": None if route is None else _finite(route["local_tokens_per_expert"]),
        "pairs_local": None if route is None else _finite(route["pairs_local"]),
        "hit_experts": None if route is None else route["hit_experts"],
        "n_local_experts": None if route is None else route["n_local"],
        "m_e": None if route is None else route["m_e"],
        "arithmetic_intensity": _finite(ai),
        "decode_bound": bound_d, "prefill_bound": bound_p,
        "decode_bound_kind": _bound_kind(bound_d),
        "prefill_bound_kind": _bound_kind(bound_p),
        "comm_bound": bound_d == "LINK",
        "compute_bound": bound_d in _COMPUTE_BOUNDS,
        "memory_bound": bound_d in _MEMORY_BOUNDS,
        "warnings": ([] if rd is None else list(rd.warnings))
                    + ([] if rp is None else [w for w in rp.warnings if rd is None or w not in rd.warnings]),
    }


def _best(rows: list[dict], kind: str) -> dict | None:
    feas = [r for r in rows if r["feasible"] and r.get(kind) is not None]
    if not feas:
        scored = [r for r in rows if r.get(kind) is not None]
        if not scored:
            return None
        feas = scored
    if kind == "tpot_ms" or kind == "ttft_ms":
        return min(feas, key=lambda r: (r[kind], - (r["decode_tok_s"] or 0.0), r["tp"], r["ep"]))
    return max(feas, key=lambda r: (r[kind], - (r["tpot_ms"] or 1e99), -r["tp"], -r["ep"]))


def _pure_tp(rows: list[dict]) -> dict | None:
    hits = [r for r in rows if r["ep"] == 1]
    return hits[0] if hits else None


def _min_fit_ep(rows: list[dict]) -> int | None:
    fit = [r["ep"] for r in rows if r["fits_hbm"]]
    return min(fit) if fit else None


def _crossover(best_ep: dict | None, pure: dict | None) -> dict:
    if best_ep is None or pure is None or pure.get("decode_tok_s") in (None, 0.0):
        return {"ep": None if best_ep is None else best_ep["ep"],
                "tp": None if best_ep is None else best_ep["tp"],
                "speedup_vs_pure_tp": None, "pure_tp_tok_s": None if pure is None else pure.get("decode_tok_s"),
                "best_ep_tok_s": None if best_ep is None else best_ep.get("decode_tok_s")}
    speed = None
    if best_ep.get("decode_tok_s") is not None and pure["decode_tok_s"]:
        speed = best_ep["decode_tok_s"] / pure["decode_tok_s"]
    return {
        "ep": best_ep["ep"], "tp": best_ep["tp"],
        "speedup_vs_pure_tp": _finite(speed),
        "pure_tp_tok_s": pure.get("decode_tok_s"),
        "best_ep_tok_s": best_ep.get("decode_tok_s"),
        "pure_tp_tpot_ms": pure.get("tpot_ms"),
        "best_ep_tpot_ms": best_ep.get("tpot_ms"),
    }


def _summary(model_id: str, chip: str, n_chips: int, batch: int, sweep: list[dict],
             best_thr: dict | None, best_ttft: dict | None, pure: dict | None,
             cross: dict, min_ep: int | None, base: dict) -> dict:
    wall = "none"
    if best_thr is None:
        wall = "hbm_capacity"
    elif best_thr.get("comm_bound"):
        wall = "all_to_all" if (best_thr.get("ep") or 1) > 1 else "tp_comm"
    elif best_thr.get("memory_bound"):
        wall = "hbm_bandwidth"
    elif best_thr.get("compute_bound"):
        wall = "compute"
    headline = (
        f"{model_id} on {chip} x{n_chips} batch {batch}: "
        f"best decode TP{None if best_thr is None else best_thr['tp']} "
        f"EP{None if best_thr is None else best_thr['ep']} "
        f"{_fmt(None if best_thr is None else best_thr['decode_tok_s'])} tok/s, "
        f"first wall {wall}."
    )
    bits = [
        f"当前 {model_id} / {chip}，{n_chips} 卡，batch {batch}："
        f"基线 TP{base['tp']} EP{base['ep']} 的 decode TPOT {_fmt(base['tpot_ms'])} ms，"
        f"吞吐 {_fmt(base['decode_tok_s'])} tok/s，"
        f"All-to-All {_fmt(base['a2a_ms'])} ms（份额 {_fmt(base['a2a_share_pct'])}%），"
        f"专家权重 {_fmt(base['expert_weight_gib'])} GiB/卡，fits_hbm {base['fits_hbm']}。",
    ]
    if best_thr is None:
        bits.append("扫描的 (tp, ep) 网格上没有同时放下 prefill 与 decode 的点：先加大 EP 或换更大 HBM。")
    else:
        bits.append(
            f"Decode 吞吐最优为 TP{best_thr['tp']} EP{best_thr['ep']}："
            f"{_fmt(best_thr['decode_tok_s'])} tok/s，TPOT {_fmt(best_thr['tpot_ms'])} ms，"
            f"瓶颈 {best_thr['decode_bound']}（{best_thr['decode_bound_kind']}）。")
    if best_ttft is None:
        bits.append("扫描范围内没有可行的 TTFT 最优点。")
    else:
        bits.append(
            f"Prefill TTFT 最优为 TP{best_ttft['tp']} EP{best_ttft['ep']}："
            f"TTFT {_fmt(best_ttft['ttft_ms'])} ms。")
    if pure is None:
        bits.append("当前芯片预算下没有纯 TP（ep=1）对照点。")
    elif cross["speedup_vs_pure_tp"] is None:
        bits.append("无法计算最优 EP 相对纯 TP 的加速比。")
    elif cross["speedup_vs_pure_tp"] > 1.0 + 1e-9:
        bits.append(
            f"最优 EP 相对纯 TP 加速 {_fmt(cross['speedup_vs_pure_tp'])}x"
            f"（交叉点 EP{cross['ep']} / TP{cross['tp']}）。")
    else:
        bits.append(
            f"纯 TP（ep=1）decode 吞吐不低于当前最优 EP 点"
            f"（加速比 {_fmt(cross['speedup_vs_pure_tp'])}x）：专家已能放下时优先 TP 切分。")
    if min_ep is None:
        bits.append("TP=1 的 EP 容量扫描未能在上限内放下权重。")
    else:
        bits.append(f"TP=1 时放下 HBM 的最小 EP 为 {min_ep}。")
    if wall == "all_to_all":
        bits.append("当前首先碰到 All-to-All 通信墙：提高 link.GBps，或降低 EP / 打开计算通信重叠。")
    elif wall == "tp_comm":
        bits.append("当前首先碰到 TP 集合通信墙：提高互连带宽，或减少 TP。")
    elif wall == "hbm_bandwidth":
        bits.append("当前首先碰到 HBM 带宽墙：加大 batch 提高每专家 token 与算术强度，或提高 HBM 带宽。")
    elif wall == "hbm_capacity":
        bits.append("当前首先碰到 HBM 容量墙：提高 EP 切分专家权重，或换更大 HBM。")
    elif wall == "compute":
        bits.append("当前 decode 为计算瓶颈：提高每专家 token（更大 batch）或增加算力。")
    else:
        bits.append("扫描范围内尚未形成单一通信 / 计算 / 访存墙。")
    rec = "".join(bits)
    recs = [
        {"kind": "wall", "wall": wall, "text": bits[-1]},
        {"kind": "best_throughput", "tp": None if best_thr is None else best_thr["tp"],
         "ep": None if best_thr is None else best_thr["ep"], "text": bits[1]},
        {"kind": "best_ttft", "tp": None if best_ttft is None else best_ttft["tp"],
         "ep": None if best_ttft is None else best_ttft["ep"],
         "text": bits[2]},
        {"kind": "ep_vs_tp_crossover", "speedup": cross["speedup_vs_pure_tp"], "text": bits[3]},
        {"kind": "min_hbm_fitting_ep", "ep": min_ep, "text": bits[4]},
    ]
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "first_wall": wall,
        "best_throughput": None if best_thr is None else {
            "tp": best_thr["tp"], "ep": best_thr["ep"],
            "decode_tok_s": best_thr["decode_tok_s"], "tpot_ms": best_thr["tpot_ms"],
            "ttft_ms": best_thr["ttft_ms"]},
        "best_ttft": None if best_ttft is None else {
            "tp": best_ttft["tp"], "ep": best_ttft["ep"],
            "ttft_ms": best_ttft["ttft_ms"], "decode_tok_s": best_ttft["decode_tok_s"]},
        "ep_vs_tp_crossover": cross,
        "min_hbm_fitting_ep": min_ep,
        "recommendations": recs,
    }


def compute_moe_insight(sc: Scenario, *, n_chips=None, max_chips=None, tp_ep_grid=None,
                        batches=None, batch_sizes=None, bw_scales=None, skews=None,
                        batch_size=None, prompt_len=None, gen_len=None, output_len=None) -> dict:
    """MoE (tp, ep) sweep, batch / All-to-All / skew sensitivity from evaluate().

    Every reported TTFT, TPOT, tok/s, HBM byte count, fits flag and bound is
    evaluate() of the same scenario after replacing layout, serving.batch,
    link.GBps or serving.moe_skew. Prefill and decode are separate evaluate()
    calls. Dense, unknown and non-autoregressive models raise ValueError.
    """
    sc = _require_scenario(sc)
    model = _load_model(sc.model)
    _require_model(model)
    if sc.chip.name not in CHIPS:
        raise ValueError(f"unknown chip {sc.chip.name!r}")
    n_experts, top_k = _moe_geom(model)
    cap = _max_chips(max_chips)
    n = _n_chips(n_chips, sc, cap)
    grid = _tp_ep_grid(tp_ep_grid, n, n_experts)
    batch = None if batch_size is None else _pos_int(batch_size, "batch_size", 1, SERVING_MAX)
    prompt = None if prompt_len is None else _pos_int(prompt_len, "prompt_len", 1, SERVING_MAX)
    out_len = _alias_int(gen_len, output_len, "gen_len", "output_len", 1, SERVING_MAX)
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
    b0 = int(sc.serving.batch)
    p0 = int(sc.serving.prompt)
    o0 = int(sc.serving.out_len)
    batch_grid = _batches(batches, batch_sizes, b0)
    scales = _bw_scales(bw_scales)
    has_load = bool(sc.serving.moe_expert_load) or bool(sc.serving.moe_expert_load_layers)
    skew_grid = _skews(skews, float(sc.serving.moe_skew), has_load)
    ev = _Eval(sc)
    sweep = [_point(ev, model, _layout(tp, ep), b0, p0, o0, n_experts, top_k) for tp, ep in grid]
    if not sweep:
        raise ValueError("tp_ep_grid produced no valid points")
    base_lay = sc.layout if sc.layout.valid_for(True) and sc.layout.cards == n and sc.layout.pp == 1 \
        else _layout(grid[0][0], grid[0][1])
    if (base_lay.tp, base_lay.ep) not in grid:
        base_lay = _layout(grid[0][0], grid[0][1])
    base = _point(ev, model, base_lay, b0, p0, o0, n_experts, top_k)
    if base["error"]:
        raise ValueError(base["error"] or "baseline evaluate() failed")
    best_thr = _best(sweep, "decode_tok_s")
    best_tpot = _best(sweep, "tpot_ms")
    best_ttft = _best(sweep, "ttft_ms")
    pure = _pure_tp(sweep)
    pin = best_thr if best_thr is not None else sweep[0]
    pin_lay = _layout(pin["tp"], pin["ep"])
    ep_pin = pin
    ep_cands = [r for r in sweep if r["ep"] > 1]
    if ep_cands:
        feas_ep = [r for r in ep_cands if r["feasible"] and r["decode_tok_s"] is not None]
        pool = feas_ep or [r for r in ep_cands if r["decode_tok_s"] is not None] or ep_cands
        ep_pin = max(pool, key=lambda r: (r["decode_tok_s"] or 0.0, -r["tp"], -r["ep"]))
    ep_lay = _layout(ep_pin["tp"], ep_pin["ep"])
    batch_rows = [_point(ev, model, pin_lay, b, p0, o0, n_experts, top_k) for b in batch_grid]
    ref_link = float(sc.link.GBps)
    bw_rows = []
    for scale in scales:
        row = _point(ev, model, ep_lay, b0, p0, o0, n_experts, top_k, link_GBps=ref_link * scale)
        row["scale"] = scale
        row["link_field"] = "link.GBps"
        bw_rows.append(row)
    imb_rows = []
    if has_load:
        row = _point(ev, model, ep_lay, b0, p0, o0, n_experts, top_k)
        row["skew"] = row["moe_skew"]
        row["source"] = "moe_expert_load"
        imb_rows.append(row)
    else:
        for sk in skew_grid:
            row = _point(ev, model, ep_lay, b0, p0, o0, n_experts, top_k, skew=sk)
            row["skew"] = sk
            row["source"] = "moe_skew"
            imb_rows.append(row)
    ep_cap = min(n, n_experts, cap)
    hbm_eps = []
    e = 1
    while e <= ep_cap:
        hbm_eps.append(e)
        e *= 2
    if ep_cap not in hbm_eps:
        hbm_eps.append(ep_cap)
    hbm_sweep = [_point(ev, model, _layout(1, ep), b0, p0, o0, n_experts, top_k) for ep in hbm_eps]
    min_ep = _min_fit_ep(hbm_sweep)
    best_ep_row = None
    ep_rows = [r for r in sweep if r["ep"] > 1 and r["decode_tok_s"] is not None]
    if ep_rows:
        best_ep_row = max(ep_rows, key=lambda r: (r["feasible"], r["decode_tok_s"] or 0.0, -r["tp"]))
    elif best_thr is not None:
        best_ep_row = best_thr
    cross = _crossover(best_ep_row, pure)
    summary = _summary(sc.model, sc.chip.name, n, b0, sweep, best_thr, best_ttft, pure,
                       cross, min_ep, base)
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": n, "max_chips": cap,
        "mapping": sc.mapping, "moe": True,
        "n_experts": n_experts, "top_k": top_k, "n_layers": int(model.n_layers),
        "batch": b0, "ctx": int(sc.serving.ctx), "prompt": p0, "prompt_len": p0,
        "output_len": o0, "gen_len": o0, "out_len": o0,
        "link_GBps": ref_link, "link_field": "link.GBps",
        "layout": {"tp": int(base_lay.tp), "pp": int(base_lay.pp),
                   "ep": int(base_lay.ep), "dp": int(base_lay.dp), "etp": int(base_lay.etp)},
        "tp_ep_grid": [{"tp": tp, "ep": ep} for tp, ep in grid],
        "batches": list(batch_grid), "bw_scales": list(scales), "skews": list(skew_grid),
        "baseline": base, "ep_tp_sweep": sweep, "batch_sweep": batch_rows,
        "bw_sensitivity": bw_rows, "imbalance_sensitivity": imb_rows,
        "ep_hbm_sweep": hbm_sweep,
        "best_throughput": best_thr, "best_tpot": best_tpot, "best_ttft": best_ttft,
        "pure_tp": pure, "ep_vs_tp_crossover": cross,
        "min_hbm_fitting_ep": min_ep,
        "optimal_tp_ep_throughput": None if best_thr is None else {"tp": best_thr["tp"], "ep": best_thr["ep"]},
        "optimal_tp_ep_ttft": None if best_ttft is None else {"tp": best_ttft["tp"], "ep": best_ttft["ep"]},
        "summary": summary, "summary_zh": summary["summary_zh"],
        "recommendations": summary["recommendations"],
        "evals": ev.n,
        "basis": ("evaluate() after layout / serving.batch / link.GBps / serving.moe_skew "
                  "replacement; All-to-All and TP times from the same rank-op collectives; "
                  "expert weights from stage_storage; tokens per expert from moe_routing; "
                  "no fitted MoE formula"),
        "chips": sorted(CHIPS),
    }


insight_moe = compute_moe_insight
moe_insight = compute_moe_insight
