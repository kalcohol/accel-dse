"""0.583: Prefix caching, KV-cache hit-rate and multi-turn session reuse insight.

Every cold TTFT, uncached prefill latency, TPOT, HBM byte count and fits flag
is an evaluate() of the scenario after replacing serving.prompt, serving.ctx,
serving.phase or serving.batch. Nothing is fitted. Prefill TTFT is
Result.ttft. Decode TPOT is Result.tpot. KV bytes per token come from the
decode evaluate() kv_total over batch * (prompt_len + decode_len). A hit-rate
point prefills only the uncached suffix with evaluate() at prompt_len =
uncached_tokens, then adds the exact transfer time of the cached prefix KV
over chip HBM bandwidth, host DRAM / PCIe, or NVMe. Host DRAM and NVMe
reload times are those transfer times; they do not replace evaluate().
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
DEFAULT_HIT_RATES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95)
DEFAULT_PROMPT_LEN = 4096
DEFAULT_DECODE_LEN = 256
DEFAULT_BATCH = 1
DEFAULT_TP = 1
DEFAULT_HOST_DRAM_GB = 512.0
DEFAULT_HOST_BW_GB_S = 64.0
DEFAULT_NVME_BW_GB_S = 14.0
_HIT_MAX = 0.99
_MAX_LIST = 32
_TP_MAX = 64
_BW_MAX = 1.0e6
_CAP_MAX = 1.0e6
_GIB = 1024.0 * 1024.0 * 1024.0
_MIB = 1024.0 * 1024.0
_TIER_HIT = 0.75
_DTYPES = ("bf16", "fp16", "fp8", "int8", "int4", "nvfp4", "mxfp4")
_KV_DTYPES = ("bf16", "fp16", "fp8", "int8", "int4")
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
_WORKLOADS = (
    ("system_prompt_chat", "共享系统提示词对话", 0.30),
    ("rag_shared_docs", "RAG 共享检索文档", 0.75),
    ("coding_agent_multi_turn", "编码 Agent 多轮仓库上下文", 0.90),
    ("few_shot_eval", "共享 few-shot 评测模板", 0.85),
)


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
            f"prefix insight needs an autoregressive LLM with KV cache "
            f"(domain {model.domain!r})")
    params = int(model.params())
    if params <= 0:
        raise ValueError("prefix insight needs a model with positive parameters")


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


def _fmt(v, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{digits}g}"


def _gib(n: float) -> float:
    return float(n) / _GIB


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
                                       prompt=prompt, out_len=out_len, prefix_cached=0))


def _hit_rates(raw) -> tuple[float, ...]:
    if raw is None:
        return DEFAULT_HIT_RATES
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError("hit_rates must be a sequence of numbers")
    if not raw or len(raw) > _MAX_LIST:
        raise ValueError(f"hit_rates must have 1 to {_MAX_LIST} entries")
    vals = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError("hit_rates entries must be finite numbers in [0.0, 0.99]")
        x = float(v)
        if not 0.0 <= x <= _HIT_MAX:
            raise ValueError("hit_rates entries must be finite numbers in [0.0, 0.99]")
        vals.append(x)
    return tuple(sorted(set(vals)))


def _sys_of(sc: Scenario) -> System:
    return System(sc.chip, sc.mem_id, sc.mem_eff, sc.link, sc.d2d_link, sc.package_eff,
                  sc.net, sc.node_cards, sc.fabric, sc.layout.cards, sc.mem_cap_GB,
                  sc.kv_mem_frac, sc.kv_mem_eff)


def _tight(r):
    return min(r.stages, key=lambda s: (s.mem.dram_cap - s.mem.dram_need, s.index))


def _kv_bytes(r) -> float:
    return sum(float(stage.mem.kv_total) for stage in r.stages)


def _split_hit(prompt_len: int, hit_rate: float) -> tuple[int, int]:
    if hit_rate == 0.0:
        return 0, int(prompt_len)
    cached = int(round(float(prompt_len) * float(hit_rate)))
    uncached = max(1, int(prompt_len) - cached)
    return cached, uncached


def _xfer_ms(nbytes: float, bw_gb_s: float) -> float:
    if nbytes <= 0.0:
        return 0.0
    if bw_gb_s <= 0.0:
        raise ValueError("bandwidth must be a finite number > 0")
    return float(nbytes) / (float(bw_gb_s) * 1.0e9) * 1.0e3


def _speedup(cold: float | None, hit: float | None) -> float | None:
    if cold is None or hit is None or hit <= 0.0:
        return None
    return float(cold) / float(hit)


def _saved_pct(cold: float | None, uncached: float | None) -> float | None:
    if cold is None or uncached is None or cold <= 0.0:
        return None
    return 100.0 * max(0.0, float(cold) - float(uncached)) / float(cold)


def _verdict(reload_ms: float | None, recompute_ms: float | None) -> str:
    if reload_ms is None or recompute_ms is None:
        return "unknown"
    if reload_ms < recompute_ms:
        return "reload_beats_recompute"
    if reload_ms > recompute_ms:
        return "recompute_beats_reload"
    return "tie"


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


def _point(ev: _Eval, hit_rate: float, batch: int, prompt: int, decode_len: int,
           cold_ttft_ms: float, tpot_ms: float | None, kv_bytes_per_token: float,
           hbm_bw: float, host_bw: float, nvme_bw: float) -> dict:
    cached, uncached = _split_hit(prompt, hit_rate)
    rp, err = ev.run("prefill", batch, uncached, uncached, decode_len)
    uncached_prefill_ms = None if rp is None else float(rp.ttft) * 1e3
    cached_bytes = float(cached) * float(kv_bytes_per_token)
    hbm_kv_read_ms = _xfer_ms(cached_bytes, hbm_bw)
    dram_reload_ms = _xfer_ms(cached_bytes, host_bw)
    nvme_reload_ms = _xfer_ms(cached_bytes, nvme_bw)
    ttft_hbm = None if uncached_prefill_ms is None else uncached_prefill_ms + hbm_kv_read_ms
    ttft_dram = None if uncached_prefill_ms is None else uncached_prefill_ms + dram_reload_ms
    ttft_nvme = None if uncached_prefill_ms is None else uncached_prefill_ms + nvme_reload_ms
    decode_ms = None if tpot_ms is None else float(decode_len) * float(tpot_ms)
    e2e_hbm = None if ttft_hbm is None or decode_ms is None else ttft_hbm + decode_ms
    cold_e2e = None if decode_ms is None else float(cold_ttft_ms) + decode_ms
    recompute_ms = None
    if uncached_prefill_ms is not None:
        recompute_ms = max(0.0, float(cold_ttft_ms) - float(uncached_prefill_ms))
    return {
        "hit_rate": float(hit_rate),
        "cached_tokens": int(cached),
        "uncached_tokens": int(uncached),
        "uncached_prefill_ms": _finite(uncached_prefill_ms),
        "hbm_kv_read_ms": _finite(hbm_kv_read_ms),
        "dram_reload_ms": _finite(dram_reload_ms),
        "nvme_reload_ms": _finite(nvme_reload_ms),
        "ttft_hbm_hit_ms": _finite(ttft_hbm),
        "ttft_dram_hit_ms": _finite(ttft_dram),
        "ttft_nvme_hit_ms": _finite(ttft_nvme),
        "ttft_speedup_hbm": _finite(_speedup(cold_ttft_ms, ttft_hbm)),
        "ttft_speedup_dram": _finite(_speedup(cold_ttft_ms, ttft_dram)),
        "ttft_speedup_nvme": _finite(_speedup(cold_ttft_ms, ttft_nvme)),
        "prefill_compute_saved_pct": _finite(_saved_pct(cold_ttft_ms, uncached_prefill_ms)),
        "e2e_ms_hbm": _finite(e2e_hbm),
        "e2e_speedup_hbm": _finite(_speedup(cold_e2e, e2e_hbm)),
        "recompute_faster_than_dram": bool(
            recompute_ms is not None and dram_reload_ms > recompute_ms),
        "recompute_faster_than_nvme": bool(
            recompute_ms is not None and nvme_reload_ms > recompute_ms),
        "fits_hbm": bool(rp is not None and rp.fits),
        "error": err,
        "prefill": rp,
    }


def _public_point(p: dict) -> dict:
    return {k: v for k, v in p.items() if k != "prefill"}


def _slots(capacity_bytes: float, kv_bytes_per_token: float, prompt_len: int) -> tuple[int, int]:
    if kv_bytes_per_token <= 0.0 or capacity_bytes <= 0.0:
        return 0, 0
    tokens = int(capacity_bytes / kv_bytes_per_token)
    slots = tokens // int(prompt_len) if prompt_len > 0 else 0
    return tokens, slots


def _tier_row(name: str, capacity_gb: float | None, capacity_bytes: float | None,
              bandwidth: float, reload_ms: float | None, recompute_ms: float | None,
              kv_bytes_per_token: float, prompt_len: int) -> dict:
    tokens, slots = (None, None)
    if capacity_bytes is not None:
        tokens, slots = _slots(capacity_bytes, kv_bytes_per_token, prompt_len)
    beats = bool(reload_ms is not None and recompute_ms is not None and reload_ms < recompute_ms)
    return {
        "tier": name,
        "capacity_gb": None if capacity_gb is None else _finite(capacity_gb),
        "capacity_tokens": tokens,
        "prefix_slots": slots,
        "bandwidth_gb_s": _finite(bandwidth),
        "reload_ms_at_75pct_hit": _finite(reload_ms),
        "beats_recompute": beats,
    }


def _curve_at(curve: list[dict], hit_rate: float) -> dict | None:
    for row in curve:
        if abs(float(row["hit_rate"]) - float(hit_rate)) <= 1e-12:
            return row
    return None


def _workload_row(ev: _Eval, spec: tuple, batch: int, prompt: int, decode_len: int,
                  cold_ttft_ms: float, tpot_ms: float | None, kv_bytes_per_token: float,
                  hbm_bw: float, host_bw: float, nvme_bw: float) -> dict:
    wid, label_zh, hit = spec
    pt = _point(ev, hit, batch, prompt, decode_len, cold_ttft_ms, tpot_ms,
                kv_bytes_per_token, hbm_bw, host_bw, nvme_bw)
    cached_ttft = pt["ttft_hbm_hit_ms"]
    mult = _speedup(cold_ttft_ms, cached_ttft)
    return {
        "id": wid,
        "label_zh": label_zh,
        "hit_rate": float(hit),
        "cold_ttft_ms": _finite(cold_ttft_ms),
        "cached_ttft_hbm_ms": cached_ttft,
        "ttft_speedup": pt["ttft_speedup_hbm"],
        "prefill_compute_saved_pct": pt["prefill_compute_saved_pct"],
        "effective_prefill_capacity_multiplier": _finite(mult),
    }


def _summary(model_id: str, chip: str, prompt: int, decode_len: int, tp: int,
             baseline: dict, curve: list[dict], tiers: dict, workloads: list[dict],
             verdict_dram: str, verdict_nvme: str) -> dict:
    hbm = tiers["hbm"]
    dram = tiers["host_dram"]
    nvme = tiers["nvme"]
    p75 = _curve_at(curve, 0.75)
    p90 = _curve_at(curve, 0.90)
    if p75 is None:
        p75 = min(curve, key=lambda r: abs(float(r["hit_rate"]) - 0.75)) if curve else None
    if p90 is None:
        p90 = min(curve, key=lambda r: abs(float(r["hit_rate"]) - 0.90)) if curve else None
    headline = (
        f"{model_id} on {chip}: HBM prefix slots {hbm['prefix_slots']}, "
        f"75% TTFT speedup {_fmt(None if p75 is None else p75['ttft_speedup_hbm'])}x."
    )
    bits = [
        f"当前 {model_id}，芯片 {chip}，prompt {prompt}，decode {decode_len}，TP {tp}。",
        f"冷启动 TTFT {_fmt(baseline['cold_ttft_ms'])} ms，"
        f"TPOT {_fmt(baseline['tpot_ms'])} ms，"
        f"每 token KV {_fmt(baseline['kv_bytes_per_token'])} B，"
        f"单请求前缀 KV {_fmt(baseline['prefix_kv_mb'])} MiB。",
        f"HBM 前缀池剩余 {_fmt(baseline['free_hbm_gb'])} GiB，"
        f"可放 {hbm['prefix_slots']} 个 prompt={prompt} 前缀"
        f"（{hbm['capacity_tokens']} tokens）。",
        f"75% 命中 TTFT 加速 "
        f"{_fmt(None if p75 is None else p75['ttft_speedup_hbm'])}x，"
        f"90% 命中 TTFT 加速 "
        f"{_fmt(None if p90 is None else p90['ttft_speedup_hbm'])}x。",
        f"Host DRAM 裁决 {verdict_dram}（beats_recompute="
        f"{dram['beats_recompute']}）；NVMe 裁决 {verdict_nvme}"
        f"（beats_recompute={nvme['beats_recompute']}）。",
    ]
    recs = []
    recs.append({
        "kind": "fp8_kv",
        "text": ("将 KV cache 量化到 fp8 可把每 token KV "
                 "字节减半，HBM 前缀槽位大致翻倍。"),
    })
    if dram["beats_recompute"]:
        recs.append({
            "kind": "dram_offload",
            "text": ("75% 命中时 Host DRAM 回刷快于重算 "
                     "prefill，可把溢出前缀放到 Host DRAM。"),
        })
    else:
        recs.append({
            "kind": "skip_dram_offload",
            "text": ("75% 命中时从 Host DRAM 回刷不快于"
                     "重算，不应把短前缀卸到 Host DRAM。"),
        })
    if nvme["beats_recompute"]:
        recs.append({
            "kind": "nvme_offload",
            "text": ("75% 命中时 NVMe 回刷快于重算，"
                     "冷前缀可以落到 NVMe。"),
        })
    else:
        recs.append({
            "kind": "skip_nvme_offload",
            "text": ("75% 命中时从 NVMe 回刷慢于重算 "
                     "prefill，短前缀应直接在芯片上重算。"),
        })
    recs.append({
        "kind": "sticky_routing",
        "text": ("多轮会话应使用 prefix-aware sticky routing，"
                 "把同一会话的后续轮次粘在已缓存"
                 "该前缀的副本上。"),
    })
    rec = "".join(bits)
    return {
        "headline": headline, "recommendation": rec, "summary_zh": rec,
        "recommendations": recs,
    }


def analyze_prefix_caching(sc: Scenario, *, model=None, chip=None, tp=None, dtype=None,
                           batch=None, batch_size=None, prompt_len=None, decode_len=None,
                           gen_len=None, output_len=None, hit_rates=None, kv_dtype=None,
                           host_dram_gb=None, host_bw_gb_s=None, nvme_bw_gb_s=None) -> dict:
    """Prefix-cache hit-rate curve, multi-tier KV pool and workload reuse.

    Cold TTFT is a prefill evaluate() at prompt_len. Each hit-rate point
    prefills the uncached suffix with evaluate() at prompt_len =
    uncached_tokens, then adds the cached-prefix KV transfer over HBM, Host
    DRAM or NVMe. Unknown models, unknown chips and non-positive parameters
    raise ValueError.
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
    batch_v = _alias_int(batch, batch_size, "batch", "batch_size", 1, SERVING_MAX)
    if batch_v is None:
        batch_v = DEFAULT_BATCH
    dtype_v = _dtype_name(dtype)
    kv_v = _dtype_name(kv_dtype, "kv_dtype")
    if tp is None:
        tp_v = DEFAULT_TP
        tp_v = _pos_int(tp_v, "tp", 1, _TP_MAX)
    else:
        tp_v = _pos_int(tp, "tp", 1, _TP_MAX)
    rates = _hit_rates(hit_rates)
    host_gb = DEFAULT_HOST_DRAM_GB if host_dram_gb is None else _pos_float(
        host_dram_gb, "host_dram_gb", _CAP_MAX)
    host_bw = DEFAULT_HOST_BW_GB_S if host_bw_gb_s is None else _pos_float(
        host_bw_gb_s, "host_bw_gb_s", _BW_MAX)
    nvme_bw = DEFAULT_NVME_BW_GB_S if nvme_bw_gb_s is None else _pos_float(
        nvme_bw_gb_s, "nvme_bw_gb_s", _BW_MAX)
    sc = sc.colocated()
    sc = replace(sc, layout=_layout_tp(sc, tp_v, bool(loaded.is_moe)))
    sc = _apply_dtype(sc, dtype_v)
    sc = _apply_kv_dtype(sc, kv_v)
    sv = replace(sc.serving, prompt=prompt, ctx=prompt, out_len=out_len, batch=batch_v,
                 prefix_cached=0)
    sc = replace(sc, serving=sv)
    ev = _Eval(sc)
    rp, err_p = ev.run("prefill", batch_v, prompt, prompt, out_len)
    rd, err_d = ev.run("decode", batch_v, prompt, prompt + out_len, out_len)
    if rp is None or rd is None:
        raise ValueError(err_p or err_d or "baseline evaluate() failed")
    used, cap, weights, kv = _hbm_pair(rp, rd)
    kv_dec = _kv_bytes(rd)
    tokens = float(batch_v) * float(prompt + out_len)
    kv_per = 0.0 if tokens <= 0.0 else float(kv_dec) / tokens
    prefix_bytes = float(prompt) * kv_per
    cold_ttft_ms = float(rp.ttft) * 1e3
    tpot_ms = float(rd.tpot) * 1e3
    cold_e2e_ms = cold_ttft_ms + float(out_len) * tpot_ms
    hbm_cap_gb = None if cap is None else _gib(cap)
    weights_gb = None if weights is None else _gib(weights)
    active_kv_gb = _gib(kv_dec)
    free_hbm_gb = 0.0
    free_hbm_bytes = 0.0
    if cap is not None and weights is not None:
        free_hbm_bytes = max(0.0, float(cap) - float(weights) - float(kv_dec))
        free_hbm_gb = max(0.0, float(hbm_cap_gb) - float(weights_gb) - float(active_kv_gb))
    sysm = _sys_of(sc)
    hbm_bw = float(sysm.dram_GBps)
    if hbm_bw <= 0.0:
        raise ValueError("chip HBM bandwidth must be positive")
    fits = bool(rp.fits and rd.fits)
    baseline = {
        "cold_ttft_ms": _finite(cold_ttft_ms),
        "tpot_ms": _finite(tpot_ms),
        "cold_e2e_ms": _finite(cold_e2e_ms),
        "fits_hbm": fits,
        "hbm_capacity_gb": None if hbm_cap_gb is None else _finite(hbm_cap_gb),
        "weights_gb": None if weights_gb is None else _finite(weights_gb),
        "active_kv_gb": _finite(active_kv_gb),
        "free_hbm_gb": _finite(free_hbm_gb),
        "kv_bytes_per_token": _finite(kv_per),
        "prefix_kv_mb": _finite(prefix_bytes / _MIB),
        "hbm_bw_gb_s": _finite(hbm_bw),
        "hbm_used_gb": None if used is None else _finite(_gib(used)),
        "kv_cache_gb": _finite(_gib(kv_dec)),
    }
    raw_curve = [_point(ev, h, batch_v, prompt, out_len, cold_ttft_ms, tpot_ms, kv_per,
                        hbm_bw, host_bw, nvme_bw) for h in rates]
    if raw_curve and raw_curve[0]["error"] and raw_curve[0]["prefill"] is None:
        raise ValueError(raw_curve[0]["error"] or "hit-rate evaluate() failed")
    curve = [_public_point(p) for p in raw_curve]
    pt75 = _point(ev, _TIER_HIT, batch_v, prompt, out_len, cold_ttft_ms, tpot_ms, kv_per,
                  hbm_bw, host_bw, nvme_bw)
    recompute_ms = None
    if pt75["uncached_prefill_ms"] is not None:
        recompute_ms = max(0.0, cold_ttft_ms - float(pt75["uncached_prefill_ms"]))
    host_bytes = float(host_gb) * _GIB
    tiers = {
        "hbm": _tier_row("hbm", free_hbm_gb, free_hbm_bytes, hbm_bw,
                         pt75["hbm_kv_read_ms"], recompute_ms, kv_per, prompt),
        "host_dram": _tier_row("host_dram", host_gb, host_bytes, host_bw,
                               pt75["dram_reload_ms"], recompute_ms, kv_per, prompt),
        "nvme": _tier_row("nvme", None, None, nvme_bw,
                          pt75["nvme_reload_ms"], recompute_ms, kv_per, prompt),
    }
    verdict_dram = _verdict(pt75["dram_reload_ms"], recompute_ms)
    verdict_nvme = _verdict(pt75["nvme_reload_ms"], recompute_ms)
    workloads = [_workload_row(ev, spec, batch_v, prompt, out_len, cold_ttft_ms, tpot_ms,
                               kv_per, hbm_bw, host_bw, nvme_bw) for spec in _WORKLOADS]
    dtype_used = dtype_v or loaded.act_fmt
    kv_used = kv_v or dict(sc.formats_override).get("kv") or loaded.kv_fmt
    summary = _summary(sc.model, sc.chip.name, prompt, out_len, tp_v, baseline, curve,
                       tiers, workloads, verdict_dram, verdict_nvme)
    return {
        "model_id": sc.model, "chip": sc.chip.name, "n_chips": int(sc.layout.cards),
        "mapping": sc.mapping, "prefix_insight": True,
        "prompt_len": prompt, "decode_len": out_len, "gen_len": out_len,
        "output_len": out_len, "batch": batch_v, "batch_size": batch_v,
        "dtype": dtype_used, "kv_dtype": kv_used, "tp": int(sc.layout.tp),
        "layout": {"tp": int(sc.layout.tp), "pp": int(sc.layout.pp),
                   "ep": int(sc.layout.ep), "dp": int(sc.layout.dp)},
        "hit_rates": list(rates),
        "host_dram_gb": host_gb, "host_bw_gb_s": host_bw, "nvme_bw_gb_s": nvme_bw,
        "baseline": baseline, "hit_rate_curve": curve, "kv_pool_tiers": tiers,
        "recompute_vs_dram_verdict": verdict_dram,
        "recompute_vs_nvme_verdict": verdict_nvme,
        "workloads": workloads,
        "summary": summary, "summary_zh": summary["summary_zh"],
        "recommendations": summary["recommendations"],
        "evals": ev.n,
        "basis": ("evaluate() after serving.prompt / ctx / phase / batch replacement; "
                  "cold TTFT from prefill Result.ttft at prompt_len; uncached prefill "
                  "from evaluate() at prompt_len = uncached_tokens; TPOT from decode "
                  "Result.tpot; KV bytes per token from decode kv_total / "
                  "(batch * (prompt_len + decode_len)); HBM / Host DRAM / NVMe reload "
                  "is cached_tokens * kv_bytes_per_token over the tier bandwidth; "
                  "no fitted prefix-cache formula"),
        "chips": sorted(set(CHIPS) | set(FLEET_CHIPS)),
    }


insight_prefix = analyze_prefix_caching
compute_prefix_insight = analyze_prefix_caching
prefix_insight = analyze_prefix_caching

