"""0.554: audit official Nemotron-3 / Nemotron-3.5 MoE rows and bind none.

Phase C would store one product_rules tuple on every main layer.
vec_kind stays empty. product_rule stays empty. Every frozen product
rule bills silu(gate)*up on a gated SwiGLU. Nemotron-H publishes
mlp_hidden_act relu2 (Bolt also sets hidden_act relu2) and builds
ungated relu2 experts, ungated relu2 shared experts, and ungated
relu2 dense MLP. There is no silu(gate)*up product site.

The catalog has five top-level NemotronHForCausalLM rows and four
VLM wrappers whose llm_config is nemotron_h or nemotron_h_puzzle.
Nano-9B-v2 and Nano-4B are dense relu2, not MoE. Bolt-E4B is gemma4.
Dory stays on UNBOUND_PRODUCT_RULES. No new vec_kind and no new
RULES id. UNBOUND_PRODUCT_RULES stays at 40.
UNBOUND_MULTI_PRODUCT_RULES stays at 34.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model
from accel_dse.core.ir import Phase, Shard, build_rank_ops
from accel_dse.core.model import RELEASES, from_release, load_release
from accel_dse.core import vector_rules as vr
from tests.test_core_0100 import _fp


_PRIOR = {
    "qwen4-35b-a3b", "qwen4-35b-a3b-fp8", "glm-4.7", "glm-4.7-fp8",
    "qwen3-coder-next-fp8", "glm-4.7-flash", "hunyuan-a13b-instruct",
    "jais-3-375b-a23b", "jais-3-375b-a23b-fp8",
    "jais-3-mova-36b-a4b", "jais-3-mova-36b-a4b-fp8",
    "lfm2.5-24b-a2b", "lfm2.5-24b-a2b-fp8", "lfm2.5-8b-a1b",
    "hy-memory-30b-a3b", "hy-memory-30b-a3b-fp8", "hy3",
    "ling-3.0-tiny", "ling-3.0-flash", "ling-3.1-flash",
    "ernie-4.5-21b-a3b-pt", "ernie-4.5-21b-a3b-base-pt",
    "ernie-4.5-21b-a3b-thinking",
    "longcat-flash-chat", "longcat-flash-thinking",
    "longcat-flash-thinking-2601", "longcat-flash-prover",
    "longcat-flash-thinking-2601-fp8",
    "beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8",
    "step-3.5-flash", "ling-flash-2.0", "mimo-v2-flash", "flint",
    "longcat-flash-omni", "longcat-flash-lite", "longcat-flash-lite-fp8",
}
_TOP = (
    ("nemotron-3.5-lightning-30b-a3b-nvfp4",
     "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4", 295),
    ("nemotron-3.5-lightning-30b-a3b-bf16",
     "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", 296),
    ("nemotron-nano-9b-v2", "nvidia/NVIDIA-Nemotron-Nano-9B-v2", 326),
    ("nemotron-3-nano-4b-bf16", "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", 327),
    ("nemotron-3-ultra-550b-a55b-bf16",
     "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", 328),
)
_NESTED = (
    ("nemotron-3.5-super-vl-120b-a12b-nvfp4",
     "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", 276,
     "nemotron_h", "NemotronHForCausalLM"),
    ("nemotron-3.5-bolt-74b-a9b-24gb",
     "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB", 292,
     "nemotron_h_puzzle", "NemotronHPuzzleForCausalLM"),
    ("nemotron-3.5-bolt-74b-a9b-bf16",
     "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16", 293,
     "nemotron_h_puzzle", "NemotronHPuzzleForCausalLM"),
    ("nemotron-3.5-super-vl-120b-a12b-bf16",
     "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", 297,
     "nemotron_h", "NemotronHForCausalLM"),
)
_FAMILY = tuple(mid for mid, *_rest in _TOP) + tuple(mid for mid, *_rest in _NESTED)
_MOE = (
    "nemotron-3.5-lightning-30b-a3b-nvfp4",
    "nemotron-3.5-lightning-30b-a3b-bf16",
    "nemotron-3-ultra-550b-a55b-bf16",
    "nemotron-3.5-super-vl-120b-a12b-nvfp4",
    "nemotron-3.5-super-vl-120b-a12b-bf16",
    "nemotron-3.5-bolt-74b-a9b-24gb",
    "nemotron-3.5-bolt-74b-a9b-bf16",
)
_DENSE = ("nemotron-nano-9b-v2", "nemotron-3-nano-4b-bf16")
_NEAR = (
    ("drama-3", 275, "fish_omni", "FishOmniModel"),
    ("index-echo-s2st-2b", 277, "index_echo_s2st", "DubbingBridgeModel"),
    ("pplx-decider-v1.2", 298, "qwen3_5", "Qwen3_5Model"),
    ("hy3", 329, "hy_v3", "HYV3ForCausalLM"),
)
_DORY = (
    ("dory1.0-4b", 210, True),
    ("dory1.0-4b-mxfp8", 211, False),
    ("dory1.0-4b-nvfp4", 212, False),
)
_RELEASE_FILES = {
    "nvidia__NVIDIA-Nemotron-3-Nano-4B-BF16.json",
    "nvidia__NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.json",
    "nvidia__NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.json",
    "nvidia__NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16.json",
    "nvidia__NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.json",
    "nvidia__NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.json",
    "nvidia__NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.json",
    "nvidia__NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.json",
    "nvidia__NVIDIA-Nemotron-Nano-9B-v2.json",
}
_RULES = (
    "routed_shared_one_silu_product",
    "shared_one_silu_product",
)
_LATENT_RULES = (
    "routed_latent_silu_product",
    "shared_one_silu_product",
)


def _names(ops):
    return [o.name for o in ops]


def _gemms(ops):
    return [
        (o.name, o.k, o.n, o.m, o.flops, o.w_params, o.count, o.w_fmt, o.a_fmt)
        for o in ops if o.kind == "gemm"
    ]


def _llm(cfg):
    llm = cfg.get("llm_config")
    if isinstance(llm, dict):
        return llm
    return cfg


def _walk(obj, path=""):
    hits = []
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        arch = obj.get("architectures")
        if isinstance(mt, str) and "nemotron_h" in mt:
            hits.append((path or "<root>", "model_type", mt))
        if isinstance(arch, list) and any(
                isinstance(a, str) and "NemotronH" in a for a in arch):
            hits.append((path or "<root>", "architectures", tuple(arch)))
        for key, val in obj.items():
            if key in ("model_type", "architectures"):
                continue
            child = f"{path}.{key}" if path else key
            hits.extend(_walk(val, child))
    elif isinstance(obj, list):
        for i, val in enumerate(obj):
            if isinstance(val, (dict, list)):
                hits.extend(_walk(val, f"{path}[{i}]"))
    return hits


def _fpx(top):
    h = hashlib.sha256()
    for e in entries()[:60]:
        if e["id"].startswith("deepseek-v4"):
            continue
        for extra in ({}, {"chip": {"slc_mib": 256}}, {"chip": {"slc_mib": 256, "slc_policy": "lru"}},
                      {"layout": {"tp": 2}}):
            try:
                from accel_dse.core.evaluate import evaluate
                from accel_dse.core.scenario import Scenario
                h.update(json.dumps(evaluate(Scenario.from_dict({"model": e["id"], **top, **extra})).summary(),
                                    sort_keys=True, default=str).encode())
            except Exception as ex:  # noqa: BLE001
                h.update(type(ex).__name__.encode())
    return h.hexdigest()[:16]


def _counts(llm):
    types = llm.get("layers_block_type")
    if types:
        return Counter(types), len(types)
    bcs = llm.get("block_configs") or ()
    if bcs:
        return Counter(b["block_type"] for b in bcs), len(bcs)
    pat = llm.get("hybrid_override_pattern") or ""
    alphabet = {"M": "mamba", "E": "moe", "*": "attention", "-": "mlp"}
    return Counter(alphabet[ch] for ch in pat), len(pat)


def _unbound(m):
    assert m.vec_kind == ""
    assert all(L.product_rules == () and L.product_rule == ""
               and L.vec_kind == "" for L in m.layers)
    assert all(L.product_rules == () and L.product_rule == ""
               and L.vec_kind == "" for L in m.mtp_layers)


def test_version_catalog_and_tables():
    assert __version__ == "0.572.0"
    assert len(_PRIOR) == 37
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[:60][-2:] == ["wan2.1-14b", "wan2.1-1.3b"]
    for mid, _hf, idx, *_rest in _TOP + _NESTED:
        assert ids.index(mid) == idx
        assert mid not in ids[:60]
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
        assert mid not in vr.UNBOUND_PRODUCT_RULES
    kinds = Counter(vr.UNBOUND_PRODUCT_RULES.values())
    assert len(vr.UNBOUND_PRODUCT_RULES) == 40
    assert kinds["dense_silu_product"] == 27
    assert kinds["routed_plain_silu_product"] == 13
    assert len(vr.UNBOUND_MULTI_PRODUCT_RULES) == 42
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES) == _PRIOR | {
        "ling-3.0-flash-vl", "ling-3.2-air", "ling-3.2-flash",
        "ming-3.0-asr-tiny", "ming-3.0-tts-tiny",
        }
    assert set(vr.UNBOUND_MULTI_PRODUCT_RULES).isdisjoint(vr.UNBOUND_PRODUCT_RULES)
    assert set(vr.RULES) == {
        "dense_silu_product",
        "routed_gated_silu_product",
        "routed_plain_silu_product",
        "routed_latent_silu_product",
        "routed_vision_silu_product",
        "routed_shared_one_silu_product",
        "shared_positive_silu_product",
        "shared_one_silu_product",
    }
    assert len(vr.RULES) == 8
    assert len(vr.FROZEN_PRODUCT_KINDS) == 19
    assert "nemotron_h" not in vr.FROZEN_PRODUCT_KINDS
    assert "nemotron_relu2" not in vr.FROZEN_PRODUCT_KINDS
    rules, binding = vr.resolve("", "", _RULES)
    assert binding is None
    assert tuple(r.rule_id for r in rules) == _RULES
    files = {
        p.name for p in Path(RELEASES).glob("*.json")
        if "nemotron_h" in p.read_text(encoding="utf-8")
        or "NemotronH" in p.read_text(encoding="utf-8")
    }
    assert files == _RELEASE_FILES


def test_census_of_every_nemotron_h_row():
    found_top = []
    found_nested = []
    for i, e in enumerate(entries()):
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            hits = _walk(rel)
        if not hits:
            continue
        root = [h for h in hits if h[0] in ("<root>", "config")]
        nested = [h for h in hits if h[0] == "config.llm_config"]
        if root and any(h[2] == "nemotron_h" or h[2] == ("NemotronHForCausalLM",)
                        for h in root):
            found_top.append((i, e["id"], e["hf_id"], hits))
        elif nested:
            found_nested.append((i, e["id"], e["hf_id"], hits))
        else:
            raise AssertionError((e["id"], hits))
    assert [(i, mid) for i, mid, *_rest in found_top] == [
        (idx, mid) for mid, _hf, idx in _TOP]
    assert [(i, mid) for i, mid, *_rest in found_nested] == [
        (idx, mid) for mid, _hf, idx, *_rest in _NESTED]
    for mid, hf, _idx in _TOP:
        cfg = load_release(hf)["config"]
        assert cfg["model_type"] == "nemotron_h"
        assert cfg["architectures"] == ["NemotronHForCausalLM"]
        assert "llm_config" not in cfg and "text_config" not in cfg
        assert cfg["mlp_hidden_act"] == "relu2"
        assert cfg.get("hidden_act") in (None,)
        assert cfg["mamba_hidden_act"] == "silu"
        assert "vision_config" not in cfg
    lightning = load_release(_TOP[1][1])["config"]
    assert lightning["hidden_size"] == 2688
    assert lightning["num_hidden_layers"] == 52
    assert lightning["n_routed_experts"] == 128
    assert lightning["num_experts_per_tok"] == 6
    assert lightning["moe_intermediate_size"] == 1856
    assert lightning["moe_shared_expert_intermediate_size"] == 3712
    assert lightning["n_shared_experts"] == 1
    assert lightning["moe_latent_size"] is None
    assert lightning["n_group"] == 1 and lightning["topk_group"] == 1
    assert lightning["num_nextn_predict_layers"] == 1
    assert lightning["mtp_layers_block_type"] == ["attention", "moe"]
    assert "hybrid_override_pattern" not in lightning
    counts, depth = _counts(lightning)
    assert depth == 52
    assert counts["mamba"] == 23 and counts["moe"] == 23
    assert counts["attention"] == 6 and counts["mlp"] == 0
    ultra = load_release(_TOP[4][1])["config"]
    assert ultra["hidden_size"] == 8192
    assert ultra["n_routed_experts"] == 512
    assert ultra["num_experts_per_tok"] == 22
    assert ultra["moe_intermediate_size"] == 5120
    assert ultra["moe_shared_expert_intermediate_size"] == 10240
    assert ultra["moe_latent_size"] == 2048
    assert ultra["n_shared_experts"] == 1
    assert ultra["num_nextn_predict_layers"] == 1
    counts, depth = _counts(ultra)
    assert depth == 108
    assert counts["mamba"] == 48 and counts["moe"] == 48
    assert counts["attention"] == 12
    nano9 = load_release(_TOP[2][1])["config"]
    nano4 = load_release(_TOP[3][1])["config"]
    assert nano9["hybrid_override_pattern"] == (
        "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-")
    assert nano4["hybrid_override_pattern"] == (
        "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-")
    assert "layers_block_type" not in nano9 and "layers_block_type" not in nano4
    assert nano9["intermediate_size"] == 15680 and nano9["num_hidden_layers"] == 56
    assert nano4["intermediate_size"] == 12544 and nano4["num_hidden_layers"] == 42
    assert "n_routed_experts" not in nano9 and "n_routed_experts" not in nano4
    counts, depth = _counts(nano9)
    assert depth == 56
    assert counts["mamba"] == 27 and counts["mlp"] == 25 and counts["attention"] == 4
    counts, depth = _counts(nano4)
    assert depth == 42
    assert counts["mamba"] == 21 and counts["mlp"] == 17 and counts["attention"] == 4
    for mid, hf, _idx, llm_mt, llm_arch in _NESTED:
        cfg = load_release(hf)["config"]
        llm = cfg["llm_config"]
        assert cfg["model_type"] == "nemotron_h_omni"
        assert cfg["architectures"] == ["NemotronH_Omni_Reasoning_V3"]
        assert llm["model_type"] == llm_mt
        assert llm["architectures"] == [llm_arch]
        assert llm["mlp_hidden_act"] == "relu2"
        assert llm["mamba_hidden_act"] == "silu"
        assert cfg["vision_config"]["model_type"] == "radio"
        assert cfg["vision_config"]["hidden_act"] == "gelu"
        counts, depth = _counts(llm)
        assert depth == 88
        assert counts["mamba"] == 40 and counts["moe"] == 40
        assert counts["attention"] == 8
        if llm_mt == "nemotron_h":
            assert llm.get("hidden_act") is None
            assert llm["hidden_size"] == 4096
            assert llm["n_routed_experts"] == 512
            assert llm["num_experts_per_tok"] == 22
            assert llm["moe_intermediate_size"] == 2688
            assert llm["moe_latent_size"] == 1024
            assert llm["moe_shared_expert_intermediate_size"] == 5376
            assert llm["num_nextn_predict_layers"] == 1
        else:
            assert llm["hidden_act"] == "relu2"
            assert llm["hidden_size"] == 4096
            assert llm["moe_latent_size"] == 1024
            assert llm["moe_shared_expert_intermediate_size"] == 5376
            assert llm["num_nextn_predict_layers"] == 0
            moe = [b for b in llm["block_configs"] if b["block_type"] == "moe"]
            assert sorted({b["n_routed_experts"] for b in moe}) == [
                240, 304, 368, 432, 496]
            assert sorted({b["moe_intermediate_size"] for b in moe}) == [
                1536, 2048, 2304, 2560]
            assert {b["num_experts_per_tok"] for b in moe} == {9}


def test_official_moe_rows_stay_unbound():
    one = Phase("prefill", 1, 1, 0)
    ph = Phase("prefill", 1, 16, 0)
    expect = {
        "nemotron-3.5-lightning-30b-a3b-bf16": dict(
            hidden=2688, depth=52, moe=23, experts=128, topk=6, d_expert=1856,
            d_shared=3712, latent=0, mtp=1, vision=False, quant=False,
            act="bf16", kv="bf16", expert_w="bf16", expert_a="bf16"),
        "nemotron-3.5-lightning-30b-a3b-nvfp4": dict(
            hidden=2688, depth=52, moe=23, experts=128, topk=6, d_expert=1856,
            d_shared=3712, latent=0, mtp=1, vision=False, quant=True,
            act="bf16", kv="fp8", expert_w="nvfp4", expert_a="bf16"),
        "nemotron-3-ultra-550b-a55b-bf16": dict(
            hidden=8192, depth=108, moe=48, experts=512, topk=22, d_expert=5120,
            d_shared=10240, latent=2048, mtp=1, vision=False, quant=False,
            act="bf16", kv="bf16", expert_w="bf16", expert_a="bf16"),
        "nemotron-3.5-super-vl-120b-a12b-bf16": dict(
            hidden=4096, depth=88, moe=40, experts=512, topk=22, d_expert=2688,
            d_shared=5376, latent=1024, mtp=1, vision=True, quant=False,
            act="bf16", kv="bf16", expert_w="bf16", expert_a="bf16"),
        "nemotron-3.5-super-vl-120b-a12b-nvfp4": dict(
            hidden=4096, depth=88, moe=40, experts=512, topk=22, d_expert=2688,
            d_shared=5376, latent=1024, mtp=1, vision=True, quant=True,
            act="bf16", kv="fp8", expert_w="nvfp4", expert_a="nvfp4"),
        "nemotron-3.5-bolt-74b-a9b-bf16": dict(
            hidden=4096, depth=88, moe=40, experts=None, topk=9, d_expert=None,
            d_shared=5376, latent=1024, mtp=0, vision=True, quant=False,
            act="bf16", kv="bf16", expert_w="bf16", expert_a="bf16"),
        "nemotron-3.5-bolt-74b-a9b-24gb": dict(
            hidden=4096, depth=88, moe=40, experts=None, topk=9, d_expert=None,
            d_shared=5376, latent=1024, mtp=0, vision=True, quant=True,
            act="bf16", kv="bf16", expert_w="iq2_xxs", expert_a="bf16"),
    }
    ids = {e["id"]: e["hf_id"] for e in entries()}
    for mid in _MOE:
        spec = expect[mid]
        hf = ids[mid]
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
        _unbound(m)
        _unbound(built)
        assert m.hidden == spec["hidden"]
        assert len(m.layers) == spec["depth"] == len(built.layers)
        assert len(m.mtp_layers) == spec["mtp"]
        assert (m.vision is not None) is spec["vision"]
        assert m.quantized_release is spec["quant"]
        assert m.act_fmt == spec["act"] and m.kv_fmt == spec["kv"]
        assert m.draft == ""
        n_moe = n_mamba = n_attn = 0
        moe_i = None
        for i, layer in enumerate(m.layers):
            assert layer.product_rules == () and built.layers[i].product_rules == ()
            ops = build_rank_ops(m, i, one, Shard())
            names = _names(ops)
            assert "mlp_mul" not in names
            if layer.ffn.kind == "moe":
                n_moe += 1
                if moe_i is None:
                    moe_i = i
                assert layer.ffn.gated is False
                assert layer.ffn.n_shared == 1
                assert layer.ffn.d_shared == spec["d_shared"]
                assert layer.ffn.latent == spec["latent"]
                assert layer.ffn.groups == ()
                assert layer.ffn.top_k == spec["topk"]
                if spec["experts"] is not None:
                    assert layer.ffn.n_experts == spec["experts"]
                    assert layer.ffn.d_expert == spec["d_expert"]
                need = ["router", "shared_gate_up", "shared_down"]
                if spec["latent"]:
                    need += ["latent_up", "latent_down"]
                assert [ln.name for ln in layer.ffn_linears] == need
                assert vr.expert_failure("", "", layer.ffn, _RULES) != ""
                assert vr.expert_failure("", "", layer.ffn, _LATENT_RULES) != ""
                emit, err = vr.shared_site("", "", "shared_gate_up", layer.ffn, _RULES)
                assert emit is False and err == "shared silu product is not swiglu"
                assert names.index("expert.gate_up") < names.index("expert.down")
                assert names.index("expert.down") < names.index("expert_act")
                expert = next(o for o in ops if o.name == "expert.gate_up")
                shared = next(o for o in ops if o.name == "moe.shared_gate_up")
                assert expert.n == layer.ffn.d_expert
                assert shared.n == spec["d_shared"]
            elif layer.core.kind == "linear":
                n_mamba += 1
                assert layer.ffn.kind == "none"
            else:
                n_attn += 1
                assert layer.ffn.kind == "none"
        assert n_moe == spec["moe"]
        assert moe_i is not None
        moe_ops = build_rank_ops(m, moe_i, one, Shard())
        expert = next(o for o in moe_ops if o.name == "expert.gate_up")
        shared = next(o for o in moe_ops if o.name == "moe.shared_gate_up")
        assert expert.w_fmt == spec["expert_w"] and expert.a_fmt == spec["expert_a"]
        assert shared.w_fmt == spec["expert_w"]
        wide = build_rank_ops(m, moe_i, ph, Shard())
        assert "mlp_mul" not in _names(wide)
        assert _gemms(wide) == _gemms(build_rank_ops(m, moe_i, ph, Shard()))
        if spec["mtp"]:
            assert m.mtp_layers[0].ffn.kind == "moe"
            assert m.mtp_layers[0].ffn.gated is False
    lightning_nv = load_release(
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4")["config"]
    qc = lightning_nv["quantization_config"]
    assert qc["quant_method"] == "modelopt"
    assert qc["quant_algo"] == "MIXED_PRECISION"
    assert qc["ignore_count"] == 72
    assert qc["algo_by_role"]["expert"] == ["W4A16_NVFP4"]
    assert qc["algo_by_role"]["attn"] == ["FP8"]
    super_nv = load_release(
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4")["config"]
    qc = super_nv["quantization_config"]
    assert qc["quant_method"] == "modelopt_mixed"
    assert qc["ignore_count"] == 172
    assert qc["algo_by_role"]["expert"] == ["NVFP4"]
    bolt_q = load_release(
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB")["config"]
    qc = bolt_q["quantization_config"]
    assert qc["quant_method"] == "modelopt"
    assert qc["ignore_count"] == 0
    assert qc["algo_by_role"]["expert"] == ["IQ2_XXS"]
    bolt = get_model("nemotron-3.5-bolt-74b-a9b-bf16")
    moe = [L.ffn for L in bolt.layers if L.ffn.kind == "moe"]
    assert sorted({f.n_experts for f in moe}) == [240, 304, 368, 432, 496]
    assert sorted({f.d_expert for f in moe}) == [1536, 2048, 2304, 2560]


def test_dense_nano_rows_stay_unbound():
    one = Phase("prefill", 1, 1, 0)
    rows = (
        ("nemotron-nano-9b-v2", "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
         4480, 56, 25, 15680),
        ("nemotron-3-nano-4b-bf16", "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
         3136, 42, 17, 12544),
    )
    for mid, hf, hidden, depth, n_mlp, d_ff in rows:
        m = get_model(mid)
        rel = load_release(hf)
        built = from_release(mid, hf, rel, copy.deepcopy(rel["config"]))
        _unbound(m)
        _unbound(built)
        assert m.hidden == hidden and len(m.layers) == depth
        assert m.mtp_layers == () and m.vision is None
        assert m.act_fmt == "bf16" and m.quantized_release is False
        n_dense = 0
        dense_i = None
        for i, layer in enumerate(m.layers):
            ops = build_rank_ops(m, i, one, Shard())
            names = _names(ops)
            assert "mlp_mul" not in names
            if layer.ffn.kind == "dense":
                n_dense += 1
                if dense_i is None:
                    dense_i = i
                assert layer.ffn.gated is False and layer.ffn.d_ff == d_ff
                assert [ln.name for ln in layer.ffn_linears] == ["up", "down"]
                assert names.index("mlp.up") < names.index("mlp.down")
                assert names.index("mlp.down") < names.index("act")
            else:
                assert layer.ffn.kind == "none"
        assert n_dense == n_mlp
        assert vr.dense_message("", "dense_silu_product") == (
            "dense silu product is not gate_up then down")
        tagged = replace(m.layers[dense_i], product_rule="dense_silu_product")
        layers = m.layers[:dense_i] + (tagged,) + m.layers[dense_i + 1:]
        try:
            build_rank_ops(replace(m, layers=layers), dense_i, one, Shard())
            raise AssertionError("ungated dense relu2 billed a silu product")
        except ValueError as exc:
            assert str(exc) == "dense silu product is not gate_up then down"


def test_perturbed_configs_do_not_enter_phase_c():
    mid = "nemotron-3.5-lightning-30b-a3b-bf16"
    hf = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
    rel = load_release(hf)
    cfg = copy.deepcopy(rel["config"])
    published = from_release(mid, hf, rel, copy.deepcopy(cfg))
    _unbound(published)
    patched = (
        {**cfg, "mlp_hidden_act": "silu"},
        {**cfg, "mlp_hidden_act": "gelu"},
        {**cfg, "hidden_act": "silu"},
        {**cfg, "model_type": "llama"},
        {**cfg, "architectures": ["LlamaForCausalLM"]},
        {**cfg, "hidden_size": cfg["hidden_size"] + 1},
        {**cfg, "moe_intermediate_size": cfg["moe_intermediate_size"] + 1},
        {**cfg, "n_routed_experts": cfg["n_routed_experts"] + 1},
        {**cfg, "num_experts_per_tok": cfg["num_experts_per_tok"] + 1},
        {**cfg, "n_shared_experts": 0},
        {**cfg, "moe_latent_size": 1024},
        {**cfg, "n_group": 8},
        {**cfg, "dtype": "float16"},
        {**cfg, "quantization_config": {"quant_method": "fp8"}},
        {**cfg, "num_hidden_layers": cfg["num_hidden_layers"] - 1},
        {**cfg, "moe_shared_expert_intermediate_size": 1856},
    )
    for item in patched:
        try:
            built = from_release(mid, hf, rel, item)
        except (ValueError, KeyError, TypeError):
            continue
        assert built.vec_kind == ""
        assert all(L.product_rules == () and L.product_rule == ""
                   and L.vec_kind == "" for L in built.layers)
        assert all(L.product_rules == () for L in built.mtp_layers)
        assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
    m = get_model(mid)
    moe_i = next(i for i, L in enumerate(m.layers) if L.ffn.kind == "moe")
    tagged = replace(m.layers[moe_i], product_rules=_RULES)
    layers = m.layers[:moe_i] + (tagged,) + m.layers[moe_i + 1:]
    try:
        build_rank_ops(replace(m, layers=layers), moe_i, Phase("prefill", 1, 1, 0),
                       Shard())
        raise AssertionError("ungated relu2 moe billed a silu product")
    except ValueError as exc:
        assert str(exc) == "shared silu product is not swiglu"
    assert m.layers[moe_i].product_rules == ()
    ultra = get_model("nemotron-3-ultra-550b-a55b-bf16")
    ultra_i = next(i for i, L in enumerate(ultra.layers) if L.ffn.kind == "moe")
    tagged = replace(ultra.layers[ultra_i], product_rules=_LATENT_RULES)
    layers = ultra.layers[:ultra_i] + (tagged,) + ultra.layers[ultra_i + 1:]
    try:
        build_rank_ops(replace(ultra, layers=layers), ultra_i,
                       Phase("prefill", 1, 1, 0), Shard())
        raise AssertionError("ungated latent relu2 billed a silu product")
    except ValueError as exc:
        assert "swiglu" in str(exc)
    for vmid, vhf, *_rest in _NESTED:
        vrel = load_release(vhf)
        vcfg = copy.deepcopy(vrel["config"])
        built = from_release(vmid, vhf, vrel, vcfg)
        _unbound(built)
        llm = copy.deepcopy(vcfg["llm_config"])
        llm["mlp_hidden_act"] = "silu"
        try:
            rebuilt = from_release(vmid, vhf, vrel, {**vcfg, "llm_config": llm})
        except (ValueError, KeyError, TypeError):
            continue
        _unbound(rebuilt)


def test_excluded_nemotron_rows_stay_unbound():
    ids = [e["id"] for e in entries()]
    found = []
    for e in entries():
        rel = load_release(e["hf_id"])
        hits = []
        if rel is not None:
            hits = _walk(rel)
        if hits:
            found.append(e["id"])
    assert found == [
        "nemotron-3.5-super-vl-120b-a12b-nvfp4",
        "nemotron-3.5-bolt-74b-a9b-24gb",
        "nemotron-3.5-bolt-74b-a9b-bf16",
        "nemotron-3.5-lightning-30b-a3b-nvfp4",
        "nemotron-3.5-lightning-30b-a3b-bf16",
        "nemotron-3.5-super-vl-120b-a12b-bf16",
        "nemotron-nano-9b-v2",
        "nemotron-3-nano-4b-bf16",
        "nemotron-3-ultra-550b-a55b-bf16",
    ]
    nvidia = [e["id"] for e in entries() if e["hf_id"].startswith("nvidia/")]
    assert "nemotron-3.5-bolt-e4b-bf16" in nvidia
    e4b = get_model("nemotron-3.5-bolt-e4b-bf16")
    assert ids.index("nemotron-3.5-bolt-e4b-bf16") == 294
    rel = load_release(e4b.hf_id)
    assert rel["config"]["model_type"] == "gemma4"
    assert rel["config"]["architectures"] == ["Gemma4ForConditionalGeneration"]
    assert _walk(rel) == []
    _unbound(e4b)
    assert e4b.vision is not None
    for mid, idx, quant_unbound in _DORY:
        assert ids.index(mid) == idx
        rel = load_release(get_model(mid).hf_id)
        assert rel["config"]["model_type"] == "dory"
        assert rel["config"]["architectures"] == ["DoryForCausalLM"]
        assert rel["config"]["hidden_act"] == "silu"
        other = get_model(mid)
        if quant_unbound:
            assert vr.UNBOUND_PRODUCT_RULES[mid] == "dense_silu_product"
            assert other.vec_kind == ""
            assert any(L.product_rule == "dense_silu_product" for L in other.layers)
            assert all(L.product_rules == () for L in other.layers)
        else:
            _unbound(other)
            assert mid not in vr.UNBOUND_PRODUCT_RULES
            assert mid not in vr.UNBOUND_MULTI_PRODUCT_RULES
    for mid, idx, model_type, arch in _NEAR:
        assert ids.index(mid) == idx
        rel = load_release(get_model(mid).hf_id)
        assert rel["config"]["model_type"] == model_type
        assert rel["config"]["architectures"] == [arch]
        other = get_model(mid)
        if mid == "hy3":
            assert mid in vr.UNBOUND_MULTI_PRODUCT_RULES
        else:
            _unbound(other)
    for mid in _FAMILY:
        _unbound(get_model(mid))


def test_fingerprints_unchanged():
    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert _fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert _fpx({}) == "8b2b2628ae241327"

