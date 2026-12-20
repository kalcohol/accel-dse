"""Command line: serve | models | eval | search | compare | stability | validate | insight-vec | insight-kv | insight-parallel | insight-sla | insight-quant | insight-spec | insight-pd | insight-sram | insight-power-tco | insight-context | insight-moe | insight-omni | insight-gen | insight-chip | insight-bio | insight-roofline | insight-batch | insight-prefix."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__, api
from .core.d2d_catalog import D2D_DEFAULT_STD, D2D_DEFAULT_UNITS, D2D_STANDARDS
from .core.parallel import ATTN_MODES, EXEC_OVERLAPS, INDEXER_MODES


_BUDGET_FLAGS = (
    ("--budget-sram-mib", "b_sram_mib", "max SRAM MiB per card"), ("--budget-slc-mib", "b_slc_mib", "max SLC MiB per card"),
    ("--budget-macs", "b_macs", "max MAC units per card"), ("--budget-tflops", "b_tflops", "max peak bf16 TFLOPS per card"),
    ("--budget-dram-GiB", "b_dram_GiB", "max DRAM GiB per card"), ("--budget-cards", "b_cards", "max cards per replica"),
    ("--budget-power-W", "b_power_W_card", "max average W per card (needs the energy table)"),
    ("--budget-die-mm2", "b_die_mm2", "max die-area proxy per card, mm²"),
    ("--budget-system-mm2", "b_system_mm2", "max silicon-area proxy per replica, mm²"),
    ("--mm2-per-mib-sram", "b_mm2_per_mib_sram", "area density 「假设」"), ("--mm2-per-mib-slc", "b_mm2_per_mib_slc", "area density 「假设」"),
    ("--mm2-per-kmac", "b_mm2_per_kmac", "mm² per 1024 MACs 「假设」"), ("--mm2-fixed", "b_mm2_fixed", "fixed mm² per card 「假设」"))


def _load_list(v: str) -> list[float]:
    import os
    if os.path.exists(v):
        with open(v) as f:
            x = json.load(f)
        if not isinstance(x, list):
            raise SystemExit("--moe-expert-load / --mova-expert-load file must hold a JSON list")
        return x
    return [float(t) for t in v.split(",") if t.strip()]


def _load_lists(v: str) -> list:
    """0.293: a JSON file holding a list of lists (one load vector per layer)."""
    with open(v) as f:
        x = json.load(f)
    if not (isinstance(x, list) and all(isinstance(r, list) for r in x)):
        raise SystemExit("--*-expert-load-layers file must hold a JSON list of lists")
    return x


def _scenario_args(p: argparse.ArgumentParser, layout: bool = True) -> None:
    p.add_argument("--model", default="qwen3-8b", help="model id (see `models`)")
    p.add_argument("--chip", default="100T", help="chip preset: 100T | 1P | H100-like")
    p.add_argument("--kernel-us", dest="kernel_us", type=float, default=None,
                   help="per-kernel launch / dispatch overhead in µs (default 0 = off): GEMMs, fused attentions, "
                        "structure-model kernels incl. every chunk of a chunked triangle attention")
    p.add_argument("--scenario", dest="scenario_file", default=None, metavar="FILE",
                   help="0.113: evaluate a full scenario JSON (UI export / API 'scenario', or a body with 'scenario' "
                        "[+ 'chip_preset']) — scenario flags are then ignored; energy / budget flags still apply")
    p.add_argument("--mem", default=None, help="memory id, e.g. lpddr5x_4x64_8533_16g / hbm3e_8s_12h24g_9200")
    p.add_argument("--mem-eff", type=float, default=None, help="DRAM efficiency 「假设」 (default 0.7)")
    p.add_argument("--hbm-base", dest="hbm_base", choices=["std", "custom"], default=None,
                   help="0.324: HBM4 / 4E base die — custom = controller on a logic base die + narrow D2D (host PHY area, "
                        "PHY pJ/bit, memory $/GB change; MODEL §269)")
    p.add_argument("--hbm-pkg", dest="hbm_pkg", choices=["si", "sphbm4"], default=None,
                   help="0.326: HBM package — sphbm4 = JEDEC SPHBM4 (JESD330-4) stacks on the organic substrate: 8.33 mm "
                        "of die edge per stack (Eliyan 3 per 25 mm), stacks off the interposer; HBM4 only (MODEL §271)")
    p.add_argument("--mem-cap-gb", type=float, default=None, help="usable DRAM per card, GB (default: stack capacity)")
    p.add_argument("--kv-mem-frac", type=float, default=None, help="KV / state share of post-weight free memory (default 1)")
    p.add_argument("--kv-mem-eff", type=float, default=None, help="DRAM efficiency of KV-cache streams (opt-in; default = mem_eff)")
    p.add_argument("--mapping", default="os", help="os | ws_edge | ws_broad | os_vec | reconf")
    p.add_argument("--phase", default="decode", choices=["decode", "prefill"])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--ctx", type=int, default=None, help="decode context length")
    p.add_argument("--prompt", type=int, default=None, help="prompt length (prefill / goodput)")
    p.add_argument("--spec-k", type=int, default=0)
    p.add_argument("--pp-split", choices=("cost", "layers"), default=None,
                   help="pipeline stages: cost-balanced (default) or equal layer counts (<= 0.61)")
    p.add_argument("--microbatches", type=int, default=None, help="microbatches per step (default min(pp, batch))")
    p.add_argument("--exec-overlap", dest="exec_overlap", default=None, choices=EXEC_OVERLAPS,
                   help="compute / memory / link overlap inside a stage (0.66; default stage)")
    p.add_argument("--layer-overhead-us", dest="layer_overhead_us", type=float, default=None,
                   help="fixed per-layer time per step, µs (0.69; default 0) 「假设」")
    p.add_argument("--host-step-us", dest="host_step_us", type=float, default=None,
                   help="host / runtime time per engine step, µs (0.164; default 0 = off)")
    p.add_argument("--host-seq-us", dest="host_seq_us", type=float, default=None,
                   help="host time per sequence per DP rank per step, µs (0.164; default 0)")
    p.add_argument("--host-overlap", dest="host_overlap", default=None, choices=("serial", "async"),
                   help="host time added to (serial) or overlapped with (async) the device step (0.164)")
    p.add_argument("--host-steps", dest="host_steps", type=int, default=None,
                   help="multi-step scheduling: decode steps per host pass (0.164; default 1)")
    p.add_argument("--indexer", default=None, choices=INDEXER_MODES,
                   help="sparse-attention indexer over TP (0.87): reference (as released) | replicated | tp_split | key_split")
    p.add_argument("--hyena-prefill", dest="hyena_prefill", default=None, choices=("reference", "recurrence", "fused"),
                   help="StripedHyena 2 (Evo 2) prefill: reference (FFT + modal-FFT state, as released) | recurrence | fused (what-if)")
    p.add_argument("--attn-mode", dest="attn_mode", default=None, choices=ATTN_MODES,
                   help="attention mask what-if (0.106): reference (as released) | bidir (non-causal, full S², no KV cache; prefill only)")
    p.add_argument("--clip-slo", dest="clip_slo_s", type=float, default=None, help="video: clip latency SLO, s")
    p.add_argument("--seq-slo", dest="seq_slo_ms", type=float, default=None, help="protein encoder: per-sequence SLO, ms")
    p.add_argument("--fold-slo", dest="fold_slo_s", type=float, default=None, help="structure model: fold SLO, s")
    p.add_argument("--images", type=int, default=None,
                   help="VLM: images per request (default 0 = text only); encoder runs at prefill, image tokens extend prompt / KV")
    p.add_argument("--image-size", default=None, metavar="WxH",
                   help="VLM: image resolution in pixels (default 1024x1024 「假设」)")
    p.add_argument("--audio-s", dest="audio_s", type=float, default=None,
                   help="seconds of audio per request (models with an audio encoder, e.g. Muse Spark)")
    p.add_argument("--videos", type=int, default=None,
                   help="VLM (0.165): video clips per request (Qwen3VLVideoProcessor models); slices run the encoder at prefill")
    p.add_argument("--video-frames", type=int, default=None, help="VLM: sampled frames per clip (default 32 「假设」; processor 2 fps, 4…768)")
    p.add_argument("--video-size", default=None, metavar="WxH", help="VLM: source video resolution (default 1280x720 「假设」)")
    p.add_argument("--video-cap", action="store_true", default=None,
                   help="VLM: qwen-vl-utils per-frame pixel cap (transformers cap_pixels_per_frame)")
    p.add_argument("--spec-accept", type=float, default=None)
    p.add_argument("--draft-model", default=None, help="independent draft model id for --spec-k (0.222)")
    p.add_argument("--mamba-track-interval", type=int, default=None,
                   help="radix-track hybrid states every N tokens (SGLang default 256 when on; 0 = off) (0.224)")
    p.add_argument("--spec-topk", type=int, default=None, help="tree drafting: branches per draft step (1 = chain) (0.224)")
    p.add_argument("--spec-draft-tokens", type=int, default=None,
                   help="tree drafting: verified tree tokens incl. root (0 = 1 + k·topk) (0.224)")
    p.add_argument("--spec-sampling", default=None, choices=["greedy", "sampled"],
                   help="0.253: draft-round sampling (sampled adds DSpine's fp32 serial_rs_table)")
    p.add_argument("--spec-accept-src", default=None, choices=["manual", "published"],
                   help="0.253: acceptance from --spec-accept (manual) or the draft's published τ (published)")
    p.add_argument("--loops", type=int, default=None, help="0.253 looped LM (Dory): recurrent-block loops per token")
    p.add_argument("--loop-kv", dest="loop_kv", default=None, choices=["per_loop", "last_loop"],
                   help="0.253 looped LM: recurrent KV cache mode (default per_loop)")
    p.add_argument("--spec-tree-accept-model", default=None, choices=["chain", "rank", "indep"],
                   help="tree acceptance: chain (lower bound, default 0.226) | rank (Sequoia positional vector) | "
                        "indep (i.i.d. siblings, upper bound) (0.225)")
    p.add_argument("--spec-rollback", default=None, choices=["snapshot", "replay"],
                   help="hybrid-layer spec verify rollback: snapshot (SGLang default) | replay (ReplaySSM) (0.223)")
    p.add_argument("--tpot-slo", type=float, default=None, help="TPOT SLO ms")
    p.add_argument("--ttft-slo", type=float, default=None, help="TTFT SLO ms")
    p.add_argument("--out-len", dest="out_len", type=int, default=None, help="output tokens per request (goodput / PD)")
    p.add_argument("--prefix-cached", dest="prefix_cached", type=int, default=None,
                   help="prefill: prompt tokens already in the KV cache (prefix-cache hit, 0.52)")
    p.add_argument("--think", nargs="?", type=int, const=596, default=None, metavar="TOKENS",
                   help="decision: AutoThink thought decoded before the readout (default 596 = card mean 「二手」)")
    p.add_argument("--questions", type=int, default=None,
                   help="0.291 joint decision request: question readouts per sequence (pplx-decider v1.2; needs --labels)")
    p.add_argument("--labels", type=int, default=None,
                   help="0.191 decision readout: logits over N option tokens, one forward (needs --phase prefill)")
    for k, hlp in (("frames", "video frames"), ("height", "video height px"), ("width", "video width px"),
                   ("steps", "denoise steps (structure models: diffusion steps)"), ("cfg", "forwards per step (2 = CFG)"),
                   ("seq-len", "protein residues"), ("msa", "MSA rows (structure models)"),
                   ("recycles", "trunk passes incl. the first (structure models)"),
                   ("samples", "diffusion samples per sequence (structure models)")):
        p.add_argument(f"--{k}", type=int, default=0, help=f"{hlp} (0 = release default; video / protein models)")
    if layout:
        for k in ("pp", "tp", "dp", "ep", "etp", "sp", "cp"):
            p.add_argument(f"--{k}", type=int, default=1)
    p.add_argument("--dit-only", action="store_true",
                   help="video: evaluate the DiT denoiser only (text encoder + VAE decode not counted; default counts them)")
    p.add_argument("--placement", default=None, choices=["auto", "resident", "shard", "offload", "shard+offload"],
                   help="video: where text encoder / VAE live (default auto: first that fits of resident → shard → "
                        "offload → shard+offload)")
    p.add_argument("--host-GBps", dest="host_GBps", type=float, default=None,
                   help="video offload: host → card bandwidth per card (default 50 GB/s 「假设」)")
    p.add_argument("--tri-attn", dest="tri_attn", choices=("fused", "materialized", "chunked", "reference"),
                   default=None, help="structure models: triangle-attention kernel (default fused)")
    p.add_argument("--tri-chunk", dest="tri_chunk", type=int, default=None,
                   help="structure models, --tri-attn chunked: rows per chunk (0 → reference default)")
    p.add_argument("--step-skip", dest="step_skip", type=int, default=None,
                   help="video/image gen (0.167): TeaCache-skipped denoise steps per request (blocks → cached residual)")
    p.add_argument("--ref-images", dest="ref_images", type=int, default=None,
                   help="image gen (0.252, FLUX 3): reference images per request (0 = text-to-image)")
    p.add_argument("--ref-size", dest="ref_size", default=None,
                   help="image gen: reference size WxH px (default = the output size, fitted by the release rules)")
    p.add_argument("--step-cache", dest="step_cache", choices=("teacache", "teacache_ret"), default=None,
                   help="step cache rule: teacache (first + last step computed) | teacache_ret (first 5 computed)")
    p.add_argument("--prefix-kv", dest="prefix_kv", choices=("auto", "on", "off"), default=None,
                   help="image/video gen: reuse the text-prefix K/V across denoise steps (auto = as the model declares; "
                        "Qwen-Image-2.1 causal_condition)")
    p.add_argument("--mode-cache", dest="mode_cache", choices=("on", "off"), default=None,
                   help="FLUX 3 Base: reuse the text / reference mode-stream outputs across denoise steps (SGLang "
                        "StaticStreams; off = reference)")
    p.add_argument("--cfg-branches", dest="cfg_branches", choices=("ref", "same"), default=None,
                   help="image gen: CFG negative branch as the release runs it (ref: MOSS-Image empty negative prompt + "
                        "skipped block, two serial calls) or at the conditional shape (same)")
    p.add_argument("--vae-tiling", action="store_true",
                   help="video: diffusers enable_tiling() decode (CogVideoX / Mochi / Wan / LTX; HunyuanVideo and "
                        "MiniMax-H3 always tile)")
    p.add_argument("--dit-fsdp", action="store_true",
                   help="video: DiT weights FSDP-sharded over each stage's SP·DP cards (Wan --dit_fsdp)")
    p.add_argument("--te-cpu", action="store_true", help="video: text encoder on the host CPU (Wan --t5_cpu)")
    p.add_argument("--host-TFLOPS", dest="host_TFLOPS", type=float, default=None,
                   help="--te-cpu: effective host CPU TFLOPS for the encoder (default 2 「假设」)")
    p.add_argument("--vae-parallel", action="store_true",
                   help="video: tiled VAE decode split over the replica's cards (MiniMax-H3 parallel_tiling)")
    p.add_argument("--overlap", action="store_true",
                   help="video, with --te-cpu: host encodes the next request while the cards denoise this one")
    p.add_argument("--no-sample-split", action="store_true",
                   help="structure models under DAP: replicate the diffusion samples on every DAP card (default: split)")
    p.add_argument("--act", default=None, choices=["fp32", "bf16"],
                   help="what-if activation dtype (video / protein models; labelled what-if)")
    for flag, dest, hlp in (("--pJ-mac", "pJ_mac", "per bf16-equivalent MAC"), ("--pJ-vec", "pJ_vec", "per vector op"),
                            ("--pJ-bit-sram", "pJ_bit_sram", "per SRAM-port bit"),
                            ("--pJ-bit-dram", "pJ_bit_dram", "per DRAM bit"),
                            ("--pJ-bit-dram-hbm", "pJ_bit_dram_hbm", "per DRAM bit when the memory is HBM (else --pJ-bit-dram)"),
                            ("--pJ-bit-dram-lpddr", "pJ_bit_dram_lpddr", "per DRAM bit for non-HBM memory (else --pJ-bit-dram)"),
                            ("--pJ-bit-dram-hbm4", "pJ_bit_dram_hbm4", "per DRAM bit for HBM4 / HBM4E (else --pJ-bit-dram-hbm)"),
                            ("--pJ-bit-dram-lpddr6", "pJ_bit_dram_lpddr6", "per DRAM bit for LPDDR6 (else --pJ-bit-dram-lpddr)"),
                           ("--pJ-bit-phy-hbm", "pJ_bit_phy_hbm", "chip-side HBM PHY per DRAM bit (separate dram_phy line)"),
                           ("--pJ-bit-phy-lpddr", "pJ_bit_phy_lpddr", "chip-side LPDDR PHY per DRAM bit"),
                           ("--idle-frac-tdp", "idle_frac_tdp", "idle power as a fraction of card TDP (needs --tdp-W)"),
                           ("--tdp-W", "tdp_W", "card TDP in W for --idle-frac-tdp"),
                            ("--pJ-bit-link", "pJ_bit_link", "per in-node scale-up link bit"),
                            ("--idle-W", "idle_W", "W per card"),
                            ("--idle-W-prefill", "idle_W_prefill", "W per card of the PD prefill pool (default --idle-W)"),
                            ("--pJ-bit-slc", "pJ_bit_slc", "per SLC bit"), ("--pJ-bit-d2d", "pJ_bit_d2d", "per D2D bit"),
                            ("--pJ-bit-net", "pJ_bit_net", "per cross-node network bit"),
                            ("--pJ-bit-host", "pJ_bit_host", "per host-link (PCIe) bit: PD kv_policy=swap transfers, video offload reloads")):
        p.add_argument(flag, dest=dest, type=float, default=None,
                       help=f"energy table (user-supplied, no default): {hlp}")
    p.add_argument("--slc-mib", dest="slc_mib", type=float, default=None,
                   help="system-level cache per card, MiB (0.48; default 0 = none) 「假设」")
    p.add_argument("--slc-GBps", dest="slc_GBps", type=float, default=None, help="SLC bandwidth (default 2000 「假设」)")
    p.add_argument("--slc-policy", dest="slc_policy", default=None, choices=["pin", "lru", "pin_bw", "dip"],
                   help="SLC policy: pin (software-pinned like SRAM) | lru (all-or-nothing cyclic bound) | pin_bw | "
                        "dip (thrash-resistant insertion, Qureshi ISCA 2007: (K − ε(T − K)) / T of a cyclic sweep)")
    p.add_argument("--attn-fmt", dest="attn_fmt", default=None, choices=["", "kv"],
                   help="attention core: '' = bf16 + KV up-cast (default) | kv = native KV-format attention (0.96)")
    p.add_argument("--sram-port-per-engine", dest="sram_port_Bpc_per_engine", type=float, default=None,
                   help="SRAM port width per engine, B/cycle (scales with engines; 0.96)")
    p.add_argument("--no-sensitivity", dest="no_sensitivity", action="store_true",
                   help="skip the 0.96 sensitivity block (no-overlap / DRAM efficiency / vector lanes re-evaluation)")
    p.add_argument("--link-GBps", dest="link_GBps", type=float, default=None,
                   help="in-node scale-up tier bandwidth per rank (default 400 「假设」)")
    p.add_argument("--dispatch", dest="dispatch", default=None, choices=["", "static", "trace", "host"],
                   help="0.203 NPU dispatch model: static (per-step graph launch + sync, 10 µs) / trace (1.5 µs per op) / "
                        "host (20 µs per op) 「二手」; '' = ideal (default)")
    p.add_argument("--dispatch-us", dest="dispatch_us", type=float, default=None, help="override the dispatch mode's µs")
    p.add_argument("--link-alpha-us", dest="link_alpha_us", type=float, default=None, help="scale-up tier α (default 3)")
    for t in ("link", "d2d", "net"):   # 0.201: all-reduce latency model of the tier ("" = own α; gpu = CUDA custom AR / NCCL)
        p.add_argument(f"--{t}-ar-lat", dest=f"{t}_ar_lat", default=None, choices=["", "gpu", "rocm"],
                       help=f"{t} all-reduce latency model: '' = own α (default), gpu = CUDA custom all-reduce / NCCL floor, rocm = MI300X custom all-reduce")
    p.add_argument("--d2d", dest="d2d_enabled", action="store_true", default=None,
                   help="chiplet stacking with a die-to-die tier (0.50; default off = monolithic die)")
    p.add_argument("--package-cards", dest="package_cards", type=int, default=None,
                   help="dies per package on the D2D tier (> 1 implies --d2d; default 1)")
    p.add_argument("--d2d-std", dest="d2d_std", default=None, choices=[*D2D_STANDARDS, "custom"],
                   help=f"D2D grade (default {D2D_DEFAULT_STD}; custom = --d2d-GBps)")
    p.add_argument("--d2d-units", dest="d2d_units", type=int, default=None,
                   help=f"D2D units per die (UCIe modules / BoW slices / links; default {D2D_DEFAULT_UNITS} 「假设」)")
    p.add_argument("--d2d-GBps", dest="d2d_GBps", type=float, default=None,
                   help="custom D2D bandwidth per die (implies --d2d-std custom)")
    p.add_argument("--d2d-alpha-us", dest="d2d_alpha_us", type=float, default=None, help="D2D α (default 0.5 「假设」)")
    p.add_argument("--node-cards", dest="node_cards", type=int, default=None,
                   help="cards per node for the cross-node tier (0.50; default 0 = one node, tier unused)")
    p.add_argument("--net-GBps", dest="net_GBps", type=float, default=None,
                   help="cross-node (IB / RoCE) bandwidth per card (default 50 = one 400 Gb/s NIC 「假设」)")
    p.add_argument("--net-alpha-us", dest="net_alpha_us", type=float, default=None, help="cross-node α (default 5 「假设」)")
    p.add_argument("--fabric", action="store_true",
                   help="0.59 topology-aware collectives (ring / tree / hier α-β + per-step latency, fat-tree oversub, "
                        "rail, scale-up topology, in-network reduction, KV contention) 「假设」; off = 0.50 model")
    p.add_argument("--fabric-algo", dest="fabric_algo", default=None, choices=["auto", "auto_overlap", "ring", "tree", "hier"],
                   help="auto_overlap (0.60): per stage the algorithms minimising exposed time (compute / DRAM overlap)")
    p.add_argument("--net-tiers", dest="net_tiers", type=int, default=None, choices=[2, 3],
                   help="0.60: 3 = leaf / spine / core fat-tree with --pod-nodes / --oversub-spine 「假设」")
    p.add_argument("--pod-nodes", dest="pod_nodes", type=int, default=None,
                   help="nodes per pod (3-tier; default 0 = leaf nodes × spine down ports from --switch-radix)")
    p.add_argument("--oversub-spine", dest="oversub_spine", type=float, default=None,
                   help="spine → core oversubscription r2 (3-tier, default 1) 「假设」")
    p.add_argument("--fabric-overlap", dest="fabric_overlap", default=None, choices=["sum", "ports"],
                   help="0.60: ports = different tiers' ports run concurrently (stage link = busiest port), sum = 0.59")
    p.add_argument("--hop-spine-us", dest="hop_spine_us", type=float, default=None,
                   help="0.61: extra per-step latency of a network step leaving the leaf (default 0) 「假设」")
    p.add_argument("--hop-d2d-us", dest="hop_d2d_us", type=float, default=None,
                   help="fabric: per-hop latency, µs (D2D tier) 「假设」")
    p.add_argument("--hop-link-us", dest="hop_link_us", type=float, default=None,
                   help="fabric: per-hop latency, µs (scale-up tier) 「假设」")
    p.add_argument("--hop-net-us", dest="hop_net_us", type=float, default=None,
                   help="fabric: per-hop latency, µs (network tier) 「假设」")
    p.add_argument("--hop-net-tree-us", dest="hop_net_tree_us", type=float, default=None,
                   help="fabric: per-hop latency, µs (network tree step) 「假设」")
    p.add_argument("--hop-core-us", dest="hop_core_us", type=float, default=None,
                   help="0.61: extra per-step latency of a network step leaving the pod (3-tier, default 0) 「假设」")
    p.add_argument("--fabric-protocol", dest="fabric_protocol", default=None, choices=["off", "auto", "LL", "LL128", "Simple"],
                   help="0.61: NCCL-like protocol (bandwidth efficiency vs per-step latency); auto = fastest per collective 「假设」")
    p.add_argument("--kv-feedback", dest="kv_feedback", action="store_true", default=None,
                   help="0.60 PD: KV stream's NIC share slows the decode pool's network collectives 「假设」")
    p.add_argument("--fabric-channels", dest="fabric_channels", type=int, default=None,
                   help="0.124: channels per collective (NCCL nChannels; with --channel-gbps) 「假设」")
    p.add_argument("--channel-gbps", dest="channel_GBps", type=float, default=None,
                   help="0.124: GB/s one channel's copy engine moves 「假设」")
    p.add_argument("--kv-feedback-prefill", dest="kv_feedback_prefill", action="store_true", default=None,
                   help="0.121 PD (with --kv-feedback): the same KV share also slows the prefill pool's network "
                        "collectives (TTFT recomputed) 「假设」")
    p.add_argument("--net-topology", dest="net_topology", default=None, choices=["fat_tree", "rail"],
                   help="cross-node topology with --fabric (default fat_tree)")
    p.add_argument("--oversub", dest="oversub", type=float, default=None,
                   help="leaf uplink oversubscription r (down:up, default 1 = non-blocking) with --fabric 「假设」")
    p.add_argument("--leaf-nodes", dest="leaf_nodes", type=int, default=None,
                   help="nodes per leaf (fat_tree) / per rail switch (rail); default 0 = from --switch-radix")
    p.add_argument("--switch-radix", dest="switch_radix", type=int, default=None, help="leaf / rail switch ports (64)")
    p.add_argument("--link-topology", dest="link_topology", default=None, choices=["switch", "ring", "full_mesh", "torus2d"],
                   help="in-node scale-up topology with --fabric (default switch)")
    p.add_argument("--torus-x", dest="torus_x", type=int, default=None, help="X extent of a torus2d scale-up domain")
    p.add_argument("--innet-reduce", dest="innet_reduce", default=None, choices=["off", "net", "net+link"],
                   help="in-network reduction (SHARP / NVLS-class vendor option 「假设」) with --fabric")
    p.add_argument("--moe-skew", dest="moe_skew", type=float, default=None,
                   help="MoE: busiest EP rank's token load / mean (0.49; default 1 = uniform routing) 「假设」")
    p.add_argument("--moe-skew-spread", dest="moe_skew_spread", choices=("popular", "uniform"), default=None,
                   help="where a scalar --moe-skew's extra pairs land on the hot rank (0.132; uniform = opt-in)")
    p.add_argument("--moe-a2a", dest="moe_a2a", choices=("pair", "node", "auto"), default=None,
                   help="MoE EP all-to-all across nodes: per pair | once per node (DeepEP normal) | auto (0.134)")
    p.add_argument("--moe-a2a-sm", dest="moe_a2a_sm", type=float, default=None,
                   help="share of compute units node-mode all-to-all kernels hold during prefill overlap (0.134)")
    p.add_argument("--moe-rank-max", dest="moe_rank_max", choices=("off", "expected"), default=None,
                   help="MoE: route with the expected per-step max over EP ranks (random imbalance; 0.133 opt-in)")
    p.add_argument("--moe-expert-load", dest="moe_expert_load", default=None,
                   help="MoE: measured tokens per routed expert — JSON file with a list, or comma-separated numbers "
                        "(skew derived per EP layout, contiguous expert placement)")
    p.add_argument("--mova-expert-load", dest="mova_expert_load", default=None,
                   help="MoVA: measured tokens per value expert (v_router) — JSON file with a list, or comma-separated "
                        "numbers (touched value experts and their SRAM / SLC read share; 0.293)")
    p.add_argument("--moe-expert-load-layers", dest="moe_expert_load_layers", default=None,
                   help="MoE: measured tokens per routed expert per MoE layer — JSON file with a list of lists, one "
                        "per MoE layer in layer order (heterogeneous MoE: each with its layer's expert count; 0.293)")
    p.add_argument("--mova-expert-load-layers", dest="mova_expert_load_layers", default=None,
                   help="MoVA: measured tokens per value expert per MoVA layer — JSON file with a list of lists (0.293)")
    p.add_argument("--pd", action="store_true", help="LLM: prefill / decode disaggregation report (0.50; decode pool = "
                   "the layout flags, prefill pool = --pd-prefill-*)")
    for k in ("pp", "tp", "dp", "ep", "etp"):
        p.add_argument(f"--pd-prefill-{k}", dest=f"pd_prefill_{k}", type=int, default=1, help=f"PD prefill layout {k}")
    p.add_argument("--pd-prefill-cards", dest="pd_prefill_cards", type=int, default=0, help="PD prefill pool cards (0 = one replica)")
    p.add_argument("--pd-decode-cards", dest="pd_decode_cards", type=int, default=0, help="PD decode pool cards (0 = one replica)")
    p.add_argument("--pd-kv-GBps", dest="pd_kv_GBps", type=float, default=None,
                   help="PD KV transfer GB/s per card (default: network link) 「假设」")
    p.add_argument("--pd-layerwise", action="store_true", help="PD: stream KV layer by layer during prefill")
    p.add_argument("--pd-load", dest="pd_load", type=float, default=None,
                   help="PD queueing: offered load as a fraction of the PD fluid capacity (0.51; default 0.8 「假设」)")
    p.add_argument("--pd-rate", dest="pd_rate", type=float, default=None,
                   help="PD queueing: absolute offered load, requests/s (overrides --pd-load)")
    p.add_argument("--pd-chunk-profile", dest="pd_chunk_profile", default=None,
                   choices=("vllm", "vllm_v0", "sglang", "sglang_mixed", "legacy_512", "fixed"),
                   help="0.231: colocated chunked-prefill engine profile (default vllm: budget − running decodes, budget "
                        "by card memory 2048/8192/16384 「来源」; vllm_v0 = 2048; sglang = SGLang non-mixed: prefill-first, chunked_prefill_size by memory, decodes paused (0.232); sglang_mixed = --enable-mixed-chunk; legacy_512 = ≤ 0.230 「假设」; fixed = --pd-chunk)")
    p.add_argument("--pd-chunk-budget", dest="pd_chunk_budget", type=int, default=None,
                   help="0.231: vLLM token budget per iteration (max_num_batched_tokens) / SGLang chunked_prefill_size override")
    p.add_argument("--pd-chunk", dest="pd_chunk", type=int, default=None,
                   help="colocated chunked-prefill prompt tokens per iteration (implies --pd-chunk-profile fixed; 0.231)")
    p.add_argument("--pd-prompt-cv", dest="pd_prompt_cv", type=float, default=None,
                   help="PD: prompt-length coefficient of variation (lognormal, 8 bins; 0.52 「假设」)")
    p.add_argument("--pd-out-cv", dest="pd_out_cv", type=float, default=None,
                   help="PD: output-length coefficient of variation (lognormal, 8 bins)")
    p.add_argument("--pd-mix", dest="pd_mix", default=None,
                   help="PD: discrete length mix 'weight:prompt:out,…' (e.g. 0.7:1024:256,0.3:11264:1109)")
    p.add_argument("--pd-prefix-hit", dest="pd_prefix_hit", type=float, default=None,
                   help="PD: prefix-cache hit fraction of each prompt (0–0.99; skips that prefill, shrinks KV hand-off)")
    p.add_argument("--pd-prefix-not-on-decode", dest="pd_prefix_not_on_decode", action="store_true",
                   help="PD: the decode pool does not hold the cached prefix (transfer the full KV)")
    p.add_argument("--pd-search-layouts", dest="pd_search_layouts", action="store_true",
                   help="PD: also search the pools' layouts (not only the card split)")
    p.add_argument("--pd-prefill-chip", dest="pd_prefill_chip", default=None,
                   help="PD (0.53): chip preset of the prefill pool, 100T | 1P | H100-like (default: same as decode)")
    p.add_argument("--pd-prefill-mem", dest="pd_prefill_mem", default=None,
                   help="PD (0.53): memory id of the prefill pool (default: same as decode)")
    p.add_argument("--pd-prefix-len", dest="pd_prefix_len", type=int, default=None,
                   help="PD (0.53): shared-prefix length, tokens → prefix-cache capacity + LRU model (0 = off)")
    p.add_argument("--pd-prefix-tree", dest="pd_prefix_tree", default=None,
                   help="PD (0.58): radix prefix tree 'tokens:branching:zipf,…' root → leaf "
                        "(e.g. 1024:8:1,4096:100:1,1024:50:0) → partial prefix matching 「假设」; replaces --pd-prefix-len")
    p.add_argument("--pd-prefix-count", dest="pd_prefix_count", type=int, default=None,
                   help="PD (0.53): distinct prefixes in the working set (default 1000)")
    p.add_argument("--pd-prefix-zipf", dest="pd_prefix_zipf", type=float, default=None,
                   help="PD (0.53): Zipf popularity exponent of the prefixes (default 1.0; 0 = uniform)")
    p.add_argument("--pd-prefix-cache-GB", dest="pd_prefix_cache_GB", type=float, default=None,
                   help="PD (0.53): prefix-cache capacity per replica, GB (default: DRAM left after weights + active KV)")
    p.add_argument("--pd-prefix-host-GB", dest="pd_prefix_host_GB", type=float, default=None,
                   help="PD (0.168): host-memory L2 prefix cache per replica, GB (SGLang HiCache; 0 = off)")
    p.add_argument("--pd-prefix-host-policy", dest="pd_prefix_host_policy", choices=("write_through", "write_back"),
                   default=None, help="L2 policy: write_through (inclusive) | write_back (exclusive)")
    p.add_argument("--pd-prefix-affinity", dest="pd_prefix_affinity", action="store_true",
                   help="PD (0.53): prefix-aware routing (replicas partition the prefixes)")
    p.add_argument("--pd-search-decode-batch", dest="pd_search_decode_batch", action="store_true",
                   help="PD (0.53, with --pd-search-layouts): also search each decode layout's batch (B/2…4B, TPOT SLO)")
    p.add_argument("--pd-sim", dest="pd_sim", action="store_true",
                   help="PD (0.54): also run the request-level DES and print simulated tails vs the closed form (slower)")
    p.add_argument("--pd-kv-policy", dest="pd_kv_policy", choices=("off", "wait", "recompute", "swap"), default=None,
                   help="PD (0.55/0.56): decode KV capacity — wait (reserve prompt+output, admission waits) | recompute "
                        "(optimistic admission, preempt youngest + re-prefill) | swap (preempt youngest, KV out/in "
                        "over the host link); default off")
    p.add_argument("--pd-turns", dest="pd_turns", type=int, default=None,
                   help="0.122 with --pd-prefix-tree: turns per conversation (prompt_t = prompt_{t-1} + output + user) 「假设」")
    p.add_argument("--pd-turn-user", dest="pd_turn_user", type=int, default=None,
                   help="0.122: new user-message tokens per turn 「假设」")
    p.add_argument("--pd-writeback", dest="pd_writeback", action="store_true", default=None,
                   help="0.122: insert each finished sequence (prompt + output) into the prefix tree")
    p.add_argument("--pd-sessions", dest="pd_sessions", type=int, default=None,
                   help="0.122: conversations open at once (sequential turns); 0 = independent turns (IRM) 「假设」")
    p.add_argument("--pd-turn-prompt", dest="pd_turn_prompt", action="store_true", default=None,
                   help="0.123: serving.prompt := the turns' mean prompt (tree + (T-1)/2·(output + user)), ctx := prompt + out/2")
    p.add_argument("--pd-ttft-resid", dest="pd_ttft_resid", choices=("full", "busy"), default=None,
                   help="PD (0.111, opt-in): colocated prefill-first TTFT decode residual — full (default) | busy "
                        "(only when an iteration is in flight: p = (1 − ρ)(1 − π₀), U(0, step) convolved)")
    p.add_argument("--pd-kv-admit", dest="pd_kv_admit", choices=("before_prefill", "after_prefill"), default=None,
                   help="PD (0.56): KV admission order — before_prefill (vLLM: slot + KV reserved before prefill / KV "
                        "pull, the wait is in TTFT and SLO goodput; default) | after_prefill (0.55: wait reported apart)")
    p.add_argument("--pd-swap-GBps", dest="pd_swap_GBps", type=float, default=None,
                   help="PD (0.56, --pd-kv-policy swap): host-link GB/s per card (default workload host_GBps 「假设」)")
    p.add_argument("--pd-kv-capacity-GB", dest="pd_kv_capacity_GB", type=float, default=None,
                   help="PD (0.55): KV capacity per decode replica, GB (default: DRAM left after weights)")
    for flag, dest, hlp in _BUDGET_FLAGS:
        p.add_argument(flag, dest=dest, type=float, default=None, help=f"budget (0.49, user-supplied): {hlp}")
    p.add_argument("--json", action="store_true", help="print raw JSON")


def _parse_mix(text: str) -> list:
    rows = []
    for part in text.split(","):
        bits = part.strip().split(":")
        if len(bits) != 3:
            raise SystemExit(f"--pd-mix: expected weight:prompt:out, got {part!r}")
        try:
            rows.append([float(bits[0]), int(bits[1]), int(bits[2])])
        except ValueError:
            raise SystemExit(f"--pd-mix: bad number in {part!r}") from None
    return rows


def _parse_tree(text: str) -> list:
    rows = []
    for part in text.split(","):
        bits = part.strip().split(":")
        if len(bits) != 3:
            raise SystemExit(f"--pd-prefix-tree: expected tokens:branching:zipf, got {part!r}")
        try:
            rows.append([int(bits[0]), int(bits[1]), float(bits[2])])
        except ValueError:
            raise SystemExit(f"--pd-prefix-tree: bad number in {part!r}") from None
    return rows


def _body(a: argparse.Namespace, layout: bool = True) -> dict:
    sv = {"phase": a.phase, "batch": a.batch, "spec_k": a.spec_k}
    for k, attr in (("ctx", "ctx"), ("prompt", "prompt"), ("spec_accept", "spec_accept"), ("tpot_slo_ms", "tpot_slo"),
                    ("ttft_slo_ms", "ttft_slo"), ("out_len", "out_len"), ("prefix_cached", "prefix_cached"),
                    ("labels", "labels"), ("questions", "questions"), ("draft_model", "draft_model"), ("spec_rollback", "spec_rollback"),
                    ("mamba_track_interval", "mamba_track_interval"), ("spec_topk", "spec_topk"),
                    ("spec_draft_tokens", "spec_draft_tokens"),
                    ("spec_tree_accept_model", "spec_tree_accept_model"), ("spec_sampling", "spec_sampling"),
                    ("spec_accept_src", "spec_accept_src")):
        if getattr(a, attr, None) is not None:
            sv[k] = getattr(a, attr)
    if getattr(a, "think", None) is not None:
        sv["think"], sv["think_tokens"] = True, a.think
    if getattr(a, "images", None) is not None:
        sv["images"] = a.images
    if getattr(a, "image_size", None):
        try:
            w, h = (int(x) for x in a.image_size.lower().split("x"))
        except ValueError:
            raise SystemExit(f"--image-size: expected WxH, got {a.image_size!r}") from None
        sv["image_w"], sv["image_h"] = w, h
    for k in ("videos", "video_frames", "video_cap", "audio_s"):
        if getattr(a, k, None) is not None:
            sv[k] = getattr(a, k)
    if getattr(a, "video_size", None):
        try:
            w, h = (int(x) for x in a.video_size.lower().split("x"))
        except ValueError:
            raise SystemExit(f"--video-size: expected WxH, got {a.video_size!r}") from None
        sv["video_w"], sv["video_h"] = w, h
    if getattr(a, "moe_skew", None) is not None:
        sv["moe_skew"] = a.moe_skew
    if getattr(a, "moe_a2a_sm", None) is not None:
        sv["moe_a2a_sm"] = a.moe_a2a_sm
    if getattr(a, "moe_a2a", None):
        sv["moe_a2a"] = a.moe_a2a
    if getattr(a, "moe_rank_max", None):
        sv["moe_rank_max"] = a.moe_rank_max
    if getattr(a, "moe_skew_spread", None):
        sv["moe_skew_spread"] = a.moe_skew_spread
    if getattr(a, "moe_expert_load", None):
        sv["moe_expert_load"] = _load_list(a.moe_expert_load)
    if getattr(a, "mova_expert_load", None):
        sv["mova_expert_load"] = _load_list(a.mova_expert_load)
    for k in ("moe_expert_load_layers", "mova_expert_load_layers"):
        if getattr(a, k, None):
            sv[k] = _load_lists(getattr(a, k))
    if getattr(a, "microbatches", None) is not None:
        sv["microbatches"] = a.microbatches
    sc = {"model": a.model, "mapping": a.mapping, "serving": sv}
    if getattr(a, "pp_split", None):
        sc["pp_split"] = a.pp_split
    for k in ("exec_overlap", "layer_overhead_us", "indexer", "attn_mode", "hyena_prefill", "host_step_us", "host_seq_us", "host_overlap",
              "host_steps"):
        if getattr(a, k, None) is not None:
            sc[k] = getattr(a, k)
    wl = {k: getattr(a, k) for k in ("frames", "height", "width", "steps", "cfg", "seq_len", "msa", "recycles",
                                     "samples") if getattr(a, k)}
    if getattr(a, "dit_only", False):
        wl["pipeline"] = False
    if getattr(a, "placement", None):
        wl["placement"] = a.placement
    if getattr(a, "host_GBps", None):
        wl["host_GBps"] = a.host_GBps
    if getattr(a, "vae_tiling", False):
        wl["vae_tiling"] = True
    if getattr(a, "tri_attn", None):
        wl["tri_attn"] = a.tri_attn
    if getattr(a, "tri_chunk", None) is not None:
        wl["tri_chunk"] = a.tri_chunk
    if getattr(a, "prefix_kv", None):
        wl["prefix_kv"] = a.prefix_kv
    if getattr(a, "mode_cache", None):
        wl["mode_cache"] = a.mode_cache
    if getattr(a, "cfg_branches", None):
        wl["cfg_branches"] = a.cfg_branches
    if getattr(a, "step_skip", None) is not None:
        wl["step_skip"] = a.step_skip
    if getattr(a, "step_cache", None):
        wl["step_cache"] = a.step_cache
    if getattr(a, "ref_images", None) is not None:
        wl["ref_images"] = a.ref_images
    if getattr(a, "loops", None) is not None:
        wl["loops"] = a.loops
    if getattr(a, "loop_kv", None):
        wl["loop_kv"] = a.loop_kv
    if getattr(a, "ref_size", None):
        rw, rh = (int(x) for x in a.ref_size.lower().split("x"))
        wl["ref_width"], wl["ref_height"] = rw, rh
    if getattr(a, "dit_fsdp", False):
        wl["dit_fsdp"] = True
    if getattr(a, "te_cpu", False):
        wl["te_cpu"] = True
    if getattr(a, "host_TFLOPS", None):
        wl["host_TFLOPS"] = a.host_TFLOPS
    for k in ("vae_parallel", "overlap"):
        if getattr(a, k, False):
            wl[k] = True
    if getattr(a, "no_sample_split", False):
        wl["sample_split"] = False
    for k in ("clip_slo_s", "seq_slo_ms", "fold_slo_s"):
        if getattr(a, k, None) is not None:
            wl[k] = getattr(a, k)
    if wl:
        sc["workload"] = wl
    if getattr(a, "act", None):
        sc["formats_override"] = [["act", a.act]]
    if a.mem:
        sc["mem_id"] = a.mem
    if a.mem_eff is not None:
        sc["mem_eff"] = a.mem_eff
    if a.mem_cap_gb is not None:
        sc["mem_cap_GB"] = a.mem_cap_gb
    if a.kv_mem_frac is not None:
        sc["kv_mem_frac"] = a.kv_mem_frac
    if a.kv_mem_eff is not None:
        sc["kv_mem_eff"] = a.kv_mem_eff
    if layout:
        sc["layout"] = {k: getattr(a, k) for k in ("pp", "tp", "dp", "ep", "etp", "sp")}
        if getattr(a, "cp", 1) > 1:     # 0.88 context parallel (omitted at 1: hash unchanged)
            sc["layout"]["cp"] = a.cp
    chip = {k: getattr(a, k) for k in ("slc_mib", "slc_GBps", "slc_policy", "attn_fmt", "sram_port_Bpc_per_engine", "kernel_us", "dispatch", "dispatch_us",
                                       "hbm_base", "hbm_pkg")
            if getattr(a, k, None) is not None}
    if chip:
        sc["chip"] = chip
    for tier, pre in (("link", "link"), ("d2d", "d2d"), ("net", "net")):
        lk = {k: getattr(a, f"{pre}_{k}") for k in ("GBps", "alpha_us", "ar_lat") if getattr(a, f"{pre}_{k}", None) is not None}
        if lk:
            sc[tier] = lk
    for k in ("package_cards", "d2d_enabled", "d2d_std", "d2d_units", "node_cards"):
        if getattr(a, k, None) is not None:
            sc[k] = getattr(a, k)
    fab = {k: getattr(a, dest) for k, dest in (("algo", "fabric_algo"), ("net_topology", "net_topology"),
                                                ("oversub", "oversub"), ("leaf_nodes", "leaf_nodes"),
                                                ("switch_radix", "switch_radix"), ("torus_x", "torus_x"),
                                                ("innet_reduce", "innet_reduce"), ("net_tiers", "net_tiers"),
                                                ("pod_nodes", "pod_nodes"), ("oversub_spine", "oversub_spine"),
                                                ("overlap", "fabric_overlap"), ("kv_feedback", "kv_feedback"),
                                                ("kv_feedback_prefill", "kv_feedback_prefill"),
                                                ("channels", "fabric_channels"), ("channel_GBps", "channel_GBps"),
                                                ("hop_spine_us", "hop_spine_us"), ("hop_core_us", "hop_core_us"),
                                                ("hop_d2d_us", "hop_d2d_us"), ("hop_link_us", "hop_link_us"),
                                                ("hop_net_us", "hop_net_us"), ("hop_net_tree_us", "hop_net_tree_us"),
                                                ("protocol", "fabric_protocol"))
           if getattr(a, dest, None) is not None}
    if getattr(a, "fabric", False) or fab:
        sc["fabric"] = {"enabled": True, **fab}
    if getattr(a, "link_topology", None):
        sc.setdefault("link", {})["topology"] = a.link_topology
    if sc.get("package_cards", 1) > 1 and "d2d_enabled" not in sc:
        sc["d2d_enabled"] = True
    if getattr(a, "pd", False):
        sc["pd"] = {"enabled": True, "prefill_layout": {k: getattr(a, f"pd_prefill_{k}") for k in ("pp", "tp", "dp", "ep", "etp")},
                    "prefill_cards": a.pd_prefill_cards, "decode_cards": a.pd_decode_cards,
                    "kv_GBps": a.pd_kv_GBps, "kv_layerwise": a.pd_layerwise}
        for k, dest in (("load", "pd_load"), ("rate_rps", "pd_rate"), ("chunk_tokens", "pd_chunk"), ("chunk_profile", "pd_chunk_profile"),
                        ("chunk_budget", "pd_chunk_budget"),
                        ("prompt_cv", "pd_prompt_cv"), ("out_cv", "pd_out_cv"), ("prefix_hit", "pd_prefix_hit"),
                        ("prefill_chip", "pd_prefill_chip"), ("prefill_mem_id", "pd_prefill_mem"),
                        ("prefix_len", "pd_prefix_len"), ("prefix_count", "pd_prefix_count"),
                        ("prefix_zipf", "pd_prefix_zipf"), ("prefix_cache_GB", "pd_prefix_cache_GB"),
                        ("prefix_host_GB", "pd_prefix_host_GB"), ("prefix_host_policy", "pd_prefix_host_policy"),
                        ("kv_policy", "pd_kv_policy"), ("kv_capacity_GB", "pd_kv_capacity_GB"),
                        ("kv_admit", "pd_kv_admit"), ("swap_GBps", "pd_swap_GBps"),
                        ("ttft_resid", "pd_ttft_resid"), ("prefix_turns", "pd_turns"),
                        ("prefix_turn_user", "pd_turn_user"), ("prefix_writeback", "pd_writeback"),
                        ("prefix_sessions", "pd_sessions"), ("prefix_turn_prompt", "pd_turn_prompt")):
            if getattr(a, dest, None) is not None:
                sc["pd"][k] = getattr(a, dest)
        if getattr(a, "pd_chunk", None) is not None and getattr(a, "pd_chunk_profile", None) is None:
            sc["pd"]["chunk_profile"] = "fixed"          # 0.231: an explicit chunk size = the fixed profile
        if getattr(a, "pd_mix", None):
            sc["pd"]["length_mix"] = _parse_mix(a.pd_mix)
        if getattr(a, "pd_prefix_tree", None):
            sc["pd"]["prefix_tree"] = _parse_tree(a.pd_prefix_tree)
        if getattr(a, "pd_prefix_not_on_decode", False):
            sc["pd"]["prefix_on_decode"] = False
        if getattr(a, "pd_search_layouts", False):
            sc["pd"]["search_layouts"] = True
        if getattr(a, "pd_prefix_affinity", False):
            sc["pd"]["prefix_affinity"] = True
        if getattr(a, "pd_search_decode_batch", False):
            sc["pd"]["search_decode_batch"] = True
        if getattr(a, "pd_sim", False):
            sc["pd"]["simulate"] = True
    body = {"chip_preset": a.chip, "scenario": sc}
    if getattr(a, "scenario_file", None):
        with open(a.scenario_file, encoding="utf-8") as f:
            x = json.load(f)
        if not isinstance(x, dict):
            raise SystemExit("--scenario: expected a JSON object")
        body = {"chip_preset": x.get("chip_preset", a.chip), "scenario": x["scenario"]} if "scenario" in x \
            else {"chip_preset": a.chip, "scenario": x}
    en = {k: getattr(a, k) for k in ("pJ_mac", "pJ_vec", "pJ_bit_sram", "pJ_bit_dram", "pJ_bit_link", "idle_W",
                                     "pJ_bit_slc", "pJ_bit_d2d", "pJ_bit_net", "idle_W_prefill",
                                     "pJ_bit_host", "pJ_bit_dram_hbm", "pJ_bit_dram_lpddr",
                                     "pJ_bit_dram_hbm4", "pJ_bit_dram_lpddr6", "pJ_bit_phy_hbm", "pJ_bit_phy_lpddr", "idle_frac_tdp", "tdp_W")
          if getattr(a, k, None) is not None}
    if en:
        body["energy"] = en
    bud = {d[2:]: (int(getattr(a, d)) if d == "b_cards" else getattr(a, d))
           for _, d, _ in _BUDGET_FLAGS if getattr(a, d, None) is not None}
    if bud:
        body["budget"] = bud
    return body


def _table(rows: list[list], head: list[str]) -> None:
    cells = [head] + [[("" if c is None else f"{c:.3g}" if isinstance(c, float) else str(c)) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cells) for i in range(len(head))]
    for i, r in enumerate(cells):
        print("  ".join(c.ljust(w[j]) for j, c in enumerate(r)))
        if i == 0:
            print("  ".join("-" * x for x in w))


def _d2d_GBps(sc: dict) -> float:
    if sc["d2d_std"] == "custom":
        return sc["d2d"]["GBps"]
    return D2D_STANDARDS[sc["d2d_std"]]["per_unit_GBps"] * sc["d2d_units"]


def cmd_d2d(a) -> dict:
    from .core.d2d_catalog import D2D_PHY_GEOM
    geo = lambda k: ({"phy_edge_mm": D2D_PHY_GEOM[k][0], "phy_depth_mm": D2D_PHY_GEOM[k][1], "phy_src": D2D_PHY_GEOM[k][2]}
                     if k in D2D_PHY_GEOM else {})       # 0.308: PHY footprint per unit
    out = {"standards": [{"id": k, **v, **geo(k)} for k, v in D2D_STANDARDS.items()], "default_std": D2D_DEFAULT_STD,
           "default_units": D2D_DEFAULT_UNITS, "default_enabled": False}
    if a.json:
        return out
    print("D2D tier: off by default (monolithic die). --d2d turns it on; default grade "
          f"{D2D_DEFAULT_STD} x{D2D_DEFAULT_UNITS} units/die 「假设」")
    for k, v in D2D_STANDARDS.items():
        print(f"  {k:<11} {v['per_unit_GBps']:>6.0f} GB/s per {v['unit']:<14} {v['pJ_bit']:.2g} pJ/bit  "
              f"{'open' if v['open'] else 'vendor'}  {v['label']}"
              + (f"  PHY {D2D_PHY_GEOM[k][0]:.3g} × {D2D_PHY_GEOM[k][1]:.3g} mm ({v['per_unit_GBps'] / D2D_PHY_GEOM[k][0]:.0f} GB/s/mm)"
                 if k in D2D_PHY_GEOM else ""))
    return {}


def cmd_insight_parallel(a) -> dict:
    """TP/PP/EP scaling and scale-up bandwidth (same numbers as /api/insight_parallel)."""
    body = _body(a)
    if getattr(a, "n_chips", None) is not None:
        body["n_chips"] = a.n_chips
    if getattr(a, "max_chips", None) is not None:
        body["max_chips"] = a.max_chips
    if getattr(a, "chip_counts", None):
        try:
            body["chip_counts"] = [int(x) for x in a.chip_counts.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--chip-counts: expected comma-separated integers") from None
    if getattr(a, "bw_scales", None):
        try:
            body["bw_scales"] = [float(x) for x in a.bw_scales.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--bw-scales: expected comma-separated numbers") from None
    if getattr(a, "topology", None):
        parts = [x.strip() for x in a.topology.split(",") if x.strip()]
        try:
            tp, pp, ep = (int(x) for x in parts)
        except ValueError:
            tp = pp = ep = None
        if len(parts) != 3 or tp is None:
            raise SystemExit("--topology: expected tp,pp,ep")
        body["topology"] = {"tp": tp, "pp": pp, "ep": ep}
    out = api.api_insight_parallel(body)
    if a.json:
        return out
    s = out["summary"]
    print(f"{out['model_id']}  {out['n_chips']} 芯片  moe {out['moe']}  link {out['link_GBps']:.4g} GB/s")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"最小可放下芯片数 {s['min_chips_no_oom']}  通信界 {s['is_comm_bound']}")
    bt = out["best_throughput"]
    if bt:
        print(f"最优吞吐 PP{bt['pp']} TP{bt['tp']} EP{bt['ep']}  "
              f"TPOT {bt['tpot_ms']:.4g} ms  TTFT {bt['ttft_ms']:.4g} ms  "
              f"{bt['throughput_tok_s']:.4g} tok/s  {bt['tok_s_per_chip']:.4g} tok/s/chip  "
              f"bound {bt['bottleneck']}")
    for row in out["chip_sweep"]:
        eff = row["scaling_efficiency"]
        tok = row["tok_s_per_chip"]
        print(f"  芯片 {row['n_chips']:<3} 可行 {row['n_feasible']}  oom_only {row['oom_only']}  "
              f"tok/s/chip {None if tok is None else round(tok, 4)}  "
              f"效率 {None if eff is None else round(eff, 4)}  bound {row['bottleneck']}")
    for row in out["bw_sweep"]:
        print(f"  带宽 x{row['scale']:<5} {row['link_GBps']:.4g} GB/s  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"加速 {None if row['speedup_vs_1x'] is None else round(row['speedup_vs_1x'], 4)}  "
              f"comm_bound {row['comm_bound']}")
    return {}


def cmd_insight_sla(a) -> dict:
    """Serving SLA goodput frontier and batch size (same numbers as /api/insight_sla)."""
    body = _body(a)
    if getattr(a, "max_tpot_ms", None) is not None:
        body["max_tpot_ms"] = a.max_tpot_ms
    if getattr(a, "max_ttft_ms", None) is not None:
        body["max_ttft_ms"] = a.max_ttft_ms
    if getattr(a, "max_batch", None) is not None:
        body["max_batch"] = a.max_batch
    if getattr(a, "batches", None):
        try:
            body["batches"] = [int(x) for x in a.batches.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--batches: expected comma-separated integers") from None
    if getattr(a, "tpot_targets_ms", None):
        try:
            body["tpot_targets_ms"] = [float(x) for x in a.tpot_targets_ms.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--tpot-targets: expected comma-separated numbers") from None
    if getattr(a, "prompt_regimes", None):
        try:
            body["prompt_regimes"] = [int(x) for x in a.prompt_regimes.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--prompt-regimes: expected comma-separated integers") from None
    out = api.api_insight_sla(body)
    if a.json:
        return out
    s = out["summary"]
    tt = "none" if out["max_ttft_ms"] is None else f"{out['max_ttft_ms']:g} ms"
    gp = s["goodput_tok_s"]
    print(f"{out['model_id']}  {out['n_chips']} chips  batch {out['batch']}  ctx {out['ctx']}  "
          f"prompt {out['prompt']}  TPOT {out['max_tpot_ms']:g} ms  TTFT {tt}  max_batch {out['max_batch']}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"max_batch_no_oom {s['max_batch_no_oom']}  max_batch_under_sla {s['max_batch_under_sla']}  "
          f"goodput {None if gp is None else round(gp, 4)} tok/s  "
          f"limit {s['limiting_factor']}  sla_failed {s['sla_failed']}")
    for row in out["batch_sweep"]:
        print(f"  batch {row['batch']:<4} feasible {row['feasible']}  oom {row['oom']}  "
              f"sla {row['meets_sla']}  TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"TTFT {None if row['ttft_ms'] is None else round(row['ttft_ms'], 4)} ms  "
              f"{None if row['throughput_tok_s'] is None else round(row['throughput_tok_s'], 4)} tok/s  "
              f"bound {row['bottleneck']}")
    for row in out["sla_sweep"]:
        print(f"  TPOT<={row['tpot_target_ms']:g} ms  feasible {row['feasible']}  "
              f"batch {row['opt_batch']}  goodput {None if row['goodput_tok_s'] is None else round(row['goodput_tok_s'], 4)}  "
              f"limit {row['limiting_factor']}")
    for row in out["regime_sweep"]:
        print(f"  prompt {row['prompt']:<6} no_oom {row['max_batch_no_oom']}  "
              f"sla {row['max_batch_under_sla']}  "
              f"goodput {None if row['goodput_tok_s'] is None else round(row['goodput_tok_s'], 4)}  "
              f"limit {row['limiting_factor']}")
    return {}


def cmd_insight_quant(a) -> dict:
    """Quantization and precision tradeoff (same numbers as /api/insight_quant)."""
    body = _body(a)
    if getattr(a, "presets", None):
        body["presets"] = [x.strip() for x in a.presets.split(",") if x.strip()]
    if getattr(a, "compute_ratios", None):
        try:
            body["compute_ratios"] = [float(x) for x in a.compute_ratios.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--compute-ratios: expected comma-separated numbers") from None
    if getattr(a, "compute_preset", None):
        body["compute_preset"] = a.compute_preset
    if getattr(a, "kv_dtypes", None):
        body["kv_dtypes"] = [x.strip() for x in a.kv_dtypes.split(",") if x.strip()]
    if getattr(a, "ctx_points", None):
        try:
            body["ctx_points"] = [int(x) for x in a.ctx_points.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--ctx-points: expected comma-separated integers") from None
    if getattr(a, "speedup_pct", None) is not None:
        body["speedup_pct"] = a.speedup_pct
    out = api.api_insight_quant(body)
    if a.json:
        return out
    b, s = out["baseline"], out["summary"]
    print(f"{out['model_id']}  {out['n_chips']} chips  batch {out['batch']}  ctx {out['ctx']}  "
          f"prompt {out['prompt']}  W {b['weight_dtype']}  A {b['act_dtype']}  KV {b['kv_dtype']}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"baseline TPOT {None if b['tpot_ms'] is None else round(b['tpot_ms'], 4)} ms  "
          f"TTFT {None if b['ttft_ms'] is None else round(b['ttft_ms'], 4)} ms  "
          f"{None if b['decode_tok_s'] is None else round(b['decode_tok_s'], 4)} tok/s  "
          f"HBM {None if b['hbm_used_GB'] is None else round(b['hbm_used_GB'], 4)} GB  "
          f"bound {b['bottleneck']}")
    for row in out["precision_sweep"]:
        print(f"  {row['name']:<12} feasible {row['feasible']}  oom {row['oom']}  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"{None if row['decode_tok_s'] is None else round(row['decode_tok_s'], 4)} tok/s  "
              f"HBM {None if row['hbm_used_GB'] is None else round(row['hbm_used_GB'], 4)} GB  "
              f"加速 {None if row['speedup_vs_baseline'] is None else round(row['speedup_vs_baseline'], 4)}  "
              f"bound {row['bottleneck']}")
    for row in out["compute_ratio_sweep"]:
        print(f"  TOPS x{row['ratio']:<4} TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"TTFT {None if row['ttft_ms'] is None else round(row['ttft_ms'], 4)} ms  "
              f"decode x{None if row['decode_speedup_vs_1x'] is None else round(row['decode_speedup_vs_1x'], 4)}  "
              f"bound {row['bottleneck']}")
    for row in out["kv_precision_sweep"]:
        print(f"  ctx {row['ctx']:<7} KV {row['kv_dtype']:<6} feasible {row['feasible']}  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"HBM {None if row['hbm_used_GB'] is None else round(row['hbm_used_GB'], 4)} GB  "
              f"unlock {row['capacity_unlock']}")
    return {}


def cmd_insight_spec(a) -> dict:
    """Speculative decoding and MTP acceleration (same numbers as /api/insight_spec)."""
    body = _body(a)
    if getattr(a, "draft_lengths", None):
        try:
            body["draft_lengths"] = [int(x) for x in a.draft_lengths.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--draft-lengths: expected comma-separated integers") from None
    if getattr(a, "acceptance_rates", None):
        try:
            body["acceptance_rates"] = [float(x) for x in a.acceptance_rates.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--acceptance-rates: expected comma-separated numbers") from None
    if getattr(a, "accept_model", None):
        body["accept_model"] = a.accept_model
    if getattr(a, "batch_sizes", None):
        try:
            body["batch_sizes"] = [int(x) for x in a.batch_sizes.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--batch-sizes: expected comma-separated integers") from None
    if getattr(a, "reference_accept", None) is not None:
        body["reference_accept"] = a.reference_accept
    out = api.api_insight_spec(body)
    if a.json:
        return out
    b, s = out["baseline"], out["summary"]
    print(f"{out['model_id']}  {out['n_chips']} chips  batch {out['batch']}  ctx {out['ctx']}  "
          f"MTP {out['mtp_layers']}  accept_model {out['accept_model']}  "
          f"ref_accept {out['reference_accept']:g}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"baseline TPOT {None if b['tpot_ms'] is None else round(b['tpot_ms'], 4)} ms  "
          f"{None if b['decode_tok_s'] is None else round(b['decode_tok_s'], 4)} tok/s  "
          f"bound {b['bottleneck']}  AI {None if b['arithmetic_intensity'] is None else round(b['arithmetic_intensity'], 4)}")
    for row in out["sweep"]:
        print(f"  k {row['draft_length']:<3} a {row['acceptance_rate']:<5} feasible {row['feasible']}  "
              f"tau {None if row['expected_tokens_per_step'] is None else round(row['expected_tokens_per_step'], 4)}  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"{None if row['decode_tok_s'] is None else round(row['decode_tok_s'], 4)} tok/s  "
              f"加速 {None if row['speedup'] is None else round(row['speedup'], 4)}  "
              f"bound {row['verify_bound']}")
    xo = out["batch_crossover"]
    print(f"crossover_batch {xo['crossover_batch']}  remains_faster {xo['remains_faster']}  "
          f"curve_k {xo['draft_length']}")
    for row in xo["curve"]:
        print(f"  batch {row['batch']:<4} feasible {row['feasible']}  "
              f"加速 {None if row['speedup'] is None else round(row['speedup'], 4)}  "
              f"beats {row['beats_baseline']}  bound {row['spec_bound']}")
    for row in out["breakeven"]:
        print(f"  k {row['draft_length']:<3} alpha_breakeven "
              f"{None if row['alpha_breakeven'] is None else round(row['alpha_breakeven'], 4)}")
    return {}


def cmd_insight_pd(a) -> dict:
    """Prefill-decode disaggregation ratio sizing (same numbers as /api/insight_pd)."""
    body = _body(a)
    if getattr(a, "total_chips", None) is not None:
        body["total_chips"] = a.total_chips
    if getattr(a, "total_instances", None) is not None:
        body["total_instances"] = a.total_instances
    if getattr(a, "pd_ratios", None):
        try:
            body["pd_ratios"] = [[int(p) for p in part.split(":")] for part in a.pd_ratios.split(",") if part.strip()]
        except ValueError:
            raise SystemExit("--pd-ratios: expected comma-separated prefill:decode pairs") from None
    if getattr(a, "prefill_shares", None):
        try:
            body["prefill_shares"] = [float(x) for x in a.prefill_shares.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--prefill-shares: expected comma-separated numbers") from None
    if getattr(a, "kv_bw_gbps_list", None):
        try:
            body["kv_bw_gbps_list"] = [float(x) for x in a.kv_bw_gbps_list.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--kv-bw-gbps-list: expected comma-separated numbers") from None
    if getattr(a, "prompt_lens", None):
        try:
            body["prompt_lens"] = [int(x) for x in a.prompt_lens.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--prompt-lens: expected comma-separated integers") from None
    out = api.api_insight_pd(body)
    if a.json:
        return out
    b, s = out["baseline"], out["summary"]
    print(f"{out['model_id']}  {out['n_chips']} chips  batch {out['batch']}  "
          f"prompt {out['prompt']}  out {out['output_len']}  kv {out['kv_bw_gbps']:g} GB/s")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"colocated TTFT {None if b['ttft_ms'] is None else round(b['ttft_ms'], 4)} ms  "
          f"TPOT {None if b['tpot_ms'] is None else round(b['tpot_ms'], 4)} ms  "
          f"eff TPOT {None if b['tpot_eff_ms'] is None else round(b['tpot_eff_ms'], 4)} ms  "
          f"{None if b['throughput_tok_s'] is None else round(b['throughput_tok_s'], 4)} tok/s  "
          f"decode share {None if b['decode_share'] is None else round(b['decode_share'], 4)}")
    for row in out["ratio_sweep"]:
        print(f"  P {row['n_prefill_instances']:<3} D {row['n_decode_instances']:<3} feasible {row['feasible']}  "
              f"{None if row['throughput_tok_s'] is None else round(row['throughput_tok_s'], 4)} tok/s  "
              f"TTFT {None if row['ttft_ms'] is None else round(row['ttft_ms'], 4)} ms  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"加速 {None if row['speedup_vs_colocated'] is None else round(row['speedup_vs_colocated'], 4)}  "
              f"bottleneck {row['bottleneck']}")
    print(f"kv_bw_floor_gbps {out['kv_bw_floor_gbps']}")
    for row in out["kv_sweep"]:
        print(f"  kv {row['kv_bw_gbps']:<7} t_kv {None if row['kv_transfer_ms'] is None else round(row['kv_transfer_ms'], 4)} ms  "
              f"TTFT {None if row['ttft_ms'] is None else round(row['ttft_ms'], 4)} ms  "
              f"share {None if row['kv_share_of_ttft'] is None else round(row['kv_share_of_ttft'], 4)}  "
              f"bottleneck {row['bottleneck']}")
    xo = out["workload_crossover"]
    print(f"crossover_prompt_len {xo['crossover_prompt_len']}  "
          f"throughput {xo['throughput_crossover_prompt_len']}  "
          f"isolation {xo['isolation_crossover_prompt_len']}")
    for row in xo["curve"]:
        print(f"  prompt {row['prompt_len']:<6} coloc {None if row['colocated_tok_s'] is None else round(row['colocated_tok_s'], 4)}  "
              f"pd {None if row['pd_tok_s'] is None else round(row['pd_tok_s'], 4)}  "
              f"加速 {None if row['speedup_vs_colocated'] is None else round(row['speedup_vs_colocated'], 4)}  "
              f"wins {row['pd_wins']}")
    return {}


def cmd_insight_sram(a) -> dict:
    """On-chip SRAM capacity, port bandwidth and dataflow hierarchy (same numbers as /api/insight_sram)."""
    body = _body(a)
    if getattr(a, "sram_scales", None):
        try:
            body["sram_scales"] = [float(x) for x in a.sram_scales.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--sram-scales: expected comma-separated numbers") from None
    if getattr(a, "sram_mib_list", None):
        try:
            body["sram_mib_list"] = [float(x) for x in a.sram_mib_list.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--sram-mib-list: expected comma-separated numbers") from None
    if getattr(a, "bw_scales", None):
        try:
            body["bw_scales"] = [float(x) for x in a.bw_scales.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--bw-scales: expected comma-separated numbers") from None
    if getattr(a, "batches", None):
        try:
            body["batches"] = [int(x) for x in a.batches.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--batches: expected comma-separated integers") from None
    if getattr(a, "seq_lens", None):
        try:
            body["seq_lens"] = [int(x) for x in a.seq_lens.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--seq-lens: expected comma-separated integers") from None
    out = api.api_insight_sram(body)
    if a.json:
        return out
    b, s = out["baseline"], out["summary"]
    print(f"{out['model_id']}  {out['n_chips']} chips  batch {out['batch']}  "
          f"ctx {out['ctx']}  prompt {out['prompt']}  mapping {out['mapping']}  "
          f"SRAM {out['baseline_sram_mib']:g} MiB")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"baseline TTFT {None if b['ttft_ms'] is None else round(b['ttft_ms'], 4)} ms  "
          f"TPOT {None if b['tpot_ms'] is None else round(b['tpot_ms'], 4)} ms  "
          f"{None if b['decode_tok_s'] is None else round(b['decode_tok_s'], 4)} tok/s  "
          f"bound {b['decode_bound']}  limiter {b['decode_limiter']}  "
          f"HBM {None if b['hbm_bytes'] is None else round(b['hbm_bytes'], 4)} B  "
          f"residency {None if b['residency'] is None else round(b['residency'], 4)}")
    for row in out["sram_sweep"]:
        print(f"  SRAM {row['sram_mib']:<8g} feasible {row['feasible']}  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"TTFT {None if row['ttft_ms'] is None else round(row['ttft_ms'], 4)} ms  "
              f"{None if row['decode_tok_s'] is None else round(row['decode_tok_s'], 4)} tok/s  "
              f"加速 {None if row['speedup'] is None else round(row['speedup'], 4)}  "
              f"HBM {None if row['hbm_bytes'] is None else round(row['hbm_bytes'], 4)} B  "
              f"res {None if row['residency'] is None else round(row['residency'], 4)}  "
              f"bound {row['decode_bound']}")
    print(f"knee_sram_mib {out['knee']['knee_sram_mib']}  "
          f"saturation_sram_mib {out['knee']['saturation_sram_mib']}  "
          f"active_limiter {s['active_limiter']}")
    for row in out["bw_sweep"]:
        print(f"  SRAM {row['sram_mib']:<8g} port x{row['port_scale']:<4g}  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"{None if row['decode_tok_s'] is None else round(row['decode_tok_s'], 4)} tok/s  "
              f"bound {row['decode_bound']}  limiter {row['decode_limiter']}")
    xo = out["workload_crossover"]
    print(f"sram_helps_any {xo['sram_helps_any']}  sram_helps_all {xo['sram_helps_all']}")
    for row in xo["curve"]:
        print(f"  batch {row['batch']:<4} seq {row['seq_len']:<6}  "
              f"加速 {None if row['speedup'] is None else round(row['speedup'], 4)}  "
              f"helps {row['sram_helps']}  bound {row['baseline_bound']} -> {row['scaled_bound']}")
    return {}


def cmd_insight_power_tco(a) -> dict:
    """Power, energy efficiency and TCO cost insight (same numbers as /api/insight_power_tco)."""
    body = _body(a)
    if getattr(a, "batches", None):
        try:
            body["batches"] = [int(x) for x in a.batches.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--batches: expected comma-separated integers") from None
    if getattr(a, "freq_scales", None):
        try:
            body["freq_scales"] = [float(x) for x in a.freq_scales.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--freq-scales: expected comma-separated numbers") from None
    if getattr(a, "freq_ghz_list", None):
        try:
            body["freq_ghz_list"] = [float(x) for x in a.freq_ghz_list.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--freq-ghz-list: expected comma-separated numbers") from None
    if getattr(a, "power_caps", None):
        try:
            body["power_caps"] = [float(x) for x in a.power_caps.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--power-caps: expected comma-separated numbers") from None
    if getattr(a, "max_tpot_ms", None) is not None:
        body["max_tpot_ms"] = a.max_tpot_ms
    if getattr(a, "max_ttft_ms", None) is not None:
        body["max_ttft_ms"] = a.max_ttft_ms
    if getattr(a, "energy_preset", None):
        body["energy_preset"] = a.energy_preset
    if getattr(a, "usd_per_kWh", None) is not None:
        body["usd_per_kWh"] = a.usd_per_kWh
    if getattr(a, "life_years", None) is not None:
        body["life_years"] = a.life_years
    if getattr(a, "util", None) is not None:
        body["util"] = a.util
    if getattr(a, "tdp_W", None) is not None:
        body["tdp_W"] = a.tdp_W
    out = api.api_insight_power_tco(body)
    if a.json:
        return out
    b, s = out["baseline"], out["summary"]
    print(f"{out['model_id']}  {out['n_chips']} chips  batch {out['batch']}  "
          f"prompt {out['prompt']}  gen {out['gen_len']}  freq {out['freq_ghz']:g} GHz  "
          f"TDP {out['tdp_W']:g} W")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"baseline TTFT {None if b['ttft_ms'] is None else round(b['ttft_ms'], 4)} ms  "
          f"TPOT {None if b['tpot_ms'] is None else round(b['tpot_ms'], 4)} ms  "
          f"{None if b['decode_tok_s'] is None else round(b['decode_tok_s'], 4)} tok/s  "
          f"{None if b['avg_W'] is None else round(b['avg_W'], 4)} W  "
          f"TDP {None if b['tdp_util_pct'] is None else round(b['tdp_util_pct'], 4)}%  "
          f"{None if b['energy_j_per_tok'] is None else round(b['energy_j_per_tok'], 4)} J/tok  "
          f"{None if b['tok_s_per_W'] is None else round(b['tok_s_per_W'], 4)} tok/s/W  "
          f"{None if b['usd_per_Mtok'] is None else round(b['usd_per_Mtok'], 4)} $/1M tok")
    print(f"energy_optimal_batch {s['energy_optimal_batch']}  "
          f"cost_optimal_batch {s['cost_optimal_batch']}")
    for row in out["batch_sweep"]:
        print(f"  batch {row['batch']:<4} feasible {row['feasible']}  sla {row['sla_ok']}  "
              f"{None if row['decode_tok_s'] is None else round(row['decode_tok_s'], 4)} tok/s  "
              f"{None if row['avg_W'] is None else round(row['avg_W'], 4)} W  "
              f"{None if row['energy_j_per_tok'] is None else round(row['energy_j_per_tok'], 4)} J/tok  "
              f"{None if row['tok_s_per_W'] is None else round(row['tok_s_per_W'], 4)} tok/s/W  "
              f"{None if row['usd_per_Mtok'] is None else round(row['usd_per_Mtok'], 4)} $/1M  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms")
    for row in out["freq_sweep"]:
        print(f"  freq {row['freq_ghz']:<6g} pareto {row['pareto_optimal']}  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"{None if row['tok_s_per_W'] is None else round(row['tok_s_per_W'], 4)} tok/s/W  "
              f"{None if row['usd_per_Mtok'] is None else round(row['usd_per_Mtok'], 4)} $/1M  "
              f"{None if row['avg_W'] is None else round(row['avg_W'], 4)} W")
    for row in out["tco_sensitivity"]["electricity"]:
        print(f"  kWh {row['value']:<7g}  "
              f"{None if row['usd_per_Mtok'] is None else round(row['usd_per_Mtok'], 4)} $/1M  "
              f"opex {None if row['opex_share'] is None else round(row['opex_share'], 4)}")
    return {}


def cmd_insight_context(a) -> dict:
    """Long-context and attention-architecture scaling (same numbers as /api/insight_context)."""
    body = _body(a)
    if getattr(a, "prompt_lens", None):
        try:
            body["prompt_lens"] = [int(x) for x in a.prompt_lens.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--prompt-lens: expected comma-separated integers") from None
    if getattr(a, "compare_models", None):
        body["compare_models"] = [x.strip() for x in a.compare_models.split(",") if x.strip()]
    if getattr(a, "compare", False):
        body["compare"] = True
    if getattr(a, "max_tpot_ms", None) is not None:
        body["max_tpot_ms"] = a.max_tpot_ms
    if getattr(a, "max_ttft_ms", None) is not None:
        body["max_ttft_ms"] = a.max_ttft_ms
    out = api.api_insight_context(body)
    if a.json:
        return out
    b, s = out["baseline"], out["summary"]
    print(f"{out['model_id']}  {out['n_chips']} chips  batch {out['batch']}  "
          f"prompt {out['prompt']}  gen {out['gen_len']}  arch {out['arch']}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"baseline TTFT {None if b['ttft_ms'] is None else round(b['ttft_ms'], 4)} ms  "
          f"TPOT {None if b['tpot_ms'] is None else round(b['tpot_ms'], 4)} ms  "
          f"{None if b['decode_tok_s'] is None else round(b['decode_tok_s'], 4)} tok/s  "
          f"attn {None if b['prefill_attn_share_pct'] is None else round(b['prefill_attn_share_pct'], 4)}%  "
          f"KV {None if b['kv_gib'] is None else round(b['kv_gib'], 4)} GiB  "
          f"fits {b['fits_hbm']}")
    print(f"attn_crossover_tokens {out['attn_crossover_tokens']}  "
          f"kv_crossover_tokens {out['kv_crossover_tokens']}  "
          f"max_fit_context_tokens {out['max_fit_context_tokens']}  "
          f"max_sla_context_tokens {out['max_sla_context_tokens']}")
    for row in out["context_sweep"]:
        print(f"  prompt {row['prompt_len']:<7} feasible {row['feasible']}  "
              f"TTFT {None if row['ttft_ms'] is None else round(row['ttft_ms'], 4)} ms  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"attn {None if row['prefill_attn_share_pct'] is None else round(row['prefill_attn_share_pct'], 4)}%  "
              f"KV {None if row['kv_gib'] is None else round(row['kv_gib'], 4)} GiB  "
              f"kv_share {None if row['kv_share_of_decode_traffic_pct'] is None else round(row['kv_share_of_decode_traffic_pct'], 4)}%  "
              f"fits {row['fits_hbm']}  bound {row['prefill_bound']}/{row['decode_bound']}")
    for row in out["arch_comparison"]:
        xo = row["crossovers"]
        print(f"  compare {row['model_id']}  arch {row['arch']}  "
              f"attn_x {xo['attn_crossover_tokens']}  kv_x {xo['kv_crossover_tokens']}  "
              f"max_fit {xo['max_fit_context_tokens']}")
    return {}


def cmd_insight_moe(a) -> dict:
    """MoE expert parallelism, All-to-All and load imbalance (same numbers as /api/insight_moe)."""
    body = _body(a)
    if getattr(a, "n_chips", None) is not None:
        body["n_chips"] = a.n_chips
    if getattr(a, "max_chips", None) is not None:
        body["max_chips"] = a.max_chips
    if getattr(a, "tp_ep_grid", None):
        try:
            pairs = []
            for item in a.tp_ep_grid.split(","):
                item = item.strip()
                if not item:
                    continue
                tp_s, ep_s = item.split(":")
                pairs.append([int(tp_s), int(ep_s)])
            body["tp_ep_grid"] = pairs
        except ValueError:
            raise SystemExit("--tp-ep-grid: expected comma-separated tp:ep pairs") from None
    if getattr(a, "batches", None):
        try:
            body["batches"] = [int(x) for x in a.batches.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--batches: expected comma-separated integers") from None
    if getattr(a, "bw_scales", None):
        try:
            body["bw_scales"] = [float(x) for x in a.bw_scales.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--bw-scales: expected comma-separated numbers") from None
    if getattr(a, "skews", None):
        try:
            body["skews"] = [float(x) for x in a.skews.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--skews: expected comma-separated numbers") from None
    out = api.api_insight_moe(body)
    if a.json:
        return out
    b, s = out["baseline"], out["summary"]
    print(f"{out['model_id']}  {out['n_chips']} chips  batch {out['batch']}  "
          f"prompt {out['prompt']}  gen {out['gen_len']}  experts {out['n_experts']} top-{out['top_k']}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"baseline TP{b['tp']} EP{b['ep']}  TTFT {None if b['ttft_ms'] is None else round(b['ttft_ms'], 4)} ms  "
          f"TPOT {None if b['tpot_ms'] is None else round(b['tpot_ms'], 4)} ms  "
          f"{None if b['decode_tok_s'] is None else round(b['decode_tok_s'], 4)} tok/s  "
          f"a2a {None if b['a2a_ms'] is None else round(b['a2a_ms'], 4)} ms  "
          f"fits {b['fits_hbm']}")
    xo = out["ep_vs_tp_crossover"]
    print(f"best_throughput {out['optimal_tp_ep_throughput']}  best_ttft {out['optimal_tp_ep_ttft']}  "
          f"ep_vs_tp {None if xo['speedup_vs_pure_tp'] is None else round(xo['speedup_vs_pure_tp'], 4)}x  "
          f"min_hbm_fitting_ep {out['min_hbm_fitting_ep']}")
    for row in out["ep_tp_sweep"]:
        print(f"  TP{row['tp']} EP{row['ep']}  feasible {row['feasible']}  "
              f"TTFT {None if row['ttft_ms'] is None else round(row['ttft_ms'], 4)} ms  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"{None if row['decode_tok_s'] is None else round(row['decode_tok_s'], 4)} tok/s  "
              f"a2a {None if row['a2a_share_pct'] is None else round(row['a2a_share_pct'], 4)}%  "
              f"wt {None if row['weight_gib'] is None else round(row['weight_gib'], 4)} GiB  "
              f"fits {row['fits_hbm']}  bound {row['decode_bound']}")
    for row in out["batch_sweep"]:
        print(f"  batch {row['batch']:<5} tok/expert {None if row['tokens_per_expert'] is None else round(row['tokens_per_expert'], 4)}  "
              f"AI {None if row['arithmetic_intensity'] is None else round(row['arithmetic_intensity'], 4)}  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"{None if row['decode_tok_s'] is None else round(row['decode_tok_s'], 4)} tok/s")
    return {}


def cmd_insight_omni(a) -> dict:
    """Multimodal vision / audio tower and Omni pipeline (same numbers as /api/insight_omni)."""
    body = _body(a)
    if getattr(a, "image_counts", None):
        try:
            body["image_counts"] = [int(x) for x in a.image_counts.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--image-counts: expected comma-separated integers") from None
    if getattr(a, "resolutions", None):
        try:
            sides = []
            for item in a.resolutions.split(","):
                item = item.strip()
                if not item:
                    continue
                if "x" in item.lower():
                    w_s, h_s = item.lower().split("x")
                    sides.append([int(w_s), int(h_s)])
                else:
                    sides.append(int(item))
            body["resolutions"] = sides
        except ValueError:
            raise SystemExit("--resolutions: expected comma-separated sides or WxH") from None
    if getattr(a, "audio_seconds", None):
        try:
            body["audio_seconds"] = [float(x) for x in a.audio_seconds.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--audio-seconds: expected comma-separated numbers") from None
    if getattr(a, "compare_models", None):
        body["compare_models"] = [x.strip() for x in a.compare_models.split(",") if x.strip()]
    if getattr(a, "compare", False):
        body["compare"] = True
    if getattr(a, "max_tpot_ms", None) is not None:
        body["max_tpot_ms"] = a.max_tpot_ms
    if getattr(a, "max_ttft_ms", None) is not None:
        body["max_ttft_ms"] = a.max_ttft_ms
    out = api.api_insight_omni(body)
    if a.json:
        return out
    b, s = out["baseline"], out["summary"]
    print(f"{out['model_id']}  {out['n_chips']} chips  batch {out['batch']}  "
          f"prompt {out['prompt']}  gen {out['gen_len']}  images {out['images']}  "
          f"audio_s {out['audio_s']}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"baseline TTFT {None if b['ttft_ms'] is None else round(b['ttft_ms'], 4)} ms  "
          f"TPOT {None if b['tpot_ms'] is None else round(b['tpot_ms'], 4)} ms  "
          f"{None if b['decode_tok_s'] is None else round(b['decode_tok_s'], 4)} tok/s  "
          f"vision {None if b['vision_tower_ms'] is None else round(b['vision_tower_ms'], 4)} ms  "
          f"LLM {None if b['llm_prefill_ms'] is None else round(b['llm_prefill_ms'], 4)} ms  "
          f"KV {None if b['kv_gib'] is None else round(b['kv_gib'], 4)} GiB  "
          f"fits {b['fits_hbm']}")
    print(f"vision_vs_llm_crossover_images {out['vision_vs_llm_crossover_images']}  "
          f"max_fit_images {out['max_fit_images']}  "
          f"max_sla_images {out['max_sla_images']}")
    for row in out["vision_sweep"] or []:
        print(f"  images {row['images']:<4} feasible {row['feasible']}  "
              f"TTFT {None if row['ttft_ms'] is None else round(row['ttft_ms'], 4)} ms  "
              f"vision {None if row['vision_tower_ms'] is None else round(row['vision_tower_ms'], 4)} ms  "
              f"LLM {None if row['llm_prefill_ms'] is None else round(row['llm_prefill_ms'], 4)} ms  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"tok {row['image_tokens']}  "
              f"KV {None if row['kv_gib'] is None else round(row['kv_gib'], 4)} GiB  "
              f"fits {row['fits_hbm']}")
    for row in out["audio_sweep"] or []:
        print(f"  audio_s {row['audio_s']:<6g}  "
              f"enc {None if row['audio_encoder_ms'] is None else round(row['audio_encoder_ms'], 4)} ms  "
              f"TTFT {None if row['ttft_ms'] is None else round(row['ttft_ms'], 4)} ms  "
              f"RTF {None if row['rtf'] is None else round(row['rtf'], 4)}")
    for row in out["model_comparison"]:
        print(f"  compare {row['model_id']}  TTFT {None if row['ttft_ms'] is None else round(row['ttft_ms'], 4)} ms  "
              f"tower {None if row['tower_ms'] is None else round(row['tower_ms'], 4)} ms  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"fits {row['fits_hbm']}")
    return {}


def cmd_insight_chip(a) -> dict:
    """Cross-accelerator fleet benchmark and Pareto frontier (same numbers as /api/insight_chip)."""
    body = _body(a, layout=False)
    if getattr(a, "chips", None):
        body["chips"] = [x.strip() for x in a.chips.split(",") if x.strip()]
    if getattr(a, "fleet", None):
        body["fleet"] = a.fleet
    if getattr(a, "tp_fleet", None) is not None:
        raw = a.tp_fleet
        if raw == "auto":
            body["tp"] = "auto"
        else:
            try:
                body["tp"] = int(raw)
            except ValueError:
                raise SystemExit("--tp: expected auto or an integer") from None
    if getattr(a, "dtype", None):
        body["dtype"] = a.dtype
    if getattr(a, "prompt_len", None) is not None:
        body["prompt_len"] = a.prompt_len
    if getattr(a, "gen_len", None) is not None:
        body["gen_len"] = a.gen_len
    if getattr(a, "ttft_sla_s", None) is not None:
        body["ttft_sla_s"] = a.ttft_sla_s
    if getattr(a, "tpot_sla_ms", None) is not None:
        body["tpot_sla_ms"] = a.tpot_sla_ms
    if getattr(a, "reference_chip", None):
        body["reference_chip"] = a.reference_chip
    out = api.api_insight_chip(body)
    if a.json:
        return out
    s = out["summary"]
    print(f"{out['model_id']}  batch {out['batch']}  prompt {out['prompt_len']}  "
          f"gen {out['gen_len']}  tp {out['tp']}  fleet {len(out['results'])}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"fastest_tpot {out['fastest_tpot_chip']}  "
          f"highest_throughput {out['highest_throughput_per_chip']}  "
          f"energy {out['most_energy_efficient_chip']}  "
          f"cost {out['lowest_cost_chip']}  sla {out['best_sla_chip']}")
    print(f"pareto latency/throughput {', '.join(out['pareto_latency_vs_throughput']) or 'n/a'}")
    print(f"pareto latency/cost {', '.join(out['pareto_latency_vs_cost']) or 'n/a'}")
    for row in out["results"]:
        print(f"  {row['chip']}  TP {row['tp_used']}  fits {row['fits_hbm']}  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"TTFT {None if row['ttft_s'] is None else round(row['ttft_s'], 4)} s  "
              f"{None if row['tok_per_s_per_chip'] is None else round(row['tok_per_s_per_chip'], 4)} tok/s/chip  "
              f"{row['dominant_bottleneck']}")
    return {}


def cmd_insight_gen(a) -> dict:
    """Diffusion / DiT image and video generation insight (same numbers as /api/insight_gen)."""
    body = _body(a)
    if getattr(a, "steps_grid", None):
        try:
            body["steps_grid"] = [int(x) for x in a.steps_grid.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--steps-grid: expected comma-separated integers") from None
    if getattr(a, "tp_grid", None):
        try:
            body["tp_grid"] = [int(x) for x in a.tp_grid.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--tp-grid: expected comma-separated integers") from None
    if getattr(a, "cfg_grid", None):
        try:
            body["cfg_grid"] = [int(x) for x in a.cfg_grid.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--cfg-grid: expected comma-separated integers") from None
    if getattr(a, "batches", None):
        try:
            body["batches"] = [int(x) for x in a.batches.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--batches: expected comma-separated integers") from None
    if getattr(a, "resolutions", None):
        try:
            sides = []
            for item in a.resolutions.split(","):
                item = item.strip()
                if not item:
                    continue
                if "x" in item.lower():
                    w_s, h_s = item.lower().split("x")
                    sides.append([int(w_s), int(h_s)])
                else:
                    sides.append(int(item))
            body["resolutions"] = sides
        except ValueError:
            raise SystemExit("--resolutions: expected comma-separated sides or WxH") from None
    if getattr(a, "compare_models", None):
        body["compare_models"] = [x.strip() for x in a.compare_models.split(",") if x.strip()]
    if getattr(a, "compare", False):
        body["compare"] = True
    if getattr(a, "target_latency_s", None) is not None:
        body["target_latency_s"] = a.target_latency_s
    if getattr(a, "steps", 0):
        body["steps"] = a.steps
    if getattr(a, "cfg", 0):
        body["cfg"] = a.cfg
    out = api.api_insight_gen(body)
    if a.json:
        return out
    b, s = out["baseline"], out["summary"]
    print(f"{out['model_id']}  {out['n_chips']} chips  {out['mode']}  "
          f"{out['width']}x{out['height']}  frames {out['frames']}  "
          f"steps {out['steps']}  CFG {out['cfg']}  batch {out['batch']}  TP {out['tp']}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"baseline latency {None if b['total_s'] is None else round(b['total_s'], 4)} s  "
          f"step {None if b['per_step_ms'] is None else round(b['per_step_ms'], 4)} ms  "
          f"{None if b['frames_per_s'] is None else round(b['frames_per_s'], 4)} frames/s  "
          f"fits {b['fits_hbm']}")
    print(f"max_sla_steps {out['max_sla_steps']}  best_tp {out['best_tp']}")
    for row in out["steps_sweep"]:
        print(f"  steps {row['steps']:<4} feasible {row['feasible']}  "
              f"latency {None if row['total_s'] is None else round(row['total_s'], 4)} s  "
              f"speedup {None if row['speedup_vs_baseline'] is None else round(row['speedup_vs_baseline'], 4)}  "
              f"fits {row['fits_hbm']}")
    for row in out["tp_sweep"]:
        print(f"  tp {row['tp']:<4} latency {None if row['total_s'] is None else round(row['total_s'], 4)} s  "
              f"eff {None if row['scaling_efficiency_pct'] is None else round(row['scaling_efficiency_pct'], 4)}%  "
              f"comm {None if row['comm_share_pct'] is None else round(row['comm_share_pct'], 4)}%  "
              f"fits {row['fits_hbm']}")
    for row in out["model_comparison"]:
        print(f"  compare {row['model_id']}  {row['mode']}  "
              f"latency {None if row['total_s'] is None else round(row['total_s'], 4)} s  "
              f"fits {row['fits_hbm']}")
    return {}


def cmd_insight_bio(a) -> dict:
    """Bio-AI protein folding and genomics sequence-length scaling (same numbers as /api/insight_bio)."""
    body = _body(a)
    if getattr(a, "lengths", None):
        try:
            body["lengths"] = [int(x) for x in a.lengths.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--lengths: expected comma-separated integers") from None
    if getattr(a, "tp_grid", None):
        try:
            body["tp_grid"] = [int(x) for x in a.tp_grid.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--tp-grid: expected comma-separated integers") from None
    if getattr(a, "sp_grid", None):
        try:
            body["sp_grid"] = [int(x) for x in a.sp_grid.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--sp-grid: expected comma-separated integers") from None
    if getattr(a, "batches", None):
        try:
            body["batches"] = [int(x) for x in a.batches.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--batches: expected comma-separated integers") from None
    if getattr(a, "compare_models", None):
        body["compare_models"] = [x.strip() for x in a.compare_models.split(",") if x.strip()]
    if getattr(a, "compare", False):
        body["compare"] = True
    if getattr(a, "target_latency_s", None) is not None:
        body["target_latency_s"] = a.target_latency_s
    if getattr(a, "dtype", None):
        body["dtype"] = a.dtype
    out = api.api_insight_bio(body)
    if a.json:
        return out
    b, s = out["baseline"], out["summary"]
    print(f"{out['model_id']}  {out['n_chips']} chips  {out['regime']}  "
          f"L {out['seq_len']}  batch {out['batch']}  TP {out['tp']}  SP {out['sp']}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    rate = b["bp_per_s"] if b.get("bp_per_s") is not None else b.get("residues_per_s")
    unit = "bp/s" if b.get("bp_per_s") is not None else "residues/s"
    print(f"baseline latency {None if b['total_s'] is None else round(b['total_s'], 4)} s  "
          f"{None if rate is None else round(rate, 4)} {unit}  "
          f"fits {b['fits_hbm']}")
    print(f"max_fit_seq_len {out['max_fit_seq_len']}  best_tp {out['best_tp']}  best_sp {out['best_sp']}")
    for row in out["length_sweep"]:
        print(f"  L {row['seq_len']:<6} feasible {row['feasible']}  "
              f"latency {None if row['total_s'] is None else round(row['total_s'], 4)} s  "
              f"exp {None if row['scaling_exponent'] is None else round(row['scaling_exponent'], 4)}  "
              f"fits {row['fits_hbm']}")
    for row in out["tp_sweep"]:
        print(f"  tp {row['tp']:<4} latency {None if row['total_s'] is None else round(row['total_s'], 4)} s  "
              f"eff {None if row['scaling_efficiency_pct'] is None else round(row['scaling_efficiency_pct'], 4)}%  "
              f"comm {None if row['comm_share_pct'] is None else round(row['comm_share_pct'], 4)}%  "
              f"fits {row['fits_hbm']}")
    for row in out["sp_sweep"]:
        print(f"  sp {row['sp']:<4} latency {None if row['total_s'] is None else round(row['total_s'], 4)} s  "
              f"eff {None if row['scaling_efficiency_pct'] is None else round(row['scaling_efficiency_pct'], 4)}%  "
              f"fits {row['fits_hbm']}")
    for row in out["model_comparison"]:
        print(f"  compare {row['model_id']}  {row['regime']}  "
              f"latency {None if row['total_s'] is None else round(row['total_s'], 4)} s  "
              f"fits {row['fits_hbm']}")
    return {}


def cmd_insight_roofline(a) -> dict:
    """Hardware spec sensitivity and operator roofline (same numbers as /api/insight_roofline)."""
    from .core.hardware import CHIPS
    body = _body(a)
    chip = getattr(a, "chip", None)
    if chip and chip not in CHIPS:
        body["chip"] = chip
        body["chip_preset"] = "100T"
    if getattr(a, "dtype", None):
        body["dtype"] = a.dtype
    if getattr(a, "prompt_len", None) is not None:
        body["prompt_len"] = a.prompt_len
    if getattr(a, "gen_len", None) is not None:
        body["gen_len"] = a.gen_len
    if getattr(a, "multipliers", None):
        try:
            body["multipliers"] = [float(x) for x in a.multipliers.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--multipliers: expected comma-separated numbers") from None
    if getattr(a, "axes", None):
        body["axes"] = [x.strip() for x in a.axes.split(",") if x.strip()]
    out = api.api_insight_roofline(body)
    if a.json:
        return out
    b, s = out["baseline"], out["summary"]
    print(f"{out['model_id']}  {out['chip']}  batch {out['batch']}  prompt {out['prompt_len']}  "
          f"gen {out['gen_len']}  TP {out['tp']}  dtype {out['dtype']}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"baseline TTFT {None if b['ttft_s'] is None else round(b['ttft_s'], 4)} s  "
          f"TPOT {None if b['tpot_ms'] is None else round(b['tpot_ms'], 4)} ms  "
          f"{None if b['tok_per_s'] is None else round(b['tok_per_s'], 4)} tok/s  "
          f"fits {b['fits_hbm']}")
    print(f"ridge {None if b['ridge_flop_per_byte'] is None else round(b['ridge_flop_per_byte'], 4)} FLOP/B  "
          f"prefill {b['prefill_bottleneck']}  decode {b['decode_bottleneck']}")
    for row in out["upgrade_ranking"]["combined"]:
        print(f"  rank {row['rank']}  {row['axis']}  "
              f"2x {None if row['speedup_at_2x'] is None else round(row['speedup_at_2x'], 4)}  "
              f"sat {row['saturated']}")
    co = out.get("co_scaling")
    if co:
        print(f"co-scale {co['axes'][0]}+{co['axes'][1]}  "
              f"prefill {None if co['prefill']['speedup_both'] is None else round(co['prefill']['speedup_both'], 4)}  "
              f"decode {None if co['decode']['speedup_both'] is None else round(co['decode']['speedup_both'], 4)}")
    return {}


def cmd_insight_batch(a) -> dict:
    """Batching, concurrency and continuous-batching goodput (same numbers as /api/insight_batch)."""
    from .core.hardware import CHIPS
    body = _body(a)
    chip = getattr(a, "chip", None)
    if chip and chip not in CHIPS:
        body["chip"] = chip
        body["chip_preset"] = "100T"
    if getattr(a, "dtype", None):
        body["dtype"] = a.dtype
    if getattr(a, "kv_dtype", None):
        body["kv_dtype"] = a.kv_dtype
    if getattr(a, "prompt_len", None) is not None:
        body["prompt_len"] = a.prompt_len
    if getattr(a, "decode_len", None) is not None:
        body["decode_len"] = a.decode_len
    if getattr(a, "batch_sizes", None):
        try:
            body["batch_sizes"] = [int(x) for x in a.batch_sizes.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--batch-sizes: expected comma-separated integers") from None
    if getattr(a, "chunk_sizes", None):
        try:
            body["chunk_sizes"] = [int(x) for x in a.chunk_sizes.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--chunk-sizes: expected comma-separated integers") from None
    if getattr(a, "max_ttft_ms", None) is not None:
        body["max_ttft_ms"] = a.max_ttft_ms
    if getattr(a, "max_tpot_ms", None) is not None:
        body["max_tpot_ms"] = a.max_tpot_ms
    if getattr(a, "tp", None) is not None:
        body["tp"] = a.tp
    out = api.api_insight_batch(body)
    if a.json:
        return out
    ops, s, ch = out["operating_points"], out["summary"], out["chunked_prefill"]
    print(f"{out['model_id']}  {out['chip']}  prompt {out['prompt_len']}  "
          f"decode {out['decode_len']}  TP {out['tp']}  dtype {out['dtype']}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    bmax = ops["b_max_feasible"]
    bknee = ops["b_knee"]
    bgp = ops["b_best_goodput"]
    print(f"B_max {None if bmax is None else bmax['batch']}  "
          f"ceiling {ops['b_oom_ceiling']}  driver {ops['oom_driver']}  "
          f"knee {None if bknee is None else bknee['batch']}  "
          f"best_goodput {None if bgp is None else bgp['batch']}")
    for row in out["curve"]:
        print(f"  B {row['batch']:<4} fits {row['fits_hbm']}  "
              f"TTFT {None if row['ttft_ms'] is None else round(row['ttft_ms'], 4)} ms  "
              f"TPOT {None if row['tpot_ms'] is None else round(row['tpot_ms'], 4)} ms  "
              f"{None if row['system_decode_tok_s'] is None else round(row['system_decode_tok_s'], 4)} tok/s  "
              f"goodput {None if row['goodput_tok_s'] is None else round(row['goodput_tok_s'], 4)}  "
              f"bound {row['decode_bottleneck']}")
    print(f"chunked recommended {ch['recommended_chunk_size']}  "
          f"full ITL {None if ch['full_prompt_itl_ms'] is None else round(ch['full_prompt_itl_ms'], 4)} ms")
    for row in ch["points"]:
        print(f"  chunk {row['chunk_size']:<5} ITL {None if row['worst_case_itl_ms'] is None else round(row['worst_case_itl_ms'], 4)} ms  "
              f"stall {None if row['itl_stall_ratio'] is None else round(row['itl_stall_ratio'], 4)}  "
              f"meets {row['meets_itl_budget']}")
    return {}


def cmd_insight_prefix(a) -> dict:
    """Prefix caching, KV-cache hit-rate and multi-turn session reuse (same numbers as /api/insight_prefix)."""
    from .core.hardware import CHIPS
    body = _body(a)
    chip = getattr(a, "chip", None)
    if chip and chip not in CHIPS:
        body["chip"] = chip
        body["chip_preset"] = "100T"
    if getattr(a, "dtype", None):
        body["dtype"] = a.dtype
    if getattr(a, "kv_dtype", None):
        body["kv_dtype"] = a.kv_dtype
    if getattr(a, "prompt_len", None) is not None:
        body["prompt_len"] = a.prompt_len
    if getattr(a, "decode_len", None) is not None:
        body["decode_len"] = a.decode_len
    if getattr(a, "hit_rates", None):
        try:
            body["hit_rates"] = [float(x) for x in a.hit_rates.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--hit-rates: expected comma-separated numbers") from None
    if getattr(a, "host_dram_gb", None) is not None:
        body["host_dram_gb"] = a.host_dram_gb
    if getattr(a, "host_bw_gb_s", None) is not None:
        body["host_bw_gb_s"] = a.host_bw_gb_s
    if getattr(a, "nvme_bw_gb_s", None) is not None:
        body["nvme_bw_gb_s"] = a.nvme_bw_gb_s
    if getattr(a, "tp", None) is not None:
        body["tp"] = a.tp
    if getattr(a, "batch", None) is not None:
        body["batch"] = a.batch
    out = api.api_insight_prefix(body)
    if a.json:
        return out
    b, s, tiers = out["baseline"], out["summary"], out["kv_pool_tiers"]
    print(f"{out['model_id']}  {out['chip']}  prompt {out['prompt_len']}  "
          f"decode {out['decode_len']}  batch {out['batch']}  TP {out['tp']}  dtype {out['dtype']}")
    print(s["headline"])
    print(f"建议: {s['recommendation']}")
    print(f"cold TTFT {None if b['cold_ttft_ms'] is None else round(b['cold_ttft_ms'], 4)} ms  "
          f"TPOT {None if b['tpot_ms'] is None else round(b['tpot_ms'], 4)} ms  "
          f"fits {b['fits_hbm']}  HBM slots {tiers['hbm']['prefix_slots']}")
    print(f"DRAM {out['recompute_vs_dram_verdict']}  NVMe {out['recompute_vs_nvme_verdict']}")
    for row in out["hit_rate_curve"]:
        print(f"  hit {row['hit_rate']:<5} cached {row['cached_tokens']:<5} "
              f"TTFT_hbm {None if row['ttft_hbm_hit_ms'] is None else round(row['ttft_hbm_hit_ms'], 4)} ms  "
              f"speedup {None if row['ttft_speedup_hbm'] is None else round(row['ttft_speedup_hbm'], 4)}  "
              f"saved {None if row['prefill_compute_saved_pct'] is None else round(row['prefill_compute_saved_pct'], 4)}%")
    for row in out["workloads"]:
        print(f"  workload {row['id']}  hit {row['hit_rate']}  "
              f"TTFT {None if row['cached_ttft_hbm_ms'] is None else round(row['cached_ttft_hbm_ms'], 4)} ms  "
              f"speedup {None if row['ttft_speedup'] is None else round(row['ttft_speedup'], 4)}")
    return {}


def cmd_insight_kv(a) -> dict:
    """KV-cache and context-length scaling (same numbers as /api/insight_kv)."""
    body = _body(a)
    if getattr(a, "ctx_points", None):
        try:
            body["ctx_points"] = [int(x) for x in a.ctx_points.split(",") if x.strip()]
        except ValueError:
            raise SystemExit("--ctx-points: expected comma-separated integers") from None
    if getattr(a, "kv_dtypes", None):
        body["kv_dtypes"] = [x.strip() for x in a.kv_dtypes.split(",") if x.strip()]
    out = api.api_insight_kv(body)
    if a.json:
        return out
    mem, dec = out["memory"], out["decode"]
    cross = out["kv_crossover_ctx"]
    print(f"{out['model']}  decode  batch {out['batch']}  ctx {out['ctx']}  KV {out['kv_dtype']}")
    print(f"显存 {mem['total_gb']:.4g} / {mem['mem_cap_gb']:.4g} GiB  "
          f"权重 {mem['weights_gb']:.4g}  KV {mem['kv_gb']:.4g}  激活 {mem['act_gb']:.4g}  "
          f"余量 {mem['headroom_gb']:.4g}  fits {mem['fits']}  KV占比 {mem['kv_share_of_mem_pct']:.3g}%")
    print(f"每 token KV {mem['kv_bytes_per_tok']:.6g} B  每序列状态 {mem['state_bytes_per_seq']:.6g} B")
    print(f"步时延 {dec['step_ms']:.4g} ms  {dec['tok_per_s']:.4g} tok/s  bound {dec['bound']}  "
          f"KV流量 {dec['kv_traffic_gb']:.4g} GiB  权重流量 {dec['weight_traffic_gb']:.4g} GiB  "
          f"KV流量占比 {dec['kv_share_of_traffic_pct']:.3g}%")
    print(f"容量  max_ctx {out['max_ctx_at_batch']} ({out['max_ctx_bounded_by']})  "
          f"max_batch {out['max_batch_at_ctx']} ({out['max_batch_bounded_by']})  "
          f"KV交叉 ctx {cross if cross is not None else 'none'}")
    for row in out["kv_dtype_sweep"]:
        print(f"  {row['kv_dtype']:<6} KV {row['kv_gb']:.4g} GiB  step {row['step_ms']:.4g} ms  "
              f"加速 {row['speedup_vs_baseline']:.3g}x  max_ctx {row['max_ctx_at_batch']}  "
              f"max_batch {row['max_batch_at_ctx']}")
    return {}


def cmd_insight_vec(a) -> dict:
    """Vector ALU and SFU sizing for one scenario (same numbers as /api/insight_vec)."""
    body = _body(a)
    if getattr(a, "no_phases", False):
        body["phases"] = False
    out = api.api_insight_vec(body)
    if a.json:
        return out
    b = out["breakdown"]
    s = out["sizing"]
    print(f"{out['model']}  {out['phase']}  step {b['step_ms']:.4g} ms  bound {b['bound']}  "
          f"dominant {b['dominant_family']}")
    print(f"vector overhead {b['vec_overhead_pct']:.3g}%  critical {b['vec_critical']}  "
          f"SFU overhead {b['sfu_overhead_pct']:.3g}%  critical {b['sfu_critical']}")
    for key, label in (("vec_10pct", "vector +10%"), ("sfu_10pct", "SFU +10%"),
                       ("vec_5pct", "vector +5%"), ("sfu_5pct", "SFU +5%")):
        row = s[key]
        if not row:
            print(f"  {label}: unconstrained")
        else:
            print(f"  {label}: {row['gops']:.4g} GOPS  ({row['ratio']:.3g}x {row['ratio_basis']})  "
                  f"step {row['step_ms']:.4g} ms")
    if "vec_floor_phase" in out:
        print(f"floor phase  vector {out['vec_floor_phase']}  SFU {out['sfu_floor_phase']}")
    return {}


def cmd_eval(a) -> dict:
    if getattr(a, "body_file", None):      # 0.323: the API body as-is (energy / budget / cooling / TCO included)
        with open(a.body_file, encoding="utf-8") as f:
            body = json.load(f)
        if not isinstance(body, dict):
            raise SystemExit("--body: expected a JSON object (an /api/eval body)")
    else:
        body = _body(a)
        body["best_batch"] = a.best_batch
        if getattr(a, "power_cap", False):
            body["power_cap"] = True
        if getattr(a, "no_sensitivity", False):
            body["sensitivity"] = False
    out = api.api_eval(body)
    if a.json:
        return out
    sens = out.get("sensitivity")
    if sens and sens["hinges"]:
        print("敏感度: " + "; ".join(f"{x['label']} → {x['ratio']:.2f}×{' (瓶颈 ' + x['bound'] + ')' if x.get('bound_flip') else ''}"
                                   for x in sens["rows"] if x.get("hinge")))
    s = out["summary"]
    m = out["model"]
    sc0 = out["scenario"].get("serving", {})
    print(f"{m['id']}  [{m['provenance']} · {m['coverage']} · {m['dtype']}{' · what-if' if m.get('what_if') else ''}]"
          f"{'  「架构代理」' if m['proxy_badge'] else ''}"
          + (f"  VLM：视觉编码器 {m['vision']['label']}（{m['vision_params_B']:.2f}B，按发布格式）已建模，"
             f"{'本场景 ' + str(sc0.get('images', 0)) + ' 张图/请求' if sc0.get('images') else '本场景无图像（--images 0）'}"
             if m.get("vision") else
             f"  VLM：视觉编码器（{m['vision_params_B']:.2f}B）未建模，只评估语言主干" if m.get("vision_params_B") else ""))
    print(f"layout {s['layout']}  mapping {s['mapping']}  batch {s['batch']}  bound {s['bound']}  "
          f"array_util {s['array_util']:.1%}")
    if len(out.get("stages", [])) > 1:
        print(f"PP stages ({out['scenario'].get('pp_split', 'cost')}): "
              + "  ".join(f"{st['layers'][0]}-{st['layers'][1] - 1}" for st in out["stages"]))
    sc = out["scenario"]
    if sc.get("d2d_enabled") or sc.get("node_cards"):
        d2d = (f"D2D {sc['package_cards']} dies/pkg @ {_d2d_GBps(sc):.0f} GB/s ({sc['d2d_std']}"
               + (f" x{sc['d2d_units']}" if sc["d2d_std"] != "custom" else "") + ")") if sc.get("d2d_enabled") \
            else "D2D off (monolithic)"
        net = (f"net {sc['net']['GBps']:.0f} GB/s across nodes of {sc['node_cards']} cards" if sc.get("node_cards")
               else "one node")
        print(f"interconnect: {d2d} | scale-up {sc['link']['GBps']:.0f} GB/s | {net}")
    if fb := out.get("fabric"):
        off = fb["step_ms_off"]
        print(f"fabric 「假设」: step {fb['step_ms']:.3f} ms" + (f" (model off {off:.3f} ms, {fb['step_ms'] / off - 1:+.1%})" if off else ""))
        print("  " + fb["basis"])
        if nt := fb.get("net_traffic"):
            print(f"  network traffic {nt['net_MB']:.1f} MB/step: {nt['leaf_up_share']:.0%} leaves the leaf"
                  + (f", {nt['pod_up_share']:.0%} leaves the pod" if fb.get("pod_nodes") else ""))
        if fb.get("overlap") == "ports" and fb.get("stages"):
            x = max(fb["stages"], key=lambda z: z["link_us"])
            print(f"  ports overlap (stage {x['stage']}): link {x['link_us'] / 1e3:.3f} ms vs sum {x['link_sum_us'] / 1e3:.3f} ms; "
                  "busy " + " / ".join(f"{t} {v / 1e3:.3f}" for t, v in x["busy_us"].items() if v) + " ms")
        tz = {"d2d": "D2D", "link": "scale-up", "net": "net"}
        for x in fb["rows"][:12]:
            lv = " · ".join(f"{tz[t]}×{n}" for t, n in x["levels"])
            alt = ", ".join(f"{k} {v['bw_us'] + v['alpha_us']:.2f}" for k, v in x["cands"].items() if k != x["algo"])
            print(f"  {x['kind']:<9} g={x['group']:<3} [{lv}] {x['bytes'] / 1024:9.1f} KiB ×{x['count']:<4} "
                  f"{x['algo'] + ('/' + x['top'] if x['top'] else ''):<10} bw {x['bw_us']:9.2f} µs  α {x['alpha_us']:7.2f} µs"
                  + (f"   (others: {alt})" if alt else ""))
    if g := s.get("gen"):
        w = g["workload"]
        if g["unit"] == "frame":
            print(f"video {w['width']}x{w['height']} {w['frames']} frames, {w['steps']} steps x CFG {w['cfg']}, "
                  f"{w['seq_tokens']} tokens/forward"
                  + (f" (incl. {w['audio_tokens']} audio)" if w.get("audio_tokens") else "")
                  + (" [factorized S/T attention]" if w.get("attention") == "factorized" else ""))
            print(f"clip {g['clip_s']:.1f} s   {g['s_per_frame']:.2f} s/frame   step {g['step_ms']:.0f} ms   "
                  f"{g['frames_per_s_card']:.3g} frames/s/card   SLO {'OK' if s['slo_ok'] else 'over'}")
            if pl := g.get("pipeline"):
                print(f"pipeline: text {pl['te_s']:.2f} s + denoise {g['denoise_s']:.1f} s + decode {pl['decode_s']:.1f} s"
                      + (f" + host reload {pl['load_s']:.2f} s" if pl.get("load_s") else "")
                      + f"  [placement {pl.get('place', 'resident')}"
                      + (f", TE sharded over {pl['te_cards']} cards" if pl.get("te_cards", 1) > 1 else "")
                      + (f", TE on host CPU @ {pl['host_TFLOPS']:g} TFLOPS" if pl.get("te_cpu") else "")
                      + (f", VAE decode over {pl['vae_par']} cards" if pl.get("vae_par", 1) > 1 else "")
                      + (f", overlapped period {pl['period_s']:.1f} s" if pl.get("overlap") else "") + "];  "
                      + ";  ".join(f"{p['label']} {p['s']:.2f} s {p['tflop']:.1f} TFLOP {p['stored_GB']:.2f} GB "
                                   f"{p['bound']}" for p in pl["parts"]))
            else:
                print("DiT only (text encoder / VAE decode not counted)")
        else:
            if w.get("recycles"):
                print(f"structure: MSA {w.get('msa') or w.get('xmsa') or 0} rows, {w['recycles']} trunk passes"
                      + (f", diffusion {w['diff_steps']} steps x {w['samples']} samples" if w.get("diff_steps") else "")
                      + f", {g['tflop_per_request']:.1f} TFLOP/sequence")
            print(f"protein {w['seq_len']} residues   batch {g['batch_ms']:.1f} ms   {g['seq_per_s_card']:.3g} seq/s/card"
                  f"   {g['residues_per_s_card']:.0f} residues/s/card   SLO {'OK' if s['slo_ok'] else 'over'}")
    elif s["phase"] == "decode":
        print(f"TPOT {s['tpot_ms']:.2f} ms   {s['tok_s']:.1f} tok/s   {s['tok_s_card']:.1f} tok/s/card   "
              f"TPOT SLO {sc['serving']['tpot_slo_ms']:g} ms {'OK' if s['slo_ok'] else 'over'}")
        if g := out.get("goodput"):
            print(f"goodput {g['tok_s_card']:.1f} tok/s/card   TTFT {g['ttft_ms']:.0f} ms "
                  f"{'OK' if g['ttft_ok'] else 'over SLO'}")
    else:
        print(f"TTFT {s['ttft_ms']:.1f} ms   {s['tok_s']:.0f} prompt tok/s")
    if v := s.get("vision"):
        print(f"vision {v['label']}: {v['images']} img/req @ {v['px'][0]}x{v['px'][1]} -> {v['resized_px'][0]}x{v['resized_px'][1]}, "
              f"{v['tokens_per_image']} tok/img (prompt = {v['text_prompt']} text + {v['image_tokens']} image)"
              + (f"   encoder {v['s'] * 1e3:.1f} ms  {v['tflop']:.1f} TFLOP on {v['cards']} cards ({v['per_card']} img/card, {v['bound']})"
                 if v.get("cards") else "") + f"   weights {v['weights_GB']:.2f} GB on stage 0")
    print(f"DRAM need {s['dram_need_GiB']:.1f} GiB / card   fits {s['fits']}")
    if e := out.get("energy"):
        c = e["counts_per_unit"]
        print(f"actions / {e['unit']}: MAC {c['mac']:.3g}  vec {c['vec']:.3g}  SRAM {c['sram']:.3g} B  "
              f"DRAM {c['dram']:.3g} B  link {c['link']:.3g} B  card·s {c['idle_card_s']:.3g}"
              + (f"  SLC {c['slc']:.3g} B" if c.get("slc") else "") + (f"  D2D {c['d2d']:.3g} B" if c.get("d2d") else "")
              + (f"  net {c['net']:.3g} B" if c.get("net") else "") + (f"  host {c['host']:.3g} B" if c.get("host") else ""))
        if e.get("host_note"):
            print("  " + e["host_note"])
        if "J_per_unit" in e:
            print(f"energy {e['J_per_unit']:.4g} J / {e['unit']}  (avg {e['avg_W_per_card']:.0f} W/card; user-supplied "
                  f"table: {', '.join(e['provided'])}; missing: {', '.join(e['missing']) or '-'})  "
                  + "  ".join(f"{k} {v:.3g}" for k, v in e["J_by_action"].items()))
        if e.get("idle_source_note"):
            print("  static: " + e["idle_source_note"])
        if e.get("static_warning"):
            print("  WARNING " + e["static_warning"])
        if pc := e.get("power_cap"):
            print("  power cap: " + (pc["error"] if pc.get("error") else
                  f"need {pc['P_needed_W']:.1f} W / TDP {pc['tdp_W']:g} W → throughput ×{pc['throughput_factor']:.3g}"
                  + (f", J/{e['unit']} {pc['J_per_unit_capped']:.4g}" if pc["capped"] else " (not capped)")))
            for d in (pc.get("dvfs") or {}).values():      # 0.227: clock / voltage at the cap
                if not d.get("error"):
                    print(f"    {d['curve']} ({d['tag']}): f {d['f_ghz']:.3g} GHz (x{d['s']:.3f}), V x{d['v']:.3f}"
                          f" -> throughput x{d['throughput_factor']:.3g}, {d['bound']}-bound")
    if d := out.get("summary", {}).get("decision"):
        print(f"decision: {d['labels']} labels" + (f" x {d['questions']} questions / sequence" if d.get("questions", 1) > 1 else "")
              + f", {d['latency_ms']:.2f} ms / {'request' if d.get('questions', 1) > 1 else 'decision'}, {d['decisions_per_s']:.4g} decisions/s "
              f"({d['decisions_per_s_card']:.4g} / card)"
              + (f"; = readout {d['readout_ms']:.2f} + think {d['think_ms']:.2f} ms ({d['think_tokens']} tok)" if d["think_ms"] else ""))
    if b := out.get("budget"):
        mark = {True: "OK", False: "OVER", None: "?"}
        def val(i):
            return "—" if i["value"] is None else f"{i['value']:.4g}"
        print(f"budget {mark[b['ok']]}: " + "  ".join(
            f"{i['label']} {val(i)} / {i['limit']:g} {i['unit']} [{mark[i['ok']]}]" for i in b["items"]))
        for i in b["items"]:
            if i["note"]:
                print(f"  {i['label']}: {i['note']}")
    if (pd := out.get("pd")) and "error" not in pd:
        p_, d_, k_, c_ = pd["prefill"], pd["decode"], pd["kv"], pd["coloc"]
        print(f"PD: prefill {p_['cards']} cards ({p_['replicas']} × {p_['layout']}, batch {p_['batch']}, {p_['ttft_ms']:.0f} ms)  "
              f"decode {d_['cards']} cards ({d_['replicas']} × {d_['layout']}, batch {d_['batch']})  "
              f"KV {k_['bytes_per_req'] / 2**20:.1f} MiB/req, {k_['t_ms']:.2f} ms (exposed {k_['exposed_ms']:.2f})")
        if p_.get("hetero"):
            print(f"    heterogeneous pools: prefill {p_['chip']} / {p_['mem_id']}  decode {d_['chip']} / {d_['mem_id']}")
        if kf := k_.get("fabric"):
            print(f"    KV fabric 「假设」: uplink factor {kf['leaf_factor']:.2f}, NIC busy with collectives {kf['u_coll']:.0%}, "
                  f"{kf['GBps_raw']:.1f} → {kf['GBps_eff']:.2f} GB/s per card"
                  + (f"; feedback: KV takes {kf['feedback']['u_kv']:.1%} of decode NICs → TPOT "
                     f"{kf['feedback']['tpot_ms_before']:.2f} → {kf['feedback']['tpot_ms_after']:.2f} ms"
                     + (f", prefill TTFT {kf['feedback']['ttft_ms_before']:.0f} → {kf['feedback']['ttft_ms_after']:.0f} ms"
                        if "ttft_ms_after" in kf["feedback"] else "")
                     if kf.get("feedback") else ""))
        print(f"    TTFT {pd['ttft_ms']:.0f} ms  TPOT {pd['tpot_ms']:.2f} ms  goodput {pd['goodput_per_card']:.1f} tok/s/card  "
              f"bottleneck {pd['bottleneck']}"
              + (f"  best split {pd['best_split']['prefill_cards']}P+{pd['best_split']['decode_cards']}D "
                 f"{pd['best_split']['goodput_per_card']:.1f}" if pd.get("best_split") else ""))
        print(f"    colocated {c_['cards']} cards: TTFT {c_['ttft_ms']:.0f} ms  TPOT {c_['tpot_ms']:.2f} ms "
              f"(effective {c_['tpot_eff_ms']:.2f})  goodput {c_['goodput_per_card']:.1f} tok/s/card")
        for w in pd["warnings"]:
            print("    ! " + w)
        if (L := pd.get("lengths")) and not L["plain"]:
            print(f"  lengths 「假设」 ({L['source']}): mean prompt {L['mean_prompt']:.0f} (cv {L['prompt_cv_eff']:.2f})  "
                  f"mean out {L['mean_out']:.0f} (cv {L['out_cv_eff']:.2f})  decode ctx {L['decode_ctx']}"
                  + (f"  prefix hit {L['prefix_hit']:.0%}" + ("" if L["prefix_on_decode"] else " (full KV hand-off)")
                     if L["prefix_hit"] else ""))
        if (pc := pd.get("prefix_cache")) and pc.get("tree"):          # 0.58 radix tree
            print(f"  prefix cache 「假设」 radix tree LRU (Che per node): levels "
                  + " → ".join(f"{L_} tok × {n_} (Zipf {a_:g})" for L_, n_, a_ in pc["tree"])
                  + f", {'affinity routing' if pc['affinity'] else 'random routing'}")
            for k, nm in (("prefill", "PD prefill"), ("decode", "PD decode"), ("coloc", "colocated")):
                x = pc[k]
                print(f"    {nm:10s} {x['replicas']} replicas × {x['capacity_tokens']:.0f} tok ({x['source']})  token hit "
                      f"{x['token_hit']:.1%}  P(depth ≥ k) " + " / ".join(f"{v:.0%}" for v in x["level_hit"])
                      + (f"  decode holds {x['holds_given_prefill_hit']:.1%} of the matched tokens" if k == "decode" else ""))
        elif pc := pd.get("prefix_cache"):
            print(f"  prefix cache 「假设」 {pc['policy']}: {pc['prefix_count']} prefixes × {pc['prefix_len']} tok, "
                  f"Zipf {pc['zipf']:g}, {'affinity routing' if pc['affinity'] else 'random routing'}")
            for k, nm in (("prefill", "PD prefill"), ("decode", "PD decode"), ("coloc", "colocated")):
                x = pc[k]
                print(f"    {nm:10s} {x['replicas']} replicas × {x['K']} prefixes ({x['capacity_GB']:.1f} GB / "
                      f"{x['footprint_MB']:.1f} MB each, {x['source']})  hit {x['hit']:.1%}"
                      + (f"  holds | prefill hit {x['holds_given_prefill_hit']:.1%}" if k == "decode" else ""))
        if (q := pd.get("queue")) and "modes" in q:
            print(f"  queueing at {q['lambda_rps']:.3g} req/s"
                  + (f" ({q['load']:.0%} of PD capacity)" if q.get("load") else "") + "  「假设」 Poisson, " + ("M/D/1" if (pd.get("lengths") or {}).get("source", "fixed") == "fixed" and not pd.get("prefix_cache") else "M/G/1")
                  + ", Erlang C")
            names = {"pd": "PD", "coloc_prefill_first": "colocated prefill-first", "coloc_chunked":
                     f"colocated chunked ({(q.get('chunk_profile') or {}).get('profile', 'fixed')} {q['chunk_tokens']} tok)"}
            for k, x in q["modes"].items():
                if not x["stable"]:
                    print(f"    {names[k]:<28} unstable: {x.get('why', '')}   SLO rate {x['slo_rate_rps']:.3g} req/s")
                    continue
                t = x["ttft_ms"]
                print(f"    {names[k]:<28} TTFT p50/p90/p99 {t['p50']:.0f}/{t['p90']:.0f}/{t['p99']:.0f} ms  "
                      f"TPOT mean/p90/p99 {x['tpot_mean_ms']:.1f}/{x['tpot_p90_ms']:.1f}/{x['tpot_p99_ms']:.1f} ms  "
                      f"max gap {x['itl_max_ms']:.0f} ms  SLO goodput {x['slo_goodput_per_card']:.1f} tok/s/card  "
                      f"stable ≤ {x['stable_rate_rps']:.3g} req/s")
            kvs = [(k, x["kv_cap"]) for k, x in q["modes"].items() if x.get("kv_cap")]
            if kvs:
                c0 = next((c for _, c in kvs if "admit" in c), kvs[0][1])   # an unstable mode carries no admit
                print(f"  decode KV capacity 「假设」 {c0['policy']}: {c0['capacity_tokens']} tok/replica "
                      f"({c0['source']}), mean running footprint {c0['footprint_tokens']:.0f} tok → "
                      f"{c0['slots_kv']} slots, admission {c0.get('admit', 'after_prefill')}"
                      + ((" (binds; admission wait included in TTFT and SLO goodput)" if c0.get("in_ttft") else
                          " (binds; admission wait reported here, not added to TTFT / TPOT / SLO goodput)")
                         if c0["binds"] else " (does not bind)"))
                for k, c in kvs:
                    if c["binds"] and q["modes"][k].get("stable"):
                        pol = c["policy"]
                        print(f"    {names[k]:<28} admission wait {c.get('slot_wait_mean_ms', 0):.0f} ms "
                              f"(P(wait) {c.get('p_wait', 0):.1%})"
                              + (f"  preemptions/req {c.get('preempt_per_req', 0):.3f}  re-prefill "
                                 f"{c.get('recompute_ms', 0):.0f} ms" if pol == "recompute" else "")
                              + (f"  preemptions/req {c.get('preempt_per_req', 0):.3f}  swap out+in "
                                 f"{2 * c.get('swap_ms', 0):.0f} ms @ {c.get('swap_GBps_card', 0):.0f} GB/s/card "
                                 f"({c.get('swap_source', '')})" if pol == "swap" else "")
                              + (f"  restore share {c['restore_share']:.1%} (slot hold x{c.get('slot_slowdown', 1):.3f})"
                                 if c.get("restore_share") else "")
                              + (f"  slot held through prefill {c['slot_hold_prefill_ms']:.0f} ms"
                                 if c.get("slot_hold_prefill_ms") else ""))
            for k, e in (q.get("energy") or {}).items():
                if e.get("J_per_token") is not None:
                    print(f"    {names[k]:<28} energy {e['J_per_token']:.4g} J/token  {e['tok_per_J'] or 0:.3g} tok/J"
                          + (f"  static {e['static_share']:.0%}" if e.get("static_share") else "")
                          + (f"  ({e['static_note']})" if e.get("static_note") else ""))
            if b := q.get("pd_slo_best_split"):
                print(f"    PD best split under SLO: {b['prefill_cards']}P+{b['decode_cards']}D "
                      f"{b['slo_goodput_per_card']:.1f} tok/s/card")
            if sim := q.get("sim"):
                print(f"  DES 「假设」 ({q.get('sim_basis', '')})")
                for k, sx in sim["modes"].items():
                    t, tp, it = sx["ttft_ms"], sx["tpot_ms"], sx["itl_max_ms"]
                    e = {kk: (v if v is not None else float("nan")) for kk, v in sx["err"].items()}
                    print(f"    DES {names[k]:<24} TTFT p50/p90/p99 {t['p50']:.0f}/{t['p90']:.0f}/{t['p99']:.0f} ms  "
                          f"TPOT mean/p90 {tp['mean']:.1f}/{tp['p90']:.1f} ms  max gap {it['p99']:.0f} ms"
                          f"  (err p90 TTFT {e.get('ttft_p90', float('nan')):+.0%}  TPOT {e.get('tpot_p90', float('nan')):+.0%}"
                          f"  gap {e.get('itl_max', float('nan')):+.0%})")
        elif q and q.get("error"):
            print("  queueing: " + q["error"])
        if ls := pd.get("layout_search"):
            print(f"  layout search 「假设」: {ls['candidates']} layouts{' (truncated)' if ls['truncated'] else ''}, "
                  f"{ls['pairs']} pairs on {ls['cards']} cards")
            for r in ls["rows"][:8]:
                slo = f"  SLO {r['slo_goodput_per_card']:.1f}" if "slo_goodput_per_card" in r else ""
                print(f"    P {r['prefill_layout']} ×{r['prefill_cards']}  D {r['decode_layout']} ×{r['decode_cards']}  "
                      f"{'batch '+str(r['decode_batch'])+'  ' if ls.get('decode_batch_searched') else ''}fluid {r['goodput_per_card']:.1f} tok/s/card ({r['bottleneck']}){slo}")
            if b := ls.get("best_slo"):
                print(f"    best under SLO: P {b['prefill_layout']} ×{b['prefill_cards']}  D {b['decode_layout']} "
                      f"×{b['decode_cards']}  {b['slo_goodput_per_card']:.1f} tok/s/card")
    elif pd:
        print("PD: " + pd["error"])
    for w in s["warnings"]:
        print("  ! " + w)
    return {}


def _bmark(r: dict) -> str:
    ok = r.get("budget_ok")
    return "OK" if ok is True else "?" if ok is None else "OVER " + ",".join(r.get("budget_violations", []))


def cmd_search(a) -> dict:
    body = _body(a, layout=False)
    body.update(cards=a.cards, objective=a.objective)
    out = api.api_layouts(body)
    if a.json:
        return out
    bud = "budget" in body
    _table([[r["layout"], r["batch"], r["tok_s_card"], r.get("goodput_card"), r["tpot_ms"], r["bound"],
             r["array_util"], r.get("ttft_ok")] + ([_bmark(r)] if bud else []) for r in out["rows"]],
           ["layout", "batch", "tok/s/card", "goodput/card", "TPOT ms", "bound", "util", "TTFT ok"]
           + (["budget"] if bud else []))
    return {}


def cmd_compare(a) -> dict:
    body = _body(a, layout=False)
    body.update(cards=a.cards, objective=a.objective)
    out = api.api_compare(body)
    if a.json:
        return out
    bud = "budget" in body
    _table([[r["mapping"], r["layout"], r["batch"], r["tok_s_card"], r.get("goodput_card"), r["bound"],
             r["array_util"], r.get("ttft_ok")] + ([_bmark(r)] if bud else []) for r in out["rows"]],
           ["mapping", "best layout", "batch", "tok/s/card", "goodput/card", "bound", "util", "TTFT ok"]
           + (["budget"] if bud else []))
    return {}


def cmd_stability(a) -> dict:
    body = _body(a, layout=False)
    body.update(cards=a.cards, objective=a.objective, include_mapping=a.include_mapping)
    out = api.api_stability(body)
    if a.json:
        return out
    print(f"top-1 {out['base_top']}  agree {out['agree']}/{len(out['cases'])}  "
          f"{'稳定 stable' if out['stable'] else '不稳定 unstable'}")
    for c in out["cases"]:
        print("  ", c)
    return {}


def cmd_models(a) -> dict:
    out = api.api_models()
    if a.json:
        return out
    _table([[m["id"], m["provenance"], m["coverage"] + (" 「架构代理」" if m["proxy_badge"] else "")
             + ((" · VLM 含视觉编码器" if m.get("vision") else " · VLM 视觉编码器未建模")
                if m.get("domain") == "vlm" else ""), m["dtype"],   # 0.61.4: as the Web badge
             m["params_B"], m["active_B"]] for m in out["models"]],
           ["id", "provenance", "coverage", "dtype", "params B", "active B"])
    print("\n暂未接入 v2（只列在目录中，不能评估；视频 Wan2.1 / CogVideoX 与蛋白质 ESM-2 已在上表中）:")
    _table([[o["id"], o["domain_label"], o["provider_label"], o["arch"]] for o in out["offline"]],
           ["id", "domain", "vendor", "arch"])
    return {}


def cmd_validate(a) -> dict:
    from .core.validation import v2_domain, v2_trends, v3_genz, v4_serving
    v2, v3, vd = v2_trends(), v3_genz(), v2_domain()
    v4 = None if getattr(a, "no_v4", False) else v4_serving()
    if a.json:
        return {"v2": v2, "v3": v3, "v2_domain": vd, "v4": v4}
    print("V2 trend bands (H100-like 「假设」)")
    _table([[r["check"], r["value"], f"[{r['lo']}, {r['hi']}]", r["ok"]] for r in v2], ["check", "value", "band", "ok"])
    print("\nV2 video / protein (workload + FLOP sanity, no hardware calibration)")
    _table([[r["check"], r["value"], f"[{r['lo']}, {r['hi']}]", r["ok"], r["note"]] for r in vd],
           ["check", "value", "band", "ok", "note"])
    print("\nV3 GenZ reference (Llama-3.1-8B decode)")
    _table([[r["mem_GBps"], r["batch"], r["ctx"], r["mapping"], r["tpot_ms"], r["ours_ms"], r["ratio"],
             r["comparable"]] for r in v3], ["mem GB/s", "batch", "ctx", "mapping", "GenZ ms", "ours ms", "ratio",
                                              "comparable"])
    if v4 is not None:
        print("\nV4 serving: closed-form queueing vs request-level DES (Qwen3-8B 1P HBM3E TP2, PD 2+6; "
              "err = (closed − DES)/DES, > 0 = closed form pessimistic; full grid: scripts/v4_serving.py, "
              "accel_dse/data/v4_serving.json)")
        _table([[r["scenario"], r["mode"], r["metric"], r["sim"], r["ana"], f"{r['err']:+.0%}" if r["err"] == r["err"] else "n/a",
                 f"±{r['band']:.0%}", r["ok"]] for r in v4],
               ["scenario", "mode", "metric", "DES", "closed", "err", "band", "ok"])
    print("\nV5 silicon: n/a (no NPU exists — design guidance only)")
    return {}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="accel-dse", description=f"accel_dse {__version__} (core v2)")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="web UI + JSON API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    m = sub.add_parser("models", help="list models with provenance / coverage / dtype labels")
    m.add_argument("--json", action="store_true")
    e = sub.add_parser("eval", help="evaluate one scenario")
    _scenario_args(e)
    e.add_argument("--best-batch", action="store_true", help="largest batch meeting the TPOT SLO")
    e.add_argument("--power-cap", action="store_true",
                   help="0.190: cap sustained throughput at --budget-power-W, else --tdp-W (0.323: the energy DSE's "
                        "rule), opt-in")
    e.add_argument("--body", dest="body_file", default=None, metavar="FILE",
                   help="0.323: a whole /api/eval body (chip_preset, scenario, energy, budget, cooling, power_scope, tco, "
                        "power_cap ...) evaluated as-is — the same numbers as the API / UI / static build; other flags "
                        "are then ignored except --json")
    for name, helptext in (("search", "rank layouts for N cards"), ("compare", "best layout per mapping"),
                           ("stability", "ranking stability under assumption perturbations")):
        x = sub.add_parser(name, help=helptext)
        _scenario_args(x, layout=False)
        x.add_argument("--cards", type=int, default=8)
        x.add_argument("--objective", default="decode", choices=["decode", "goodput"])
        if name == "stability":
            x.add_argument("--include-mapping", action="store_true")
    d = sub.add_parser("d2d", help="list the selectable die-to-die (D2D) grades (0.50)")
    d.add_argument("--json", action="store_true")
    iv = sub.add_parser("insight-vec", help="Vector ALU and SFU sizing for one scenario")
    _scenario_args(iv)
    iv.add_argument("--no-phases", dest="no_phases", action="store_true",
                    help="skip the other phase (prefill or decode) floor summary")
    ip = sub.add_parser("insight-parallel", help="TP/PP/EP scaling and scale-up link bandwidth for one scenario")
    _scenario_args(ip)
    ip.add_argument("--n-chips", dest="n_chips", type=int, default=None,
                    help="chips in the topology sweep (default: scenario cards, or 8)")
    ip.add_argument("--max-chips", dest="max_chips", type=int, default=None,
                    help="cap on n_chips and chip_counts (default 16)")
    ip.add_argument("--chip-counts", dest="chip_counts", default=None,
                    help="comma-separated chip counts (default 1,2,4,8,16 plus n_chips)")
    ip.add_argument("--bw-scales", dest="bw_scales", default=None,
                    help="comma-separated link.GBps multipliers (default 0.25,0.5,1,2,4)")
    ip.add_argument("--topology", default=None, metavar="TP,PP,EP",
                    help="tp,pp,ep used for the bandwidth sweep (default: best throughput)")
    isl = sub.add_parser("insight-sla", help="serving SLA goodput frontier and batch size for one scenario")
    _scenario_args(isl)
    isl.add_argument("--max-tpot-ms", dest="max_tpot_ms", type=float, default=None,
                     help="decode TPOT cap in ms (default 35)")
    isl.add_argument("--max-ttft-ms", dest="max_ttft_ms", type=float, default=None,
                     help="prefill TTFT cap in ms (default: no TTFT cap)")
    isl.add_argument("--max-batch", dest="max_batch", type=int, default=None,
                     help="largest batch the bisection may return (default 1024)")
    isl.add_argument("--batches", default=None,
                     help="comma-separated batch sizes (default powers of two through 512, capped at max-batch)")
    isl.add_argument("--tpot-targets", dest="tpot_targets_ms", default=None,
                     help="comma-separated TPOT targets in ms (default 5,10,20,35,50,100 plus max-tpot-ms)")
    isl.add_argument("--prompt-regimes", dest="prompt_regimes", default=None,
                     help="comma-separated prompt lengths (default 1024,8192,32768 plus the scenario prompt)")
    iq = sub.add_parser("insight-quant", help="quantization and precision tradeoff for one scenario")
    _scenario_args(iq)
    iq.add_argument("--presets", default=None,
                    help="comma-separated preset names (default BF16,W8A8-FP8,W8A8-INT8,W8A16,W4A16,W4A8-FP8,W4A4-FP4)")
    iq.add_argument("--compute-ratios", dest="compute_ratios", default=None,
                    help="comma-separated low-precision TOPS multipliers (default 1,1.5,2,3,4)")
    iq.add_argument("--compute-preset", dest="compute_preset", default=None,
                    help="preset used for the compute-ratio sweep (default W8A8-FP8)")
    iq.add_argument("--kv-dtypes", default=None,
                    help="comma-separated KV dtypes (default bf16,fp8,int8)")
    iq.add_argument("--ctx-points", default=None,
                    help="comma-separated decode context lengths (default 4096,16384,32768,65536,131072)")
    iq.add_argument("--speedup-pct", dest="speedup_pct", type=float, default=None,
                    help="KV speedup threshold in percent (default 10)")
    isp = sub.add_parser("insight-spec", help="speculative decoding and MTP acceleration for one scenario")
    _scenario_args(isp)
    isp.set_defaults(model="qwen3.8-27b")
    isp.add_argument("--draft-lengths", dest="draft_lengths", default=None,
                     help="comma-separated draft lengths (default 1,2,3,4,6,8)")
    isp.add_argument("--acceptance-rates", dest="acceptance_rates", default=None,
                     help="comma-separated acceptance rates in (0, 1] (default 0.4,0.55,0.7,0.85)")
    isp.add_argument("--accept-model", dest="accept_model", default=None,
                     help="iid|chain|rank|indep|tree (default chain)")
    isp.add_argument("--batch-sizes", dest="batch_sizes", default=None,
                     help="comma-separated batch sizes (default 1,2,4,8,16,32,64,128)")
    isp.add_argument("--reference-accept", dest="reference_accept", type=float, default=None,
                     help="acceptance rate used for the batch curve and the optimal point (default scenario spec_accept)")
    ipd = sub.add_parser("insight-pd", help="prefill-decode disaggregation ratio sizing for one scenario")
    _scenario_args(ipd)
    ipd.add_argument("--total-chips", dest="total_chips", type=int, default=None,
                     help="total cards in the PD / colocated pool (default 8)")
    ipd.add_argument("--total-instances", dest="total_instances", type=int, default=None,
                     help="total replicas; converted with the decode layout card count")
    ipd.add_argument("--pd-ratios", dest="pd_ratios", default=None,
                     help="comma-separated prefill:decode instance splits (default: every feasible split)")
    ipd.add_argument("--prefill-shares", dest="prefill_shares", default=None,
                     help="comma-separated prefill instance shares in (0, 1)")
    ipd.add_argument("--kv-bw-gbps-list", dest="kv_bw_gbps_list", default=None,
                     help="comma-separated KV transfer GB/s values (default 25,50,100,200,400)")
    ipd.add_argument("--prompt-lens", dest="prompt_lens", default=None,
                     help="comma-separated prompt lengths (default 512,2048,8192,32768 plus the scenario prompt)")
    isr = sub.add_parser("insight-sram", help="on-chip SRAM capacity, port bandwidth and dataflow hierarchy for one scenario")
    _scenario_args(isr)
    isr.add_argument("--sram-scales", dest="sram_scales", default=None,
                     help="comma-separated SRAM capacity multipliers of the chip baseline (default 0.25,0.5,1,2,4,8)")
    isr.add_argument("--sram-mib-list", dest="sram_mib_list", default=None,
                     help="comma-separated SRAM capacities in MiB (alternative to --sram-scales)")
    isr.add_argument("--bw-scales", dest="bw_scales", default=None,
                     help="comma-separated SRAM-port bandwidth multipliers (default 0.25,0.5,1,2,4)")
    isr.add_argument("--batches", default=None,
                     help="comma-separated batch sizes for the workload crossover (default 1,4,8,16,32)")
    isr.add_argument("--seq-lens", dest="seq_lens", default=None,
                     help="comma-separated sequence lengths for the workload crossover (default 512,2048,8192)")
    ipt = sub.add_parser("insight-power-tco", help="power, energy efficiency and TCO cost insight for one scenario")
    _scenario_args(ipt)
    ipt.add_argument("--batches", default=None,
                     help="comma-separated batch sizes (default 1,2,4,8,16,32,64 plus the scenario batch)")
    ipt.add_argument("--freq-scales", dest="freq_scales", default=None,
                     help="comma-separated clock multipliers of the chip baseline (default 0.5,0.75,1,1.25)")
    ipt.add_argument("--freq-ghz-list", dest="freq_ghz_list", default=None,
                     help="comma-separated clocks in GHz (alternative to --freq-scales)")
    ipt.add_argument("--power-caps", dest="power_caps", default=None,
                     help="comma-separated per-card power caps in W (optional)")
    ipt.add_argument("--max-tpot-ms", dest="max_tpot_ms", type=float, default=None,
                     help="optional decode TPOT SLA in ms for the energy / cost knee")
    ipt.add_argument("--max-ttft-ms", dest="max_ttft_ms", type=float, default=None,
                     help="optional prefill TTFT SLA in ms for the energy / cost knee")
    ipt.add_argument("--energy-preset", dest="energy_preset", default=None,
                     help="energy preset (default tpuv4i_7nm)")
    ipt.add_argument("--usd-per-kWh", dest="usd_per_kWh", type=float, default=None,
                     help="electricity price in $/kWh (TCO preset default if omitted)")
    ipt.add_argument("--life-years", dest="life_years", type=float, default=None,
                     help="amortization years (TCO preset default if omitted)")
    ipt.add_argument("--util", dest="util", type=float, default=None,
                     help="datacenter utilisation in (0, 1] (TCO preset default if omitted)")
    icx = sub.add_parser("insight-context", help="long-context and attention-architecture scaling for one scenario")
    _scenario_args(icx)
    icx.add_argument("--prompt-lens", dest="prompt_lens", default=None,
                     help="comma-separated context lengths (default 2048 .. 262144 plus the scenario prompt)")
    icx.add_argument("--compare-models", dest="compare_models", default=None,
                     help="comma-separated catalog model ids for GQA / MLA / hybrid comparison")
    icx.add_argument("--compare", action="store_true",
                     help="compare default GQA, MLA and hybrid catalog models on the same chip and grid")
    icx.add_argument("--max-tpot-ms", dest="max_tpot_ms", type=float, default=None,
                     help="optional decode TPOT SLA in ms for the context ceiling")
    icx.add_argument("--max-ttft-ms", dest="max_ttft_ms", type=float, default=None,
                     help="optional prefill TTFT SLA in ms for the context ceiling")
    imoe = sub.add_parser("insight-moe", help="MoE expert parallelism, All-to-All communication and load imbalance")
    _scenario_args(imoe)
    imoe.set_defaults(model="qwen3-30b-a3b")
    imoe.add_argument("--n-chips", dest="n_chips", type=int, default=None,
                      help="chips in the (tp, ep) sweep (default: scenario cards, or 8)")
    imoe.add_argument("--max-chips", dest="max_chips", type=int, default=None,
                      help="cap on n_chips (default 16)")
    imoe.add_argument("--tp-ep-grid", dest="tp_ep_grid", default=None,
                      help="comma-separated tp:ep pairs (default: every factorization of n-chips)")
    imoe.add_argument("--batches", default=None,
                      help="comma-separated decode batch sizes (default 1,4,16,32,64,128,256)")
    imoe.add_argument("--bw-scales", dest="bw_scales", default=None,
                      help="comma-separated link.GBps multipliers (default 0.25,0.5,1,2,4)")
    imoe.add_argument("--skews", default=None,
                      help="comma-separated serving.moe_skew levels (default 1,1.25,1.5,2,4)")
    iomni = sub.add_parser("insight-omni", help="multimodal vision / audio tower and Omni pipeline insight")
    _scenario_args(iomni)
    iomni.set_defaults(model="qwen3-vl-8b")
    iomni.add_argument("--image-counts", dest="image_counts", default=None,
                       help="comma-separated image counts (default 0,1,2,4,8,16,32 plus the scenario images)")
    iomni.add_argument("--resolutions", default=None,
                       help="comma-separated sides or WxH (default 448,768,1024,1280 plus the scenario size)")
    iomni.add_argument("--audio-seconds", dest="audio_seconds", default=None,
                       help="comma-separated audio durations in seconds (default 0,1,5,10,30 plus the scenario audio_s)")
    iomni.add_argument("--compare-models", dest="compare_models", default=None,
                       help="comma-separated catalog VLM / Omni model ids")
    iomni.add_argument("--compare", action="store_true",
                       help="compare default catalog VLM / Omni models on the same chip and workload")
    iomni.add_argument("--max-tpot-ms", dest="max_tpot_ms", type=float, default=None,
                       help="optional decode TPOT SLA in ms for the image ceiling")
    iomni.add_argument("--max-ttft-ms", dest="max_ttft_ms", type=float, default=None,
                       help="optional prefill TTFT SLA in ms for the image ceiling")
    igen = sub.add_parser("insight-gen", help="diffusion / DiT image and video generation insight")
    _scenario_args(igen)
    igen.set_defaults(model="wan2.1-14b")
    igen.add_argument("--steps-grid", dest="steps_grid", default=None,
                      help="comma-separated denoise steps (default 4,8,12,20,30,50 plus the scenario steps)")
    igen.add_argument("--tp-grid", dest="tp_grid", default=None,
                      help="comma-separated TP degrees (default 1,2,4,8 plus the scenario TP)")
    igen.add_argument("--cfg-grid", dest="cfg_grid", default=None,
                      help="comma-separated CFG forwards per step (default 1,2 plus the scenario CFG)")
    igen.add_argument("--batches", default=None,
                      help="comma-separated batch sizes (default 1,2,4,8 plus the scenario batch)")
    igen.add_argument("--resolutions", default=None,
                      help="comma-separated sides or WxH (default image 512,768,1024 or video 832x480,1280x720)")
    igen.add_argument("--compare-models", dest="compare_models", default=None,
                      help="comma-separated catalog gen model ids")
    igen.add_argument("--compare", action="store_true",
                      help="compare default catalog image and video DiT models on the same chip and config")
    igen.add_argument("--target-latency-s", dest="target_latency_s", type=float, default=None,
                      help="optional generation latency SLA in seconds for the step ceiling")
    ichip = sub.add_parser("insight-chip", help="cross-accelerator fleet benchmark and Pareto frontier")
    _scenario_args(ichip, layout=False)
    ichip.set_defaults(model="qwen3-32b")
    ichip.add_argument("--chips", default=None,
                       help="comma-separated fleet chip ids (default curated cross-vendor fleet)")
    ichip.add_argument("--fleet", default=None, choices=["all", "default"],
                       help="all = every catalog fleet chip; default = curated fleet")
    ichip.add_argument("--tp", dest="tp_fleet", default="auto",
                       help="auto (minimum HBM-fitting power-of-two) or a fixed integer TP")
    ichip.add_argument("--dtype", default=None,
                       help="optional weight / activation / KV format (bf16, fp16, fp8, int8, int4, nvfp4, mxfp4)")
    ichip.add_argument("--prompt-len", dest="prompt_len", type=int, default=None,
                       help="prompt length (default: scenario prompt / ctx)")
    ichip.add_argument("--gen-len", dest="gen_len", type=int, default=None,
                       help="generated tokens (default: scenario out_len)")
    ichip.add_argument("--ttft-sla-s", dest="ttft_sla_s", type=float, default=None,
                       help="optional prefill TTFT SLA in seconds")
    ichip.add_argument("--tpot-sla-ms", dest="tpot_sla_ms", type=float, default=None,
                       help="optional decode TPOT SLA in milliseconds")
    ichip.add_argument("--reference-chip", dest="reference_chip", default=None,
                       help="chip id used as the relative comparison baseline")
    ibio = sub.add_parser("insight-bio", help="Bio-AI protein folding and genomics sequence-length scaling")
    _scenario_args(ibio)
    ibio.set_defaults(model="boltz-1")
    ibio.add_argument("--lengths", default=None,
                      help="comma-separated sequence / residue / window lengths (protein default 128..1024, genomics 2048..32768)")
    ibio.add_argument("--tp-grid", dest="tp_grid", default=None,
                      help="comma-separated TP degrees (default 1,2,4,8 plus the scenario TP)")
    ibio.add_argument("--sp-grid", dest="sp_grid", default=None,
                      help="comma-separated DAP / SP degrees (default 1,2,4,8 plus the scenario SP)")
    ibio.add_argument("--batches", default=None,
                      help="comma-separated batch sizes (default 1,2,4,8 plus the scenario batch)")
    ibio.add_argument("--compare-models", dest="compare_models", default=None,
                      help="comma-separated catalog protein / genomics model ids")
    ibio.add_argument("--compare", action="store_true",
                      help="compare default catalog Bio-AI models on the same chip and config")
    ibio.add_argument("--target-latency-s", dest="target_latency_s", type=float, default=None,
                      help="optional fold / window latency SLA in seconds for the length ceiling")
    ibio.add_argument("--dtype", default=None,
                      help="optional weight / activation format (bf16, fp16, fp8, int8, int4, nvfp4, mxfp4)")
    iroof = sub.add_parser("insight-roofline", help="hardware spec sensitivity and operator roofline insight")
    _scenario_args(iroof)
    iroof.set_defaults(model="qwen3-32b")
    iroof.add_argument("--dtype", default=None,
                       help="optional weight / activation / KV format (bf16, fp16, fp8, int8, int4, nvfp4, mxfp4)")
    iroof.add_argument("--prompt-len", dest="prompt_len", type=int, default=None,
                       help="prompt length (default: scenario prompt / ctx)")
    iroof.add_argument("--gen-len", dest="gen_len", type=int, default=None,
                       help="generated tokens (default: scenario out_len)")
    iroof.add_argument("--multipliers", default=None,
                       help="comma-separated hardware multipliers (default 0.5,1,1.5,2,4)")
    iroof.add_argument("--axes", default=None,
                       help="comma-separated axes (compute,hbm_bw,interconnect,vector,sram)")
    ibatch = sub.add_parser("insight-batch", help="batching, concurrency and continuous-batching goodput insight")
    _scenario_args(ibatch)
    ibatch.set_defaults(model="qwen3-32b")
    ibatch.add_argument("--dtype", default=None,
                        help="optional weight / activation / KV format (bf16, fp16, fp8, int8, int4, nvfp4, mxfp4)")
    ibatch.add_argument("--kv-dtype", dest="kv_dtype", default=None,
                        help="optional KV format (bf16, fp16, fp8, int8, int4)")
    ibatch.add_argument("--prompt-len", dest="prompt_len", type=int, default=None,
                        help="prompt length (default 2048)")
    ibatch.add_argument("--decode-len", dest="decode_len", type=int, default=None,
                        help="generated tokens (default 512)")
    ibatch.add_argument("--batch-sizes", dest="batch_sizes", default=None,
                        help="comma-separated batch sizes (default 1,2,4,8,16,32,64,128,256)")
    ibatch.add_argument("--chunk-sizes", dest="chunk_sizes", default=None,
                        help="comma-separated prefill chunk sizes (default 512,1024,2048,4096)")
    ibatch.add_argument("--max-ttft-ms", dest="max_ttft_ms", type=float, default=None,
                        help="prefill TTFT SLA in milliseconds (default 2000)")
    ibatch.add_argument("--max-tpot-ms", dest="max_tpot_ms", type=float, default=None,
                        help="decode TPOT SLA in milliseconds (default 50)")
    iprefix = sub.add_parser("insight-prefix", help="prefix caching, KV-cache hit-rate and multi-turn session reuse insight")
    _scenario_args(iprefix)
    iprefix.set_defaults(model="qwen3-32b")
    iprefix.add_argument("--dtype", default=None,
                         help="optional weight / activation / KV format (bf16, fp16, fp8, int8, int4, nvfp4, mxfp4)")
    iprefix.add_argument("--kv-dtype", dest="kv_dtype", default=None,
                         help="optional KV format (bf16, fp16, fp8, int8, int4)")
    iprefix.add_argument("--prompt-len", dest="prompt_len", type=int, default=None,
                         help="prompt length (default 4096)")
    iprefix.add_argument("--decode-len", dest="decode_len", type=int, default=None,
                         help="generated tokens (default 256)")
    iprefix.add_argument("--hit-rates", dest="hit_rates", default=None,
                         help="comma-separated prefix-cache hit rates in [0.0, 0.99] (default 0,0.25,0.5,0.75,0.9,0.95)")
    iprefix.add_argument("--host-dram-gb", dest="host_dram_gb", type=float, default=None,
                         help="host DRAM capacity in GiB (default 512)")
    iprefix.add_argument("--host-bw-gb-s", dest="host_bw_gb_s", type=float, default=None,
                         help="host DRAM / PCIe bandwidth in GB/s (default 64 for PCIe Gen5 x16)")
    iprefix.add_argument("--nvme-bw-gb-s", dest="nvme_bw_gb_s", type=float, default=None,
                         help="NVMe bandwidth in GB/s (default 14 for Gen5 NVMe)")
    ik = sub.add_parser("insight-kv", help="KV-cache and context-length scaling for one scenario")
    _scenario_args(ik)
    ik.add_argument("--ctx-points", default=None,
                    help="comma-separated decode context lengths (default 512 .. 131072)")
    ik.add_argument("--kv-dtypes", default=None,
                    help="comma-separated KV dtypes (default bf16,fp16,fp8,int8,int4)")
    v = sub.add_parser("validate", help="V2 trend bands + V3 GenZ comparison + V4 serving (closed form vs DES)")
    v.add_argument("--no-v4", dest="no_v4", action="store_true", help="skip the V4 serving DES subset (≈ 15 s)")
    v.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "serve":
        from .serve import run_server
        run_server(a.host, a.port)
        return 0
    fn = {"models": cmd_models, "eval": cmd_eval, "search": cmd_search, "compare": cmd_compare,
          "stability": cmd_stability, "validate": cmd_validate, "d2d": cmd_d2d,
          "insight-vec": cmd_insight_vec, "insight-kv": cmd_insight_kv,
          "insight-parallel": cmd_insight_parallel, "insight-sla": cmd_insight_sla,
          "insight-quant": cmd_insight_quant, "insight-spec": cmd_insight_spec,
          "insight-pd": cmd_insight_pd, "insight-sram": cmd_insight_sram,
          "insight-power-tco": cmd_insight_power_tco,
          "insight-context": cmd_insight_context,
          "insight-moe": cmd_insight_moe,
          "insight-omni": cmd_insight_omni,
          "insight-gen": cmd_insight_gen,
          "insight-chip": cmd_insight_chip,
          "insight-bio": cmd_insight_bio,
          "insight-roofline": cmd_insight_roofline,
          "insight-batch": cmd_insight_batch,
          "insight-prefix": cmd_insight_prefix}[a.cmd]
    try:
        out = fn(a)
    except api.ApiError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    if out:
        print(json.dumps(api.clean(out), ensure_ascii=False, indent=1, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
