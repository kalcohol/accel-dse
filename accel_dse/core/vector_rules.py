"""Shared silu(gate)*up product rules.

Phase A (0.480) freezes new ``vec_kind`` string literals for SwiGLU and
RMSNorm-style product billing. A new HF family extends an allowlist below
or adds a rule id to ``RULES``. It does not add a ``vec_kind`` literal, a
``_tag_*_swiglu_vectors`` function, or an ``ir.py`` elif on a new kind.

Phase B (0.481) folds the hand-written validators named by ``LEGACY_TAGGERS``
into ``AllowRow.predicate``. One dispatcher walks ``TAG_ORDER``. The two
order slots stay hand-written. Do not add another nested swiglu tagger.

Phase C (0.517) bills two or more existing rule ids through
``Layer.product_rules``. ``product_rule`` stays the single-rule field.
A bound kind still places norms. When ``product_rule`` is empty and
``product_rules`` is set, the tuple selects the product sites and the
binding is kept for kind-specific reject text. ``UNBOUND_PRODUCT_RULES``
is not that table. Do not add a ``vec_kind`` or a ``RULES`` id.

Catalog rows stay on ``EXTRA_TAIL``. Moving a row into the front 60 is a
separate fingerprint rebaseline. A changelog may say the fingerprints are
unchanged only after the stage fingerprint, the default pipe fingerprint,
and that version's declared KPI list have all been re-run and are green.

``TAG_ORDER`` is the required ``from_release`` order for this cluster.
``kimi_situ`` and the Llama-3 tagger are order slots between ``qwen35_moe``
and ``muse_swiglu``. They are not silu product rules. The silu allowlists
are disjoint. Carbon, Qwen, Whisper, and the 0.458 ERNIE dense tagger stay
outside this list and still run first.
"""

from __future__ import annotations

from dataclasses import dataclass


RULE_DENSE = "dense_silu_product"
RULE_ROUTED_GATED = "routed_gated_silu_product"
RULE_ROUTED_PLAIN = "routed_plain_silu_product"
RULE_ROUTED_LATENT = "routed_latent_silu_product"
RULE_ROUTED_VISION = "routed_vision_silu_product"
RULE_ROUTED_SHARED_ONE = "routed_shared_one_silu_product"
RULE_SHARED_POSITIVE = "shared_positive_silu_product"
RULE_SHARED_ONE = "shared_one_silu_product"

_DEFAULT_DENSE = "dense silu product is not gate_up then down"
_DEFAULT_EXPERT = "routed silu product is not swiglu"
_DEFAULT_SHARED = "shared silu product is not swiglu"


@dataclass(frozen=True)
class ProductRule:
    """One insertion site for silu(gate)*up.

    ``dense`` inserts ``act`` then ``mlp_mul`` between fused gate_up and down.
    ``expert`` moves ``expert_act`` (or ``expert_b.act``) to before down and
    inserts ``mlp_mul`` on the useful token-expert pairs.
    ``shared`` inserts ``mlp_mul`` on every token after ``shared_gate_up``.
    Shared SiLU stays unbilled. Widths are the published intermediate width,
    not the fused gate_up rows and not the padded GEMM rows.
    """

    rule_id: str
    dense: bool = False
    expert: bool = False
    expert_fmt: str = "act"
    expert_profile: str = ""
    shared: bool = False
    shared_profile: str = ""
    shared_linear: str = "shared_gate_up"
    dense_message: str = _DEFAULT_DENSE
    expert_message: str = _DEFAULT_EXPERT
    shared_message: str = _DEFAULT_SHARED


RULES: dict[str, ProductRule] = {
    RULE_DENSE: ProductRule(RULE_DENSE, dense=True),
    RULE_ROUTED_GATED: ProductRule(
        RULE_ROUTED_GATED, expert=True, expert_profile="gated"),
    RULE_ROUTED_PLAIN: ProductRule(
        RULE_ROUTED_PLAIN, expert=True, expert_profile="plain"),
    RULE_ROUTED_LATENT: ProductRule(
        RULE_ROUTED_LATENT, expert=True, expert_fmt="expert_role",
        expert_profile="latent"),
    RULE_ROUTED_VISION: ProductRule(
        RULE_ROUTED_VISION, expert=True, expert_profile="vision"),
    RULE_ROUTED_SHARED_ONE: ProductRule(
        RULE_ROUTED_SHARED_ONE, expert=True, expert_profile="shared_one"),
    RULE_SHARED_POSITIVE: ProductRule(
        RULE_SHARED_POSITIVE, shared=True, shared_profile="positive"),
    RULE_SHARED_ONE: ProductRule(
        RULE_SHARED_ONE, shared=True, shared_profile="one"),
}


@dataclass(frozen=True)
class KindBinding:
    """A frozen ``vec_kind`` bound to one or more rule ids.

    The kind string is not an extension point. Messages stay kind-specific
    so a bad geometry still raises the historical text.
    """

    vec_kind: str
    rule_ids: tuple[str, ...]
    dense_message: str = ""
    expert_message: str = ""
    shared_message: str = ""
    dense_forbidden: str = ""


def _bind(kind: str, rule_ids: tuple[str, ...], **kwargs: str) -> KindBinding:
    return KindBinding(kind, rule_ids, **kwargs)


_DENSE = (RULE_DENSE,)
_PLAIN = (RULE_ROUTED_PLAIN,)

# Kinds whose dense MLP is the carbon / exaone silu product. Exaone is not
# in the pre-norm carbon set: its norms stay post-attention / post-FFN.
CARBON_DENSE_KINDS = frozenset({
    "carbon_llama", "carbon_qwen", "qwen3vl_text", "granite", "qwen3",
    "step_audio", "mistral_small", "qwen2_text",
})

_CARBON_MESSAGE = {
    "qwen3vl_text": "qwen3-vl mlp is not gate_up then down",
    "exaone4": "exaone4 mlp is not gate_up then down",
    "granite": "granite mlp is not gate_up then down",
    "qwen3": "qwen3 mlp is not gate_up then down",
    "step_audio": "step audio mlp is not gate_up then down",
    "mistral_small": "mistral small mlp is not gate_up then down",
    "qwen2_text": "qwen2 text mlp is not gate_up then down",
}


def _carbon_binding(kind: str) -> KindBinding:
    return _bind(kind, _DENSE, dense_message=_CARBON_MESSAGE.get(
        kind, "carbon mlp is not gate_up then down"))


_KIND_LIST: tuple[KindBinding, ...] = (
    *(_carbon_binding(k) for k in (
        "carbon_llama", "carbon_qwen", "qwen3vl_text", "granite", "qwen3",
        "step_audio", "mistral_small", "qwen2_text")),
    _carbon_binding("exaone4"),
    _bind("seed_swiglu", _DENSE,
          dense_message="seed swiglu mlp is not gate_up then down"),
    _bind("olmo3_swiglu", _DENSE,
          dense_message="olmo3 swiglu mlp is not gate_up then down"),
    _bind("jais3_swiglu", _DENSE,
          dense_message="jais3 swiglu mlp is not gate_up then down"),
    _bind("ernievl_swiglu", (RULE_DENSE, RULE_ROUTED_VISION),
          dense_message="ernievl swiglu mlp is not gate_up then down",
          expert_message="ernievl swiglu expert is not swiglu"),
    _bind("qwen35_moe", (RULE_ROUTED_GATED, RULE_SHARED_POSITIVE),
          expert_message="qwen35 moe expert is not swiglu",
          shared_message="qwen35 moe shared expert is not swiglu"),
    _bind("muse_swiglu", (RULE_ROUTED_LATENT,),
          expert_message="muse swiglu expert is not latent swiglu"),
    _bind("mixtral_swiglu", _PLAIN,
          expert_message="mixtral swiglu expert is not swiglu"),
    _bind("minimax_swiglu", _PLAIN,
          expert_message="minimax swiglu expert is not swiglu"),
    _bind("ernie300_swiglu", _PLAIN,
          expert_message="ernie300 swiglu expert is not swiglu",
          dense_forbidden="ernie300 swiglu layer is not moe"),
    _bind("glm5_swiglu", (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
          dense_message="glm5 swiglu mlp is not gate_up then down",
          expert_message="glm5 swiglu expert is not swiglu",
          shared_message="glm5 swiglu shared expert is not swiglu"),
)

BINDINGS: dict[str, KindBinding] = {b.vec_kind: b for b in _KIND_LIST}

# Frozen product kinds. Structure-domain kinds and situ / gelu kinds are
# not in this set. Do not add a key.
FROZEN_PRODUCT_KINDS = frozenset(BINDINGS)


def _expert_fail(profile: str, ffn: object) -> bool:
    gated = bool(getattr(ffn, "gated"))
    latent = getattr(ffn, "latent")
    n_shared = getattr(ffn, "n_shared")
    d_shared = getattr(ffn, "d_shared")
    d_ff = getattr(ffn, "d_ff")
    n_experts_b = getattr(ffn, "n_experts_b")
    d_expert_b = getattr(ffn, "d_expert_b")
    zero = getattr(ffn, "zero_experts")
    groups = getattr(ffn, "groups")
    role = getattr(ffn, "expert_role")
    if profile == "gated":
        return not gated
    if profile == "latent":
        return (not gated) or latent <= 0 or bool(n_shared)
    if profile == "plain":
        return bool(
            (not gated) or latent or n_shared or d_shared or d_ff
            or n_experts_b or d_expert_b or zero or groups or role)
    if profile == "vision":
        return bool(
            (not gated) or latent or n_shared or d_shared or d_ff
            or (not n_experts_b) or (not d_expert_b) or zero or groups or role)
    if profile == "shared_one":
        return bool(
            (not gated) or latent or n_shared != 1 or (not d_shared)
            or d_ff or n_experts_b or d_expert_b or zero or groups or role)
    raise KeyError(profile)


def _shared_fail(profile: str, ffn: object) -> bool:
    gated = bool(getattr(ffn, "gated"))
    n_shared = getattr(ffn, "n_shared")
    d_shared = getattr(ffn, "d_shared")
    if profile == "positive":
        return (not gated) or (not n_shared) or (not d_shared)
    if profile == "one":
        return (not gated) or n_shared != 1 or (not d_shared)
    raise KeyError(profile)


def resolve(vec_kind: str, product_rule: str = "",
            product_rules: tuple[str, ...] = ()) -> tuple[tuple[ProductRule, ...], KindBinding | None]:
    """A bound kind places the norms. Product sites follow ``product_rules``
    when that tuple is set and ``product_rule`` is empty.

    ``product_rule`` is the single-rule field. ``product_rules`` is the
    multi-rule field. When both are set, or when only the kind is bound,
    the kind's rules win. The binding is still returned with a product
    tuple so kind-specific reject text stays available. An unknown rule
    id is a caller error. An empty rule and an unbound kind select the
    historical tail (activation after down, no ``mlp_mul``).
    """
    binding = BINDINGS.get(vec_kind)
    if binding is not None and not (product_rules and not product_rule):
        return tuple(RULES[i] for i in binding.rule_ids), binding
    if product_rule and product_rules:
        raise ValueError("product_rule and product_rules are both set")
    if product_rules:
        if len(product_rules) < 2:
            raise ValueError("product_rules needs at least two rules")
        if len(set(product_rules)) != len(product_rules):
            raise ValueError("product_rules has a duplicate")
        out = []
        for rule_id in product_rules:
            rule = RULES.get(rule_id)
            if rule is None:
                raise ValueError(f"unknown product rule {rule_id}")
            out.append(rule)
        return tuple(out), binding
    if product_rule:
        rule = RULES.get(product_rule)
        if rule is None:
            raise ValueError(f"unknown product rule {product_rule}")
        return (rule,), None
    return (), None


def dense_message(vec_kind: str, product_rule: str = "",
                  product_rules: tuple[str, ...] = ()) -> str | None:
    """Reject-message when this layer inserts the dense silu product.

    ``None`` means this layer does not use that emitter.
    """
    rules, binding = resolve(vec_kind, product_rule, product_rules)
    if not any(r.dense for r in rules):
        return None
    if binding is not None and binding.dense_message:
        return binding.dense_message
    for rule in rules:
        if rule.dense:
            return rule.dense_message
    return None


def dense_forbidden(vec_kind: str, product_rule: str = "",
                    product_rules: tuple[str, ...] = ()) -> str:
    """Non-empty when a dense FFN on this kind is a hard error."""
    _rules, binding = resolve(vec_kind, product_rule, product_rules)
    if binding is None:
        return ""
    return binding.dense_forbidden


def expert_failure(vec_kind: str, product_rule: str, ffn: object,
                   product_rules: tuple[str, ...] = ()) -> str:
    """Empty when the expert pool may bill the product, or the kind has no expert rule."""
    rules, binding = resolve(vec_kind, product_rule, product_rules)
    for rule in rules:
        if not rule.expert:
            continue
        if _expert_fail(rule.expert_profile, ffn):
            if binding is not None and binding.expert_message:
                return binding.expert_message
            return rule.expert_message
    return ""


def expert_fmt_key(vec_kind: str, product_rule: str = "",
                   product_rules: tuple[str, ...] = ()) -> str:
    """``act`` follows ``ModelSpec.act_fmt``. ``expert_role`` follows ``act_fmt_for(role)``."""
    rules, _binding = resolve(vec_kind, product_rule, product_rules)
    for rule in rules:
        if rule.expert:
            return rule.expert_fmt
    return "act"


def bills_expert_product(vec_kind: str, product_rule: str = "",
                         product_rules: tuple[str, ...] = ()) -> bool:
    rules, _binding = resolve(vec_kind, product_rule, product_rules)
    return any(r.expert for r in rules)


def shared_site(vec_kind: str, product_rule: str, linear_name: str,
                ffn: object, product_rules: tuple[str, ...] = ()) -> tuple[bool, str]:
    """``(emit, error)``. No site returns ``(False, "")``.

    The caller inserts ``mlp_mul`` only when ``emit`` is true. A non-empty
    error is the historical ValueError text.
    """
    rules, binding = resolve(vec_kind, product_rule, product_rules)
    matched = False
    for rule in rules:
        if not rule.shared or linear_name != rule.shared_linear:
            continue
        matched = True
        if _shared_fail(rule.shared_profile, ffn):
            if binding is not None and binding.shared_message:
                return False, binding.shared_message
            return False, rule.shared_message
    if not matched:
        return False, ""
    return True, ""


# Allowlists. These are the catalog-id extension point for an existing kind.
QWEN35_IDS = frozenset({
    "qwen3.8-2.4t", "qwen3.5-397b-a17b", "intern-s2-397b",
    "minicpm-v-4.7-35b-a3b", "startlux-decision-v1-35b-a3b",
    "ornith-1.5-122b", "ornith-1.5-122b-fp8",
    "ornith-1.5-397b", "ornith-1.5-397b-fp8",
    "ornith-1.5-35b-a3b", "ornith-1.5-35b-a3b-fp8",
    "ornith-1.0-397b", "ornith-1.0-397b-fp8",
    "ornith-1.0-35b", "ornith-1.0-35b-fp8",
    # 0.514: official Qwen3.6-35B-A3B bf16 and block-128 FP8. Text stack
    # matches the billed 35B-A3B rows (qwen3_5_moe_text, silu, L=40,
    # d_expert=512, top_k=8, d_shared=512). The 27B rows stay off.
    "qwen3.6-35b-a3b", "qwen3.6-35b-a3b-fp8",
    # 0.564 re-audited every qwen3_5_moe_text / Qwen3_5Moe /
    # MiniCPMV4_7 catalog row. All 17 official rows stay on this
    # allowlist. Allow-row ids cannot enter UNBOUND_MULTI_PRODUCT_RULES.
})
MUSE_IDS = frozenset({
    "muse-spark-open",
    "muse-spark-open-fp8",
    "muse-spark-open-mxfp4",
    "muse-spark-open-nvfp4",
    "muse-spark-open-nvfp4-dspark",
    "muse-spark-open-nvfp4-dflash2",
})
MIXTRAL_IDS = frozenset({"mixtral-8x22b"})
SEED_IDS = frozenset({"seed-oss-36b"})
OLMO3_IDS = frozenset({
    "olmo-3-32b-think",
    "olmo-3.1-32b-instruct",
    "olmo-3-1125-32b",
})
JAIS3_IDS = frozenset({
    "jais-3-32b",
    "jais-3-32b-fp8",
})
# 0.568 re-audited every k2_horizon / K2HorizonForCausalLM catalog row.
# The 32B rows are dense SwiGLU on all 64 layers and already bill through
# jais3_swiglu. Phase C needs two rule ids, and allow-row ids cannot
# enter UNBOUND_MULTI_PRODUCT_RULES. 7B / 3.7B / 0.9B stay on
# UNBOUND_PRODUCT_RULES. 375B and MoVA keep the 0.524 tuple.
# 0.558 re-audited every ernie4_5_moe_vl row. The 424B rows stay on
# this allowlist. Allow-row ids cannot enter UNBOUND_MULTI_PRODUCT_RULES.
# The 28B rows have a second expert pool and one shared expert, so
# routed_vision_silu_product and routed_shared_one_silu_product both
# fail. They stay off this allowlist and off the Phase C table.
ERNIEVL_IDS = frozenset({
    "ernie-4.5-vl-424b-a47b-pt",
    "ernie-4.5-vl-424b-a47b",
})
MINIMAX_IDS = frozenset({"minimax-text-01", "minimax-m1-80k"})
# 0.558: the 300B text MoE rows stay on ernie300_swiglu. The matching
# tuple would be dense_silu_product plus routed_plain_silu_product, but
# allow-row ids cannot enter UNBOUND_MULTI_PRODUCT_RULES.
ERNIE300_IDS = frozenset({
    "ernie-4.5-300b-a47b-pt",
    "ernie-4.5-300b-a47b-base-pt",
    "ernie-4.5-300b-a47b-base",
})
GLM5_BF16_IDS = frozenset({
    "glm-5",
    "glm-5.2",
    "atria-dawn",
    # 0.515: official GLM-5.1 bf16. Same glm_moe_dsa shape as the billed
    # glm-5 / glm-5.2 rows (silu, L=78, first_k_dense_replace=3, hidden=6144,
    # intermediate=12288, d_expert=2048, 256 experts, top-8, one shared
    # expert). glm-4.7 stays off.
    "glm-5.1",
})
GLM5_FP8_IDS = frozenset({
    "glm-5.3",
    "atria-dawn-fp8",
    # 0.515: official GLM-5.1 block-128 FP8. Same shape as glm-5.3.
    # glm-4.7-fp8 stays off.
    "glm-5.1-fp8",
})
# 0.548 re-audited every glm_moe_dsa / GlmMoeDsaForCausalLM catalog row,
# including atria-dawn (index 170) and atria-dawn-fp8 (index 171). The
# FFN matches dense_silu_product, routed_shared_one_silu_product, and
# shared_one_silu_product: n_group is 1, so groups is empty, and there
# is one shared SwiGLU. Official FP8 ignore leaves dense, expert, and
# shared GEMMs quantized, so mlp_mul matches act_fmt. These ids already
# bill through glm5_swiglu. Allow-row ids cannot enter
# UNBOUND_MULTI_PRODUCT_RULES. glm-5, glm-5.2, and glm-5.3 also sit
# inside the front 60. glm-5.3-flash is glm5_next with a vision tower.
# 0.568 re-audited glm-5.1 and glm-5.1-fp8 beside the atria-dawn
# neighbors. Both 5.1 rows stay on this allowlist.
GLM5_IDS = GLM5_BF16_IDS | GLM5_FP8_IDS

# Catalog ids whose layers stay unbound. ``product_rule`` names an existing
# RULES id. Kind binding still wins, so these ids must not also sit on an
# AllowRow. Do not add a vec_kind. Do not add a swiglu tagger. The row stays
# where it already is; this table does not move a catalog row.
UNBOUND_PRODUCT_RULES: dict[str, str] = {
    "magistral-small": RULE_DENSE,
    # 0.483: Qwen3-Coder-480B routed experts. vec_kind stays empty.
    "qwen3-coder-480b-a35b": RULE_ROUTED_PLAIN,
    "qwen3-coder-480b-a35b-fp8": RULE_ROUTED_PLAIN,
    # 0.484: Qwen3-235B-A22B routed experts. vec_kind stays empty.
    "qwen3-235b-a22b": RULE_ROUTED_PLAIN,
    "qwen3-235b-a22b-fp8": RULE_ROUTED_PLAIN,
    # 0.485: Qwen3-VL-235B-A22B routed experts. vec_kind stays empty.
    # The text class is Qwen3VLMoeTextExperts, not Qwen3MoeExperts.
    "qwen3-vl-235b-a22b": RULE_ROUTED_PLAIN,
    "qwen3-vl-235b-a22b-fp8": RULE_ROUTED_PLAIN,
    # 0.486: Qwen3.8-27B dense MLP. vec_kind stays empty.
    # Qwen3_5MLP is down(act_fn(gate) * up). 64 * 17408 = 1,114,112.
    "qwen3.8-27b": RULE_DENSE,
    "qwen3.8-27b-fp8": RULE_DENSE,
    # 0.487: InternLM2.5-20B dense MLP. vec_kind stays empty.
    # InternLM2MLP is w2(act_fn(w1) * w3). 48 * 16384 = 786,432.
    # The row is already inside the front 60 (index 35).
    "internlm2-5-20b": RULE_DENSE,
    # 0.488: MiniMax-M2 family routed experts. vec_kind stays empty.
    # MiniMaxM2MLP is w2(act_fn(w1) * w3). shared_intermediate_size is 0.
    # 62 * 8 * 1536 = 761,856. All four rows stay outside the front 60.
    "minimax-m2": RULE_ROUTED_PLAIN,
    "minimax-m2.1": RULE_ROUTED_PLAIN,
    "minimax-m2.5": RULE_ROUTED_PLAIN,
    "minimax-m2.7": RULE_ROUTED_PLAIN,
    # 0.489: Phi-4 dense MLP. vec_kind stays empty.
    # Phi3MLP is down(act_fn(gate) * up). 40 * 17920 = 716,800.
    # The row is already inside the front 60 (index 32).
    "phi-4": RULE_DENSE,
    # 0.490: InternLM3-8B dense MLP. vec_kind stays empty.
    # InternLM3MLP is down(act_fn(gate) * up). 48 * 10240 = 491,520.
    # The row is already inside the front 60 (index 34).
    # Catalog aliases resolve to this id. There is no FP8 twin.
    "internlm3-8b": RULE_DENSE,
    # 0.491: Llama-3.1-8B and Mistral-7B dense MLP. vec_kind stays empty.
    # LlamaMLP / MistralMLP are down(act_fn(gate) * up). 32 * 14336 = 458,752.
    # Both rows are already inside the front 60 (indexes 51 and 57).
    # Neither row has an FP8 twin.
    "llama-3.1-8b": RULE_DENSE,
    "mistral-7b": RULE_DENSE,
    # 0.492: Jais-3-7B dense MLP. vec_kind stays empty.
    # K2HorizonMLP is down(act_fn(gate) * up). 36 * 12288 = 442,368.
    # Both rows stay outside the front 60 (indexes 304 and 309).
    # This does not extend jais3_swiglu. That allowlist is the 32B rows.
    "jais-3-7b": RULE_DENSE,
    "jais-3-7b-fp8": RULE_DENSE,
    # 0.493: Qwen3.5-9B dense MLP. vec_kind stays empty.
    # Qwen3_5MLP is down(act_fn(gate) * up). 32 * 12288 = 393,216.
    # The one MTP layer is the same MLP and stays unbound.
    # The row stays outside the front 60 (index 184).
    # There is no FP8 twin. Same-width clones stay off this table.
    "qwen3.5-9b": RULE_DENSE,
    # 0.494: Jais-3-3.7B dense MLP. vec_kind stays empty.
    # K2HorizonMLP is down(act_fn(gate) * up). 36 * 10240 = 368,640.
    # q width is heads * head_dim and is not hidden. layernorm_num_groups is 2.
    # Both rows stay outside the front 60 (indexes 305 and 310).
    # This does not extend jais3_swiglu. That allowlist is the 32B rows.
    "jais-3-3.7b": RULE_DENSE,
    "jais-3-3.7b-fp8": RULE_DENSE,
    # 0.495: OLMo-3 7B dense MLP. vec_kind stays empty.
    # Olmo3MLP is down(act_fn(gate) * up). 32 * 11008 = 352,256.
    # Attention is MHA: kv heads equal query heads. q width equals hidden.
    # The three rows stay outside the front 60 (indexes 362, 363, and 364).
    # This does not extend olmo3_swiglu. That allowlist is the 32B rows.
    # There is no FP8 twin.
    "olmo-3-7b-think": RULE_DENSE,
    "olmo-3-7b-instruct": RULE_DENSE,
    "olmo-3-1025-7b": RULE_DENSE,
    # 0.502: Qwen3-VL-30B-A3B routed experts. vec_kind stays empty.
    # Qwen3VLMoeTextExperts is down(silu(gate) * up). 48 * 8 * 768 = 294,912.
    # No shared expert. Both rows stay outside the front 60 (indexes 335 and 336).
    # qwen3-30b-a3b and qwen3-30b-a3b-fp8 are the same routed width, but they
    # sit inside the front 60 (indexes 22 and 41). Billing them moves the pipe
    # fingerprints and the test_full_models_unchanged KPI hashes. They stay off.
    # qwen3-omni-30b-a3b, -thinking, and -captioner are separate Omni rows.
    # The thinker text has this routed width, but model_type is
    # qwen3_omni_moe_text and the stack is not Qwen3VLMoeForConditionalGeneration.
    # Same width does not add them here. 0.556 re-audited the three rows
    # and left them off this table: UNBOUND_PRODUCT_RULES stays 40.
    "qwen3-vl-30b-a3b": RULE_ROUTED_PLAIN,
    "qwen3-vl-30b-a3b-fp8": RULE_ROUTED_PLAIN,
    # 0.503: Mellum2.1-12B-A2.5B-Thinking routed experts. vec_kind stays empty.
    # MellumExperts is down(silu(gate) * up), then the routing-weight scale.
    # 28 * 8 * 896 = 200,704. No shared expert. The one row stays outside
    # the front 60 (index 313). There is no FP8 twin and no same-width clone.
    # gpt-oss-20b is larger, sits inside the front 60, and has swiglu_limit.
    # jais-3-0.9b is the smaller dense row. 0.507 bills it below.
    "mellum2.1-12b-a2.5b-thinking": RULE_ROUTED_PLAIN,
    # 0.504: Intern-Decision-4B dense MLP. vec_kind stays empty.
    # Qwen3_5MLP is down(act_fn(gate) * up). 32 * 9216 = 294,912.
    # The config declares one MTP layer. The release ships no MTP weights,
    # so the built row has no MTP layer and the width does not include it.
    # The row stays outside the front 60 (index 144).
    # There is no FP8 twin. Same-width clones stay off this table:
    # startlux-decision-v1-4b, the two v1.1 4B rows, userrepgen-4b,
    # pplx-decider-flash-v1.2, and sage-decision-1.5-4b.
    "intern-decision-4b": RULE_DENSE,
    # 0.505: Granite-Speech-5.0-2B dense MLP. vec_kind stays empty.
    # GraniteMLP is down(act_fn(gate) * up). 40 * 4096 = 163,840.
    # residual_multiplier 0.22 multiplies the residual after GraniteMLP
    # returns. It is not inside the product. The row stays outside the
    # front 60 (index 147). There is no FP8 twin. The same-width clone
    # granite-speech-4.1-2b-plus (index 148) stays off this table.
    # The speech encoder and the Q-Former projector are not this product.
    "granite-speech-5.0-2b": RULE_DENSE,
    # 0.506: Intern-Decision-2B dense MLP. vec_kind stays empty.
    # Qwen3_5MLP is down(act_fn(gate) * up). 24 * 6144 = 147,456.
    # The config declares one MTP layer. The release ships no MTP weights,
    # so the built row has no MTP layer and the width does not include it.
    # The row stays outside the front 60 (index 145).
    # There is no FP8 twin. Same-width clones stay off this table:
    # startlux-decision-v1-2b, startlux-decision-v1.1-2b-instant,
    # index-echo-s2st-2b, and sage-decision-1.5-2b.
    "intern-decision-2b": RULE_DENSE,
    # 0.507: Jais-3-0.9B dense MLP. vec_kind stays empty.
    # K2HorizonMLP is down(act_fn(gate) * up). 28 * 5120 = 143,360.
    # mlp_only_layers lists every layer. num_experts, num_shared_experts,
    # and moe_intermediate_size are 0, so the MLP is dense.
    # q width is heads * head_dim and is not hidden. layernorm_num_groups is 1.
    # The row stays outside the front 60 (index 306).
    # There is no FP8 twin and no same-width clone.
    # This does not extend jais3_swiglu. That allowlist is the 32B rows.
    # Other k2_horizon rows stay as they are: 7B and 3.7B are already
    # dense_silu_product, and 32B is jais3_swiglu.
    # 0.524 bills the 375B and MoVA rows in UNBOUND_MULTI_PRODUCT_RULES.
    "jais-3-0.9b": RULE_DENSE,
    # 0.508: Intern-Decision-0.8B dense MLP. vec_kind stays empty.
    # Qwen3_5MLP is down(act_fn(gate) * up). 24 * 3584 = 86,016.
    # The config declares one MTP layer. The release ships no MTP weights,
    # so the built row has no MTP layer and the width does not include it.
    # The row stays outside the front 60 (index 146).
    # There is no FP8 twin. Same-width 24 * 3584 clones stay off this table:
    # startlux-decision-v1-0.8b, startlux-decision-v1.1-0.8b-instant,
    # ovisocr3, and sage-decision-1.5-0.8b.
    # The same numeric width as 28 * 3072 stays off too:
    # qwen3-asr-0.6b, fun-asr-nano-2512, qwen3-tts-0.6b-base, and
    # qwen3-tts-0.6b-custom-voice. qwen3-0.6b and carbon-500m keep their
    # existing vec_kind and are not this row.
    "intern-decision-0.8b": RULE_DENSE,
    # 0.509: ERNIE-4.5-0.3B-PT dense MLP. vec_kind stays empty.
    # Ernie4_5MLP is down(act_fn(gate) * up). 18 * 3072 = 55,296.
    # head_dim is 128 and hidden // heads is 64, so q width is not hidden.
    # The row stays outside the front 60 (index 124).
    # There is no FP8 twin. The same-width clone ernie-4.5-0.3b-base-pt
    # (index 125) stays off this table. No other catalog row has this
    # product width. This does not extend the 0.458 ERNIE MoE tag.
    "ernie-4.5-0.3b-pt": RULE_DENSE,
    # 0.510: LFM2.5-2.6B dense MLP. vec_kind stays empty.
    # Lfm2MLP is w2(silu(w1(x)) * w3(x)). 30 * 10752 = 322,560.
    # block_use_swiglu is true and block_auto_adjust_ff_dim is false.
    # hidden_act is absent. The row is 22 short-conv layers and 8 GQA
    # layers. q width equals hidden. The row stays outside the front 60
    # (index 126). There is no FP8 twin. Same-width clones stay off this
    # table: lfm2.5-2.6b-base (index 127), lfm2.5-vl-3b (index 135),
    # and d1-3b (index 137).
    "lfm2.5-2.6b": RULE_DENSE,
    # 0.511: LFM2.5-1.2B-Instruct dense MLP. vec_kind stays empty.
    # Lfm2MLP is w2(silu(w1(x)) * w3(x)). block_use_swiglu is true.
    # block_auto_adjust_ff_dim is true. block_ff_dim and intermediate_size
    # are both 12288. int(2 * 12288 / 3) is 8192 and the multiple-of-256
    # round stays 8192. 16 * 8192 = 131,072. The row is 10 short-conv
    # layers and 6 GQA layers. q width equals hidden. The row stays
    # outside the front 60 (index 129). There is no FP8 twin.
    # Same-width clones stay off this table: lfm2.5-1.2b-base (index 130)
    # and lfm2.5-vl-1.6b (index 134). llama-3.2-1b is the same numeric
    # width and stays in the front 60 with an empty vec_kind.
    "lfm2.5-1.2b": RULE_DENSE,
    # 0.512: LFM2.5-350M dense MLP. vec_kind stays empty.
    # Lfm2MLP is w2(silu(w1(x)) * w3(x)). block_use_swiglu is true.
    # block_auto_adjust_ff_dim is true. block_ff_dim and intermediate_size
    # are both 6656. int(2 * 6656 / 3) is 4437 and the multiple-of-256
    # round is 4608. 16 * 4608 = 73,728. The row is 10 short-conv layers
    # and 6 GQA layers. q width equals hidden. The row stays outside the
    # front 60 (index 131). There is no FP8 twin. Same-width clones stay
    # off this table: lfm2.5-350m-base (index 132) and lfm2.5-vl-450m
    # (index 136). No other catalog row has this product width.
    "lfm2.5-350m": RULE_DENSE,
    # 0.513: LFM2.5-230M dense MLP. vec_kind stays empty.
    # Lfm2MLP is w2(silu(w1(x)) * w3(x)). block_use_swiglu is true.
    # block_auto_adjust_ff_dim is false. block_ff_dim and intermediate_size
    # are both 2560, so the GEMM width is 2560. 14 * 2560 = 35,840.
    # The row is 8 short-conv layers and 6 GQA layers. q width equals
    # hidden. The row stays outside the front 60 (index 133).
    # There is no FP8 twin and no same-width clone.
    # block__name_mlp, the false autocast flags, and the false quantized
    # param flags are published and do not change Lfm2MLP.forward.
    "lfm2.5-230m": RULE_DENSE,
    # 0.516: Dory1.0-4B dense MLP. vec_kind stays empty.
    # DoryMLP is down(silu(gate) * up). hidden_act is silu.
    # Each physical sublayer is attention or MLP, not both.
    # 72 physical layers expand to 112: 16 input + 40 recurrent * 2
    # loops + 16 output. 56 of those are dense gated SiLU
    # (d_ff=7168). 56 * 7168 = 401,408. The other 56 are attention
    # and ffn.kind is none, so they do not bill mlp_mul.
    # The rule is stored on the physical dense layers. with_loops
    # copies it onto later loop applications. Attention copies stay
    # unbound. The row stays outside the front 60 (index 210).
    # Same-width clones stay off this table: dory1.0-4b-mxfp8
    # (index 211) and dory1.0-4b-nvfp4 (index 212).
    "dory1.0-4b": RULE_DENSE,
}

# Catalog ids whose layers bill two or more existing rule ids.
# ``product_rules`` is that tuple. ``product_rule`` stays empty.
# ``vec_kind`` stays empty. Kind binding still wins, so these ids must
# not sit on an AllowRow or in ``UNBOUND_PRODUCT_RULES``. Do not add a
# vec_kind. Do not add a RULES id. The row stays where it already is.
UNBOUND_MULTI_PRODUCT_RULES: dict[str, tuple[str, ...]] = {
    # 0.517: Qwen4-35B-A3B routed experts and the shared expert.
    # Qwen4MoeSparseMoeBlock is down(silu(gate) * up) on both.
    # 40 * (8 + 1) * 512 = 184,320. MTP stays untagged.
    # Both rows stay outside the front 60 (indices 377 and 378).
    "qwen4-35b-a3b": (RULE_ROUTED_GATED, RULE_SHARED_POSITIVE),
    "qwen4-35b-a3b-fp8": (RULE_ROUTED_GATED, RULE_SHARED_POSITIVE),
    # 0.518: GLM-4.7 and the official compressed-tensors FP8 twin.
    # Glm4MoeMLP and the routed experts are down(silu(gate) * up). The
    # shared expert is one SwiGLU of width moe_intermediate_size.
    # Three dense layers (d_ff=12288) and 89 MoE layers (top-8,
    # d_expert=1536, one shared expert of width 1536).
    # 3 * 12288 + 89 * (8 + 1) * 1536 = 1,267,200.
    # Every main layer stores this tuple. product_rule stays empty.
    # ir.py bills dense_silu_product only when ffn.kind is dense, and
    # the two MoE rules only when ffn.kind is moe. MTP stays untagged.
    # Both rows stay outside the front 60 (indices 385 and 386).
    # 0.536 re-audited every glm4_moe / Glm4Moe* catalog row. The only
    # other top-level Glm4MoeForCausalLM rows are glm-4.5 (index 16),
    # glm-4.5-air (index 17), and glm-4.6 (index 18). Their FFN matches
    # this tuple (n_group 1, one shared SwiGLU, no shared_expert_gate,
    # bf16 GEMMs, act_fmt bf16), but all three sit inside the front 60.
    # Tagging them would move the stage and pipe fingerprints, so they
    # stay off. glm-4.5 is also merged into glm-4.6. glm-4.7-flash is
    # glm4_moe_lite and is billed below. This does not extend glm5_swiglu.
    "glm-4.7": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    "glm-4.7-fp8": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    # 0.519: Qwen3-Coder-Next-FP8 routed experts and the shared expert.
    # Both sites are down(silu(gate) * up). 48 layers: 36 GDN and 12 GQA.
    # Every layer is MoE (top-10, d_expert=512, one shared expert of
    # width 512). 48 * (10 + 1) * 512 = 270,336. There is no MTP.
    # vec_kind stays empty. product_rule stays empty.
    # The row stays outside the front 60 (index 324).
    # qwen3-next-80b-a3b (index 26, inside the front 60),
    # qwen3.8-flash-next (index 8), and qwen3.8-flash-next-fp4-local
    # (index 279) stay off. This does not extend qwen35_moe.
    "qwen3-coder-next-fp8": (RULE_ROUTED_GATED, RULE_SHARED_POSITIVE),
    # 0.521: GLM-4.7-Flash. Official BF16, model_type glm4_moe_lite.
    # Glm4MoeLiteMLP and the routed experts are down(silu(gate) * up).
    # The shared expert is one SwiGLU of width moe_intermediate_size.
    # MoE linears are router, shared_gate_up, shared_down. There is no
    # shared_expert_gate. One dense layer (d_ff=10240) and 46 MoE layers
    # (top-4, d_expert=1536, one shared expert of width 1536).
    # 1 * 10240 + 46 * (4 + 1) * 1536 = 363,520.
    # Every main layer stores this tuple. product_rule stays empty.
    # ir.py bills dense_silu_product only when ffn.kind is dense, and
    # the two MoE rules only when ffn.kind is moe. MTP stays untagged.
    # The row stays outside the front 60 (index 330).
    # glm-4.5 (index 16), glm-4.5-air (index 17), and glm-4.6 (index 18)
    # stay inside the front 60. 0.536 left them off. This does not extend
    # glm5_swiglu.
    "glm-4.7-flash": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    # 0.523: Hunyuan-A13B-Instruct. Official BF16, model_type hunyuan_v1_moe.
    # HunYuanMLP is down(silu(gate) * up) on the routed experts and on the
    # one shared expert. MoE linears are router, shared_gate_up, shared_down.
    # There is no shared_expert_gate. All 32 layers are MoE (top-8,
    # d_expert=3072, one shared expert of width 3072).
    # 32 * (8 + 1) * 3072 = 884,736.
    # Every main layer stores this tuple. product_rule stays empty.
    # ir.py bills the two MoE rules. There is no dense layer and no MTP.
    # The row stays outside the front 60 (index 116).
    # hunyuanvideo (index 63) is a video DiT and stays off.
    # This does not extend glm5_swiglu.
    "hunyuan-a13b-instruct": (RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    # 0.524: Jais-3-375B-A23B and the MoVA-36B twin, official BF16 and FP8.
    # K2HorizonMLP / K2HorizonSparseMoeBlock are down(silu(gate) * up).
    # Dense layers are mlp_only_layers [0, 1, 2]. MoE linears are router,
    # shared_gate_up, shared_down. There is no shared_expert_gate.
    # 375B: 3 * 16384 + 58 * (8 + 1) * 1792 = 984,576.
    # MoVA: 3 * 6144 + 45 * (8 + 1) * 768 = 329,472.
    # Every main layer stores this tuple. product_rule stays empty.
    # ir.py bills dense_silu_product only when ffn.kind is dense, and
    # the two MoE rules only when ffn.kind is moe. There is no MTP.
    # The rows stay outside the front 60 (indices 302, 307, 311, 312).
    # 7B / 3.7B stay dense_silu_product. 32B stays jais3_swiglu.
    # This does not extend jais3_swiglu.
    "jais-3-375b-a23b": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    "jais-3-375b-a23b-fp8": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    "jais-3-mova-36b-a4b": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    "jais-3-mova-36b-a4b-fp8": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    # 0.526: official LiquidAI LFM2 MoE rows. Lfm2Moe dense layers and the
    # routed experts are w2(silu(w1) * w3). The first two layers are dense.
    # The rest are plain routed MoE (n_shared=0, top-4). There is no shared
    # expert and no MTP.
    # 24B: 2 * 11776 + 38 * 4 * 1536 = 257,024.
    # 8B: 2 * 7168 + 22 * 4 * 1792 = 172,032.
    # Every main layer stores this tuple. product_rule stays empty.
    # ir.py bills dense_silu_product only when ffn.kind is dense, and
    # routed_plain_silu_product only when ffn.kind is moe.
    # The rows stay outside the front 60 (indices 94, 95, and 128).
    # Dense LFM2 rows stay on their existing binding. The DSpark wrapper
    # (index 182) is a draft head on the FP8 target and stays off.
    "lfm2.5-24b-a2b": (RULE_DENSE, RULE_ROUTED_PLAIN),
    "lfm2.5-24b-a2b-fp8": (RULE_DENSE, RULE_ROUTED_PLAIN),
    "lfm2.5-8b-a1b": (RULE_DENSE, RULE_ROUTED_PLAIN),
    # 0.528: official Tencent hy_v3 rows (HYV3ForCausalLM). Dense MLP,
    # routed experts, and the one shared expert are down(silu(gate) * up).
    # MoE linears are router, shared_gate_up, shared_down. There is no
    # shared_expert_gate. expert_hidden_dim is the expert width.
    # Hy-Memory: 1 * 6912 + 47 * (8 + 1) * 768 = 331,776.
    # Hy3: 1 * 13312 + 79 * (8 + 1) * 1536 = 1,105,408.
    # Every main layer stores this tuple. product_rule stays empty.
    # ir.py bills dense_silu_product only when ffn.kind is dense, and
    # the two MoE rules only when ffn.kind is moe. Hy3 has one MTP layer
    # and it stays untagged. Hy-Memory ships no MTP.
    # The rows stay outside the front 60 (indices 205, 206, and 329).
    # hunyuan-a13b-instruct keeps its 0.523 binding. hunyuanvideo stays off.
    "hy-memory-30b-a3b": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    "hy-memory-30b-a3b-fp8": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    "hy3": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    # 0.530: official InclusionAI bailing_hybrid rows (BailingMoeV3ForCausalLM).
    # Dense MLP, routed experts, and the one shared expert are
    # down(silu(gate) * up). MoE linears are router, shared_gate_up,
    # shared_down. There is no shared_expert_gate. The router is
    # group-limited (n_group 8, topk_group 4), so the routed rule is
    # routed_gated_silu_product. The shared expert is one SwiGLU of width
    # moe_intermediate_size.
    # tiny: 1 * 4608 + 23 * (8 + 1) * 512 = 110,592.
    # flash: 2 * 6144 + 40 * (8 + 1) * 768 = 288,768.
    # 3.1-flash: 4 * 10240 + 68 * (8 + 1) * 1280 = 824,320.
    # Every main layer stores this tuple. product_rule stays empty.
    # ir.py bills dense_silu_product only when ffn.kind is dense, and the
    # routed and shared rules only when ffn.kind is moe. Flash and
    # 3.1-flash each ship one MTP layer and it stays untagged. Tiny ships
    # no MTP. expert_swiglu_limit_list stays unbilled.
    # The rows stay outside the front 60 (indices 314, 315, and 96).
    # 0.566 bills the official bailing_moe_v3_vl wrappers and the Ming
    # BailingMoeV3 neighbors on this same tuple. The UBTree draft pair
    # stays off. ling-flash-2.0 keeps its 0.544 binding.
    "ling-3.0-tiny": (RULE_DENSE, RULE_ROUTED_GATED, RULE_SHARED_ONE),
    "ling-3.0-flash": (RULE_DENSE, RULE_ROUTED_GATED, RULE_SHARED_ONE),
    "ling-3.1-flash": (RULE_DENSE, RULE_ROUTED_GATED, RULE_SHARED_ONE),
    # 0.532: official Baidu ERNIE-4.5 21B text MoE (ernie4_5_moe).
    # Dense prefix, routed experts, and one shared SwiGLU are
    # down(silu(gate) * up). moe_num_shared_experts is 2 and the builder
    # folds that count into one shared expert of width
    # moe_intermediate_size * 2 = 3072 (n_shared=1, d_shared=3072).
    # There is no shared_expert_gate and no group routing, so the routed
    # rule is routed_shared_one_silu_product, not routed_gated and not
    # routed_plain.
    # 1 * 12288 + 27 * (6 * 1536 + 3072) = 344,064.
    # Every main layer stores this tuple. product_rule stays empty.
    # vec_kind stays carbon_llama from 0.458 so the fp32 RMSNorm stays.
    # ir.py bills dense_silu_product only when ffn.kind is dense, and the
    # two MoE rules only when ffn.kind is moe. The PT row has one MTP
    # layer and it stays untagged. Base and Thinking ship no MTP.
    # The rows stay outside the front 60 (indices 117, 118, and 119).
    # The 300B rows stay on ernie300_swiglu. ernie4_5_moe_vl and the
    # dense 0.3B rows stay off.
    "ernie-4.5-21b-a3b-pt": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    "ernie-4.5-21b-a3b-base-pt": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    "ernie-4.5-21b-a3b-thinking": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    # 0.534: official Meituan LongCat-Flash BF16 text rows
    # (LongcatFlashForCausalLM, class model_type longcat_flash). The
    # published JSON omits model_type and hidden_act. The class default
    # activation is silu. Each of 28 blocks is one MoE sublayer and one
    # dense SwiGLU of width ffn_hidden_size. The dense-kind SwiGLU is
    # dense_silu_product. Routed experts are gated SwiGLU. Identity
    # zero-experts and the parallel dense width on the MoE sublayer make
    # routed_plain and routed_shared_one fail. There is no shared expert
    # and no group routing, so the routed rule is routed_gated_silu_product.
    # Expected routed hits per token are top_k * n_routed / (n_routed + zero)
    # = 12 * 512 / 768 = 8. Width is 28 * 12288 + 28 * 8 * 2048 = 802,816.
    # The parallel dense SiLU on the MoE sublayer stays the historical act
    # and is not an mlp_mul. Identity zero-experts are copies, not a product.
    # Every main layer stores this tuple. product_rule stays empty.
    # vec_kind stays empty. ir.py bills dense_silu_product only when
    # ffn.kind is dense, and the routed rule only when ffn.kind is moe.
    # Each row ships one MTP dense SwiGLU and it stays untagged.
    # The rows stay outside the front 60 (indices 105 and 106).
    # Chat-FP8 and Thinking-FP8 are the same class but mixed blocks: ignored
    # expert and dense GEMMs stay bf16 while mlp_mul would follow act_fmt
    # fp8, so they stay off. 0.538 bills LongcatCausalLM below.
    # 0.562 bills Omni BF16 and the Lite rows. Omni-FP8 stays off.
    "longcat-flash-chat": (RULE_DENSE, RULE_ROUTED_GATED),
    "longcat-flash-thinking": (RULE_DENSE, RULE_ROUTED_GATED),
    # 0.538: official Meituan LongcatCausalLM rows (class model_type longcat).
    # The published JSON omits model_type and hidden_act. The class default
    # activation is silu. The main stack is the Flash dual-sublayer decoder,
    # so the tuple is the same two rules and the width is the same 802,816.
    # Thinking-2601 and Prover are BF16. Thinking-2601-FP8 ignores no expert
    # or dense projection, so those GEMMs are fp8 and match act_fmt fp8.
    # Attention stays bf16 and is not a product site. The parallel dense
    # SiLU on the MoE sublayer stays the historical act. MTP stays untagged.
    # Prover ships no MTP. The rows stay outside the front 60
    # (indices 111, 112, and 113).
    "longcat-flash-thinking-2601": (RULE_DENSE, RULE_ROUTED_GATED),
    "longcat-flash-prover": (RULE_DENSE, RULE_ROUTED_GATED),
    "longcat-flash-thinking-2601-fp8": (RULE_DENSE, RULE_ROUTED_GATED),
    # 0.540: official Reflection BeamForCausalLM rows (model_type beam).
    # Dense SwiGLU is intermediate_size. Routed experts are gated SwiGLU.
    # The router is group-limited (n_group 8, topk_group 4), so
    # routed_plain_silu_product fails. There is no shared expert, so
    # routed_shared_one_silu_product fails. The routed rule is
    # routed_gated_silu_product.
    # 3 * 20480 + 49 * 8 * 2560 = 1,064,960.
    # Every main layer stores this tuple. product_rule stays empty.
    # vec_kind stays empty. ir.py bills dense_silu_product only when
    # ffn.kind is dense, and the routed rule only when ffn.kind is moe.
    # Neither row ships MTP. The rows stay outside the front 60
    # (indices 214 and 215).
    # BF16 has bf16 dense and expert GEMMs, so mlp_mul follows act_fmt bf16.
    # FP8 is compressed-tensors W8A8. Ignore is the head, the embedding,
    # and the router. Dense and expert GEMMs are fp8 and match act_fmt fp8.
    # NVFP4 keeps expert GEMMs at nvfp4 while act_fmt stays bf16, and
    # routed_gated_silu_product follows act_fmt, not the expert role.
    # That row and the DFlash2 pair stay off.
    "beam-1.0-501b-a23b": (RULE_DENSE, RULE_ROUTED_GATED),
    "beam-1.0-501b-a23b-fp8": (RULE_DENSE, RULE_ROUTED_GATED),
    # 0.542: official StepFun Step-3.5-Flash (Step3p5ForCausalLM, model_type
    # step3p5). The published JSON omits hidden_act. Step3p5MLP and
    # Step3p5MoEMLP hard-code ACT2FN["silu"]. Dense MLP, routed experts,
    # and the one shared expert are down(silu(gate) * up). MoE linears
    # are router, shared_gate_up, shared_down. There is no
    # shared_expert_gate and no group routing, so the routed rule is
    # routed_shared_one_silu_product. The dense prefix is moe_layers_enum
    # (layers 3..44 are MoE), not first_k_dense_replace.
    # 3 * 11264 + 42 * (8 + 1) * 1280 = 517,632.
    # Every main layer stores this tuple. product_rule stays empty.
    # vec_kind stays empty. ir.py bills dense_silu_product only when
    # ffn.kind is dense, and the two MoE rules only when ffn.kind is moe.
    # Three MTP layers are dense SwiGLU and stay untagged.
    # swiglu_limits stay unbilled. The row stays outside the front 60
    # (index 104). There is no FP8 twin. step5_vl and step_audio_2 stay off.
    "step-3.5-flash": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    # 0.544: official InclusionAI Ling-flash-2.0 (BailingMoeV2ForCausalLM,
    # model_type bailing_moe). Dense MLP, routed experts, and the one
    # shared expert are down(silu(gate) * up). MoE linears are router,
    # shared_gate_up, shared_down. There is no shared_expert_gate. The
    # shared width is moe_intermediate_size * num_shared_experts. The
    # router is group-limited (n_group 8, topk_group 4), so
    # routed_plain_silu_product and routed_shared_one_silu_product fail.
    # The routed rule is routed_gated_silu_product.
    # 1 * 9216 + 31 * (8 + 1) * 1024 = 294,912.
    # Every main layer stores this tuple. product_rule stays empty.
    # vec_kind stays empty. ir.py bills dense_silu_product only when
    # ffn.kind is dense, and the two MoE rules only when ffn.kind is moe.
    # There is no MTP and no speculative draft. The row stays outside
    # the front 60 (index 103). Weights and activations are bf16.
    # Nearby bailing_hybrid rows keep their 0.530 binding.
    # 0.566 bills the official VL wrappers and Ming BailingMoeV3 rows.
    # The UBTree draft pair stays off.
    "ling-flash-2.0": (RULE_DENSE, RULE_ROUTED_GATED, RULE_SHARED_ONE),
    # 0.546: official Xiaomi MiMo-V2-Flash (MiMoV2FlashForCausalLM,
    # model_type mimo_v2_flash). Dense MLP and the routed experts are
    # down(silu(gate) * up). moe_layer_freq is 0 on layer 0 and 1 after
    # that, so the dense prefix is one layer of width intermediate_size.
    # There is no shared expert (n_shared_experts is null). n_group is 1
    # and topk_group is 1, so the router is unrestricted and the routed
    # rule is routed_plain_silu_product. routed_gated still matches a
    # gated expert, but plain is the exact profile: n_shared 0, groups
    # empty, latent 0.
    # 1 * 16384 + 47 * 8 * 2048 = 786,432.
    # Every main layer stores this tuple. product_rule stays empty.
    # vec_kind stays empty. ir.py bills dense_silu_product only when
    # ffn.kind is dense, and routed_plain_silu_product only when
    # ffn.kind is moe. Three MTP layers are dense SwiGLU and stay
    # untagged. The row stays outside the front 60 (index 102).
    # Official FP8 ignore is every o_proj, so dense and expert GEMMs
    # are fp8 and match act_fmt fp8. o_proj stays bf16 and is not a
    # product site. Nearby mimo_v2 rows (MiMo-V2.6-Flash and
    # MiMo-V2.6-Pro) keep mxfp4 expert weights while act_fmt stays
    # fp8, and they ship a vision tower, so they stay off.
    "mimo-v2-flash": (RULE_DENSE, RULE_ROUTED_PLAIN),
    # 0.548 audited official Atria-Dawn and every other glm_moe_dsa row.
    # The matching tuple is the glm5_swiglu binding. Those ids stay on
    # the allow row and are not added here.
    # 0.550: official RecursiveSI Flint (FlintForCausalLM, model_type
    # flint). Dense MLP, routed experts, and the one shared expert are
    # down(silu(gate) * up). mlp_only_layers is [0, 1], so the dense
    # prefix is two layers of width intermediate_size. decoder_sparse_step
    # is 1. There is no first_k_dense_replace. MoE linears are router,
    # shared_gate_up, shared_down. There is no shared_expert_gate. The
    # shared width is shared_expert_intermediate_size 1024, not
    # moe_intermediate_size 512. There is no n_group, so groups is empty
    # and the routed rule is routed_shared_one_silu_product.
    # routed_plain_silu_product fails because n_shared is 1.
    # 2 * 6144 + 47 * (6 * 512 + 1024) = 204,800.
    # Every main layer stores this tuple. product_rule stays empty.
    # vec_kind stays empty. ir.py bills dense_silu_product only when
    # ffn.kind is dense, and the two MoE rules only when ffn.kind is moe.
    # There is no MTP and no speculative draft. The row stays outside
    # the front 60 (index 318). Weights and activations are bf16.
    # The catalog has no second flint row, no nested text_config flint,
    # and no VLM wrapper.
    "flint": (RULE_DENSE, RULE_ROUTED_SHARED_ONE, RULE_SHARED_ONE),
    # 0.552 audited official KRAFTON Raon-1-mini-preview (index 319,
    # Raon1MiniForCausalLM, model_type raon1_mini). The FFN geometry
    # would match dense_silu_product, routed_shared_one_silu_product,
    # and shared_one_silu_product: first_k_dense_replace is 1, there is
    # one shared expert of width 1088, and groups is empty. hidden_act
    # is situ, not silu. SituAndMul is not silu(gate)*up, and these
    # frozen rules bill the silu product. The row stays off this table.
    # The catalog has no second raon1_mini row, no nested text_config
    # raon, and no VLM wrapper.
    # 0.554 audited every nemotron_h / NemotronHForCausalLM catalog row,
    # including the nested llm_config of the Super-VL and Bolt VLM
    # wrappers and the Lightning, Ultra, and Nano text rows. mlp_hidden_act
    # is relu2. The MoE and dense MLP are ungated, so there is no
    # silu(gate)*up product site. Frozen rules require a gated SwiGLU.
    # Super-VL, Ultra, and Bolt also use latent projections. Lightning
    # NVFP4, Super-VL NVFP4, and Bolt 24GB are mixed precision. Those
    # rows stay off this table. Nano-9B-v2 and Nano-4B are ungated
    # relu2 dense MLP, not MoE. Bolt-E4B is gemma4. Dory stays on
    # UNBOUND_PRODUCT_RULES.
    # 0.556 audited every qwen3_omni / Qwen3OmniMoe catalog row. The
    # three official rows build Thinker text as 48 MoE layers, hidden
    # 2048, 128 experts, top-8, expert width 768, hidden_act silu, no
    # shared expert, and no dense prefix. That geometry matches only
    # routed_plain_silu_product. Phase C product_rules needs at least
    # two rule ids, so these rows stay off this table.
    # UNBOUND_PRODUCT_RULES stays 40. The vision tower is
    # gelu_pytorch_tanh and the AuT encoder is gelu; neither is a
    # catalog layer. Instruct Talker is a sidecar MoE with one shared
    # expert of width 768 and a shared_expert_gate; talker_ops stays
    # untagged. Thinking and Captioner ship no Talker. Index-Echo
    # reuses the AuT encoder only. Weights and activations are bf16.
    # 0.558 audited every ernie / ERNIE-4.5 catalog row. The 21B text
    # MoE rows keep the 0.532 tuple. The 300B rows stay on
    # ernie300_swiglu. The 424B VL rows stay on ernievl_swiglu
    # (dense_silu_product plus routed_vision_silu_product, no shared
    # expert). Allow-row ids cannot enter this table. The four 28B VL
    # rows are dual-pool MoE: text experts width 1536, vision experts
    # width 512, plus one shared SwiGLU of width 3072. That shared
    # expert makes routed_vision_silu_product fail. The vision pool
    # makes routed_shared_one_silu_product and routed_plain_silu_product
    # fail. routed_gated_silu_product only checks gated and is not the
    # exact dual-pool profile. No frozen 2+ rule tuple covers dual-pool
    # plus one shared expert, so the 28B rows stay off. The dense
    # 0.3B-PT row stays on UNBOUND_PRODUCT_RULES. The same-width clone
    # 0.3B-Base-PT stays off. Vision towers are quick_gelu and are not
    # catalog layers. Weights and activations are bf16. There is no
    # FP8 twin.
    # 0.560 audited every gemma4 / Gemma-4 catalog row, including
    # Nemotron-3.5-Bolt-E4B. Language hidden_activation is
    # gelu_pytorch_tanh. The FFN is gated GeGLU, not silu(gate)*up.
    # Frozen product rules bill the silu product, so every Gemma-4
    # row stays off this table. 26B-A4B is 30 MoE layers: a dense
    # GeGLU of width 2112 runs on every token beside 128 experts,
    # top-8, width 704. The builder stores that dense MLP as
    # n_shared 1 and d_shared 2112. Geometry would match
    # routed_shared_one_silu_product plus shared_one_silu_product,
    # and routed_plain_silu_product fails because n_shared is 1.
    # Same width does not bill GeGLU as SwiGLU. Dense 31B / 12B /
    # E4B / E2B / Bolt-E4B stacks have only dense_silu_product, and
    # Phase C needs two rule ids. UNBOUND_PRODUCT_RULES stays 40.
    # E2B / E4B / Bolt-E4B also keep ple_gate and ple_up on the
    # FFN linear list, so dense_silu_product fails the gate_up
    # then down check. Vision towers are gelu_pytorch_tanh and
    # are not catalog layers. E2B / E4B / Bolt-E4B audio is silu
    # and is not a language FFN site. Weights and activations
    # are bf16.
    # 0.562: official LongCat-Flash-Omni BF16
    # (LongcatFlashOmniForCausalLM). The published JSON omits model_type
    # and hidden_act. The class default activation is silu. The language
    # stack is the Flash dual-sublayer decoder without MTP, so the tuple
    # is dense_silu_product and routed_gated_silu_product and the width
    # is 28 * 12288 + 28 * 8 * 2048 = 802,816. Vision is longcatvit
    # SwiGLU, audio is an FSMN encoder, and codebook lookup is not a
    # catalog layer. Those towers are not product sites. Weights and
    # activations are bf16. The row stays outside the front 60
    # (index 114). Omni-FP8 keeps ignored expert and dense blocks in
    # bf16 on layers 46-55 while act_fmt is fp8, so mlp_mul would not
    # match those GEMMs. That row stays off.
    "longcat-flash-omni": (RULE_DENSE, RULE_ROUTED_GATED),
    # 0.562: official LongCat-Flash-Lite rows
    # (LongcatFlashNgramForCausalLM). The published JSON omits
    # model_type and hidden_act. The class default activation is silu.
    # The language stack is the same dual-sublayer decoder: 14 blocks,
    # hidden 3072, dense width 6144, 256 routed experts, 128 identity
    # zero-experts, top-12, expert width 1024. Expected routed hits are
    # 12 * 256 / 384 = 8. Width is 14 * 6144 + 14 * 8 * 1024 = 200,704.
    # Identity zero-experts and the parallel dense width make
    # routed_plain and routed_shared_one fail. The routed rule is
    # routed_gated_silu_product. There is no MTP. N-gram tables are
    # lookups and the projections stay bf16. They are not product sites.
    # BF16 weights and activations are bf16. Lite-FP8 ignores no expert
    # or dense projection, so those GEMMs are fp8 and match act_fmt fp8.
    # Attention is fp8 and is not a product site. The rows stay outside
    # the front 60 (indices 109 and 110).
    "longcat-flash-lite": (RULE_DENSE, RULE_ROUTED_GATED),
    "longcat-flash-lite-fp8": (RULE_DENSE, RULE_ROUTED_GATED),
    # 0.562 audited every minimax / MiniMax catalog row and every
    # longcat / LongCat catalog row. MiniMax-Text-01 and MiniMax-M1-80K
    # stay on the minimax_swiglu allow row. Allow-row ids cannot enter
    # this table. MiniMax-H3 is a video DiT domain row, not a language
    # FFN stack. MiniMax-M3.1-Flash and MiniMax-M3 use hidden_act
    # swigluoai (alpha 1.702, limit 7.0), not silu. Geometry would match
    # dense_silu_product, routed_shared_one_silu_product, and
    # shared_one_silu_product: first 3 layers are dense width 12288,
    # then 57 MoE layers, 128 experts, top-4, expert and shared width
    # 3072, one shared expert. Hypothetical width is
    # 3 * 12288 + 57 * (4 * 3072 + 3072) = 912,384. The activation
    # formula fails the frozen silu rules. M3.1-Flash also keeps NVFP4
    # expert GEMMs while act_fmt stays bf16. The M3 builder emits no
    # MTP. Vision is CLIP gelu and is not a catalog layer. Both rows
    # stay off. MiniMax-M2, M2.1, M2.5, and M2.7 stay on
    # UNBOUND_PRODUCT_RULES as routed_plain_silu_product: 62 MoE layers,
    # 256 experts, top-8, width 1536, no shared expert, no dense prefix.
    # Phase C needs two rule ids. UNBOUND_PRODUCT_RULES stays 40.
    # LongCat Chat, Thinking, and the three LongcatCausalLM rows keep
    # their earlier tuples. Chat-FP8 and Thinking-FP8 stay off because
    # ignored expert and dense blocks stay bf16 while act_fmt is fp8.
    # 0.564 audited every qwen3_5_moe_text catalog row and every
    # Qwen3_5MoeForConditionalGeneration / MiniCPMV4_7ForConditionalGeneration
    # release. Seventeen official rows already bill through qwen35_moe:
    # routed_gated_silu_product and shared_positive_silu_product.
    # hidden_act is silu. Every main layer is MoE with one shared
    # SwiGLU. There is no dense prefix. Allow-row ids cannot enter
    # this table. qwen3.8-2.4t (index 6) and qwen3.5-397b-a17b
    # (index 25) also sit inside the front 60. Official Ornith FP8
    # twins keep expert and shared GEMMs on fp8 with act_fmt fp8.
    # Qwen3.6-35B-A3B-FP8 is block-128 FP8 with the same alignment.
    # Vision towers are gelu_pytorch_tanh and are not catalog layers.
    # drama-3 is FishOmniModel. The published text type is
    # fish_omni_text. The builder remaps that stack to
    # qwen3_5_moe_text, then appends 13 dense codebook layers.
    # Routed experts are fp8 while the shared expert and act_fmt
    # stay bf16. That mixed wrapper stays off this table.
    # Dense qwen3_5_text rows are not this family.
    # qwen4-35b-a3b stays on the 0.517 tuple.
    # 0.566: official InclusionAI Ling-3.x VL and Ming-3.0 BailingMoeV3
    # neighbors. Dense MLP, routed experts, and the one shared expert
    # are down(silu(gate) * up). MoE linears are router, shared_gate_up,
    # shared_down. There is no shared_expert_gate. The router is
    # group-limited (n_group 8, topk_group 4), so the routed rule is
    # routed_gated_silu_product. VL text configs omit hidden_act and
    # num_shared_experts. BailingMoeV3Config defaults those to silu
    # and 1. Vision gelu_pytorch_tanh and the Ming Whisper tower are
    # not catalog layers.
    # flash-vl / 3.2-air: 2 * 6144 + 40 * (8 + 1) * 768 = 288,768.
    # 3.2-flash: 4 * 10240 + 68 * (8 + 1) * 1280 = 824,320.
    # Ming tiny: 1 * 4608 + 23 * (8 + 1) * 512 = 110,592.
    # Every main layer stores this tuple. product_rule stays empty.
    # vec_kind stays empty. MTP stays untagged. Official Ling-3.2 FP8
    # keeps expert, dense, shared, and MTP GEMMs on fp8 with act_fmt
    # fp8. The rows stay outside the front 60.
    # Muse Spark stays on muse_swiglu: latent experts only, one rule.
    # Allow-row ids cannot enter this table. AMD Quark FP8 / MXFP4 are
    # partner quants. NVFP4 keeps act_fmt bf16 while expert GEMMs are
    # nvfp4. DSpark and DFlash2 are speculative draft wrappers.
    # ling-3.0-tiny-ubtree is the official UBTree draft pair.
    # ming-3.0-tts-0.5b and ming-omni-tts-0.5b are dense Qwen2 and
    # match only dense_silu_product. Phase C needs two rule ids.
    # UNBOUND_PRODUCT_RULES stays 40.
    "ling-3.0-flash-vl": (RULE_DENSE, RULE_ROUTED_GATED, RULE_SHARED_ONE),
    "ling-3.2-air": (RULE_DENSE, RULE_ROUTED_GATED, RULE_SHARED_ONE),
    "ling-3.2-flash": (RULE_DENSE, RULE_ROUTED_GATED, RULE_SHARED_ONE),
    "ming-3.0-asr-tiny": (RULE_DENSE, RULE_ROUTED_GATED, RULE_SHARED_ONE),
    "ming-3.0-tts-tiny": (RULE_DENSE, RULE_ROUTED_GATED, RULE_SHARED_ONE),
    # 0.568 audited every remaining frontier unbound MoE family named
    # below and bound none of them. N is 0.
    # Step-5 (Step5ForConditionalGeneration, model_type step5_vl):
    # text omits hidden_act. Geometry is 92 layers, dense 0/1/2 and 91,
    # 88 MoE layers, 352 experts, top-8, expert and shared width 1536.
    # Hypothetical width is 4 * 13824 + 88 * (8 + 1) * 1536 = 1,271,808
    # on dense_silu_product, routed_shared_one_silu_product, and
    # shared_one_silu_product. Official FP8 leaves dense MLP, shared
    # expert, attention, and layers 88-90 expert weights in bf16 while
    # act_fmt is fp8. NVFP4 keeps expert GEMMs at nvfp4 while dense,
    # shared, and act_fmt stay bf16. Mixed precision stays off.
    # Vision is perception_encoder quick_gelu and is not a catalog layer.
    # step-3.5-flash keeps the 0.542 binding.
    # MiMo-V2.6 (MiMoV2ForCausalLM): hidden_act is silu, no shared
    # expert, n_group 1. Flash matches the 0.546 Flash geometry
    # 1 * 16384 + 47 * 8 * 2048 = 786,432. Pro is 70 layers, 384
    # experts, width 1 * 16384 + 69 * 8 * 2048 = 1,146,880. Both keep
    # mxfp4 expert weights (store_dtype mxfp4) while act_fmt is fp8.
    # Vision and audio towers stay off the main stack. mimo-v2-flash
    # keeps the 0.546 binding.
    # Jais-3-32B stays on jais3_swiglu: 64 dense layers, width
    # 64 * 26624 = 1,703,936, one rule. Allow-row ids cannot enter
    # this table. Other K2Horizon rows keep their earlier tables.
    # GLM-5.1 stays on glm5_swiglu with the atria-dawn neighbors.
    # Allow-row ids cannot enter this table.
    # Kimi-K3.1 (KimiK31ForConditionalGeneration): text hidden_act is
    # situ. SituAndMul is not silu(gate)*up. The stack is latent MoE
    # with two shared experts, mxfp4 expert weights, and act_fmt bf16.
    # kimi-k3 stays on kimi_situ. This row stays off that allowlist
    # and off this table. UNBOUND_PRODUCT_RULES stays 40.
    # 0.570 closed the remaining tail MoE rows and bound none of them.
    # N is 0. UNBOUND_MULTI_PRODUCT_RULES stays 42.
    # lfm2.5-24b-a2b-fp8-dspark is the official FP8 Lfm2Moe target plus
    # a DSpark draft. The target geometry matches the 0.526 tuple
    # dense_silu_product and routed_plain_silu_product, and the FP8
    # GEMMs match act_fmt fp8. Phase C binds official base releases
    # only. Speculative draft wrappers stay off.
    # beam-1.0-501b-a23b-nvfp4 keeps the 0.540 Beam geometry
    # (dense_silu_product and routed_gated_silu_product) but ModelOpt
    # NVFP4 leaves expert GEMMs at nvfp4 while act_fmt stays bf16.
    # mlp_mul follows act_fmt, so the expert product does not align.
    # The DFlash2 pair has the same mismatch and an untagged draft.
    # qwen3.8-flash-next-fp4-local is an NVIDIA ModelOpt MIXED_PRECISION
    # local wrapper of Qwen4ExpForConditionalGeneration. Experts are
    # NVFP4, the shared expert is MXFP8, mlp fmt is fp8, and act_fmt
    # stays bf16. The official BF16 base sits inside the front 60.
    # lingbot-video-moe-dmd is a video DiT (LingBotVideoTransformer3DModel,
    # domain gen, 128 experts). It is not a language FFN stack.
    # Every other idx>=60 MoE row already sits in this table, in
    # UNBOUND_PRODUCT_RULES, on a vec_kind allow row, or on the Phase C
    # exclusion ledger recorded by tests/test_core_570.py.
}


@dataclass(frozen=True)
class AllowRow:
    """Catalog ids that bill one frozen kind through the named rule ids.

    ``predicate`` is the Phase B checker (``_pred_<name>``). ``legacy_tagger``
    is that checker's historical name. Extend ``model_ids`` only when the
    predicate already accepts the release. Do not add a swiglu tagger.
    """

    name: str
    vec_kind: str
    rule_ids: tuple[str, ...]
    model_ids: frozenset[str]
    legacy_tagger: str
    predicate: str


def _row(name: str, ids: frozenset[str], tagger: str) -> AllowRow:
    binding = BINDINGS[name]
    return AllowRow(
        name, binding.vec_kind, binding.rule_ids, ids, tagger, "_pred_" + name)


ALLOW_ROWS: tuple[AllowRow, ...] = (
    _row("qwen35_moe", QWEN35_IDS, "_tag_qwen35_moe_vectors"),
    _row("muse_swiglu", MUSE_IDS, "_tag_muse_swiglu_vectors"),
    _row("mixtral_swiglu", MIXTRAL_IDS, "_tag_mixtral_swiglu_vectors"),
    _row("seed_swiglu", SEED_IDS, "_tag_seed_swiglu_vectors"),
    _row("olmo3_swiglu", OLMO3_IDS, "_tag_olmo3_swiglu_vectors"),
    _row("jais3_swiglu", JAIS3_IDS, "_tag_jais3_swiglu_vectors"),
    _row("ernievl_swiglu", ERNIEVL_IDS, "_tag_ernievl_swiglu_vectors"),
    _row("minimax_swiglu", MINIMAX_IDS, "_tag_minimax_swiglu_vectors"),
    _row("ernie300_swiglu", ERNIE300_IDS, "_tag_ernie300_swiglu_vectors"),
    _row("glm5_swiglu", GLM5_IDS, "_tag_glm5_swiglu_vectors"),
)

_ALLOW_BY_KIND = {row.vec_kind: row for row in ALLOW_ROWS}

# Required from_release order. The two slots are not silu allow rows.
# Unrelated taggers stay outside and run before ``_tag_product_cluster``.
TAG_ORDER: tuple[str, ...] = (
    "_tag_qwen35_moe_vectors",
    "_tag_kimi_situ_vectors",
    "_tag_llama3_vectors",
    "_tag_muse_swiglu_vectors",
    "_tag_mixtral_swiglu_vectors",
    "_tag_seed_swiglu_vectors",
    "_tag_olmo3_swiglu_vectors",
    "_tag_jais3_swiglu_vectors",
    "_tag_ernievl_swiglu_vectors",
    "_tag_minimax_swiglu_vectors",
    "_tag_ernie300_swiglu_vectors",
    "_tag_glm5_swiglu_vectors",
)

ORDER_SLOTS = frozenset({
    "_tag_kimi_situ_vectors",
    "_tag_llama3_vectors",
})

LEGACY_TAGGERS: tuple[str, ...] = tuple(
    row.legacy_tagger for row in ALLOW_ROWS)


def allow_row(vec_kind: str) -> AllowRow:
    row = _ALLOW_BY_KIND.get(vec_kind)
    if row is None:
        raise KeyError(vec_kind)
    return row


# Block-norm placement. The dense/MoE emitter asks these predicates.
# Pre-norm fp32 covers the carbon set, Whisper decoder LayerNorm, and the
# 0.458 ERNIE RMSNorm kept on ernie300_swiglu MoE layers. Exaone is post-norm
# and is not in that set. Untagged MoE and kimi_situ are not in either set.
# The strings are existing kinds. This table does not add a vec_kind.
PRE_NORM_FP32 = CARBON_DENSE_KINDS | frozenset({
    "whisper",
    "ernie300_swiglu",
})
POST_NORM_FP32 = frozenset({"exaone4"})
FP32_FINAL_NORM = PRE_NORM_FP32 | POST_NORM_FP32
TTS_FP32_BACKBONE = frozenset({"qwen3", "qwen2_text"})
QK_RMS_WHO = {
    "carbon_qwen": "carbon-x",
    "qwen3vl_text": "qwen3-vl",
    "exaone4": "exaone4",
    "qwen3": "qwen3",
}


def pre_norm_fp32(kind: str) -> bool:
    """True when attn_norm and ffn_norm reduce in fp32 before the sublayer."""
    return kind in PRE_NORM_FP32


def post_norm_fp32(kind: str) -> bool:
    """True when the same norms are emitted after the all-reduce."""
    return kind in POST_NORM_FP32


def fp32_final_norm(kind: str) -> bool:
    """True when final_norm is the published fp32 reduction."""
    return kind in FP32_FINAL_NORM


def tts_fp32_backbone(kind: str) -> bool:
    """True when a TTS head reads one fp32 backbone norm per sequence."""
    return kind in TTS_FP32_BACKBONE


def qk_rms_who(kind: str) -> str:
    """Reject-name for a head-dim q/k RMSNorm, or empty when the kind has none."""
    return QK_RMS_WHO.get(kind, "")


def final_norm_copies(kind: str, final_norm_params: int | None, hidden: int) -> int:
    """Kimi-Audio's qwen2_text row publishes two final RMSNorms. Everyone else is one."""
    if kind == "qwen2_text" and final_norm_params == 2 * hidden:
        return 2
    return 1


def _check_tables() -> None:
    seen: dict[str, str] = {}
    preds: list[str] = []
    for row in ALLOW_ROWS:
        if row.rule_ids != BINDINGS[row.vec_kind].rule_ids:
            raise RuntimeError(f"{row.vec_kind} allow row drifted from its binding")
        if row.predicate != "_pred_" + row.name:
            raise RuntimeError(f"{row.vec_kind} predicate is not _pred_{row.name}")
        preds.append(row.predicate)
        for mid in row.model_ids:
            prev = seen.get(mid)
            if prev is not None:
                raise RuntimeError(f"{mid} is in both {prev} and {row.vec_kind}")
            seen[mid] = row.vec_kind
    if len(preds) != len(set(preds)):
        raise RuntimeError("allow row predicates are not unique")
    named = [row.legacy_tagger for row in ALLOW_ROWS]
    expected = [name for name in TAG_ORDER if name not in ORDER_SLOTS]
    if named != expected:
        raise RuntimeError("allow rows are not in TAG_ORDER")
    if PRE_NORM_FP32 & POST_NORM_FP32:
        raise RuntimeError("pre-norm and post-norm kinds overlap")
    if "kimi_situ" in FP32_FINAL_NORM or "evo2_gelu" in FP32_FINAL_NORM:
        raise RuntimeError("norm predicates captured a protected kind")
    for binding in BINDINGS.values():
        for rule_id in binding.rule_ids:
            if rule_id not in RULES:
                raise RuntimeError(f"{binding.vec_kind} names unknown rule {rule_id}")
    for mid, rule_id in UNBOUND_PRODUCT_RULES.items():
        if rule_id not in RULES:
            raise RuntimeError(f"{mid} names unknown product rule {rule_id}")
        if rule_id in FROZEN_PRODUCT_KINDS:
            raise RuntimeError(f"{mid} product rule is a vec_kind")
        if mid in seen:
            raise RuntimeError(f"{mid} is both an allow row and an unbound product rule")
        if mid in FROZEN_PRODUCT_KINDS:
            raise RuntimeError(f"{mid} collides with a frozen kind")
    for mid, rule_ids in UNBOUND_MULTI_PRODUCT_RULES.items():
        if mid in UNBOUND_PRODUCT_RULES:
            raise RuntimeError(f"{mid} is both an unbound product rule and a multi rule")
        if mid in seen:
            raise RuntimeError(f"{mid} is both an allow row and an unbound multi product rule")
        if mid in FROZEN_PRODUCT_KINDS:
            raise RuntimeError(f"{mid} collides with a frozen kind")
        if len(rule_ids) < 2 or len(set(rule_ids)) != len(rule_ids):
            raise RuntimeError(f"{mid} multi product rules are not two distinct rules")
        for rule_id in rule_ids:
            if rule_id not in RULES:
                raise RuntimeError(f"{mid} names unknown product rule {rule_id}")
            if rule_id in FROZEN_PRODUCT_KINDS:
                raise RuntimeError(f"{mid} product rule is a vec_kind")


_check_tables()


def rule_ids() -> tuple[str, ...]:
    """Stable rule-id list. New billing adds an id here, not a vec_kind."""
    return tuple(RULES)

