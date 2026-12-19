"""0.498: Kimi-K3.1-Pro on the existing Kimi hybrid builder plus the indexer.

moonshotai/Kimi-K3.1-Pro (2026-11-02) is KimiK31ForConditionalGeneration.
The outer model_type is kimi_k31 and the text model_type is kimi_linear.
The text stack matches Kimi-K3 except dsa_config on the 24 full-attention
layers. Those layers reuse the existing lightning indexer. No new vec_kind
and no new product_rule. The situ width matches billed kimi-k3, so the row
stays out of UNBOUND_PRODUCT_RULES and off the kimi_situ allowlist.
"""
from __future__ import annotations

import copy

from accel_dse import __version__
from accel_dse.core.catalog import entries, get_model, list_models
from accel_dse.core.model import _KIMI_SITU, _kimi_dsa, _tc, from_release, load_release
from accel_dse.core.vector_rules import GLM5_IDS, UNBOUND_PRODUCT_RULES
from accel_dse.core.vision import video_pre


_HF = "moonshotai/Kimi-K3.1-Pro"
_MID = "kimi-k3.1-pro"
_INDEXER = 24 * (1536 * 4096 + 7168 * 128 + 7168 * 32 + 128 + 128)
_SITU = 1 * 33792 + 92 * (16 * 3072 + 2 * 3072)
_DSA = (4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48,
        52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93)


def _core(L):
    f, c = L.ffn, L.core
    return (
        c.kind, c.idx_heads, c.idx_dim, c.topk, c.idx_rope,
        tuple((x.name, x.k, x.n) for x in L.attn_linears),
        f.kind, f.d_ff, f.n_experts, f.top_k, f.d_expert, f.n_shared, f.d_shared, f.latent,
        L.misc_params, L.product_rule,
    )


def test_version():
    assert __version__ == "0.550.0"


def test_kimi_k31_reuses_k3_and_the_indexer():
    ids = [e["id"] for e in entries()]
    assert len(ids) == 388
    assert ids[58:60] == ["wan2.1-14b", "wan2.1-1.3b"]
    assert ids.index(_MID) == 376
    assert ids.index("microsoft-decision-1") == 387
    assert ids[ids.index("ling-3.2-flash") + 1] == _MID

    m, k3 = get_model(_MID), get_model("kimi-k3")
    rel, old = load_release(_HF), load_release(k3.hf_id)
    cfg, tc = rel["config"], rel["config"]["text_config"]
    assert m.hf_id == _HF == rel["repo"]
    assert cfg["architectures"] == ["KimiK31ForConditionalGeneration"]
    assert cfg["model_type"] == "kimi_k31" and tc["model_type"] == "kimi_linear"
    assert cfg["dtype"] == "bfloat16" and "quantization_config" not in cfg
    assert cfg["auto_map"] == {"AutoConfig": "configuration_kimi_k3.KimiK3Config"}
    assert "auto_map" not in tc
    assert _tc(cfg)["model_type"] == "kimi_linear"
    assert _tc(cfg)["dsa_config"]["dsa_layers"] == list(_DSA)
    q, q3 = tc["quantization_config"], old["config"]["text_config"]["quantization_config"]
    assert q["quant_method"] == "compressed-tensors" and q["format"] == "mxfp4-pack-quantized"
    assert rel["quantization_config"] == q
    extra = [name for name in q["ignore"] if name not in q3["ignore"]]
    assert extra == [
        r"re:.*block_sparse_moe\.gate$",
        r"re:.*block_sparse_moe\.routed_expert_(up|down)_proj.*",
    ]
    assert tc["hidden_act"] == "situ"
    assert tc["activation_situ_beta"] == 4.0 and tc["activation_situ_linear_beta"] == 25.0
    assert (tc["hidden_size"], tc["num_hidden_layers"], tc["num_experts"],
            tc["num_experts_per_token"], tc["num_shared_experts"]) == (7168, 93, 896, 16, 2)
    assert tc["moe_intermediate_size"] == 3072 and tc["routed_expert_hidden_size"] == 3584
    assert tc["first_k_dense_replace"] == 1 and tc["num_nextn_predict_layers"] == 0
    assert tc["mla_use_output_gate"] is True and tc["latent_moe_use_norm"] is True
    assert tc["linear_attn_config"] == old["config"]["text_config"]["linear_attn_config"]
    dsa = tc["dsa_config"]
    assert dsa["dsa_layers"] == tc["linear_attn_config"]["full_attn_layers"] == list(_DSA)
    assert (dsa["index_num_heads"], dsa["index_head_dim"], dsa["index_topk"],
            dsa["index_rope_dim"]) == (32, 128, 2048, 0)
    assert dsa["index_k_norm_type"] == "layernorm"
    assert dsa["index_topk_freq"] == 1 and dsa["index_skip_topk_offset"] == 1
    assert "dsa_config" not in old["config"]["text_config"]

    assert m.arch == "混合注意力（KDA + 门控 MLA / DSA）"
    assert k3.arch == "混合注意力（linear + full）"
    assert m.hidden == k3.hidden == 7168 and len(m.layers) == len(k3.layers) == 93
    assert not m.mtp_layers and not k3.mtp_layers
    assert m.vision == k3.vision and m.vision.params == 447_358_976
    assert m.vision.family == "kimi" and m.vision.ln_mode == "k3"
    assert video_pre(m) is None
    for i, (a, b) in enumerate(zip(m.layers, k3.layers)):
        if (i + 1) not in _DSA:
            assert _core(a) == _core(b), i
        else:
            assert a.core.kind == "mla" and a.core.idx_heads == 32 and a.core.idx_dim == 128
            assert a.core.topk == 2048 and a.core.idx_rope == 0
            assert [x.name for x in a.attn_linears] == [
                "q_a", "q_b", "kv_a", "kv_b", "o", "idx_q", "idx_k", "idx_w", "o_gate"]
            by = {x.name: x for x in a.attn_linears}
            assert (by["idx_q"].k, by["idx_q"].n) == (1536, 4096)
            assert (by["idx_k"].k, by["idx_k"].n) == (7168, 128)
            assert (by["idx_w"].k, by["idx_w"].n) == (7168, 32)
            assert a.misc_params - b.misc_params == 256
            dropped = tuple(x for x in a.attn_linears if not x.name.startswith("idx_"))
            assert dropped == b.attn_linears
            assert _core(a)[6:14] == _core(b)[6:14]
            assert a.product_rule == ""
    assert {L.vec_kind for L in m.layers} == {""}
    assert {L.product_rule for L in m.layers} == {""}
    assert m.vec_kind == "" and _MID not in UNBOUND_PRODUCT_RULES and _MID not in _KIMI_SITU
    assert _KIMI_SITU == frozenset({"kimi-k3"}) and k3.vec_kind == "kimi_situ"
    assert _SITU == 5_121_024
    assert m.params() - k3.params() == _INDEXER == 178_526_208
    assert m.release_params - k3.release_params == _INDEXER
    assert (k3.release_params - k3.params()) == (m.release_params - m.params()) == 3_012_768
    assert abs(m.param_check()["rel_err"]) < 2e-6
    assert m.active_params() - k3.active_params() == _INDEXER
    assert rel["n_tensors"] - old["n_tensors"] == 120
    assert rel["bytes_total"] - old["bytes_total"] == _INDEXER * 2
    assert rel["bytes_llm"] - old["bytes_llm"] == _INDEXER * 2
    assert rel["params_llm"] == 2_779_663_004_416 and rel["params_vision"] == old["params_vision"]
    assert rel["params_mtp"] == 0 and rel["bytes_mtp"] == 0
    assert m.quantized_release is True and m.act_fmt == "bf16" and m.kv_fmt == "bf16"
    assert m.fmt("expert") == k3.fmt("expert") and m.fmt("expert").fmt == "mxfp4"
    # The new indexer tensors are bf16. attn and norm already mix a little fp32,
    # so the weighted bits move. The fp32 buckets themselves do not.
    assert m.fmt("attn").fmt == "bf16" and m.fmt("norm").fmt == "bf16"
    assert rel["roles"]["attn"]["fp32"] == old["roles"]["attn"]["fp32"]
    assert rel["roles"]["norm"]["fp32"] == old["roles"]["norm"]["fp32"]
    for role in ("embed", "expert", "lm_head", "mlp", "router", "shared_expert", "vision"):
        assert rel["roles"][role] == old["roles"][role], role
    assert rel["roles"]["attn"]["bf16"]["params"] - old["roles"]["attn"]["bf16"]["params"] == 178_520_064
    assert rel["roles"]["norm"]["bf16"]["params"] - old["roles"]["norm"]["bf16"]["params"] == 6_144
    only = [n for n in m.notes if n not in k3.notes]
    assert len(only) == 1 and only[0].startswith("Kimi-K3.1 DSA：24 层")
    assert [n for n in k3.notes if n not in m.notes][0].startswith("0.469:")
    assert m.coverage == "full" and m.tie_embeddings is False
    assert m.max_ctx == k3.max_ctx == 1_048_576 and m.vocab == 163840
    assert rel.get("domain") is None
    listed = next(e for e in list_models() if e["id"] == _MID)
    assert listed["domain"] == "vlm" and listed["provider"] == "kimi" and listed["family"] == "Kimi-K3.1"
    assert [e["id"] for e in list_models() if e["family"] == "Kimi-K3.1"] == [_MID]
    assert next(e for e in entries() if e["id"] == _MID)["decision"] is False


def test_without_dsa_the_stack_matches_k3():
    rel = load_release(_HF)
    cfg = copy.deepcopy(rel["config"])
    del cfg["text_config"]["dsa_config"]
    bare = from_release(_MID, _HF, rel, cfg)
    k3 = get_model("kimi-k3")
    assert bare.arch == k3.arch
    assert [_core(L) for L in bare.layers] == [_core(L) for L in k3.layers]
    assert all(L.core.idx_heads == 0 for L in bare.layers)


def test_dsa_config_must_match_the_published_indexer():
    rel = load_release(_HF)

    def run(edit):
        cfg = copy.deepcopy(rel["config"])
        edit(cfg["text_config"])
        return from_release(_MID, _HF, rel, cfg)

    bad_type = copy.deepcopy(_tc(rel["config"]))
    bad_type["model_type"] = "kimi_k3"
    try:
        _kimi_dsa(bad_type)
    except ValueError as exc:
        assert str(exc) == "kimi dsa model_type is not kimi_linear"
    else:
        raise AssertionError("kimi dsa model_type is not kimi_linear")
    cases = (
        (lambda tc: tc["dsa_config"].__setitem__("dsa_layers", [4]),
         "kimi dsa layers are not the full attention layers"),
        (lambda tc: tc["dsa_config"].__setitem__("index_rope_dim", -1),
         "kimi dsa indexer shape is not positive"),
        (lambda tc: tc["dsa_config"].__setitem__("index_k_norm_type", "rmsnorm"),
         "kimi dsa k norm is not layernorm"),
        (lambda tc: tc["dsa_config"].__setitem__("index_topk_freq", 2),
         "kimi dsa topk freq is not 1"),
        (lambda tc: tc["dsa_config"].__setitem__("index_skip_topk_offset", 0),
         "kimi dsa skip offset is not 1"),
    )
    for edit, needle in cases:
        try:
            run(edit)
        except ValueError as exc:
            assert str(exc) == needle, str(exc)
        else:
            raise AssertionError(needle)


def test_glm_phase_c_unchanged():
    for mid in ("glm-4.5", "glm-4.6"):
        m = get_model(mid)
        assert m.vec_kind == "" and mid not in GLM5_IDS and mid not in UNBOUND_PRODUCT_RULES
        assert {L.product_rule for L in m.layers} == {""}
        assert {L.vec_kind for L in m.layers} == {""}


def test_fingerprints_unchanged():
    import hashlib
    import json

    from tests.test_core_0100 import _fp

    def fpx(top):
        from accel_dse.core.evaluate import evaluate
        from accel_dse.core.scenario import Scenario
        h = hashlib.sha256()
        for e in entries()[:60]:
            if e["id"].startswith("deepseek-v4"):
                continue
            for extra in ({}, {"chip": {"slc_mib": 256}}, {"chip": {"slc_mib": 256, "slc_policy": "lru"}},
                          {"layout": {"tp": 2}}):
                try:
                    h.update(json.dumps(evaluate(Scenario.from_dict({"model": e["id"], **top, **extra})).summary(),
                                        sort_keys=True, default=str).encode())
                except Exception as ex:  # noqa: BLE001
                    h.update(type(ex).__name__.encode())
        return h.hexdigest()[:16]

    assert _fp({"exec_overlap": "stage"}) == "f54f33dfa13cdd41"
    assert _fp({}) == "e690d8b4df648f44"
    assert fpx({"exec_overlap": "stage"}) == "5c058c9ed0f8f61e"
    assert fpx({}) == "8b2b2628ae241327"
