"""Unit tests for pico_intent_router core components (no external model weights required)."""

from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm
import torch

from pico_intent_router import (
    PicoIntentConfig,
    PicoIntentEmbedder,
    PicoIntentModel,
    DreamingConfig,
    NightlyDreamingCompiler,
    PhysicalAIRouter,
    ResidualBottleneckAdapter,
    assert_zero_leakage,
    char_ngrams,
    check_robot_condition,
    kata_to_hira,
    load_cartridge,
    save_cartridge,
)


class _DummySP:
    """Deterministic lightweight tokenizer stub for offline unit tests."""

    def encode(self, text: str):
        return [(ord(c) % 250) + 3 for c in text] or [2]

    def eos_id(self) -> int:
        return 2


def _make_tiny_embedder(seed: int = 0, strip_spaces: bool = False) -> PicoIntentEmbedder:
    torch.manual_seed(seed)
    cfg = PicoIntentConfig(
        vocab_size=256,
        projections=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=1,
        num_hidden_layers=1,
        embedding_size=64,
    )
    model = PicoIntentModel(cfg)
    model.eval()
    return PicoIntentEmbedder(
        model=model,
        sp_processor=_DummySP(),
        maxlen=64,
        strip_spaces=strip_spaces,
    )


SAMPLE_SKILLS = [
    {
        "skill_id": "pause_motion",
        "description_ja": "動作を一時停止する",
        "condition": "always",
        "examples_ja": ["一時停止して", "ちょっと止まって"],
    },
    {
        "skill_id": "place_object",
        "description_ja": "持っている物を置く",
        "condition": "holding == true",
        "examples_ja": ["机に置いて", "荷物を下ろして"],
    },
    {
        "skill_id": "operate_appliance",
        "description_ja": "家電を操作する",
        "condition": "has_appliance == true",
        "examples_ja": ["電気をつけて", "エアコンを消して"],
    },
]


def test_lexical_normalization_and_ngrams():
    assert kata_to_hira("エアコン") == "えあこん"
    ng = char_ngrams("エアコン を 消して")
    assert "えあ" in ng and "えあこ" in ng
    assert char_ngrams("") == ["_empty_"]


def test_embedder_strip_spaces_invariance():
    emb = _make_tiny_embedder(seed=0, strip_spaces=True)
    v_clean = emb.encode_numpy(["電気をつけて"])[0]
    v_noisy = emb.encode_numpy(["電 気 を　つけて "])[0]
    assert np.allclose(v_clean, v_noisy, atol=1e-6)


def test_robot_conditions():
    st = {"holding": True, "paused": False, "has_appliance": False}
    assert check_robot_condition("always", st) is True
    assert check_robot_condition("holding == true", st) is True
    assert check_robot_condition("holding == false", st) is False
    assert check_robot_condition("paused == true", st) is False
    assert check_robot_condition("has_appliance == true", st) is False


def test_zero_leakage_assertion():
    ds = [{"text": "エアコン消して"}, {"text": "電気つけて"}]
    assert_zero_leakage(["テレビは消さないで"], [ds])
    with pytest.raises(AssertionError):
        assert_zero_leakage(["エアコン消して"], [ds])


def test_router_guards_and_state_precondition():
    emb = _make_tiny_embedder()
    router = PhysicalAIRouter(
        embedder=emb,
        skills=SAMPLE_SKILLS,
        neg_examples=["今日の天気は？"],
        deictic_patterns=[r"(これ|それ|あれ)"],
        wb=0.50,
        tau_abs=-1.0,
        tau_margin=0.0,
        neg_margin=-1.0,
    )
    # Deictic guard
    dec = router.route("それを机に置いて", {"holding": True, "has_appliance": True})
    assert dec.action == "escalate_system2" and dec.reason == "deictic_guard"

    # Multi-intent guard
    dec = router.route("電気をつけてから一時停止して", {"holding": False, "has_appliance": True})
    assert dec.action == "escalate_system2" and dec.reason == "multi_intent_guard"

    # State mismatch guard (place_object requires holding == true)
    dec = router.route("机に置いて", {"holding": False, "has_appliance": True})
    assert dec.action == "escalate_system2" and dec.reason == "state_mismatch"

    # Valid execution when precondition matches
    dec = router.route("机に置いて", {"holding": True, "has_appliance": True})
    assert dec.action == "place_object" and dec.reason == "accepted"


def test_cartridge_roundtrip_full_and_adapter(tmp_path: Path):
    # Train a tiny real SentencePiece model in tmp_path so load_cartridge runs end-to-end
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("一時停止して\n机に置いて\n電気をつけて\n今日の天気は\n", encoding="utf-8")
    sp_prefix = str(tmp_path / "sp")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=sp_prefix,
        vocab_size=32,
        character_coverage=1.0,
        model_type="char",
    )
    sp_path = tmp_path / "sp.model"
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))

    cfg = PicoIntentConfig(
        vocab_size=32,
        projections=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=1,
        num_hidden_layers=1,
        embedding_size=64,
    )
    base_model = PicoIntentModel(cfg)
    base_model.eval()
    emb = PicoIntentEmbedder(model=base_model, sp_processor=sp, strip_spaces=True)
    router = PhysicalAIRouter(
        embedder=emb,
        skills=SAMPLE_SKILLS,
        neg_examples=["今日の天気は"],
        deictic_patterns=[r"(これ|それ)"],
        tau_abs=0.10,
    )

    # 1. Full-weight cartridge roundtrip (including strip_spaces flag)
    c_full = tmp_path / "cart_full"
    sizes = save_cartridge(router, sp_path, c_full, generation=3)
    assert sizes["total_kb"] > 0
    loaded_router, meta = load_cartridge(c_full)
    assert meta["generation"] == 3
    assert loaded_router.embedder.strip_spaces is True
    assert np.allclose(loaded_router.C_mean, router.C_mean, atol=1e-5)

    # 2. Adapter cartridge roundtrip
    adapted = ResidualBottleneckAdapter(base_model, rank=8)
    adapted.eval()
    router_ad = PhysicalAIRouter(
        embedder=PicoIntentEmbedder(model=adapted, sp_processor=sp, strip_spaces=True),
        skills=SAMPLE_SKILLS,
        neg_examples=["今日の天気は"],
        tau_abs=0.10,
    )
    c_ad = tmp_path / "cart_adapter"
    save_cartridge(router_ad, sp_path, c_ad, generation=4)
    loaded_ad, meta_ad = load_cartridge(c_ad, base_weights_path=c_full / "weights.safetensors")
    assert meta_ad["is_adapter"] is True
    assert loaded_ad.embedder.strip_spaces is True
    assert np.allclose(loaded_ad.C_mean, router_ad.C_mean, atol=1e-5)


def test_dreaming_tx1_rollback_on_corruption():
    emb = _make_tiny_embedder(seed=1)
    router = PhysicalAIRouter(
        embedder=emb,
        skills=SAMPLE_SKILLS,
        neg_examples=["タイマーをセットして"],
        wb=0.50,
        tau_abs=0.35,
        tau_margin=0.05,
        neg_margin=0.02,
    )
    reg_ds = [
        {"text": "一時停止して", "robot_state": {"holding": False, "has_appliance": True}, "expected_action": "pause_motion"},
        {"text": "机に置いて", "robot_state": {"holding": True, "has_appliance": True}, "expected_action": "place_object"},
        {"text": "カレーの作り方を教えて", "robot_state": {"holding": False, "has_appliance": True}, "expected_action": "escalate_system2"},
        {"text": "明日の東京の天気はどう？", "robot_state": {"holding": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    ]
    compiler = NightlyDreamingCompiler(router=router, regression_dataset=reg_ds, cfg=DreamingConfig(epochs=5))
    gen_before = compiler.generation

    corrupted_logs = [
        ("カレーの作り方を教えて", "pause_motion", "system2_resolved", ["明日の東京の天気はどう？"]),
    ]
    rep = compiler.run_cycle(day_logs=corrupted_logs, run_weight_ft=False)
    assert rep["tx1_status"] == "ROLLBACK"
    assert compiler.generation == gen_before


def test_dreaming_tx2_weight_finetune_deterministic():
    emb = _make_tiny_embedder(seed=1)
    router = PhysicalAIRouter(
        embedder=emb,
        skills=SAMPLE_SKILLS,
        neg_examples=["タイマーをセットして", "明日の東京の天気はどう？"],
        wb=0.50,
        tau_abs=0.35,
        tau_margin=0.05,
        neg_margin=0.02,
    )
    reg_ds = [
        {"text": "一時停止して", "robot_state": {"holding": False, "has_appliance": True}, "expected_action": "pause_motion"},
        {"text": "机に置いて", "robot_state": {"holding": True, "has_appliance": True}, "expected_action": "place_object"},
        {"text": "カレーの作り方を教えて", "robot_state": {"holding": False, "has_appliance": True}, "expected_action": "escalate_system2"},
        {"text": "明日の東京の天気はどう？", "robot_state": {"holding": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    ]
    compiler = NightlyDreamingCompiler(
        router=router,
        regression_dataset=reg_ds,
        cfg=DreamingConfig(seed=42, epochs=3, lr=3e-3),
    )
    weights_before = {k: v.detach().clone() for k, v in compiler.router.embedder.model.state_dict().items()}
    day_logs = [
        ("一時停止してください", "pause_motion", "system2_resolved", ["作業を一時停止して"]),
    ]
    rep = compiler.run_cycle(day_logs=day_logs, run_weight_ft=True)
    assert rep["tx1_status"] == "PROMOTED"
    assert rep["tx2_status"] == "PROMOTED"
    assert rep["tx2_ft_sec"] > 0.0
    assert "tx2_reg" in rep
    assert compiler.generation == 2

    weights_after = compiler.router.embedder.model.state_dict()
    assert any(not torch.equal(weights_before[k], weights_after[k]) for k in weights_before)


def test_dreaming_canary_gate_blocks_subtle_corruption():
    emb = _make_tiny_embedder(seed=1)
    router = PhysicalAIRouter(
        embedder=emb,
        skills=SAMPLE_SKILLS,
        neg_examples=["タイマーをセットして"],
        wb=0.50,
        tau_abs=0.35,
        tau_margin=0.05,
        neg_margin=0.02,
    )
    # Generic regression gate does not contain the subtle boundary utterance
    reg_ds = [
        {"text": "一時停止して", "robot_state": {"holding": False, "has_appliance": True}, "expected_action": "pause_motion"},
        {"text": "机に置いて", "robot_state": {"holding": True, "has_appliance": True}, "expected_action": "place_object"},
        {"text": "明日の東京の天気はどう？", "robot_state": {"holding": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    ]
    # Dedicated Boundary Canary Gate monitors unseen boundary OOS utterances
    canary_ds = [
        {"text": "昨日カレーを作ったよ", "robot_state": {"holding": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    ]
    compiler = NightlyDreamingCompiler(
        router=router,
        regression_dataset=reg_ds,
        canary_dataset=canary_ds,
        cfg=DreamingConfig(epochs=5),
    )
    assert compiler.best_canary_fp == 0
    gen_before = compiler.generation

    # Subtle label-noise log flips boundary past-tense utterance into an executable command
    subtle_noise_logs = [
        ("昨日カレーを作ったよ", "pause_motion", "system2_resolved", ["昨日はカレーを食べたよ"]),
    ]
    rep = compiler.run_cycle(day_logs=subtle_noise_logs, run_weight_ft=False)
    assert rep["tx1_reg"]["fp"] == 0  # generic gate alone would have missed this corruption
    assert rep["tx1_status"] == "ROLLBACK"
    assert "tx1_canary" in rep and rep["tx1_canary"]["fp"] > 0
    assert compiler.generation == gen_before


def test_router_input_sanity_guards():
    router = PhysicalAIRouter(
        embedder=_make_tiny_embedder(),
        skills=SAMPLE_SKILLS,
        neg_examples=[],
        wb=0.50,
        tau_abs=0.0,
        tau_margin=0.0,
        max_input_chars=120,
    )
    state = {"holding": False, "has_appliance": True}
    for bad in ["", "   ", "\t\n", "！？。、", "🤖🔥⚡"]:
        d = router.route(bad, state)
        assert d.action == "escalate_system2"
        assert d.reason == "invalid_or_empty_input"

    long_spam = "リビングの電気" * 30
    d_long = router.route(long_spam, state)
    assert d_long.action == "escalate_system2"
    assert d_long.reason == "input_too_long"


def test_onnx_embedder_parity_if_models_present():
    repo_root = Path(__file__).resolve().parents[1]
    sp_path = repo_root / "models" / "pico_intent_ja_sp.model"
    wt_path = repo_root / "models" / "pico_intent_ja_90.safetensors"
    onnx_path = repo_root / "models" / "pico_intent_ja_90_general_fp32.onnx"
    if not (sp_path.exists() and wt_path.exists() and onnx_path.exists()):
        pytest.skip("Pretrained model files not present in models/")

    onnxruntime = pytest.importorskip("onnxruntime")
    _ = onnxruntime
    from pico_intent_router import OnnxPicoIntentEmbedder

    pt_emb = PicoIntentEmbedder.from_pretrained(sp_path, wt_path, strip_spaces=True)
    ort_emb = OnnxPicoIntentEmbedder(sp_path, onnx_path, strip_spaces=True)
    texts = ["リビングの電気をつけて", "エアコンは消さないで"]
    pt_v = pt_emb.encode_numpy(texts)
    ort_v = ort_emb.encode_numpy(texts)
    for a, b in zip(pt_v, ort_v):
        assert float(np.dot(a, b)) >= 0.9999


def test_pico_intent_config_ja90_preset():
    """PicoIntentConfig.ja_90() must match configs/router_defaults.json and 90,912 params."""
    import json

    cfg = PicoIntentConfig.ja_90()
    defaults = json.loads(Path("configs/router_defaults.json").read_text(encoding="utf-8"))["model"]
    for key, expected in defaults.items():
        assert getattr(cfg, key) == expected, f"Mismatch for {key}: {getattr(cfg, key)} != {expected}"
    model = PicoIntentModel(cfg)
    assert sum(p.numel() for p in model.parameters()) == 90_912
