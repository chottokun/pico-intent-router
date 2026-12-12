from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm
import torch
from safetensors.torch import load_file, save_file

from pico_intent_router import (
    PicoIntentConfig,
    PicoIntentEmbedder,
    PicoIntentForMaskedLM,
    PicoIntentModel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_ja90_parameter_counts():
    """Verify exact parameter counts matching the paper and original Colab runs."""
    cfg = PicoIntentConfig(
        vocab_size=3072,
        projections=10,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=1,
        num_hidden_layers=2,
        embedding_size=1024,
    )
    base = PicoIntentModel(cfg)
    mlm = PicoIntentForMaskedLM(cfg)
    assert sum(p.numel() for p in base.parameters()) == 90_912
    assert sum(p.numel() for p in mlm.parameters()) == 127_146

    x = torch.randint(0, 3072, (2, 16))
    labels = torch.full_like(x, -100)
    labels[:, 3] = x[:, 3]
    out = mlm(input_ids=x, labels=labels)
    assert out.logits.shape == (2, 16, 3072)
    assert torch.isfinite(out.loss)


def test_three_stage_from_scratch_pipeline_smoke(tmp_path: Path):
    """Run Stage 1 (tokenizer) -> Stage 2 (MLM) -> Stage 3 (distill) offline on CPU."""
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path

    eval_path = REPO_ROOT / "data" / "eval_physical_ai_v2_200.jsonl"
    sentences = [
        json.loads(ln)["text"]
        for ln in eval_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    corpus_path = tmp_path / "mini_ja_corpus.txt"
    corpus_path.write_text("\n".join(sentences), encoding="utf-8")

    # Stage 1: Tokenizer (5 special + 256 byte pieces + subwords -> 640 vocab)
    tok_dir = tmp_path / "stage1_tok"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "training" / "train_tokenizer.py"),
            "--input-text",
            str(corpus_path),
            "--vocab-size",
            "640",
            "--character-coverage",
            "0.98",
            "--output-dir",
            str(tok_dir),
        ],
        check=True,
        env=env,
    )
    tok_model = tok_dir / "pico_intent_ja_sp.model"
    assert tok_model.exists()
    sp = spm.SentencePieceProcessor(model_file=str(tok_model))
    assert sp.get_piece_size() == 640
    assert sp.pad_id() == 0
    assert sp.piece_to_id("[MASK]") >= 0

    # Stage 2: MLM pretraining
    mlm_dir = tmp_path / "stage2_mlm"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "training" / "pretrain_mlm.py"),
            "--tokenizer",
            str(tok_model),
            "--input-text",
            str(corpus_path),
            "--max-len",
            "32",
            "--steps",
            "5",
            "--batch-size",
            "4",
            "--log-every",
            "5",
            "--device",
            "cpu",
            "--output-dir",
            str(mlm_dir),
        ],
        check=True,
        env=env,
    )
    base_weights = mlm_dir / "model.safetensors"
    assert base_weights.exists()
    assert (mlm_dir / "pico_intent_ja_90_mlm_base.safetensors").exists()

    # Stage 3: General embedding distillation (MNRL offline smoke mode)
    triplets_path = tmp_path / "mini_triplets.jsonl"
    triplets = [
        {
            "premise": "エアコンの温度を下げてください。",
            "positive": "部屋を涼しくして。",
            "negative": "暖房を強くしてください。",
        },
        {
            "premise": "照明を消してください。",
            "positive": "電気をオフにして。",
            "negative": "部屋を明るくしてください。",
        },
    ] * 8
    triplets_path.write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in triplets), encoding="utf-8"
    )
    embed_dir = tmp_path / "stage3_embed"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "training" / "distill_general.py"),
            "--tokenizer",
            str(tok_model),
            "--base-weights",
            str(base_weights),
            "--triplets-jsonl",
            str(triplets_path),
            "--teacher",
            "none",
            "--batch-size",
            "4",
            "--log-every",
            "2",
            "--device",
            "cpu",
            "--output-dir",
            str(embed_dir),
        ],
        check=True,
        env=env,
    )
    final_weights = embed_dir / "pico_intent_ja_90.safetensors"
    assert final_weights.exists()

    # Verify the from-scratch trained weights load cleanly into PicoIntentEmbedder
    embedder = PicoIntentEmbedder.from_pretrained(
        sp_model_path=tok_model,
        weights_path=final_weights,
        config_dict={
            "vocab_size": 640,
            "projections": 10,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 1,
            "num_hidden_layers": 2,
            "embedding_size": 1024,
        },
    )
    vecs = embedder.encode_numpy(["エアコンを下げて", "電気を消して"])
    assert vecs.shape == (2, 1024)
    norms = np.linalg.norm(vecs, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_distill_general_with_mock_teacher(tmp_path: Path, monkeypatch, capsys):
    """Verify Stage 3 teacher-student distillation path using a deterministic mock teacher."""
    training_dir = str(REPO_ROOT / "training")
    monkeypatch.syspath_prepend(training_dir)
    import distill_general

    eval_path = REPO_ROOT / "data" / "eval_physical_ai_v2_200.jsonl"
    sentences = [
        json.loads(ln)["text"]
        for ln in eval_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    corpus_path = tmp_path / "mini_ja_corpus.txt"
    corpus_path.write_text("\n".join(sentences), encoding="utf-8")

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok_prefix = tok_dir / "pico_intent_ja_sp"
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(tok_prefix),
        vocab_size=640,
        character_coverage=0.98,
        model_type="unigram",
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=["[MASK]"],
        byte_fallback=True,
    )
    tok_model = tok_dir / "pico_intent_ja_sp.model"

    torch.manual_seed(42)
    cfg = PicoIntentConfig(
        vocab_size=640,
        projections=10,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=1,
        num_hidden_layers=2,
        embedding_size=1024,
    )
    base_model = PicoIntentModel(cfg)
    before_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    base_weights = tmp_path / "base_weights.safetensors"
    save_file(before_state, str(base_weights))

    triplets_path = tmp_path / "triplets.jsonl"
    triplets = [
        {"premise": "エアコンの温度を下げて", "positive": "部屋を涼しくして", "negative": "暖房を強くして"},
        {"premise": "照明を消して", "positive": "電気をオフにして", "negative": "部屋を明るくして"},
    ] * 4
    triplets_path.write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in triplets), encoding="utf-8"
    )

    class DummySentenceTransformer:
        def __init__(self, model_name: str, device: str = "cpu"):
            self.model_name = model_name
            self.device = device

        def encode(self, texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
            rng = np.random.default_rng(123)
            vecs = rng.standard_normal((len(texts), 1024)).astype(np.float32)
            norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
            return vecs / np.clip(norms, 1e-12, None)

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(SentenceTransformer=DummySentenceTransformer),
    )
    out_dir = tmp_path / "distill_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "distill_general.py",
            "--tokenizer",
            str(tok_model),
            "--base-weights",
            str(base_weights),
            "--triplets-jsonl",
            str(triplets_path),
            "--teacher",
            "mock/ruri-v3-310m",
            "--batch-size",
            "4",
            "--log-every",
            "1",
            "--device",
            "cpu",
            "--output-dir",
            str(out_dir),
        ],
    )
    distill_general.main()
    captured = capsys.readouterr()
    m = re.search(r"distill=([0-9.eE+-]+|nan|inf)", captured.out, re.IGNORECASE)
    assert m is not None, f"distill= not found in stdout: {captured.out}"
    distill_val = float(m.group(1))
    assert math.isfinite(distill_val) and distill_val > 0.0

    final_weights = out_dir / "pico_intent_ja_90.safetensors"
    assert final_weights.exists()
    after_state = load_file(str(final_weights))
    assert any(not torch.equal(before_state[k], after_state[k]) for k in before_state)

    emb = PicoIntentEmbedder.from_pretrained(
        sp_model_path=tok_model,
        weights_path=final_weights,
        config_dict=cfg.to_dict(),
    )
    vecs = emb.encode_numpy(["エアコンを下げて", "電気を消して"])
    assert vecs.shape == (2, 1024)
    assert np.all(np.isfinite(vecs))
    assert np.allclose(np.linalg.norm(vecs, axis=-1), 1.0, atol=1e-4)


def test_demo_cli_one_shot():
    """Verify examples/demo_cli.py runs cleanly in one-shot ONNX mode."""
    pytest.importorskip("onnxruntime")
    models_dir = REPO_ROOT / "models"
    if not (models_dir / "pico_intent_ja_90_general_fp32.onnx").exists():
        pytest.skip("ONNX model not present in models/")
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path

    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "examples" / "demo_cli.py"),
            "--model-dir",
            str(models_dir),
            "--backend",
            "onnx",
            "--query",
            "リビングのエアコンの温度を下げて",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "latency=" in res.stdout
    assert "operate_appliance" in res.stdout and "reason=accepted" in res.stdout
