#!/usr/bin/env python3
"""Minimal interactive & one-shot CLI demo for pico-intent-router.

Try Japanese Physical AI utterances in ~0.45 ms (ONNX FP32) or PyTorch on CPU.

Note: This CLI initializes the base Day 0 model (`configs/physical_ai_candidates.json`)
with an empty negative bank (`neg_examples=[]`, prior to Nightly Dreaming adaptation).
Therefore, negation/past-tense boundary rejection requires Nightly Dreaming / negative
bank adaptation and is not active in this unadapted Day 0 demo.

Examples:
    # One-shot query
    python3 examples/demo_cli.py --model-dir ./models --query "リビングのエアコンの温度を下げて"

    # Interactive REPL
    python3 examples/demo_cli.py --model-dir ./models --backend onnx
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from pico_intent_router import (  # noqa: E402
    OnnxPicoIntentEmbedder,
    PhysicalAIRouter,
    PicoIntentEmbedder,
)


def build_router(
    model_dir: Path, config_path: Path, defaults_path: Path, backend: str
) -> PhysicalAIRouter:
    defaults = json.loads(defaults_path.read_text(encoding="utf-8"))
    router_cfg = defaults.get("router", {})
    strip_spaces = bool(router_cfg.get("strip_spaces", True))

    sp_path = model_dir / "pico_intent_ja_sp.model"
    if backend == "onnx":
        onnx_path = model_dir / "pico_intent_ja_90_general_fp32.onnx"
        embedder = OnnxPicoIntentEmbedder(
            onnx_path=onnx_path, sp_model_path=sp_path, strip_spaces=strip_spaces
        )
    else:
        weights_path = model_dir / "pico_intent_ja_90.safetensors"
        embedder = PicoIntentEmbedder.from_pretrained(
            sp_model_path=sp_path,
            weights_path=weights_path,
            strip_spaces=strip_spaces,
        )

    cand_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    return PhysicalAIRouter(
        embedder=embedder,
        skills=cand_cfg["skills"],
        deictic_patterns=cand_cfg.get("deictic_patterns", []),
        multi_intent_patterns=router_cfg.get("multi_intent_patterns"),
        wb=float(router_cfg.get("wb", 0.50)),
        tau_abs=float(router_cfg.get("tau_abs", 0.20)),
        tau_margin=float(router_cfg.get("tau_margin", 0.05)),
        neg_margin=float(router_cfg.get("neg_margin", -0.02)),
    )


DEFAULT_ROBOT_STATE = {"paused": False, "holding": False, "has_appliance": True}


def run_query(router: PhysicalAIRouter, query: str) -> None:
    t0 = time.perf_counter()
    dec = router.route(query, DEFAULT_ROBOT_STATE)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    skill_str = dec.top1_skill or "-"
    print(
        f"[{dec.action:11s}] skill={skill_str:24s} "
        f"sim_a={dec.top1_sim_a:.3f} margin={dec.fused_margin:.3f} "
        f"latency={elapsed_ms:.3f} ms | reason={dec.reason}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive/one-shot CLI demo for pico-intent-router."
    )
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument(
        "--candidates",
        type=Path,
        default=REPO_ROOT / "configs" / "physical_ai_candidates.json",
    )
    parser.add_argument(
        "--defaults",
        type=Path,
        default=REPO_ROOT / "configs" / "router_defaults.json",
    )
    parser.add_argument("--backend", choices=["onnx", "pytorch"], default="onnx")
    parser.add_argument("--query", type=str, default=None, help="Run a single query and exit.")
    args = parser.parse_args()

    router = build_router(args.model_dir, args.candidates, args.defaults, args.backend)

    # Warmup one call so first-query latency reflects steady-state runtime
    _ = router.route("テスト", DEFAULT_ROBOT_STATE)

    if args.query is not None:
        run_query(router, args.query)
        return

    print(
        f"pico-intent-router interactive demo (backend={args.backend}). "
        "Type 'exit' or Ctrl-D to quit."
    )
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if not text or text.lower() in {"exit", "quit", "q"}:
            break
        run_query(router, text)


if __name__ == "__main__":
    main()
