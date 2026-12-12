import json
import shutil
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from safetensors.torch import load_file, save_file

from .embedder import PicoIntentEmbedder, ResidualBottleneckAdapter
from .router import PhysicalAIRouter


def save_cartridge(
    router: PhysicalAIRouter,
    sp_model_path: str | Path,
    out_dir: str | Path,
    generation: int = 0,
    extra_meta: Optional[dict] = None,
) -> Dict[str, float]:
    """Save a portable Environment Adaptation Cartridge (weights + prototypes + metadata)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sp_dst = out / "tokenizer.model"
    if Path(sp_model_path).resolve() != sp_dst.resolve():
        shutil.copy2(sp_model_path, sp_dst)

    is_adapter = isinstance(router.embedder.model, ResidualBottleneckAdapter)
    weights_path = out / ("adapter.safetensors" if is_adapter else "weights.safetensors")
    if is_adapter:
        adapter_state = {
            k: v
            for k, v in router.embedder.model.state_dict().items()
            if not k.startswith("base.")
        }
        save_file(adapter_state, str(weights_path))
        model_cfg = router.embedder.model.base.config.to_dict()
    else:
        save_file(router.embedder.model.state_dict(), str(weights_path))
        model_cfg = router.embedder.model.config.to_dict()

    np.savez_compressed(
        out / "prototypes.npz",
        C_mean=router.C_mean,
        neg_vecs=router.neg_vecs,
    )

    meta = {
        "generation": generation,
        "is_adapter": is_adapter,
        "model_config": model_cfg,
        "router_params": {
            "wb": router.wb,
            "tau_abs": router.tau_abs,
            "tau_margin": router.tau_margin,
            "neg_margin": router.neg_margin,
            "strip_spaces": router.embedder.strip_spaces,
            "deictic_patterns": router.deictic_patterns,
            "multi_intent_patterns": router.multi_intent_patterns,
        },
        "skills": router.skills,
        "neg_examples": router.neg_examples,
    }
    if extra_meta:
        meta["extra"] = extra_meta

    (out / "cartridge.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sizes_kb = {
        "tokenizer_kb": sp_dst.stat().st_size / 1024.0,
        "weights_kb": weights_path.stat().st_size / 1024.0,
        "prototypes_kb": (out / "prototypes.npz").stat().st_size / 1024.0,
        "metadata_kb": (out / "cartridge.json").stat().st_size / 1024.0,
    }
    sizes_kb["total_kb"] = sum(sizes_kb.values())
    return sizes_kb


def load_cartridge(
    cartridge_dir: str | Path,
    base_weights_path: Optional[str | Path] = None,
) -> tuple[PhysicalAIRouter, dict]:
    """Load an Environment Adaptation Cartridge into an active PhysicalAIRouter."""
    cdir = Path(cartridge_dir)
    meta = json.loads((cdir / "cartridge.json").read_text(encoding="utf-8"))
    sp_path = cdir / "tokenizer.model"
    rp = meta["router_params"]
    strip_spaces = bool(rp.get("strip_spaces", False))

    if meta.get("is_adapter", False):
        if base_weights_path is None:
            raise ValueError("base_weights_path is required when loading an adapter cartridge.")
        base_emb = PicoIntentEmbedder.from_pretrained(
            sp_model_path=sp_path,
            weights_path=base_weights_path,
            config_dict=meta["model_config"],
            strip_spaces=strip_spaces,
        )
        adapter_state = load_file(str(cdir / "adapter.safetensors"))
        rank = adapter_state["down.weight"].shape[0]
        adapted = ResidualBottleneckAdapter(base_emb.model, rank=rank)
        adapted.load_state_dict(adapter_state, strict=False)
        adapted.eval()
        embedder = PicoIntentEmbedder(
            model=adapted,
            sp_processor=base_emb.sp,
            strip_spaces=strip_spaces,
        )
    else:
        embedder = PicoIntentEmbedder.from_pretrained(
            sp_model_path=sp_path,
            weights_path=cdir / "weights.safetensors",
            config_dict=meta["model_config"],
            strip_spaces=strip_spaces,
        )

    router = PhysicalAIRouter(
        embedder=embedder,
        skills=meta["skills"],
        neg_examples=meta["neg_examples"],
        deictic_patterns=rp.get("deictic_patterns", []),
        multi_intent_patterns=rp.get("multi_intent_patterns"),
        wb=rp["wb"],
        tau_abs=rp["tau_abs"],
        tau_margin=rp["tau_margin"],
        neg_margin=rp["neg_margin"],
    )
    return router, meta
