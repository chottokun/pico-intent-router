"""Export PicoIntent-JA-90 SafeTensors weights to FP32 ONNX (MaxPooling + L2Norm) and verify parity."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

from pico_intent_router import OnnxPicoIntentEmbedder, PicoIntentEmbedder


class PicoIntentOnnxWrapper(nn.Module):
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base = base_model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask_f = attention_mask.unsqueeze(-1).to(out.dtype)
        masked = out * mask_f + (1.0 - mask_f) * (-1e9)
        pooled = masked.max(dim=1).values
        return F.normalize(pooled, p=2, dim=-1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PicoIntent-JA-90 to FP32 ONNX and verify parity.")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--out-onnx", type=Path, default=None)
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    sp_path = args.model_dir / "pico_intent_ja_sp.model"
    weights_path = args.model_dir / "pico_intent_ja_90.safetensors"
    out_onnx = args.out_onnx or (args.model_dir / "pico_intent_ja_90_general_fp32.onnx")

    emb = PicoIntentEmbedder.from_pretrained(sp_path, weights_path, strip_spaces=True)
    wrapper = PicoIntentOnnxWrapper(emb.model).eval()

    dummy_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids, dtype=torch.long)

    dyn = torch.export.Dim.DYNAMIC
    dynamic_shapes = {
        "input_ids": {0: dyn, 1: dyn},
        "attention_mask": {0: dyn, 1: dyn},
    }

    onnx_prog = torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_shapes=dynamic_shapes,
        opset_version=args.opset,
        dynamo=True,
        external_data=False,
    )
    onnx_prog.save(str(out_onnx))
    # Verify single self-contained ONNX file
    onnx_model = onnx.load(str(out_onnx))
    onnx.checker.check_model(onnx_model)

    # Parity & latency verification
    ort_emb = OnnxPicoIntentEmbedder(sp_path, out_onnx, strip_spaces=True, intra_op_num_threads=1)
    test_texts = [
        "リビングの電気をつけて",
        "エアコンは消さないで",
        "さっき電気消したっけ？",
        "バッテリー残量は何パーセント？",
        "充電ドックに戻って",
        "ちょっと待って、動かないで",
        "あー、えっと、エアコン つけて",
    ]
    pt_vecs = emb.encode_numpy(test_texts)
    ort_vecs = ort_emb.encode_numpy(test_texts)
    cos_sims = [float(np.dot(a, b)) for a, b in zip(pt_vecs, ort_vecs)]
    min_cos = min(cos_sims)
    assert min_cos >= 0.9999, f"ONNX parity check failed: min cosine={min_cos:.6f}"

    # Benchmark CPU p50 latency (batch=1)
    latencies_ms = []
    for _ in range(30):
        for t in test_texts:
            t0 = time.perf_counter()
            ort_emb.encode_numpy([t])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    p50_ms = float(np.median(latencies_ms))

    print(f"Exported: {out_onnx} ({out_onnx.stat().st_size:,d} bytes)")
    print(f"SHA256  : {sha256_file(out_onnx)}")
    print(f"Parity  : min cosine = {min_cos:.6f} (all >= 0.9999 PASSED)")
    print(f"CPU p50 : {p50_ms:.3f} ms/query (batch=1, intra_op_num_threads=1)")


if __name__ == "__main__":
    main()
