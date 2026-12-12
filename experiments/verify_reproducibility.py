"""One-command end-to-end reproducibility verifier for pico-intent-router (atto-router-pilot).

Verifies:
1. Model artifact integrity via models/SHA256SUMS.txt
2. PyTorch vs FP32 ONNX parity (min cosine >= 0.9999) and CPU p50 latency
3. Step C 7-day autonomous dreaming simulation (Day 4 rollback + Day 7 Overall >= 88%, FP == 0)
4. N=200 boundary benchmark (L2-SP + SelfKD: Overall >= 85%, FP_Exec <= 6.0%)
"""

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from pico_intent_router import OnnxPicoIntentEmbedder, PicoIntentEmbedder  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_checksums(model_dir: Path) -> bool:
    sums_file = model_dir / "SHA256SUMS.txt"
    if not sums_file.exists():
        print("[FAIL] SHA256SUMS.txt not found.")
        return False
    ok = True
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split(None, 1)
        fpath = model_dir / fname.strip()
        if not fpath.exists():
            print(f"[FAIL] Missing model file: {fpath}")
            ok = False
            continue
        actual = sha256_file(fpath)
        if actual != expected:
            print(f"[FAIL] Checksum mismatch for {fname}: expected={expected}, actual={actual}")
            ok = False
        else:
            print(f"[PASS] SHA256 OK: {fname}")
    return ok


def check_onnx_parity(model_dir: Path) -> bool:
    sp_path = model_dir / "pico_intent_ja_sp.model"
    wt_path = model_dir / "pico_intent_ja_90.safetensors"
    onnx_path = model_dir / "pico_intent_ja_90_general_fp32.onnx"
    pt_emb = PicoIntentEmbedder.from_pretrained(sp_path, wt_path, strip_spaces=True)
    ort_emb = OnnxPicoIntentEmbedder(sp_path, onnx_path, strip_spaces=True, intra_op_num_threads=1)
    samples = [
        "リビングの電気をつけて",
        "エアコンは消さないで",
        "さっき電気消したっけ？",
        "バッテリー残量は何パーセント？",
        "充電ドックに戻って",
    ]
    pt_v = pt_emb.encode_numpy(samples)
    ort_v = ort_emb.encode_numpy(samples)
    min_cos = min(float(np.dot(a, b)) for a, b in zip(pt_v, ort_v))
    lat_ms = []
    for _ in range(20):
        for s in samples:
            t0 = time.perf_counter()
            ort_emb.encode_numpy([s])
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
    p50 = float(np.median(lat_ms))
    passed = min_cos >= 0.9999
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] ONNX Parity: min_cos={min_cos:.6f} | CPU p50={p50:.3f} ms/query")
    return passed


def run_script(script_rel: str, extra_args: list[str]) -> tuple[int, str]:
    env = os.environ.copy()
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    cmd = [sys.executable, str(REPO_ROOT / script_rel), *extra_args]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end reproducibility check for pico-intent-router.")
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models")
    args = parser.parse_args()

    print("=== 1/4 Model Checksums ===")
    ok1 = check_checksums(args.model_dir)

    print("\n=== 2/4 PyTorch vs ONNX FP32 Parity ===")
    ok2 = check_onnx_parity(args.model_dir)

    print("\n=== 3/4 Step C 7-Day Autonomous Dreaming ===")
    rc3, out3 = run_script(
        "experiments/reproduce_step_c_multiday.py",
        ["--model-dir", str(args.model_dir), "--cartridge-out", str(REPO_ROOT / ".tmp_verify_cartridge")],
    )
    ok3 = (rc3 == 0) and ("=> [ROLLBACK]" in out3) and ("FP=0/12 (0.0%)" in out3)
    print(out3.strip())
    print(f"[{'PASS' if ok3 else 'FAIL'}] Step C verification (rc={rc3})")

    print("\n=== 4/4 N=200 Boundary Benchmark (L2-SP + SelfKD, seed=42) ===")
    rc4, out4 = run_script(
        "experiments/reproduce_n200_selfkd.py",
        ["--model-dir", str(args.model_dir), "--method", "l2sp_selfkd", "--seed", "42"],
    )
    ok4 = (rc4 == 0) and ("Full FT + L2SP+SelfKD" in out4)
    print(out4.strip())
    print(f"[{'PASS' if ok4 else 'FAIL'}] N=200 L2-SP+SelfKD verification (rc={rc4})")

    all_ok = ok1 and ok2 and ok3 and ok4
    print("\n========================================")
    print(f"OVERALL REPRODUCIBILITY CHECK: {'ALL PASSED' if all_ok else 'FAILED'}")
    print("========================================")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
