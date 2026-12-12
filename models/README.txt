PicoIntent-JA-90 (90,912 params, 1024-dim, SentencePiece Unigram vocab=3,072)
- pico_intent_ja_90.safetensors     : General distilled PyTorch / SafeTensors weights (~366 KB / 366,216 bytes) [Primary]
- pico_intent_ja_sp.model           : SentencePiece tokenizer (~283 KB / 283,239 bytes)
- pico_intent_ja_90_general_fp32.onnx : [Primary] General distilled FP32 ONNX (exact 1.000000 parity with safetensors, ~693 KB / 692,689 bytes; use for CLI demo, parity checks, and standard inference)
- pico_intent_ja_90_sts_fp32.onnx     : [Optional / Reference] STS-specialized FP32 ONNX checkpoint for Stage 0 comparison only (~605 KB / 605,394 bytes; separate checkpoint, not standard input)
- PROVENANCE.json                   : Artifact provenance and training metadata
- SHA256SUMS.txt                    : SHA-256 checksums for integrity verification
- MODEL_CARD.md                     : Provenance, license (Code: Apache-2.0 / Weights: CC BY-SA 4.0), and attribution

Provenance: Independently pretrained on JA Wikipedia (60k sentences, MLM, CC BY-SA 4.0) & distilled from
cl-nagoya/ruri-v3-310m (Apache-2.0) on JSNLI (CC BY-SA 4.0), inspired by NeuML's English Atto architecture.
Not an official NeuML model. See MODEL_CARD.md for details.
