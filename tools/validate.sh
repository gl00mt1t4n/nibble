#!/usr/bin/env bash
# Reproduces every numerical claim in docs/experiment.md.
#
#   tools/validate.sh            (after building into ./build)
#
# Inputs (override via environment):
#   NIBBLE_MODEL      Q4_0 GGUF          NIBBLE_F32_MODEL  F32 GGUF of the same revision
#   NIBBLE_HF_DIR     Hugging Face checkpoint directory of that revision
#   PYTHON            interpreter with torch, transformers, numpy, gguf
set -euo pipefail
cd "$(dirname "$0")/.."

Q=${NIBBLE_MODEL:-$HOME/models/tinyllama-1.1b-chat-v1.0-fe8a4ea.Q4_0.pure.gguf}
F=${NIBBLE_F32_MODEL:-$HOME/models/tinyllama-1.1b-chat-v1.0-fe8a4ea.f32.gguf}
HF=${NIBBLE_HF_DIR:-$HOME/models/TinyLlama-1.1B-Chat-v1.0-fe8a4ea1ffedaf415f4da2f062534de366a451e6}
PY=${PYTHON:-.venv/bin/python}
P=tests/data/prompts.txt
OUT=build/ref
TOKENS=8
mkdir -p "$OUT"
status=0
compare() { echo; echo "== $1"; shift; "$PY" tools/compare_logits.py "$@" || status=1; }

./build/nibble-cli dump-logits "$F" --prompt-file "$P" --output "$OUT/nibble-f32.nlog" --tokens $TOKENS --kernel scalar
"$PY" tools/reference/dump_tinyllama.py --model-dir "$HF" --tokens-from "$OUT/nibble-f32.nlog" \
  --output "$OUT/torch-f32.nlog" --prompt-file "$P"
compare "1. nibble f32 (scalar) vs PyTorch f32" "$OUT/nibble-f32.nlog" "$OUT/torch-f32.nlog" --max-abs 5e-3

for kernel in scalar avx2; do
  ./build/nibble-cli dump-logits "$Q" --prompt-file "$P" --output "$OUT/nibble-q4-$kernel.nlog" --tokens $TOKENS --kernel $kernel
done
compare "2. nibble Q4_0: avx2 vs scalar" "$OUT/nibble-q4-avx2.nlog" "$OUT/nibble-q4-scalar.nlog" --max-abs 2e-4

"$PY" tools/reference/dump_tinyllama.py --model-dir "$HF" --tokens-from "$OUT/nibble-q4-scalar.nlog" \
  --output "$OUT/torch-q4.nlog" --weights-gguf "$Q"
compare "3. nibble Q4_0 vs PyTorch running the same Q4_0 weights dequantized to f32" \
  "$OUT/nibble-q4-scalar.nlog" "$OUT/torch-q4.nlog" --max-abs 2e-3

./build/reference/llama_cpp_dump "$Q" --tokens-from "$OUT/nibble-q4-scalar.nlog" --output "$OUT/llama-q4.nlog" --prompt-file "$P"
compare "4. nibble Q4_0 vs llama.cpp Q4_0 (greedy agreement; logits differ by design)" \
  "$OUT/nibble-q4-scalar.nlog" "$OUT/llama-q4.nlog" --max-abs 1.0 --top1 report
compare "5. llama.cpp Q4_0 vs exact Q4_0 math (PyTorch)" "$OUT/llama-q4.nlog" "$OUT/torch-q4.nlog" --max-abs 1.0 --top1 report

"$PY" tools/reference/dump_tinyllama.py --model-dir "$HF" --tokens-from "$OUT/nibble-q4-scalar.nlog" \
  --output "$OUT/torch-q4-llamacpp-rounding.nlog" --weights-gguf "$Q" --emulate-llama-cpp
compare "6. llama.cpp vs PyTorch with llama.cpp-style rounding (Q8_0 activations, f16 K/V)" \
  "$OUT/llama-q4.nlog" "$OUT/torch-q4-llamacpp-rounding.nlog" --max-abs 1.0 --top1 report

"$PY" tools/reference/dump_tinyllama.py --model-dir "$HF" --tokens-from "$OUT/nibble-q4-scalar.nlog" \
  --output "$OUT/torch-f32-on-q4-tokens.nlog"
compare "7. cost of 4-bit weights: nibble Q4_0 vs PyTorch f32" \
  "$OUT/nibble-q4-scalar.nlog" "$OUT/torch-f32-on-q4-tokens.nlog" --max-abs 100 --top1 report

echo
[ $status -eq 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECKS FAILED"
exit $status
