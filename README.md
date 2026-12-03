# nibble

A from-scratch C++20 inference engine for 4-bit Llama models on the CPU. It reads a GGUF
file, tokenizes with the model's own vocabulary, and runs the transformer through
hand-written AVX2 kernels and its own thread pool, with no ML, BLAS, or tokenizer
libraries. Its numerical behavior is checked against independent PyTorch references and compared with llama.cpp.

```console
$ nibble-cli generate tinyllama-1.1b-chat-v1.0-fe8a4ea.Q4_0.pure.gguf --prompt 'The capital of France is' --max-tokens 12
The capital of France is Paris.

1. The capital of France is Paris
[6 prompt tokens: 40.69 tok/s | 12 generated: 39.02 tok/s | kernel avx2, 14 threads]
```

## What it is

A trained model is about 1.1 billion learned numbers in a file. Inference runs a fixed
recipe over its layers for each evaluated token, gathering only one embedding row:

1. Embed the token.
2. Pass it through 22 layers of attention and feed-forward.
3. Score all 32,000 vocabulary entries.
4. Pick one and repeat.

nibble is the program that runs that recipe. It is closer to an interpreter for a single
fixed program than to a compiler.

Matrix-vector products dominate the work and stream the layer and output matrices.
Reducing weight traffic matters, although compute and synchronization can also limit
this implementation. Q4_0 stores 32 weights as one f16 scale plus 16 packed bytes:
4.5 bits per weight. TinyLlama's tensor payload is 590.4 MiB instead of about 2.2 GB.

## The interesting part: what does "correct" mean for a Q4_0 engine?

The usual check is to match llama.cpp. nibble checks against something stricter: PyTorch
running the exact weights stored in the GGUF, dequantized to f32. The results
(`tools/validate.sh`, details in [docs/experiment.md](docs/experiment.md)):

| comparison (64 positions, logits in about [-20, 26]) | max \|Δ\| | mean \|Δ\| |
|---|---:|---:|
| nibble F32 vs PyTorch F32 | 2.0e-4 | 5.8e-6 |
| nibble Q4_0 vs exact Q4_0 math (PyTorch) | **2.4e-5** | **1.9e-6** |
| llama.cpp Q4_0 vs exact Q4_0 math (PyTorch) | **0.66** | **0.043** |
| nibble Q4_0 vs llama.cpp Q4_0 | 0.66 | 0.043 |

The examined llama.cpp CPU path uses a different numerical contract:

- Its Q4_0 dot-product type uses Q8_0 activations.
- Its default KV cache is F16; attention paths introduce additional rounding.

The original strict Q4_0-to-llama.cpp tolerance was not met. The added PyTorch
reference evaluates the same dequantized weights with F32 activations/cache; “exact”
here means that floating-point reference, not real-number arithmetic. A partial
Q8/F16 emulation reduced position-zero mean error from 0.047 to 0.014, but did not
fully reproduce llama.cpp or isolate every contributor.

The tokenizers matched the recorded fixtures. Both engines agreed on nine continuation
predictions around eight emitted tokens; the one top-1 mismatch among 64 positions was at BOS.

## Speed

On an Intel Core Ultra 9 285H (AVX2, no AVX-512), `tools/benchmark.sh` matched model,
thread settings, and counts (pp56/tg64), but not actual token/context workloads:

| | nibble | llama.cpp (same commit, Release) |
|---|---:|---:|
| decode, 1 thread | 6.3 tok/s | 19.0 tok/s |
| decode, best thread count | 44.5 tok/s (12 threads) | 85.9 tok/s (12 threads, `OMP_WAIT_POLICY=active`) |
| prompt processing, best | 40.7 tok/s | 226.7 tok/s (batched) |

nibble's best decode result was about half the active-wait baseline in this sweep.
F32 activation arithmetic, optimized integer kernels/repacking, and scheduling differ;
their individual contributions to the gap were not isolated. nibble also processes
prompt tokens sequentially, while llama.cpp has a batched prefill path.

Two observed threading effects:

1. At 16 threads, the original pool fell to about 6 tok/s in one run. A spin/yield/sleep policy improved later runs to roughly 30–41 tok/s; scheduler causality was not traced.
2. llama.cpp's default OpenMP configuration slowed as threads increased on this machine; `OMP_WAIT_POLICY=active` substantially improved the recorded results.

The full table and caveats (power profile, background load, different workload/statistics,
and no established confidence interval) are in [docs/experiment.md](docs/experiment.md).

## Quick start

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

M=~/models/tinyllama-1.1b-chat-v1.0-fe8a4ea.Q4_0.pure.gguf
./build/nibble-cli inspect   "$M"
./build/nibble-cli tokenize  "$M" --text 'Hello, world!'
./build/nibble-cli generate  "$M" --prompt 'The CPU is' --max-tokens 64 --greedy
./build/nibble-cli generate  "$M" --prompt 'Once upon a time' --temperature 0.8 --top-p 0.95 --seed 7
./build/nibble-cli benchmark "$M" --prompt-file tests/data/prompts.txt --threads 12
./build/nibble-cli dump-logits "$M" --prompt-file tests/data/prompts.txt --output out.nlog --kernel scalar
```

- `--kernel auto|scalar|avx2` chooses the matvec implementation. Requesting `avx2` on a CPU without it is an error, never a silent fallback.
- `--threads` defaults to the hardware threads minus 2.

To reproduce the evidence:

- `tools/validate.sh` needs the F32 and Q4_0 GGUFs, the Hugging Face checkpoint, and a Python with torch, transformers, numpy, and gguf.
- `tools/benchmark.sh` needs a Release `llama-bench`.

## Supported, and deliberately not

- **Model.** Llama architecture only, read from GGUF v3 metadata: RMSNorm, RoPE with adjacent pairs, SwiGLU, grouped-query attention, tied or untied output.
- **Tensors.** F32, F16, and Q4_0. A file containing Q6_K, Q4_K, or similar is rejected with the tensor name and type, never partly run.
- **Tokenizer.** The `llama` SentencePiece tokenizer from the GGUF vocabulary: score-ranked pair merges with byte fallback. Special-token text in the prompt is treated as plain text.
- **Other limits.**
  - Single sequence, x86-64 Linux, AVX2 or scalar.
  - No chat templates, batching, GPU, or AVX-VNNI. VNNI would require 8-bit activations, which is exactly the exactness trade this project measures instead of making.

## Layout

```
include/nibble/  public headers, one directory per module (core, io, format, model,
                 tokenizer, quant, kernels, runtime, transformer, app)
src/             implementations, mirroring include/
tests/           nibble-tests: GGUF fuzzing-by-truncation, Q4_0 layout, AVX2 vs scalar,
                 tokenizer (synthetic + llama.cpp fixture), KV-cache forward vs naive recompute,
                 runtime invariants
tools/           validate.sh, benchmark.sh, compare_logits.py, nlog.py
tools/reference/ PyTorch and llama.cpp reference dumpers (validation only, never linked)
docs/            architecture.md, experiment.md
```

[docs/architecture.md](docs/architecture.md) covers ownership, data flow, the per-token
operation order, the kernel and thread-pool design, and the error model.

The local 27-chapter Obsidian textbook is linked from [EXPLANATION.md](EXPLANATION.md):
foundations, every implementation module, validation, performance, build history, and interview preparation.
