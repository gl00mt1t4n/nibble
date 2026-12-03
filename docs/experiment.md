# Experiment: is nibble right, and how fast is it?

Recorded results come from `tools/validate.sh`, `tools/benchmark.sh`, and the
development experiments described below. Rerunning measures the current environment.

## Setup

| Item | Value |
|---|---|
| Model | TinyLlama-1.1B-Chat-v1.0, Hugging Face revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6` |
| Q4_0 file | `tinyllama-1.1b-chat-v1.0-fe8a4ea.Q4_0.pure.gguf`: every matrix, including the embedding and output, is Q4_0; norms are F32 |
| F32 file | `tinyllama-1.1b-chat-v1.0-fe8a4ea.f32.gguf`, from the same checkpoint |
| llama.cpp | commit `7fe450e19305b828c199d602c23a8337aaa1f03b`. The installed system build is used for logits (`tools/reference/llama_cpp_dump`). A Release build of the same commit (`-DGGML_NATIVE=ON`, OpenMP) is used for `llama-bench`, because the distro build has asserts enabled. |
| PyTorch | torch 2.14.1+cpu, transformers 4.57.6, float32 |
| CPU | Intel Core Ultra 9 285H: 6 P + 8 E + 2 LP-E cores, AVX2/FMA/F16C/AVX-VNNI, no AVX-512, 30 GB RAM |
| Prompt | `tests/data/prompts.txt`, 56 tokens: English, double spaces, punctuation, a newline, accented letters, `€`, `—` |

Each comparison is teacher-forced: every engine evaluates the same token ids. nibble
tokenizes the prompt and appends 8 greedy tokens. The references then evaluate that exact
sequence and dump logits at all 64 positions (`NLOG` format, `tools/nlog.py`). The
references also tokenize the prompt independently and fail if their ids differ from
nibble's. Both did match: HF 56/56 and llama.cpp 56/56.

## Correctness

| # | Candidate | Reference | max abs | mean abs | top-1 agreement |
|---|---|---|---:|---:|---:|
| 1 | nibble F32 (scalar) | PyTorch F32 | 2.0e-4 | 5.8e-6 | 64/64 |
| 2 | nibble Q4_0 AVX2 | nibble Q4_0 scalar | 1.9e-5 | 1.5e-6 | 64/64 |
| 3 | nibble Q4_0 | PyTorch with the GGUF's Q4_0 weights dequantized to f32 | 2.4e-5 | 1.9e-6 | 64/64 |
| 4 | nibble Q4_0 | llama.cpp Q4_0 | 0.66 | 0.043 | 63/64; greedy 9/9 |
| 5 | llama.cpp Q4_0 | the same exact Q4_0 math as #3 | 0.66 | 0.043 | 63/64 |
| 7 | nibble Q4_0 | PyTorch F32 (the cost of 4-bit weights) | 13.2 | 0.46 | 57/64; greedy 8/9 |

Logits span about [-20, 26].

- **Thresholds.** `validate.sh` fails if #1 exceeds 5e-3, #2 exceeds 2e-4, or #3 exceeds 2e-3, or if any of those disagrees at top-1.
- **Original target.** The proposed Q4_0-to-llama.cpp maximum error of 2e-3 failed. Later relaxed/report-only checks do not satisfy that original criterion; #3 was added to validate the chosen F32 activation/cache contract.
- **Tokenizer.** The tokenizer matches llama.cpp exactly on 13 edge cases (`tests/data/tokenizer_fixture.tsv`): leading and trailing spaces, tabs, newlines, CJK, emoji through byte fallback, and literal `<s>`.

### What #3, #4 and #5 show

Comparison #3 evaluates the same represented weights in PyTorch, dequantizing the
GGUF data and undoing the Q/K row permutation for Hugging Face's RoPE convention.
nibble agrees within 2.4e-5 on these 64 positions. “Exact Q4_0” below names this F32
reference, not exact real arithmetic or superior language-model quality.

llama.cpp differs from that reference by up to 0.66, mean 0.043. Source inspection
established different rounding choices, not a complete causal decomposition:

- `ggml_vec_dot_q4_0_q8_0`: the `vec_dot_type` of Q4_0 is Q8_0. Every activation vector is first quantized to 8-bit blocks, so the products are int4×int8.
- `type_k`/`type_v` default to F16.

At position 0, attention has only one value, removing multi-position weighting.
V-cache rounding and other numerical operations still contribute; this does not isolate matmul alone:

- llama.cpp vs exact: mean error 0.047.
- llama.cpp vs PyTorch with Q8_0 linear-input rounding and F16 K/V projection-output rounding (`--emulate-llama-cpp`): mean error 0.014.
- nibble vs exact: mean error 1.2e-6.

The partial emulation supports a contribution from those rounding choices. At later
positions it does not close the gap (mean about 0.040). Source paths also contain F16
query conversion/value accumulation and online softmax; the exact selected kernel and
repacking path were not instrumented, so the remaining error is not fully explained.

Both engines agree on nine continuation predictions around eight emitted tokens.
The single top-1 disagreement is at position 0, right after BOS, with nearly tied candidates.

**The point:** references must match the intended arithmetic contract. Loose agreement
with an optimized engine can hide implementation errors; tight agreement with an
independent same-weights F32 reference is more diagnostic for nibble's chosen contract.

### The cost of 4 bits (#7)

Against the original F32 model on the same teacher-forced sequence, Q4_0 shifts logits
by 0.46 on average (up to 13.2), with top-1 disagreement at 7 of 64 positions and one
of nine continuation predictions. This does not establish an exact free-running
divergence step or measure language-model quality.

## Speed

Settings for the table below:

- nibble: one warmup then median of three runs on a real 56-token prompt and 64-token continuation.
- llama-bench: average of three runs for separate synthetic pp56/tg64 workloads. Counts match, actual token sequences and context histories do not.
- The machine was in the `powersave` governor with the `quiet` platform profile, and a browser was using about half a core.

Background load and power behavior made results noisy. No statistically justified
confidence interval was established; ratios are also subject to these confounders.

Throughput in tokens/second:

| threads | nibble prefill | nibble decode | llama.cpp prefill (pp56) | llama.cpp decode (tg64) | llama.cpp decode, `OMP_WAIT_POLICY=active` |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.4 | 6.3 | 55.3 | 18.4 | 19.0 |
| 4 | 24.2 | 24.4 | 102.8 | 22.1 | 59.4 |
| 8 | 33.6 | 30.7 | 141.0 | 18.4 | 80.2 |
| 12 | 40.7 | 44.5 | 178.5 | 12.9 | 85.9 |
| 14 | 27.8 | 37.6 | 207.2 | 11.8 | 57.5 |
| 16 | 34.7 | 36.4 | 226.7 | 12.9 | 79.4 |

Best decode in this run: nibble 44.5 tok/s against llama.cpp 85.9 tok/s (active wait),
about 0.52×. llama.cpp as shipped (passive wait) peaked at 22.1 tok/s, below nibble from 4
threads up. The best single-run figures observed during development were nibble 64 tok/s
and llama.cpp 104 tok/s, at 14 and 12 threads respectively, in quieter conditions.

nibble feeds prompt tokens one at a time, so prefill and decode have similar work,
not necessarily identical measured rates. llama.cpp batches prompt processing.

### Why llama.cpp decodes faster

1. **Kernel arithmetic.** nibble widens packed weights and computes with F32 activations. llama.cpp has Q8 activation integer-dot kernels and optional repacking. The exact active variant was not instrumented.
   - The nibble microbenchmark recorded about 2.7 ns/block for the small working set and 4.7 ns/block for the RAM-sized case; effective weight rates were about 6.6 and 3.8 GB/s.
   - Its single-core full-model rate corresponds to about 3.7 GB/s, consistent with the kernel measurement. This does not establish machine-wide DRAM saturation or isolate the limiting execution unit.
   - llama.cpp's single-core decode was about 3× faster. F32 activation arithmetic is a plausible contributor, but that factor cannot be assigned entirely to precision.
   - Q8 activation/VNNI kernels would change the numerical contract; their potential speedup remains unmeasured in nibble.
2. **Prefill.** Batched matrix-matrix work can reuse weights across prompt tokens; nibble re-streams the matrices for each token.

### What the threading measurements found

- **A full-occupancy fork-join cliff was observed.**
  - One token needs 177 dispatches: 155 matrix-vector products and 22 attention loops.
  - Preempted workers delaying dependent loops are a plausible explanation, not a scheduler-traced cause.
  - With 14 threads, a CPUs 0–13 pinned run reached 12.7 tok/s; an earlier unpinned run reached 63.9 under different background conditions.
  - Spin → yield → sleep improved later 16-thread runs from a prior 6.4 result to roughly 30–41 tok/s. `yield()` does not guarantee a particular peer is scheduled.
  - Default hardware threads minus two is a heuristic, not CPU reservation or topology-aware placement.
- **Topology was not isolated.** A 14-thread CPUs 2–15 pinned run reached 35.94 tok/s. Different available cores and background load prevent attributing the differences solely to LP-E cores.
- **llama.cpp's OpenMP default depends on scheduling.** With the default passive wait policy, its decode *drops* as threads are added (19.7 tok/s at 1 thread, 12.6 at 16) on this machine and power profile. `OMP_WAIT_POLICY=active` restores scaling (about 80–86 tok/s). Both settings are reported.

### Effective bandwidth

`benchmark` reports decode tok/s × 582,231,168 accounted weight bytes per token:
the layer/output matrices and norms plus one embedding row. It is not a hardware traffic counter.

- nibble's best runs reach about 37 GB/s.
- Applying the same accounting to llama.cpp at about 100 tok/s gives about 60 GB/s. Repacking, caches, and other traffic prevent interpreting this as measured DRAM bandwidth.

A dedicated memory bandwidth (STREAM-style) measurement was not run. No absolute
"ceiling" is claimed.
