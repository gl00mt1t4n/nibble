# Architecture

nibble runs one model family (Llama) from one file format (GGUF), so the design avoids
anything general. There is no tensor graph, no operator registry, and no backend
abstraction. Each layer of the code has one job, and data moves through them in one
direction.

```mermaid
flowchart LR
  F[MappedFile<br/>mmap, owns bytes] --> G[GgufReader<br/>validates header,<br/>metadata, tensor table]
  G --> M[Model<br/>LlamaConfig + weight views<br/>+ Tokenizer]
  M --> S[Session<br/>KV cache, scratch,<br/>RoPE table, thread pool]
  S --> R[run_llama_token<br/>one token through 22 layers]
  R --> K[MatVecFunction<br/>scalar or AVX2]
  S --> Gen[generate<br/>prefill, sample, decode]
```

## Ownership

| Object | Owns | Borrows | Lifetime |
|---|---|---|---|
| `MappedFile` | the read-only mapping | | as long as the `Model` |
| `Model` | `MappedFile`, `GgufDocument`, `LlamaConfig`, `ModelWeights` (views), `Tokenizer` | | immutable after `Model::load` |
| `Session` | `KVCache`, `ForwardBuffers`, `RopeTable`, `ThreadPool`, position | `const Model&` | one sequence at a time; `reset()` restarts it |
| kernels | nothing | `LinearView`, input/output spans | one call |

Matrix views point into the mapped file rather than an application-owned copy.
Mapping does not eagerly read every page, and load latency was not measured here.
F16 norm vectors are converted once; F32 norms are used in place.

## Modules

| Directory | Responsibility |
|---|---|
| `core/` | Shared vocabulary: `types.hpp` (ids, dimensions, `TensorView`, `LinearView`), `Status`/`Result`, checked arithmetic, f16 conversion, UTF-8, timing |
| `io/` | `MappedFile` (POSIX mmap), `BinaryReader` (bounds-checked little-endian cursor) |
| `format/` | `GgufReader`: GGUF v3 parsing and validation; typed metadata lookups |
| `model/` | Binds metadata and tensor names to `LlamaConfig` and `ModelWeights`, checking every shape |
| `tokenizer/` | `Vocabulary` from GGUF; Llama SentencePiece encode/decode |
| `quant/` | Q4_0 block layout and dequantization |
| `kernels/` | `matvec_scalar` (the oracle), `matvec_avx2`, runtime CPU dispatch |
| `transformer/` | RMSNorm, RoPE, softmax, SwiGLU, attention, the parallel `linear`, `run_llama_token` |
| `runtime/` | `ThreadPool`, `KVCache`, `Session`, `Sampler`, `generate` |
| `app/` | `nibble-cli` commands |

The dependency order has no cycles: `core → io → format → model/tokenizer/quant →
kernels → runtime/thread_pool, kv_cache → transformer → runtime/session, generator →
app`.

## One token

`run_llama_token` makes every operation explicit, in this order:

1. Gather the embedding row for the token. The row is dequantized; no matrix multiply is involved.
2. For each layer:
   - `n = rmsnorm(x)`.
   - Compute `q, k, v = Wq·n, Wk·n, Wv·n`.
   - Apply RoPE to `q` and `k`, using adjacent element pairs.
   - Append `k` and `v` to the cache at `position`.
   - Each query head attends over cache positions `0..position`. Query head `h` reads key/value head `h / (heads / kv_heads)` (grouped-query attention).
   - `x += Wo·attn`.
3. Feed-forward: `n = rmsnorm(x)`, then `x += Wdown·(silu(Wgate·n) * Wup·n)`.
4. `logits = Wout·rmsnorm(x)`.

There are seven matrix-vector products per layer, plus the output projection. These
stream the layer and output matrices; embedding lookup reads only one row. Memory
bandwidth is an important bound, but kernel compute and synchronization also matter.

## Kernels

`MatVecFunction` computes `output[r] = dot(row r, input)` for a range of rows.

- **`matvec_scalar`** follows storage order with plain loops. It is the reference that every faster kernel is tested against.
- **`matvec_avx2`** works one Q4_0 block (32 weights, 18 bytes) at a time:
  1. Widen packed bytes 0–7 and 8–15 straight from memory into two vectors of eight 32-bit lanes (`vpmovzxbd`).
  2. In those lanes, the low nibbles are weights 0–7 and 8–15 and the high nibbles are weights 16–23 and 24–31. Mask or shift them out and subtract 8.
  3. Convert to four vectors of 8 floats.
  4. FMA them against the f32 activations.
  5. Scale the block sum by the f16 block scale, converted with F16C.

  Each unpacked vector lines up with a contiguous activation slice. Two accumulators let consecutive blocks overlap. The source-level rewrite reduces byte-shuffle work; execution-port pressure was not profiled on this CPU.

The AVX2 code is confined to a single translation unit compiled with
`-mavx2 -mfma -mf16c`. `select_kernel` checks the CPU at runtime. If you explicitly ask
for `avx2` and it is unavailable, that is an error, never a silent fallback.

## Threads

`ThreadPool` runs fork-join loops with a function pointer and a context pointer, so a
dispatch allocates nothing. One token needs 177 dispatches: 155 matrix-vector products
(7 per layer × 22, plus the output projection) and 22 attention loops.

- Waiting threads escalate in three steps:
  1. Spin with `pause` (1,024 checks, the cheapest wake-up).
  2. Call `yield()` (1,024 checks), allowing the scheduler an opportunity to run other work without guaranteeing a particular peer runs.
  3. Sleep using `std::atomic::wait` (futex-backed in the measured implementation).
- The default uses two fewer threads than reported hardware concurrency; it does not reserve or pin CPUs. These policies improved measured full-occupancy behavior, but the preemption explanation was not traced. See `docs/experiment.md`.
- Rows are handed out in chunks claimed from an atomic counter (about 4 chunks per thread), not split statically. On a hybrid CPU a static split would make every product wait for the slowest core.
- Each output row is computed by exactly one thread with a fixed summation order, so results are bitwise identical for any thread count. A test asserts this.

## Errors

Expected input-file and request failures use `Status` or `Result<T>`, carrying a
code and a message naming the key, tensor, or limit. This is not a blanket guarantee
against allocation exceptions or resource-exhaustion termination.

- Unsupported content returns `unsupported`: other architectures, tensor types such as Q6_K, RoPE scaling, or other tokenizers.
- A request that does not fit the context returns `capacity_exceeded` before any work starts.
- Programming errors (span size mismatches inside the engine) are `assert`s.

## Tests

`nibble-tests` is a single executable with no framework (`tests/check.hpp`).

- It builds GGUF files in memory and checks that truncation, misalignment, duplicate tensors, and unsupported types are all rejected.
- Q4_0 layout and AVX2 results are checked against the scalar kernel.
- The tokenizer runs on a synthetic vocabulary and on token ids recorded from llama.cpp for the real model.
- The incremental KV-cache forward pass is compared with a naive full-recompute implementation (double precision, no cache) on a tiny random model.
- Runtime invariants: determinism, reset, thread-count invariance, context overflow, and invalid sampling parameters.

The checks against PyTorch and llama.cpp on the real model are in `docs/experiment.md`.
