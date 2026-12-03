# nibble: 4-bit LLM engine

A from-scratch C++ LLM inference engine: loads a small open model (e.g. Llama-family GGUF), runs it on CPU with hand-written SIMD kernels and 4-bit quantization, no ML/BLAS libraries.
Proof: outputs match reference logits; tokens/sec benchmarked against llama.cpp.
