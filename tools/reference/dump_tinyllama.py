#!/usr/bin/env python3
"""Validation-only PyTorch reference: teacher-forced f32 logits for the token sequence in
a nibble NLOG dump. Never part of nibble itself.

    dump_tinyllama.py --model-dir DIR --tokens-from nibble.nlog --output ref.nlog
                      [--prompt-file F]        check HF tokenizes the prompt identically
                      [--weights-gguf FILE]    replace the HF weights with the GGUF's weights,
                                               dequantized to f32 (exact Q4_0 reference)
                      [--emulate-llama-cpp]    also round like llama.cpp's CPU path: every
                                               matmul input quantized to Q8_0 blocks, K/V to f16

--weights-gguf undoes the converter's Q/K row permutation: GGUF stores RoPE pairs as
adjacent elements, Hugging Face as (i, i + d/2).
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaForCausalLM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import nlog  # noqa: E402


def unpermute(weights, n_head):
    """Inverse of convert_hf_to_gguf.LlamaModel.permute."""
    rows = weights.shape[0]
    return (weights.reshape(n_head, rows // n_head // 2, 2, *weights.shape[1:])
            .swapaxes(1, 2).reshape(weights.shape))


def quantize_q8_0(x):
    """ggml quantize_row_q8_0_ref then dequantize: 32-value blocks, f16 scale amax/127."""
    blocks = x.reshape(*x.shape[:-1], -1, 32)
    d = blocks.abs().amax(dim=-1, keepdim=True) / 127.0
    inverse = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    q = torch.round(blocks * inverse)
    return (q * d.half().float()).reshape(x.shape)


def emulate_llama_cpp(model):
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(lambda _m, inputs: (quantize_q8_0(inputs[0]),))
        if name.endswith("k_proj") or name.endswith("v_proj"):  # f16 KV cache (rounded before RoPE here)
            module.register_forward_hook(lambda _m, _i, out: out.half().float())


def gguf_state_dict(path, config):
    import gguf
    from gguf import quants

    reader = gguf.GGUFReader(path)
    names = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
    }
    per_layer = {
        "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
        "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
        "ffn_down": "mlp.down_proj",
    }
    state = {}
    for tensor in reader.tensors:
        shape = tuple(int(d) for d in reversed(tensor.shape))  # GGUF lists the contiguous axis first
        values = quants.dequantize(tensor.data, tensor.tensor_type).astype(np.float32).reshape(shape)
        name = tensor.name
        if name in names:
            hf = names[name]
        else:
            _, layer, kind, _ = name.split(".")
            hf = f"model.layers.{layer}.{per_layer[kind]}.weight"
            if kind == "attn_q":
                values = unpermute(values, config.num_attention_heads)
            elif kind == "attn_k":
                values = unpermute(values, config.num_key_value_heads)
        state[hf] = torch.from_numpy(np.ascontiguousarray(values))
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--tokens-from", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt-file")
    parser.add_argument("--weights-gguf")
    parser.add_argument("--emulate-llama-cpp", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(os.cpu_count())
    recorded = nlog.read(args.tokens_from)
    tokens = recorded.tokens.astype(np.int64)

    if args.prompt_file:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
        with open(args.prompt_file, encoding="utf-8") as f:
            ids = tokenizer(f.read())["input_ids"]
        same = ids == tokens[: recorded.prompt_length].tolist()
        print(f"tokenizer: HF {len(ids)} ids, nibble {recorded.prompt_length} ids -> "
              f"{'identical' if same else 'DIFFERENT'}", file=sys.stderr)
        if not same:
            return 1

    model = LlamaForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32)
    if args.weights_gguf:
        model.load_state_dict(gguf_state_dict(args.weights_gguf, model.config), strict=True)
    if args.emulate_llama_cpp:
        emulate_llama_cpp(model)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(tokens[None, :])).logits[0].float().numpy()

    nlog.write(args.output, tokens, recorded.prompt_length, logits)
    manifest = {
        "model_dir": os.path.abspath(args.model_dir),
        "weights": os.path.abspath(args.weights_gguf) if args.weights_gguf else "hf safetensors",
        "dtype": "float32",
        "emulate_llama_cpp": args.emulate_llama_cpp,
        "torch": torch.__version__,
        "positions": int(len(tokens)),
        "prompt_length": int(recorded.prompt_length),
        "token_ids": tokens.tolist(),
    }
    with open(args.output + ".json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"wrote {len(tokens)} positions from PyTorch", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
