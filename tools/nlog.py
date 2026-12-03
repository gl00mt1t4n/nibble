"""NLOG v1: the logits dump format shared by nibble-cli and the reference tools.

Little-endian: b"NLOG", u32 version=1, u32 vocab, u32 count, u32 prompt_len,
u32 tokens[count], f32 logits[count][vocab]. logits[i] predicts the token after tokens[i].
"""

import struct
from dataclasses import dataclass

import numpy as np


@dataclass
class Nlog:
    tokens: np.ndarray  # uint32 [count]
    prompt_length: int
    logits: np.ndarray  # float32 [count, vocab]


def read(path):
    with open(path, "rb") as f:
        if f.read(4) != b"NLOG":
            raise ValueError(f"{path}: not an NLOG file")
        version, vocab, count, prompt_length = struct.unpack("<4I", f.read(16))
        if version != 1:
            raise ValueError(f"{path}: NLOG version {version}")
        tokens = np.frombuffer(f.read(4 * count), dtype="<u4")
        logits = np.frombuffer(f.read(4 * count * vocab), dtype="<f4").reshape(count, vocab)
    return Nlog(tokens, prompt_length, logits)


def write(path, tokens, prompt_length, logits):
    logits = np.ascontiguousarray(logits, dtype="<f4")
    with open(path, "wb") as f:
        f.write(b"NLOG")
        f.write(struct.pack("<4I", 1, logits.shape[1], len(tokens), prompt_length))
        f.write(np.asarray(tokens, dtype="<u4").tobytes())
        f.write(logits.tobytes())
