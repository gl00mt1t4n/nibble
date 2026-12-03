#!/usr/bin/env python3
"""Compare two NLOG dumps of the same token sequence; exit 1 if a threshold fails.

    compare_logits.py CANDIDATE REFERENCE --max-abs 1e-3 [--top1 all|report]
"""

import argparse
import sys

import numpy as np

import nlog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate")
    parser.add_argument("reference")
    parser.add_argument("--max-abs", type=float, required=True, help="fail if max |a-b| exceeds this")
    parser.add_argument("--top1", choices=["all", "report"], default="all",
                        help="all: every position's argmax must agree")
    args = parser.parse_args()

    a, b = nlog.read(args.candidate), nlog.read(args.reference)
    problems = []
    if a.logits.shape != b.logits.shape:
        problems.append(f"shape {a.logits.shape} vs {b.logits.shape}")
    if a.prompt_length != b.prompt_length:
        problems.append(f"prompt length {a.prompt_length} vs {b.prompt_length}")
    if not np.array_equal(a.tokens, b.tokens):
        problems.append("token ids differ")
    if problems:
        print("INCOMPARABLE:", "; ".join(problems))
        return 1

    diff = np.abs(a.logits.astype(np.float64) - b.logits.astype(np.float64))
    scale = np.maximum(np.abs(b.logits.astype(np.float64)), 1.0)
    top_a, top_b = a.logits.argmax(axis=1), b.logits.argmax(axis=1)
    agree = top_a == top_b
    first_disagreement = int(np.argmin(agree)) if not agree.all() else None
    # Greedy continuation = positions from the last prompt token on.
    continuation = agree[a.prompt_length - 1:]

    print(f"positions             {len(a.tokens)} ({a.prompt_length} prompt), vocab {a.logits.shape[1]}")
    print(f"max |diff|            {diff.max():.6g}")
    print(f"mean |diff|           {diff.mean():.6g}")
    print(f"max |diff|/max(|ref|,1) {(diff / scale).max():.6g}")
    print(f"logit range (ref)     [{b.logits.min():.3f}, {b.logits.max():.3f}]")
    print(f"top-1 agreement       {agree.sum()}/{len(agree)}"
          + ("" if first_disagreement is None else f" (first disagreement at position {first_disagreement})"))
    print(f"greedy continuation   {continuation.sum()}/{len(continuation)} positions pick the same token")
    # Position 0 attends only to itself, so its error isolates the matrix products.
    print(f"position 0 mean |diff| {diff[0].mean():.6g}")

    failed = diff.max() > args.max_abs or (args.top1 == "all" and not agree.all())
    print("RESULT                " + ("FAIL" if failed else "PASS")
          + f" (max-abs <= {args.max_abs:g}" + (", top-1 all" if args.top1 == "all" else "") + ")")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
