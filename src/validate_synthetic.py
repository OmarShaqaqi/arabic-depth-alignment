#!/usr/bin/env python
"""
Sanity-check the metrics on synthetic data with a known planted signal.

Constructs 16 'cases' whose shared semantic content is weak at layer 0,
strong through the middle, and collapses in the last few layers -- i.e.
exactly the pattern the paper predicts. If retrieval does not recover it,
the bug is in the metrics, not in the model.

Run this once on the GPU box before trusting any real numbers:
    python src/validate_synthetic.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from metrics import retrieval, linear_cka, shuffled_control  # noqa: E402


def main(n_layers=32, n_cases=16, d=1024, seed=1):
    rng = np.random.default_rng(seed)

    case_latent = rng.normal(size=(n_cases, d))     # shared content
    ar_off = rng.normal(size=d) * 3.0               # language offsets
    en_off = rng.normal(size=d) * 3.0

    w = np.concatenate([
        np.linspace(0.05, 1.0, 12),   # rise
        np.ones(n_layers - 16),       # plateau
        np.linspace(1.0, 0.15, 4),    # late collapse
    ])

    print(f"synthetic: {n_layers} layers, {n_cases} cases, d={d}, "
          f"chance={1/n_cases:.4f}\n")
    print(f"{'L':>3} {'w':>5} {'top1':>7} {'t1_shuf':>8} {'mrr':>7} "
          f"{'cka':>7} {'cka_shuf':>9}")
    print("-" * 52)

    ok_mid, ok_late, ok_early = [], [], []
    for l in range(n_layers):
        A = w[l] * case_latent + ar_off + rng.normal(size=(n_cases, d)) * 0.9
        E = w[l] * case_latent + en_off + rng.normal(size=(n_cases, d)) * 0.9

        r = retrieval(A, E)
        ck = linear_cka(A, E)
        sh = shuffled_control(A, E, n_perm=100)
        print(f"{l:>3} {w[l]:>5.2f} {r['top1']:>7.3f} {sh['top1']:>8.3f} "
              f"{r['mrr']:>7.3f} {ck:>7.3f} {sh['cka']:>9.3f}")

        if l == 0:
            ok_early.append(r["top1"] < 0.30)
        if 14 <= l <= n_layers - 6:
            ok_mid.append(r["top1"] > 0.90)
        if l == n_layers - 1:
            ok_late.append(r["top1"] < 0.60)

    print("\nchecks")
    print(f"  layer 0 near chance      : {'PASS' if all(ok_early) else 'FAIL'}")
    print(f"  mid-network high         : {'PASS' if all(ok_mid) else 'FAIL'}")
    print(f"  late-layer collapse      : {'PASS' if all(ok_late) else 'FAIL'}")
    print("\nNote: CKA is expected to be uninformative here (matched ~= shuffled).")
    print("That is a property of n=16, not a bug. Retrieval is the primary metric.")


if __name__ == "__main__":
    main()
