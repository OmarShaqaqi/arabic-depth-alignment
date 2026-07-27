#!/usr/bin/env python
"""
Layer-wise cross-lingual alignment analysis.

Reads an .npz from extract_activations.py and reports, per layer:
    top1       nearest-neighbour case retrieval accuracy (chance = 1/n)
    ci95       bootstrap CI over cases
    mrr        mean reciprocal rank
    shuf       shuffled-pairing control
    cka        linear CKA (see caveat in metrics.py)

Also emits a compact paragraph suitable for pasting into a text-only
rebuttal.

Example
-------
python src/analyze_alignment.py results/qwen3_8b.npz --tag "Qwen3-8B"
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from metrics import (  # noqa: E402
    retrieval, linear_cka, shuffled_control, bootstrap_ci, permutation_pvalue,
)


def analyze(npz_path, n_perm=200, n_boot=2000):
    d = np.load(npz_path, allow_pickle=True)
    ar, en = d["ar"], d["en"]
    meta = json.loads(str(d["meta"])) if "meta" in d else {}
    n_points, n_cases, _ = ar.shape

    rows = []
    for l in range(n_points):
        A = ar[l].astype(np.float64)
        E = en[l].astype(np.float64)

        r = retrieval(A, E, return_per_case=True)
        ck = linear_cka(A, E)
        sh = shuffled_control(A, E, n_perm=n_perm)
        lo, hi = bootstrap_ci(r["per_case_hit"], n_boot=n_boot)

        rows.append({
            "layer": l,
            "top1": r["top1"], "ci_lo": lo, "ci_hi": hi,
            "mrr": r["mrr"], "mean_rank": r["mean_rank"],
            "top1_shuf": sh["top1"], "mrr_shuf": sh["mrr"],
            "cka": ck, "cka_shuf": sh["cka"],
        })
    return rows, meta, n_cases


def print_table(rows, tag, n_cases, meta):
    chance = 1.0 / n_cases
    print(f"\n{'=' * 78}")
    print(f"{tag}    n_cases={n_cases}   chance top-1 = {chance:.4f}")
    if meta:
        print(f"model={meta.get('model')}  pool={meta.get('pool')}  "
              f"masked={meta.get('mask_numerals')}")
        if "fertility_ratio_ar_over_en" in meta:
            print(f"tokens  ar={meta['tokens_ar_mean']:.0f}  "
                  f"en={meta['tokens_en_mean']:.0f}  "
                  f"ratio={meta['fertility_ratio_ar_over_en']:.2f}x")
    print("=" * 78)

    hdr = (f"{'L':>3} {'top1':>6} {'95% CI':>15} {'mrr':>6} "
           f"{'rank':>6} {'t1_sh':>6} {'cka':>6} {'cka_sh':>7}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['layer']:>3} {r['top1']:>6.3f} "
              f"[{r['ci_lo']:>5.3f},{r['ci_hi']:>5.3f}] "
              f"{r['mrr']:>6.3f} {r['mean_rank']:>6.2f} "
              f"{r['top1_shuf']:>6.3f} {r['cka']:>6.3f} {r['cka_shuf']:>7.3f}")


def summarize(rows, n_cases, tag, ar_data=None, en_data=None):
    chance = 1.0 / n_cases
    top1 = np.array([r["top1"] for r in rows])
    peak_i = int(top1.argmax())

    # first layer whose CI lower bound clears the shuffled 95th percentile
    rise = next((r["layer"] for r in rows
                 if r["ci_lo"] > max(r["top1_shuf"], chance)), None)

    # plateau = contiguous run within 10 points of peak
    plateau = [r["layer"] for r in rows if r["top1"] >= top1[peak_i] - 0.10]

    lines = [
        f"\n{'-' * 78}",
        f"SUMMARY  {tag}",
        f"{'-' * 78}",
        f"  layer 0 top-1        : {top1[0]:.3f}   (chance {chance:.3f})",
        f"  first clears control : layer {rise}" if rise is not None
        else "  first clears control : never",
        f"  peak top-1           : {top1[peak_i]:.3f} at layer {peak_i}",
        f"  plateau (>= peak-.10): layers {min(plateau)}-{max(plateau)}"
        if plateau else "  plateau: none",
        f"  final layer top-1    : {top1[-1]:.3f}",
        f"  peak -> final drop   : {top1[peak_i] - top1[-1]:+.3f}",
    ]

    if top1[0] > chance * 3:
        lines.append(
            "\n  WARNING: layer-0 retrieval is well above chance. Shared literal\n"
            "  strings (amounts, dates, case numbers) may be driving this.\n"
            "  Re-run extraction with --mask-numerals before reporting.")

    lines.append(f"{'-' * 78}")
    return "\n".join(lines)


def rebuttal_paragraph(rows, n_cases, tag):
    """Text-only, numbers-forward. Paste straight into OpenReview."""
    chance = 1.0 / n_cases
    top1 = np.array([r["top1"] for r in rows])
    peak_i = int(top1.argmax())
    anchors = sorted({0, max(1, peak_i // 2), peak_i,
                      (peak_i + len(rows) - 1) // 2, len(rows) - 2, len(rows) - 1})
    anchors = [a for a in anchors if 0 <= a < len(rows)]

    parts = [f"L{a}={rows[a]['top1']:.3f}" for a in anchors]
    shuf = np.mean([r["top1_shuf"] for r in rows])

    return (
        f"\n[REBUTTAL TEXT — {tag}]\n"
        f"Cross-lingual case retrieval at the final prompt token "
        f"(n={n_cases} matched cases, chance={chance:.3f}), top-1 accuracy by layer: "
        + ", ".join(parts) + ". "
        f"Peak {top1[peak_i]:.3f} at layer {peak_i}; final layer {top1[-1]:.3f} "
        f"(drop of {top1[peak_i] - top1[-1]:.3f}). "
        f"Shuffled-pairing control averages {shuf:.3f} across all layers. "
        f"95% bootstrap CI at peak: [{rows[peak_i]['ci_lo']:.3f}, "
        f"{rows[peak_i]['ci_hi']:.3f}].\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    tag = args.tag or os.path.basename(args.npz).replace(".npz", "")
    rows, meta, n_cases = analyze(args.npz, args.perms, args.boot)

    print_table(rows, tag, n_cases, meta)
    print(summarize(rows, n_cases, tag))
    print(rebuttal_paragraph(rows, n_cases, tag))

    out_csv = args.npz.replace(".npz", "_alignment.csv")
    keys = list(rows[0].keys())
    with open(out_csv, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k])
                             for k in keys) + "\n")
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
