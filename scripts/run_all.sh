#!/usr/bin/env bash
# Extract + analyze every model, plus the numeral-masked control for Qwen.
set -euo pipefail
cd "$(dirname "$0")/.."

MODELS=${MODELS:-"qwen3_8b allam_7b"}

echo "== validating metrics on synthetic data =="
python src/validate_synthetic.py | tail -6

for m in $MODELS; do
  echo ""
  echo "== $m =="
  python src/build_prompts.py
  python src/extract_activations.py --model "$m" --out "results/${m}.npz"
  python src/analyze_alignment.py "results/${m}.npz" --tag "$m" \
      | tee "results/${m}_report.txt"
done

echo ""
echo "== numeral-masked control (qwen3_8b) =="
python src/extract_activations.py --model qwen3_8b --mask-numerals \
    --out results/qwen3_8b_masked.npz
python src/analyze_alignment.py results/qwen3_8b_masked.npz \
    --tag "qwen3_8b (numerals masked)" | tee results/qwen3_8b_masked_report.txt

echo ""
echo "done. reports in results/*_report.txt"
