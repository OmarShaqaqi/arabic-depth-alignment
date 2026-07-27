#!/usr/bin/env bash
# One command. Extracts activations, runs both controls, writes reports.
#
#   bash scripts/run_all.sh
#
# Override the model list:
#   MODELS="qwen3_8b allam_7b qwen25_7b llama31_8b" bash scripts/run_all.sh
#
# Already-extracted .npz files are reused; delete results/*.npz to force a
# re-run.

set -euo pipefail
cd "$(dirname "$0")/.."

MODELS=${MODELS:-"qwen3_8b allam_7b"}
mkdir -p results

hr() { printf '%.0s=' {1..70}; echo; }

hr
echo "STEP 1/4  sanity-check the metrics (no GPU, ~30s)"
hr
python src/validate_synthetic.py | tail -5

hr
echo "STEP 2/4  rebuild prompt files"
hr
python src/build_prompts.py
python src/build_prompts.py --translate-law-keys \
    --out-en data/prompts_en_translated_keys.json >/dev/null
echo "ok"

extract () {  # $1=model  $2=out  $3...=extra flags
  local model="$1" out="$2"; shift 2
  if [[ -f "$out" ]]; then
    echo "  reusing $out"
  else
    python src/extract_activations.py --model "$model" --out "$out" "$@"
  fi
}

hr
echo "STEP 3/4  extract activations   (models: $MODELS)"
hr
for m in $MODELS; do
  echo "-- $m : main"
  extract "$m" "results/${m}.npz"
  echo "-- $m : numerals masked"
  extract "$m" "results/${m}_masked.npz" --mask-numerals
  echo "-- $m : statute names in English"
  extract "$m" "results/${m}_enkeys.npz" \
      --prompts-en data/prompts_en_translated_keys.json
done

hr
echo "STEP 4/4  analyze"
hr
for m in $MODELS; do
  for v in "" "_masked" "_enkeys"; do
    npz="results/${m}${v}.npz"
    [[ -f "$npz" ]] || continue
    tag="${m}${v}"
    python src/analyze_alignment.py "$npz" --tag "$tag" \
        > "results/${tag}_report.txt"
    echo "wrote results/${tag}_report.txt"
  done
done

hr
echo "REBUTTAL SNIPPETS"
hr
grep -h -A6 "REBUTTAL TEXT" results/*_report.txt || true

hr
echo "Done."
echo "  full tables      : results/*_report.txt"
echo "  per-layer numbers: results/*_alignment.csv"
hr
