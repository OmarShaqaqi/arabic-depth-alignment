> **New here? Read [QUICKSTART.md](QUICKSTART.md) — clone, pip install, one command.**

# Matched Arabic–English Representational Alignment

Layer-wise test of whether a model encodes the *same case* in both languages,
using the parallel structure of ALARB.

Addresses reviewer fLdb's points #4 (methodology is incremental) and #5
(the language-agnostic claim rests on aggregate curves, not matched
comparisons), and supplies the variance and tokenization statistics
requested by reviewer KHiK.

## What it measures

For each layer, take the residual at the final prompt token for all 16 cases
in Arabic and all 16 in English. Then ask: **is Arabic case *i*'s nearest
English neighbour case *i*?**

Chance is 1/16 = 6.25%. The expected result:

| depth | expected top-1 | interpretation |
|---|---|---|
| layer 0 | ≈ chance | raw token embeddings share nothing across scripts |
| early–middle | rising | model builds an abstract case representation |
| middle | high, flat | representation is language-independent |
| final layers | drops | language realization overwrites shared content |

A drop confined to the last layers *is* the paper's thesis, measured on the
representations directly rather than inferred from averaged curves. The
prediction is that Qwen3-8B drops sharply and ALLaM-7B does not.

## Setup

```bash
git clone <this repo>
cd arabic-depth-alignment
pip install -r requirements.txt
```

1. Put your 16 cases at `data/cases.json` — a list of objects, or
   `{"cases": [...]}`.
2. Edit `configs/prompts.py`: paste the Appendix E system prompts and set
   the JSON field names.

## Run

```bash
# 0. verify the metrics on synthetic data (no GPU, ~30s)
python src/validate_synthetic.py

# 1. extract activations (GPU)
python src/extract_activations.py --model qwen3_8b --out results/qwen3_8b.npz
python src/extract_activations.py --model allam_7b --out results/allam_7b.npz

# 2. analyze (CPU, seconds)
python src/analyze_alignment.py results/qwen3_8b.npz --tag "Qwen3-8B"
python src/analyze_alignment.py results/allam_7b.npz --tag "ALLaM-7B"
```

Or everything at once:

```bash
bash scripts/run_all.sh
```

Each analysis prints a per-layer table, a summary, and a
**`[REBUTTAL TEXT]`** block written to be pasted straight into a text-only
OpenReview response.

## The numeral confound — run this control

Legal cases contain contract amounts, dates, and case numbers that often
appear *identically* in both language versions. If retrieval is driven by
those literal strings rather than by shared semantics, the result means
nothing.

Diagnostic: **layer-0 retrieval should be near chance.** If it isn't, the
analysis script prints a warning. Either way, run the masked control before
reporting:

```bash
python src/extract_activations.py --model qwen3_8b --mask-numerals \
    --out results/qwen3_8b_masked.npz
python src/analyze_alignment.py results/qwen3_8b_masked.npz --tag "Qwen3-8B (masked)"
```

If the curve survives masking, the effect is semantic.

## Notes on the metrics

**Per-language centering is not optional.** Every Arabic representation
carries a large shared "this input is Arabic" offset. It is constant across
cases within a language, so it inflates all pairwise similarities equally
and drowns the case-specific signal. Both languages are centred before
similarities are computed.

**CKA is reported but not trustworthy at n=16.** On synthetic data with an
unambiguously planted signal, matched and shuffled pairings both score
≈0.97. Lead with retrieval; mention CKA only with the caveat, or drop it.

**MRR alongside top-1.** With 16 cases, top-1 moves in 6.25% steps and looks
like a staircase. MRR is continuous and distinguishes "ranked 2nd" from
"completely wrong", which matters as the late layers degrade.

## Layout

```
configs/prompts.py           <- the only file you need to edit
src/extract_activations.py   <- GPU: forward passes, saves .npz
src/metrics.py               <- retrieval, CKA, bootstrap, permutation test
src/analyze_alignment.py     <- CPU: per-layer table + rebuttal text
src/validate_synthetic.py    <- sanity check with known ground truth
scripts/run_all.sh
```

## Also reported for free

`extract_activations.py` records tokenizer fertility (mean prompt tokens per
language and the Arabic/English ratio) into the `.npz` metadata. KHiK asked
for exactly this, and it also grounds the "why Arabic" motivation fLdb
found underdeveloped.

---

## Prompt files

`src/build_prompts.py` converts the raw ALARB export into two index-parallel
prompt files. `prompts_ar.json[i]` and `prompts_en.json[i]` are always the
same case; the script asserts this.

```bash
python src/build_prompts.py                      # default variant
python src/build_prompts.py --translate-law-keys \
    --out-en data/prompts_en_translated_keys.json   # clean-English variant
```

Each entry carries `index`, `case_id`, `label`, `language`, `system`, `user`,
and a concatenated `prompt`. Only facts and statutes are included — court
reasoning, verdict text, and classification are the targets and are excluded.

### Two confounds this data has

**1. Arabic statute names inside the English prompts.** The English statute
text is keyed by Arabic law names, so 15 of 16 "English" prompts contain
Arabic script (~1,270 chars total). These strings are *identical* across the
two language versions, which means cross-lingual retrieval could ride on
them rather than on shared semantics. `--translate-law-keys` renders the
names in English via `data/law_key_map.json` and brings Arabic script in the
English prompts to 0/16. Run the analysis on both variants.

**2. Shared numerals.** Contract amounts, dates, and case numbers appear
identically in both versions — 0 to 15 shared 3+ digit strings per case.
Use `--mask-numerals` at extraction time for the control.

Together these are the reason to watch layer-0 retrieval: if the
representations at the embedding layer already identify the case, shared
literal strings are doing the work, not the model.
