# QUICKSTART

Everything is already configured. No files to edit.

## On the GPU machine

```bash
git clone <your-repo-url>
cd arabic-depth-alignment
pip install -r requirements.txt
bash scripts/run_all.sh
```

That's it. Expect 10–20 minutes, most of it downloading model weights.

## What it does

| Step | What happens | Needs GPU |
|---|---|---|
| 1 | Checks the metrics against synthetic data with a known answer | no |
| 2 | Rebuilds the prompt files from the case JSON | no |
| 3 | Runs 32 forward passes per variant, saves per-layer residuals | yes |
| 4 | Computes retrieval, prints tables, writes reports | no |

Three variants per model: **main**, **numerals masked**, **statute names in
English**. The last two are controls — if the effect disappears under either,
it was riding on shared literal strings rather than shared meaning.

## Output

```
results/
  qwen3_8b_report.txt          <- read this
  qwen3_8b_alignment.csv       <- per-layer numbers for plotting
  qwen3_8b_masked_report.txt
  qwen3_8b_enkeys_report.txt
  allam_7b_report.txt
  ...
```

Each report ends with a `[REBUTTAL TEXT]` block already formatted for a
text-only OpenReview post. `run_all.sh` prints all of them together at the
end.

## Reading the result

The number that matters is **top-1 retrieval per layer**. Chance is 0.0625.

```
  layer 0 top-1        : 0.094   (chance 0.063)   <- good, near chance
  peak top-1           : 0.875 at layer 19
  final layer top-1    : 0.406
  peak -> final drop   : +0.469                   <- the finding
```

The paper's prediction: **Qwen3-8B** shows a large peak-to-final drop,
**ALLaM-7B** shows a small one. If layer 0 is well above chance the script
prints a warning — that means shared strings are leaking, and the masked or
enkeys variant is the one to trust.

## If something breaks

**Out of memory** — run one model at a time:
```bash
MODELS="qwen3_8b" bash scripts/run_all.sh
MODELS="allam_7b" bash scripts/run_all.sh
```
or use fp16: add `--dtype float16` to the extract calls.

**Gated model on HuggingFace** (Llama) — `huggingface-cli login` first.

**Want to redo an extraction** — delete the `.npz` and re-run; existing ones
are reused.

**Add more models** — edit `MODELS` in `configs/prompts.py`, then
`MODELS="qwen25_7b llama31_8b" bash scripts/run_all.sh`.

## Send back

The contents of `results/*_report.txt` for Qwen and ALLaM. That's enough to
write the rebuttal around.
