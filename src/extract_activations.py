#!/usr/bin/env python
"""
Extract per-layer residual representations for matched Arabic/English cases.

Writes an .npz containing
    ar       : (n_layers+1, n_cases, d)
    en       : (n_layers+1, n_cases, d)
    case_ids : (n_cases,)
    labels   : (n_cases,)
    meta     : json string (model, pooling, token counts)

Axis-0 index 0 is the embedding output; index l > 0 is the output of block l.

Example
-------
python src/extract_activations.py --model qwen3_8b --out results/qwen3_8b.npz
python src/extract_activations.py --model qwen3_8b --mask-numerals \
       --out results/qwen3_8b_masked.npz
"""

import argparse
import json
import os
import re
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.prompts import MODELS  # noqa: E402

# ASCII + Arabic-Indic + Eastern Arabic-Indic digits
_DIGIT_RUN = re.compile(
    r"[0-9\u0660-\u0669\u06F0-\u06F9](?:[0-9\u0660-\u0669\u06F0-\u06F9,.\u066B\u066C]*"
    r"[0-9\u0660-\u0669\u06F0-\u06F9])?"
)


def mask_numerals(text: str) -> str:
    """Replace digit runs with a constant token.

    Control for the possibility that cross-lingual retrieval is driven by
    literal shared strings (contract amounts, dates, case numbers) rather
    than by shared semantics.
    """
    return _DIGIT_RUN.sub("#", text)


def build_prompt(tokenizer, prompt_text):
    """Prompt files carry a single pre-assembled `prompt` string; it is sent
    as one user turn so both languages get identical treatment."""
    msgs = [{"role": "user", "content": prompt_text}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return prompt_text + "\n\n"


@torch.no_grad()
def hidden_states_for(model, tokenizer, prompt, pool, device):
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    out = model(**enc, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states  # tuple len n_layers+1, each (1, T, d)

    if pool == "last":
        vecs = [h[0, -1, :] for h in hs]
    elif pool == "mean":
        vecs = [h[0].mean(dim=0) for h in hs]
    else:
        raise ValueError(f"unknown pooling: {pool}")

    n_tok = int(enc["input_ids"].shape[1])
    return torch.stack(vecs).float().cpu().numpy(), n_tok


def load_prompts(path):
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, list):
        raise ValueError(f"{path} must be a list of prompt objects")
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="key from configs/prompts.py MODELS, or a HF model id")
    ap.add_argument("--prompts-ar", default="data/prompts_ar.json")
    ap.add_argument("--prompts-en", default="data/prompts_en.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", default="last", choices=["last", "mean"],
                    help="'last' = final prompt token (the verdict position)")
    ap.add_argument("--mask-numerals", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    model_id = MODELS.get(args.model, args.model)
    p_ar = load_prompts(args.prompts_ar)
    p_en = load_prompts(args.prompts_en)
    if len(p_ar) != len(p_en):
        raise ValueError("prompt files differ in length")
    if [r["case_id"] for r in p_ar] != [r["case_id"] for r in p_en]:
        raise ValueError("prompt files are not index-parallel")
    print(f"model : {model_id}")
    print(f"cases : {len(p_ar)}  (pool={args.pool}, mask_numerals={args.mask_numerals})")

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=getattr(torch, args.dtype),
        device_map="auto",
        trust_remote_code=True,
    ).eval()
    device = next(model.parameters()).device

    ar_all, en_all, ids, labels, tok_ar, tok_en = [], [], [], [], [], []

    for i, (ra, re_) in enumerate(zip(p_ar, p_en)):
        ar_text, en_text = ra["prompt"], re_["prompt"]
        if args.mask_numerals:
            ar_text, en_text = mask_numerals(ar_text), mask_numerals(en_text)

        a, na = hidden_states_for(
            model, tok, build_prompt(tok, ar_text), args.pool, device)
        e, ne = hidden_states_for(
            model, tok, build_prompt(tok, en_text), args.pool, device)

        ar_all.append(a)
        en_all.append(e)
        tok_ar.append(na)
        tok_en.append(ne)
        ids.append(str(ra["case_id"]))
        labels.append(str(ra.get("label", "")))
        print(f"  [{i+1:>2}/{len(p_ar)}] {ids[-1]:<20} tokens ar={na:<6} en={ne:<6}")

    ar = np.stack(ar_all, axis=1)   # (n_layers+1, n_cases, d)
    en = np.stack(en_all, axis=1)

    meta = {
        "model": model_id,
        "pool": args.pool,
        "mask_numerals": bool(args.mask_numerals),
        "n_cases": len(p_ar),
        "n_points": int(ar.shape[0]),
        "d_model": int(ar.shape[2]),
        # tokenizer fertility stats — reviewer KHiK asked for these directly
        "tokens_ar_mean": float(np.mean(tok_ar)),
        "tokens_en_mean": float(np.mean(tok_en)),
        "tokens_ar_std": float(np.std(tok_ar)),
        "tokens_en_std": float(np.std(tok_en)),
        "fertility_ratio_ar_over_en": float(np.mean(tok_ar) / np.mean(tok_en)),
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out, ar=ar, en=en,
        case_ids=np.array(ids), labels=np.array(labels),
        tokens_ar=np.array(tok_ar), tokens_en=np.array(tok_en),
        meta=json.dumps(meta),
    )

    print(f"\nsaved {args.out}   ar/en shape = {ar.shape}")
    print(f"token counts   ar {meta['tokens_ar_mean']:.0f} +- {meta['tokens_ar_std']:.0f}"
          f"   en {meta['tokens_en_mean']:.0f} +- {meta['tokens_en_std']:.0f}"
          f"   ratio {meta['fertility_ratio_ar_over_en']:.2f}x")


if __name__ == "__main__":
    main()
