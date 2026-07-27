#!/usr/bin/env python
"""
Build parallel Arabic and English prompt files from the raw ALARB case JSON.

Produces two files, each a list of 16 objects:

    {
      "index": 0,
      "case_id": "4570492806",
      "label": "PLAINTIFF",
      "language": "ar",
      "system": "<system prompt>",
      "user":   "<facts + laws>",
      "prompt": "<system>\n\n<user>"     # convenience, chat template not applied
    }

Only facts and statutes go into the prompt. Court reasoning, verdict text,
and the classification are the targets and are deliberately excluded.

Usage:
    python src/build_prompts.py --cases data/cases_for_analysis.json \
        --out-ar data/prompts_ar.json --out-en data/prompts_en.json
"""

import argparse
import json
import os

# --------------------------------------------------------------------------
# System prompts (Appendix E, verbatim)
# --------------------------------------------------------------------------

SYSTEM_AR = """أنت قاضٍ خبير في النظام القانوني السعودي. مهمتك هي تقديم التحليل والحكم وتصنيف الحكم لقضية قانونية من المملكة العربية السعودية. تتعلق القضايا بالأنظمة التجارية والمالية والتجارية.

## Task
سيتم تزويدك بمجموعة من الوقائع والأنظمة الخاصة بالقضية، ويجب عليك تقديم ثلاثة أقسام:
1. قسم التحليل والتعليل لتحليل الوقائع
2. قسم التنبؤ بالحكم يوضح ملخصاً لما تعتقد أن المحكمة ستقرره
3. تصنيف الحكم

## Guidelines:
- قدّم الحكم بناءً على الوقائع والأنظمة السعودية
- كن حازماً وواضحاً في حكمك، كما لو كنت قاضياً بنفسك
- استند في الحكم فقط إلى الوقائع المقدمة دون آراء أو تحيزات شخصية
- يجب أن يكون حكمك وتحليلك باللغة العربية حصراً
- يجب أن يكون التحليل مفصلاً وخطوة بخطوة، كل خطوة مفصولة بنقطة
- يجب أن يكون الحكم قصيراً ومباشراً

## Classification options
خيارات التصنيف (اختر خياراً واحداً فقط):
- المدعي: حكمت المحكمة لصالح المدعي
- المدعى عليه: حكمت المحكمة لصالح المدعى عليه
- رفض الدعوى: لم يصدر حكم في الموضوع (رفض الدعوى، عدم الاختصاص، أو رفض إجرائي)
- تسوية: توصل الأطراف إلى تسوية أو صلح

## Format
اتبع هذا التنسيق بالضبط:
<REASONING>
تحليلك المفصل وتعليلك هنا. يجب أن تكون كل خطوة من خطوات تحليلك مفصولة بنقطة.
</REASONING>
<VERDICT>
ملخص بيان حكمك الواضح والمباشر هنا
</VERDICT>
<VERDICT_CLASSIFICATION>
تصنيفك هنا
</VERDICT_CLASSIFICATION>

لا تُخرج أي شيء خارج هذه الأقسام الثلاثة. يجب أن تكون جميع ردودك باللغة العربية فقط."""

SYSTEM_EN = """You are a judge expert in Saudi law. Your task is to produce the reasoning, verdict, and classification of a legal case from Saudi Arabia. The cases involve trade and finance and commercial laws.

## Task
You will be given a set of facts and laws from the case, and you MUST provide THREE sections:
1. A reasoning section analyzing the facts
2. A verdict prediction section stating a summary of what you think the court will decide
3. A classification of the verdict

## Guidelines:
- Provide a verdict based on the facts and the Saudi laws
- Be assertive and clear in your verdict, as if you were a judge yourself
- Base the verdict only on the facts provided without personal opinions or biases
- Your verdict and reasoning should be strictly in English
- The reasoning should be detailed and step-by-step, each step separated by a period
- The verdict should be short and direct

## Classification options
Classification options (Choose only one):
- PLAINTIFF: Court ruled in favor of the plaintiff
- DEFENDANT: Court ruled in favor of the defendant
- DISMISSED: No ruling issued (dismissed, lack of jurisdiction, procedural rejection)
- SETTLEMENT: Parties reached settlement/reconciliation

## Format
Follow this exact format:
<REASONING>
Your detailed reasoning and analysis here. Each step of your reasoning should be separated by a period.
</REASONING>
<VERDICT>
Your clear and direct verdict statement summary here
</VERDICT>
<VERDICT_CLASSIFICATION>
Your classification here
</VERDICT_CLASSIFICATION>

Do not output anything outside these three sections. All your responses must be in English only."""


# --------------------------------------------------------------------------

def english_laws(case):
    """laws_desc_eng is the primary English statute text; one case has it
    empty, so fall back to laws_desc_eng_translation."""
    laws = case.get("laws_desc_eng") or {}
    if not laws:
        laws = case.get("laws_desc_eng_translation") or {}
    return laws


def build_user_ar(case):
    sc = case["structured_case"]
    parts = ["## الوقائع", ""]
    parts += [str(s).strip() for s in sc["facts_steps"]]

    laws = case.get("laws_desc") or {}
    if laws:
        parts += ["", "## الأنظمة", ""]
        for name, text in laws.items():
            parts.append(f"### {name}")
            parts.append(str(text).strip())
            parts.append("")
    return "\n".join(parts).strip()


def build_user_en(case, translate_law_keys=False, key_map=None):
    sc = case["structured_case"]
    parts = ["## Facts", ""]
    parts += [str(s).strip() for s in sc["fact_steps_english"]]

    laws = english_laws(case)
    if laws:
        parts += ["", "## Laws", ""]
        for name, text in laws.items():
            label = (key_map or {}).get(name, name) if translate_law_keys else name
            parts.append(f"### {label}")
            parts.append(str(text).strip())
            parts.append("")
    return "\n".join(parts).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/cases_for_analysis.json")
    ap.add_argument("--out-ar", default="data/prompts_ar.json")
    ap.add_argument("--out-en", default="data/prompts_en.json")
    ap.add_argument("--translate-law-keys", action="store_true",
                    help="use data/law_key_map.json to render statute names in "
                         "English (see README: shared-string confound)")
    args = ap.parse_args()

    with open(args.cases, encoding="utf-8") as f:
        cases = json.load(f)
    if isinstance(cases, dict):
        cases = cases.get("cases") or list(cases.values())

    key_map = {}
    if args.translate_law_keys:
        with open("data/law_key_map.json", encoding="utf-8") as f:
            key_map = json.load(f)

    out_ar, out_en = [], []
    for i, c in enumerate(cases):
        cid = str(c.get("Case number") or c.get("رقم الحكم") or i)
        label = c.get("verdict_classification", "")

        ua = build_user_ar(c)
        ue = build_user_en(c, args.translate_law_keys, key_map)

        out_ar.append({
            "index": i, "case_id": cid, "label": label, "language": "ar",
            "system": SYSTEM_AR, "user": ua,
            "prompt": f"{SYSTEM_AR}\n\n{ua}",
        })
        out_en.append({
            "index": i, "case_id": cid, "label": label, "language": "en",
            "system": SYSTEM_EN, "user": ue,
            "prompt": f"{SYSTEM_EN}\n\n{ue}",
        })

    for path, data in ((args.out_ar, out_ar), (args.out_en, out_en)):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"wrote {path}  ({len(data)} prompts)")

    # alignment check: the two files must stay index-parallel
    assert [r["case_id"] for r in out_ar] == [r["case_id"] for r in out_en]
    assert [r["label"] for r in out_ar] == [r["label"] for r in out_en]
    print("index alignment verified: ar[i] and en[i] are the same case")


if __name__ == "__main__":
    main()
