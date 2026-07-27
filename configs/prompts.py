"""
Edit this file to match your setup. Nothing else needs changing.

1. Paste the Arabic and English system prompts from Appendix E of the paper
   (the verdict-classification-only variant used in Section 4).
2. Set the JSON field names for your cases file.
"""

# --------------------------------------------------------------------------
# System prompts  (Appendix E — classification-only variant)
# --------------------------------------------------------------------------

SYSTEM_AR = """<<< PASTE YOUR ARABIC SYSTEM PROMPT HERE >>>"""

SYSTEM_EN = """<<< PASTE YOUR ENGLISH SYSTEM PROMPT HERE >>>"""


# --------------------------------------------------------------------------
# JSON schema:  data/cases.json is a list of objects (or {"cases": [...]}).
# Map your field names here.
# --------------------------------------------------------------------------

AR_KEY = "arabic"     # field holding the Arabic case text
EN_KEY = "english"    # field holding the English case text
ID_KEY = "case_id"    # field holding the case identifier
LABEL_KEY = "label"   # optional: ruling class, used only for reporting


# --------------------------------------------------------------------------
# Models to run. Add or remove freely.
# --------------------------------------------------------------------------

MODELS = {
    "qwen3_8b":   "Qwen/Qwen3-8B",
    "allam_7b":   "ALLaM-AI/ALLaM-7B-Instruct-preview",
    "qwen25_7b":  "Qwen/Qwen2.5-7B-Instruct",
    "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
}
