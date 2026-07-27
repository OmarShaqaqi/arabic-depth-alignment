"""
Model registry. Prompts now live in the generated files
data/prompts_ar.json and data/prompts_en.json (see src/build_prompts.py);
the Appendix E system prompts are embedded there.
"""

MODELS = {
    "qwen3_8b":   "Qwen/Qwen3-8B",
    "allam_7b":   "ALLaM-AI/ALLaM-7B-Instruct-preview",
    "qwen25_7b":  "Qwen/Qwen2.5-7B-Instruct",
    "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
}
