"""Each Part D script writes its own report fragment; the fragments are joined into one report."""
import glob
import os

REPORT = "reports/partD_support_assistant.md"
PARTS = "reports/partD_parts"
HEADER = ("# Part D - Support assistant: triage, retrieval-augmented answers, guardrails and evaluation\n\n"
          "This report is assembled from the fragments written by `scripts/partD_triage.py`, `partD_build_index.py`, `partD_retrieval.py`, "
          "`partD_rag.py`, `partD_guardrails.py` and `partD_evaluate.py`. Every number comes from those scripts. "
          "Each section states which model path ran (real local model or deterministic stub) because the numbers depend on it.\n")


def write_fragment(order, text):
    os.makedirs(PARTS, exist_ok=True)
    with open(f"{PARTS}/{order}.md", "w", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")
    frags = sorted(glob.glob(f"{PARTS}/*.md"))
    body = "\n".join(open(p, encoding="utf-8").read() for p in frags)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(HEADER + "\n" + body)
