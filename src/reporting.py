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


REPORT_E = "reports/partE_serving_and_responsible_ai.md"
PARTS_E = "reports/partE_parts"
HEADER_E = ("# Part E - Serving, MLOps, monitoring and responsible AI\n\n"
            "Assembled from the fragments written by `scripts/partE_drift.py`, `scripts/partE_responsible_ai.py` and `scripts/partE_verify.py`. "
            "Every number comes from those scripts; the verbatim command outputs are in `docs/verification_log.md`.\n")


def write_fragment_e(order, text):
    os.makedirs(PARTS_E, exist_ok=True)
    with open(f"{PARTS_E}/{order}.md", "w", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")
    body = "\n".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(f"{PARTS_E}/*.md")))
    with open(REPORT_E, "w", encoding="utf-8") as f:
        f.write(HEADER_E + "\n" + body)
