"""Part D task 1 - prompt-engineered ticket triage: zero-shot vs few-shot on 100 sampled tickets.
Run from the repository root:  PYTHONPATH=. python scripts/partD_triage.py
Set FORCE_STUB=1 (Anaconda Prompt: set FORCE_STUB=1) to skip the model download and use the deterministic stub.
"""
import re

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app import config, llm
from app.triage import LABELS, _EX, classify_ticket_raw, load_prompt
from src.features import md_table
from src.reporting import write_fragment

tickets = pd.read_csv(config.TICKETS_PATH)
sample = tickets.sample(100, random_state=42)             # exactly the 100 evaluation tickets
assert len(sample) == 100
zero = load_prompt("prompts/triage_zero_shot.txt")
few = load_prompt("prompts/triage_few_shot.txt")

# --- required prompt elements and text-disjointness of the few-shot examples (by TEXT, not ticket_id)
for p, name in [(zero, "zero-shot"), (few, "few-shot")]:
    assert "Role:" in p and "Task:" in p and "exactly one" in p.lower() and '{"category"' in p and "{ticket}" in p, name
    assert all(lbl in p for lbl in LABELS), name
examples = _EX.findall(few)
assert len(examples) == 6 and {lbl for _, lbl in examples} == set(LABELS), "need one worked example per category"
eval_texts = set(sample.text)
assert not any(t in eval_texts for t, _ in examples), "a few-shot example text occurs in the evaluation sample"
unused = tickets[~tickets.text.isin(eval_texts)].groupby("category").text.nunique()
assert (unused >= 11).all(), unused.to_dict()
print("Few-shot example texts are disjoint from the 100 evaluation texts; unused distinct texts per category:", unused.to_dict())


def evaluate(prompt):
    preds, raws = [], []
    for t in sample.text:
        lab, raw = classify_ticket_raw(t, prompt)
        preds.append(lab); raws.append(raw)
    y = sample.category.to_numpy()
    p = np.array([x if x is not None else "invalid" for x in preds])
    acc = float((p == y).mean())
    inv = float((p == "invalid").mean())
    pr, rc, _, sup = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    per = pd.DataFrame({"class": LABELS, "precision": pr, "recall": rc, "support": sup})
    cm = confusion_matrix(y, p, labels=LABELS + ["invalid"])[:6]
    cmdf = pd.DataFrame(cm[:, :6], index=LABELS, columns=LABELS)
    cmdf["invalid output"] = cm[:, 6]
    cmdf.insert(0, "true \\ predicted", LABELS)
    return acc, inv, per, cmdf


res = {}
for name, pr in [("zero-shot", zero), ("few-shot", few)]:
    res[name] = evaluate(pr)
    print(f"{name}: accuracy {res[name][0]:.3f}, invalid-output rate {res[name][1]:.3f}")

lines = ["## 1. Prompt-engineered ticket triage", "",
         f"Model path: **{llm.describe()}**. Decoding: greedy (`do_sample=False`). Evaluation set: exactly `tickets.sample(100, random_state=42)` (100 tickets; {sample.text.nunique()} distinct texts). "
         "Prompts: `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` (role, task, six allowed labels, exactly-one-label constraint, JSON output with one key `category`; the few-shot prompt adds six worked examples, one per category). "
         "`classify_ticket(text, prompt)` parses the JSON, validates the label against the six allowed ones and returns `None` for unparsable or invalid output, which counts as an error (and in the invalid-output rate).", "",
         "Few-shot example texts were checked against the evaluation sample **by text string** (not ticket_id) with an assertion; the 600 tickets contain only 172 distinct texts, and "
         f"at least {int(unused.min())} distinct unused texts exist in every category (assertion: >= 11).", ""]
if llm.mode() == "stub":
    lines += ["> **Stub notice:** the language model was not available, so a deterministic keyword-rule stub produced these labels (the zero-shot stub uses a sparse keyword list and emits nothing when no keyword matches; "
              "the few-shot stub adds nearest-worked-example matching using the examples in the prompt). The comparison below therefore measures the stubs, not a language model. "
              "Rerun without `FORCE_STUB` on a machine that can download Qwen 2.5 0.5B to get model numbers.", ""]
summary = pd.DataFrame({"prompt": list(res), "accuracy": [res[k][0] for k in res], "invalid-output rate": [res[k][1] for k in res]})
lines += [md_table(summary), ""]
for name in res:
    acc, inv, per, cmdf = res[name]
    lines += [f"### {name}: per-class precision and recall", "", md_table(per), "",
              f"### {name}: confusion matrix (rows = true class, columns = predicted; the last column counts invalid outputs)", "", md_table(cmdf), ""]
z, f_ = res["zero-shot"], res["few-shot"]
lines += ["### What the few-shot examples changed", "",
          f"Accuracy moved from {z[0]:.3f} (zero-shot) to {f_[0]:.3f} (few-shot) and the invalid-output rate from {z[1]:.3f} to {f_[1]:.3f}. "
          "_Replace or extend this paragraph with your own reading of the confusion matrices: which classes gained recall, which confusions disappeared or remained, "
          "and whether the examples mainly fixed the output format or the decision between similar classes (for example refund vs payment_failure)._", ""]
write_fragment("01_triage", "\n".join(lines))
print("Wrote fragment 01_triage")
