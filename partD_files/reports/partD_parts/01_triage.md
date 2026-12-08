## 1. Prompt-engineered ticket triage

Model path: **deterministic stub (FORCE_STUB=1)**. Decoding: greedy (`do_sample=False`). Evaluation set: exactly `tickets.sample(100, random_state=42)` (100 tickets; 78 distinct texts). Prompts: `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` (role, task, six allowed labels, exactly-one-label constraint, JSON output with one key `category`; the few-shot prompt adds six worked examples, one per category). `classify_ticket(text, prompt)` parses the JSON, validates the label against the six allowed ones and returns `None` for unparsable or invalid output, which counts as an error (and in the invalid-output rate).

Few-shot example texts were checked against the evaluation sample **by text string** (not ticket_id) with an assertion; the 600 tickets contain only 172 distinct texts, and at least 11 distinct unused texts exist in every category (assertion: >= 11).

> **Stub notice:** the language model was not available, so a deterministic keyword-rule stub produced these labels (the zero-shot stub uses a sparse keyword list and emits nothing when no keyword matches; the few-shot stub adds nearest-worked-example matching using the examples in the prompt). The comparison below therefore measures the stubs, not a language model. Rerun without `FORCE_STUB` on a machine that can download Qwen 2.5 0.5B to get model numbers.

| prompt | accuracy | invalid-output rate |
|---|---|---|
| zero-shot | 0.4900 | 0.5100 |
| few-shot | 0.6700 | 0.0000 |

### zero-shot: per-class precision and recall

| class | precision | recall | support |
|---|---|---|---|
| delivery_delay | 1.0000 | 0.6111 | 18 |
| refund | 1.0000 | 0.8462 | 13 |
| wrong_item | 1.0000 | 0.5556 | 18 |
| payment_failure | 1.0000 | 0.3478 | 23 |
| food_quality | 1.0000 | 0.2000 | 15 |
| account | 1.0000 | 0.4615 | 13 |

### zero-shot: confusion matrix (rows = true class, columns = predicted; the last column counts invalid outputs)

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | invalid output |
|---|---|---|---|---|---|---|---|
| delivery_delay | 11 | 0 | 0 | 0 | 0 | 0 | 7 |
| refund | 0 | 11 | 0 | 0 | 0 | 0 | 2 |
| wrong_item | 0 | 0 | 10 | 0 | 0 | 0 | 8 |
| payment_failure | 0 | 0 | 0 | 8 | 0 | 0 | 15 |
| food_quality | 0 | 0 | 0 | 0 | 3 | 0 | 12 |
| account | 0 | 0 | 0 | 0 | 0 | 6 | 7 |

### few-shot: per-class precision and recall

| class | precision | recall | support |
|---|---|---|---|
| delivery_delay | 0.5417 | 0.7222 | 18 |
| refund | 0.4783 | 0.8462 | 13 |
| wrong_item | 1.0000 | 0.5556 | 18 |
| payment_failure | 0.6923 | 0.7826 | 23 |
| food_quality | 1.0000 | 0.3333 | 15 |
| account | 0.8333 | 0.7692 | 13 |

### few-shot: confusion matrix (rows = true class, columns = predicted; the last column counts invalid outputs)

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | invalid output |
|---|---|---|---|---|---|---|---|
| delivery_delay | 13 | 0 | 0 | 3 | 0 | 2 | 0 |
| refund | 2 | 11 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 3 | 2 | 10 | 3 | 0 | 0 | 0 |
| payment_failure | 2 | 3 | 0 | 18 | 0 | 0 | 0 |
| food_quality | 4 | 4 | 0 | 2 | 5 | 0 | 0 |
| account | 0 | 3 | 0 | 0 | 0 | 10 | 0 |

### What the few-shot examples changed

Accuracy moved from 0.490 (zero-shot) to 0.670 (few-shot) and the invalid-output rate from 0.510 to 0.000. _Replace or extend this paragraph with your own reading of the confusion matrices: which classes gained recall, which confusions disappeared or remained, and whether the examples mainly fixed the output format or the decision between similar classes (for example refund vs payment_failure)._
