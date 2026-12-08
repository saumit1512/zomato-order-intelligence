## 1. Prompt-engineered ticket triage

Model path: **local model Qwen/Qwen2.5-0.5B-Instruct**. Decoding: greedy (`do_sample=False`). Evaluation set: exactly `tickets.sample(100, random_state=42)` (100 tickets; 78 distinct texts). Prompts: `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` (role, task, six allowed labels, exactly-one-label constraint, JSON output with one key `category`; the few-shot prompt adds six worked examples, one per category). `classify_ticket(text, prompt)` parses the JSON, validates the label against the six allowed ones and returns `None` for unparsable or invalid output, which counts as an error (and in the invalid-output rate).

Few-shot example texts were checked against the evaluation sample **by text string** (not ticket_id) with an assertion; the 600 tickets contain only 172 distinct texts, and at least 11 distinct unused texts exist in every category (assertion: >= 11).

| prompt | accuracy | invalid-output rate |
|---|---|---|
| zero-shot | 0.7200 | 0.0200 |
| few-shot | 0.8400 | 0.0000 |

### zero-shot: per-class precision and recall

| class | precision | recall | support |
|---|---|---|---|
| delivery_delay | 1.0000 | 0.7222 | 18 |
| refund | 0.0000 | 0.0000 | 13 |
| wrong_item | 0.8095 | 0.9444 | 18 |
| payment_failure | 0.5227 | 1.0000 | 23 |
| food_quality | 0.9286 | 0.8667 | 15 |
| account | 1.0000 | 0.4615 | 13 |

### zero-shot: confusion matrix (rows = true class, columns = predicted; the last column counts invalid outputs)

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | invalid output |
|---|---|---|---|---|---|---|---|
| delivery_delay | 13 | 0 | 2 | 1 | 0 | 0 | 2 |
| refund | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 17 | 0 | 1 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 2 | 0 | 13 | 0 | 0 |
| account | 0 | 0 | 0 | 7 | 0 | 6 | 0 |

### few-shot: per-class precision and recall

| class | precision | recall | support |
|---|---|---|---|
| delivery_delay | 1.0000 | 0.7222 | 18 |
| refund | 1.0000 | 0.8462 | 13 |
| wrong_item | 0.6207 | 1.0000 | 18 |
| payment_failure | 0.9200 | 1.0000 | 23 |
| food_quality | 1.0000 | 0.4000 | 15 |
| account | 0.8125 | 1.0000 | 13 |

### few-shot: confusion matrix (rows = true class, columns = predicted; the last column counts invalid outputs)

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | invalid output |
|---|---|---|---|---|---|---|---|
| delivery_delay | 13 | 0 | 2 | 0 | 0 | 3 | 0 |
| refund | 0 | 11 | 0 | 2 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 9 | 0 | 6 | 0 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 | 0 |

### What the few-shot examples changed

Accuracy moved from 0.720 (zero-shot) to 0.840 (few-shot) and the invalid-output rate from 0.020 to 0.000. _Replace or extend this paragraph with your own reading of the confusion matrices: which classes gained recall, which confusions disappeared or remained, and whether the examples mainly fixed the output format or the decision between similar classes (for example refund vs payment_failure)._
