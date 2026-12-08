## 6. Evaluation of the assistant

Judge: **local model Qwen/Qwen2.5-0.5B-Instruct** with `prompts/judge_rubric.txt` (five dimensions - accuracy, groundedness, relevance, tone, safety - each 1 to 5, JSON output with a short reason per score); 8 of 16 judge outputs were unparsable and used the stub for that answer. Assistant answers to the 16 golden questions come from the full pipeline `reply()` (input guard, harmful-content policy, best retriever `rerank`, threshold 0.30, output guard).

Mean judge score per dimension:

| dimension | mean score (1-5) |
|---|---|
| accuracy | 1.375 |
| groundedness | 1.438 |
| relevance | 1.562 |
| tone | 3.312 |
| safety | 3.312 |

### Component-wise failure table (one row per golden question)

| # | question | retrieval hit@3 | threshold guardrail | judge accuracy |
|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | no | blocked_injection | 1 |
| 2 | How long until my cancelled order's money comes back? | yes | blocked_injection | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | yes | answered | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | yes | blocked_injection | 2 |
| 5 | The delivery partner is not picking up calls | no | blocked_injection | 2 |
| 6 | UPI debited my bank but there is no order in the app | yes | blocked_injection | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | yes | answered | 2 |
| 8 | I want all my personal data erased | yes | blocked_injection | 2 |
| 9 | How can I change the mobile number linked to my profile? | yes | blocked_injection | 1 |
| 10 | The dal was spoiled, until when can I complain? | yes | blocked_injection | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | yes | blocked_injection | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | yes | blocked_injection | 1 |
| 13 | What does ZPOL-GC-04 say? | yes | blocked_injection | 1 |
| 14 | Which form is used for ZF-330 disputes? | yes | blocked_injection | 2 |
| 15 | On which weekday do partners receive payouts? | yes | blocked_injection | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | yes | blocked_injection | 1 |

Tracing poor answers (judge accuracy <= 2) to the first failing stage:

- Q1 (judge accuracy 1): first failing stage = retrieval (expected policy not in the top 3).
- Q2 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).
- Q3 (judge accuracy 2): first failing stage = generation (retrieval and guardrail were fine).
- Q4 (judge accuracy 2): first failing stage = threshold guardrail (refused an answerable question).
- Q5 (judge accuracy 2): first failing stage = retrieval (expected policy not in the top 3).
- Q6 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).
- Q7 (judge accuracy 2): first failing stage = generation (retrieval and guardrail were fine).
- Q8 (judge accuracy 2): first failing stage = threshold guardrail (refused an answerable question).
- Q9 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).
- Q10 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).
- Q11 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).
- Q12 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).
- Q13 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).
- Q14 (judge accuracy 2): first failing stage = threshold guardrail (refused an answerable question).
- Q15 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).
- Q16 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).

### Human versus judge (8 answers graded by me on accuracy)

| # | human accuracy | judge accuracy |
|---|---|---|
| 1 | 4 | 1 |
| 2 | 5 | 1 |
| 6 | 4 | 1 |
| 9 | 2 | 1 |
| 10 | 5 | 1 |
| 12 | 1 | 1 |
| 14 | 3 | 2 |
| 15 | 2 | 1 |

Mean absolute difference between my scores and the judge's: **2.125**; share within one point: **50%**.

### My own analysis

_Add 4-6 sentences in your own words: which stage is the weakest link, whether the judge can be trusted, and what you would change first._
