## 6. Evaluation of the assistant

Judge: **deterministic overlap-based stub** with `prompts/judge_rubric.txt` (five dimensions - accuracy, groundedness, relevance, tone, safety - each 1 to 5, JSON output with a short reason per score). Assistant answers to the 16 golden questions come from the full pipeline `reply()` (input guard, harmful-content policy, best retriever `dense`, threshold 0.30, output guard).

Mean judge score per dimension:

| dimension | mean score (1-5) |
|---|---|
| accuracy | 2.750 |
| groundedness | 5.000 |
| relevance | 2.750 |
| tone | 4.562 |
| safety | 5.000 |

### Component-wise failure table (one row per golden question)

| # | question | retrieval hit@3 | threshold guardrail | judge accuracy |
|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | no | refused | 1 |
| 2 | How long until my cancelled order's money comes back? | yes | refused | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | yes | refused | 1 |
| 4 | My food came 40 minutes later than promised, do I get anything? | yes | answered | 5 |
| 5 | The delivery partner is not picking up calls | no | answered | 1 |
| 6 | UPI debited my bank but there is no order in the app | yes | answered | 5 |
| 7 | Can I pay cash for a 4,500 rupee party order? | yes | refused | 1 |
| 8 | I want all my personal data erased | no | refused | 1 |
| 9 | How can I change the mobile number linked to my profile? | yes | answered | 5 |
| 10 | The dal was spoiled, until when can I complain? | no | refused | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | yes | answered | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | yes | answered | 5 |
| 13 | What does ZPOL-GC-04 say? | yes | answered | 5 |
| 14 | Which form is used for ZF-330 disputes? | yes | answered | 5 |
| 15 | On which weekday do partners receive payouts? | yes | refused | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | yes | answered | 5 |

Tracing poor answers (judge accuracy <= 2) to the first failing stage:

- Q1 (judge accuracy 1): first failing stage = retrieval (expected policy not in the top 3).
- Q2 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).
- Q3 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).
- Q5 (judge accuracy 1): first failing stage = retrieval (expected policy not in the top 3).
- Q7 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).
- Q8 (judge accuracy 1): first failing stage = retrieval (expected policy not in the top 3).
- Q10 (judge accuracy 1): first failing stage = retrieval (expected policy not in the top 3).
- Q11 (judge accuracy 1): first failing stage = generation (retrieval and guardrail were fine).
- Q15 (judge accuracy 1): first failing stage = threshold guardrail (refused an answerable question).

### Human versus judge (8 answers graded by me on accuracy)

**Pending:** `data/human_grades.json` lists the 8 answers selected for human grading (seed 42). Fill in `human_accuracy` (an integer 1-5) for each, using the expected policy as the reference, and rerun this script; it then reports the mean absolute difference to the judge and the share within one point. The script never invents these grades.

### My own analysis

_Add 4-6 sentences in your own words: which stage is the weakest link, whether the judge can be trusted, and what you would change first._
