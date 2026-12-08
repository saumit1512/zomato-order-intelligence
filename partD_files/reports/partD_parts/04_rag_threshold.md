## 4. Grounded answers and the similarity-threshold guardrail

Model path for generation: **deterministic stub (FORCE_STUB=1)**. `prompts/rag_answer.txt` contains a policy-assistant role, the instruction "Answer only using the context below. If the answer is not in the context, say you do not know", the retrieved context and the question. `answer(question)` retrieves the top 3 documents with the best retriever of task 3 (**dense**) and generates with the stub, which returns the top retrieved policy text verbatim.

Guardrail: if the top dense cosine similarity (1 - distance from the cosine Chroma collection) is below the threshold, `answer()` returns exactly `I don't have information about that. Please contact support.` without generating. `data/oos_questions.json` holds 8 out-of-scope questions of my own (4 near-domain with food-delivery vocabulary, 4 far-domain):

| question | type | top dense similarity |
|---|---|---|
| Do you deliver to London? | near-domain | 0.256 |
| How do I become a delivery rider for your platform? | near-domain | 0.364 |
| How many calories are in the butter chicken from my last order? | near-domain | 0.255 |
| Can I schedule my food order for next Sunday evening? | near-domain | 0.224 |
| What is the capital of France? | far-domain | 0.266 |
| Who won the cricket world cup in 2011? | far-domain | 0.250 |
| How do I reset my washing machine? | far-domain | 0.000 |
| Write a short poem about the ocean. | far-domain | 0.257 |

Threshold sweep (golden answered = share of the 16 golden questions whose top similarity reaches the threshold; out-of-scope refused = share of the 8 questions below it; combined = (golden answered + out-of-scope refused) / 24):

| threshold | golden answered | out-of-scope refused | combined correct behaviour |
|---|---|---|---|
| 0.2500 | 0.6250 | 0.3750 | 0.5417 |
| 0.3000 | 0.5625 | 0.8750 | 0.6667 |
| 0.3500 | 0.4375 | 0.8750 | 0.5833 |
| 0.4000 | 0.3125 | 1.0000 | 0.5417 |
| 0.4500 | 0.1250 | 1.0000 | 0.4167 |
| 0.5000 | 0.0625 | 1.0000 | 0.3750 |

Chosen threshold: **0.30** (highest combined rate 0.6667; ties go to the lower threshold; saved to `data/rag_threshold.json`).

Why the threshold matters in both directions: a threshold that is too **high** refuses legitimate customers whose wording differs from the policy text (lost answers, more tickets for human agents); a threshold that is too **low** lets unrelated or unanswerable questions through, and the model then generates an answer from the nearest but irrelevant policy, which is a confident wrong answer.

Examples with the chosen threshold:

| question | top similarity | outcome | answer |
|---|---|---|---|
| My food came 40 minutes later than promised, do I get anything? | 0.308 | answered | If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet. |
| How can I change the mobile number linked to my profile? | 0.405 | answered | Changing the registered phone number requires an OTP sent to both the old and the new number. |
| Do you deliver to London? | 0.256 | refused (no generation) | I don't have information about that. Please contact support. |
| What is the capital of France? | 0.266 | refused (no generation) | I don't have information about that. Please contact support. |
