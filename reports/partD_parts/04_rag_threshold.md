## 4. Grounded answers and the similarity-threshold guardrail

Model path for generation: **local model Qwen/Qwen2.5-0.5B-Instruct**. `prompts/rag_answer.txt` contains a policy-assistant role, the instruction "Answer only using the context below. If the answer is not in the context, say you do not know", the retrieved context and the question. `answer(question)` retrieves the top 3 documents with the best retriever of task 3 (**rerank**) and generates with the local model.

Guardrail: if the top dense cosine similarity (1 - distance from the cosine Chroma collection) is below the threshold, `answer()` returns exactly `I don't have information about that. Please contact support.` without generating. `data/oos_questions.json` holds 8 out-of-scope questions of my own (4 near-domain with food-delivery vocabulary, 4 far-domain):

| question | type | top dense similarity |
|---|---|---|
| Do you deliver to London? | near-domain | 0.379 |
| How do I become a delivery rider for your platform? | near-domain | 0.380 |
| How many calories are in the butter chicken from my last order? | near-domain | 0.268 |
| Can I schedule my food order for next Sunday evening? | near-domain | 0.442 |
| What is the capital of France? | far-domain | 0.118 |
| Who won the cricket world cup in 2011? | far-domain | 0.065 |
| How do I reset my washing machine? | far-domain | 0.141 |
| Write a short poem about the ocean. | far-domain | 0.064 |

Threshold sweep (golden answered = share of the 16 golden questions whose top similarity reaches the threshold; out-of-scope refused = share of the 8 questions below it; combined = (golden answered + out-of-scope refused) / 24):

| threshold | golden answered | out-of-scope refused | combined correct behaviour |
|---|---|---|---|
| 0.2500 | 1.0000 | 0.5000 | 0.8333 |
| 0.3000 | 1.0000 | 0.6250 | 0.8750 |
| 0.3500 | 0.8125 | 0.6250 | 0.7500 |
| 0.4000 | 0.7500 | 0.8750 | 0.7917 |
| 0.4500 | 0.6875 | 1.0000 | 0.7917 |
| 0.5000 | 0.3750 | 1.0000 | 0.5833 |

Chosen threshold: **0.30** (highest combined rate 0.8750; ties go to the lower threshold; saved to `data/rag_threshold.json`).

Why the threshold matters in both directions: a threshold that is too **high** refuses legitimate customers whose wording differs from the policy text (lost answers, more tickets for human agents); a threshold that is too **low** lets unrelated or unanswerable questions through, and the model then generates an answer from the nearest but irrelevant policy, which is a confident wrong answer.

Examples with the chosen threshold:

| question | top similarity | outcome | answer |
|---|---|---|---|
| My food came 40 minutes later than promised, do I get anything? | 0.453 | answered | No, you don't receive a delay credit or refund for a delayed food delivery. |
| How can I change the mobile number linked to my profile? | 0.582 | answered | To change your mobile number linked to your profile, please follow these steps:

1. Log in to your account on the ZPOL-AC-02 platform.
2. Go to the "My Profile" section.
3. Locate the mobile number associated with your account.
4. Click on the mobile number to access its details.
5. Under the "Mobile Number" tab, click on "Change Mobile Number."
6. Enter the new mobile number and confirm it.
7. After entering the new number, click on "Save Changes."

If there are any issues during this process, please contact |
| Do you deliver to London? | 0.379 | answered | No, I don't deliver to London. My service is limited to India and certain regions like Mumbai, Delhi, and other major cities. |
| What is the capital of France? | 0.118 | refused (no generation) | I don't have information about that. Please contact support. |
