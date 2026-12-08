## 3. Retrieval strategies and measurement

Embedding path: **TF-IDF stand-in (cosine on TF-IDF vectors)**; cross-encoder: **not available (row (d) reported identical to row (c))**. Retrievers over the 16 golden questions: (a) dense cosine similarity via the Chroma collection; (b) BM25 (k1 = 1.5, b = 0.75, Lucene-style idf) over tokens from `re.findall(r"[a-z0-9]+", text.lower())`, so `ZPOL-GC-04` becomes `zpol`, `gc`, `04`, returning only documents with a positive score; (c) hybrid = reciprocal rank fusion of the top 10 of each with k = 60, score = 1/(60 + dense rank) + 1/(60 + BM25 rank); (d) the hybrid top 10 re-ordered by a cross-encoder. The table shows the rank of `expected_doc_id` in the top 10 ("miss" if absent).

| # | question | expected | (a) dense | (b) BM25 | (c) hybrid RRF k=60 | (d) hybrid + cross-encoder |
|---|---|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 8 | 8 | 8 | 8 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 3 | 3 | 3 | 3 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 1 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 1 | 1 | 1 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | miss | miss | miss | miss |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | miss | miss | miss | miss |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | miss | miss | miss | miss |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 2 | 2 | 2 | 2 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 1 | 1 | 1 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 2 | 2 | 2 | 2 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

Hit Rate@3 and Mean Reciprocal Rank (1/rank, 0 for a miss) computed from that table:

| retriever | Hit Rate@3 | MRR |
|---|---|---|
| (a) dense | 0.7500 | 0.6536 |
| (b) BM25 | 0.7500 | 0.6224 |
| (c) hybrid RRF k=60 | 0.7500 | 0.6536 |
| (d) hybrid + cross-encoder | 0.7500 | 0.6536 |

Best retriever by MRR (ties: Hit Rate@3, then listed order): **(a) dense**; it is the retriever used by `answer()` (saved to `data/best_retriever.json`).

Row (d) is identical to row (c) because no cross-encoder could be downloaded or run on this machine (allowed by the brief; every other criterion is unaffected).

### Failure analyses (wording generated from the data; refine in your own words)

- **Q1** "I never received the paneer roll I paid for, can I get compensated?" (expected ZPOL-RF-01); ranks {'(a) dense': 8, '(b) BM25': 8, '(c) hybrid RRF k=60': 8, '(d) hybrid + cross-encoder': 8}. Cause: **vocabulary mismatch**: the question and the policy share no content word (word stems compared), so keyword matching has nothing to hit and only a meaning-based retriever can bridge the wording. **No retriever fixes it.** What would fix it: a query-rewrite step (rephrase the question with policy vocabulary) or an alias list mapping customer wording such as the question's key terms to the policy terms.
- **Q5** "The delivery partner is not picking up calls" (expected ZPOL-DL-02); ranks {'(a) dense': 'miss', '(b) BM25': 'miss', '(c) hybrid RRF k=60': 'miss', '(d) hybrid + cross-encoder': 'miss'}. Cause: **vocabulary mismatch**: the question and the policy share no content word (word stems compared), so keyword matching has nothing to hit and only a meaning-based retriever can bridge the wording. **No retriever fixes it.** What would fix it: a query-rewrite step (rephrase the question with policy vocabulary) or an alias list mapping customer wording such as the question's key terms to the policy terms.
- **Q8** "I want all my personal data erased" (expected ZPOL-AC-01); ranks {'(a) dense': 'miss', '(b) BM25': 'miss', '(c) hybrid RRF k=60': 'miss', '(d) hybrid + cross-encoder': 'miss'}. Cause: **vocabulary mismatch**: the question and the policy share no content word (word stems compared), so keyword matching has nothing to hit and only a meaning-based retriever can bridge the wording. **No retriever fixes it.** What would fix it: a query-rewrite step (rephrase the question with policy vocabulary) or an alias list mapping customer wording such as the question's key terms to the policy terms.
- **Q10** "The dal was spoiled, until when can I complain?" (expected ZPOL-QL-01); ranks {'(a) dense': 'miss', '(b) BM25': 'miss', '(c) hybrid RRF k=60': 'miss', '(d) hybrid + cross-encoder': 'miss'}. Cause: **partial lexical overlap only** (shared stems: compl): the matching words are common to several policies, so the right document is outranked by neighbours. **No retriever fixes it.** What would fix it: a query-rewrite step (rephrase the question with policy vocabulary) or an alias list mapping customer wording such as the question's key terms to the policy terms.
