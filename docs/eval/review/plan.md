# Plain search against GraphRAG: the rules, written before the run

2026-12-25. Asked for: score retrieval and rate GraphRAG using Claude instead of Gemini. Gemini stays in
the project and is not called.

## Set-up

- **Material:** the 12 sample documents and 35 questions (`src/graphrag/eval/`). The expected answers
  (`answer_key.json`) were committed before this run.
- **Graph:** extracted by a fresh Claude helper that sees only the passages and the project's own
  extraction prompt and schema.
- **Vectors:** word matching (the hashing embedder). **Neither side has semantic search.**
- **Plain:** the `vector` strategy, passages only. **Graph:** the app's default `auto` router, passages plus
  its graph facts.
- **Passages per question: 3** on both sides. The app's default is 8, but each document is one passage,
  so 8 of 12 would hand over most of the corpus. Questions needing four documents cannot be fully covered.
- **Answers:** fresh Claude helpers that see only their packet: no documents, question file or key. No
  packet holds a question twice, or material from a document that another of its questions needed and did
  not retrieve. Where both sides have identical input, it is answered once.

## Scoring

- **Retrieval:** are all the needed documents among the 3 passages? Also Recall@3, Recall@5, MRR and
  NDCG@5 for every strategy.
- **Answers:** graded against the key without knowing which side produced them: **correct**, **partly**,
  **wrong** or **declined**. A question the documents cannot answer is correct only if declined. Separately:
  do the cited passages support the claims?

## Rating, graph against plain (out of 5)

| Difference in questions | Score |
| --- | --- |
| graph +6 or more | 5 |
| graph +3 to +5 | 4 |
| within 2 either way | 3 (no difference) |
| graph −3 to −5 | 2 |
| graph −6 or worse | 1 |

This rule covers finding passages (30 answerable questions), multi-step questions (correct answers among
the 8; this first said 9, a miscount found when scoring) and correct answers (35). Only **correct** counts, not partly correct. Traceability and cost to
build are judgements, and so is any overall rating.

## Known bias

Claude wrote the documents, the questions and the key, and Claude builds the graph, answers and grades.
The helpers are the same model as the grader. The documents are 12 short invented ones.
