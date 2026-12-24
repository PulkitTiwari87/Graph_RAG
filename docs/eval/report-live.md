# Evaluation with a real model

`python -m graphrag.eval.runner --live` on 2026-12-25: extraction and answers by `gemini-3.5-flash-lite`, vectors by `gemini-embedding-001@768`. The same 12 short, invented documents and 35 questions. One run; a model's replies vary between runs, and with this few questions a difference of 0.03 is about one question.

## Extraction against the hand labels

A relationship counts when both ends match; its type and direction are not checked. These scores come from a second extraction pass, not the one that built the graph.

| | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| entities | 0.95 | 0.97 | 0.96 |
| relationships | 0.91 | 0.91 | 0.91 |

## Retrieval

| Strategy | Recall@3 | Recall@5 | MRR | NDCG@5 | Nothing for unanswerable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Embedding search only | 0.91 | 0.98 | 0.97 | 0.96 | 0% |
| Graph: PageRank | 0.72 | 0.81 | 0.72 | 0.71 | 60% |
| Graph: traversal | 0.72 | 0.90 | 0.78 | 0.78 | 60% |
| Graph: communities | 0.58 | 0.75 | 0.64 | 0.63 | 0% |
| Hybrid (embeddings + graph) | 0.88 | 0.93 | 0.91 | 0.86 | 0% |
| Router picks | 0.89 | 0.96 | 0.94 | 0.91 | 0% |

Recall@3 by question type:

| Strategy | factual | multi-hop | relationship | comparative | global |
| --- | ---: | ---: | ---: | ---: | ---: |
| Embedding search only | 1.00 | 0.71 | 1.00 | 1.00 | 0.83 |
| Graph: PageRank | 0.80 | 0.58 | 0.70 | 0.88 | 0.67 |
| Graph: traversal | 0.80 | 0.65 | 0.70 | 0.75 | 0.67 |
| Graph: communities | 0.50 | 0.54 | 0.90 | 0.50 | 0.56 |
| Hybrid (embeddings + graph) | 1.00 | 0.65 | 1.00 | 1.00 | 0.75 |
| Router picks | 1.00 | 0.65 | 1.00 | 1.00 | 0.83 |

No timings here: each question's vector is fetched once and then reused.

## Answers (router's choice of retrievers)

- The model answered 28 of the 30 answerable questions. Whether those answers are right was not checked.
- On average 96% of the documents an answer cites are ones labelled as holding the answer. The claims themselves were not checked.
- It declined 5 of 5 questions the documents cannot answer.
- 0 questions got no reply from the provider.
