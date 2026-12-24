# Plain search against GraphRAG: results

Rules, written before the run: [plan.md](plan.md). No provider was called. Claude built the graph, answered blind and graded blind; search on both sides is by matching words. 12 short invented documents, 35 questions, one run.

## How the run went

- Claude Sonnet 5.6 built the graph, answered and graded. Helpers answered; the session that graded had read the documents and written the key.
- Ten helper runs: one for the graph and one for each of 8 answer packets, with one packet run twice. Its first helper had consulted a stronger advisor model, so that reply was discarded unread.
- Logs show each helper read only its own packet. Each also had the project instructions and commit titles loaded: these held no passages or expected answers, but showed that plain search was being compared with GraphRAG.
- 56 distinct inputs were answered. Where both sides retrieved the same thing (14 questions) one answer counts for both.
- Grades were given without knowing which side produced an answer. Where only one side had graph facts, the answer's wording could sometimes hint at it.

## Answers and passages

| | Plain search | GraphRAG |
| --- | ---: | ---: |
| All needed documents in the 3 passages | 21 of 30 | 22 of 30 |
| Correct answers | 26 of 35 | 29 of 35 |
| Partly correct | 2 of 35 | 1 of 35 |
| Wrong | 1 of 35 | 0 of 35 |
| Declined though the documents answer it | 6 of 35 | 5 of 35 |
| Multi-step questions correct | 2 of 8 | 3 of 8 |
| Multi-step and overview questions correct (split after the run) | 2 of 11 | 5 of 11 |
| All other questions correct (split after the run) | 24 of 24 | 24 of 24 |
| Answers with a claim its passage does not support | 1 of 35 | 1 of 35 |
| Correct with every claim backed (added after the run) | 26 of 35 | 28 of 35 |

## Rating of GraphRAG against plain search (out of 5; 3 is no difference)

| Aspect | Score | How it was decided |
| --- | ---: | --- |
| Finding passages | 3 | measured, by the rule |
| Multi-step questions | 3 | measured, by the rule |
| Correct answers | 4 | measured, by the rule |
| Showing why | 4 | judgement: It can show how two things are connected, each link tied to a sentence. Held back because a model cannot cite a graph fact, so an answer built on one can point at passages that do not state it. |
| Cost to build | 1 | judgement: It needs a model call for every passage, repeated when a document changes. Plain word search needs none. |
| Overall | 3 | judgement: A small gain in correct answers, at the edge of what counts as a difference, no gain in finding passages, and a much higher cost. It may help with overview questions. No gain on looking facts up. |

## Every retrieval strategy on the same graph (top 5, by document)

| Strategy | Recall@3 | Recall@5 | MRR | NDCG@5 | Nothing for unanswerable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word matching only | 0.86 | 0.92 | 0.96 | 0.90 | 60% |
| Graph: PageRank | 0.71 | 0.78 | 0.67 | 0.67 | 60% |
| Graph: traversal | 0.68 | 0.79 | 0.70 | 0.68 | 60% |
| Graph: communities | 0.78 | 0.89 | 0.72 | 0.74 | 60% |
| Hybrid (words + graph) | 0.84 | 0.89 | 0.94 | 0.87 | 60% |
| Router picks | 0.87 | 0.91 | 0.93 | 0.87 | 60% |

Recall@3 by question type:

| Strategy | factual | multi-hop | relationship | comparative | global |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word matching only | 1.00 | 0.65 | 1.00 | 1.00 | 0.56 |
| Graph: PageRank | 0.80 | 0.50 | 1.00 | 0.88 | 0.25 |
| Graph: traversal | 0.80 | 0.46 | 0.90 | 0.88 | 0.25 |
| Graph: communities | 0.90 | 0.52 | 1.00 | 0.75 | 0.75 |
| Hybrid (words + graph) | 1.00 | 0.58 | 1.00 | 1.00 | 0.56 |
| Router picks | 1.00 | 0.65 | 1.00 | 1.00 | 0.67 |

## The graph itself

Extracted blind, then compared with the hand labels. It also lists things the labels leave out (frost, cracks), which counts against precision.

| | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| entities | 0.66 | 0.97 | 0.79 |
| relationships | 0.51 | 0.80 | 0.62 |

Names or quotes not found in their own passage: 0.

## Question by question

| Question | Type | Plain | GraphRAG | Note |
| --- | --- | --- | --- | --- |
| Which institute developed the method used by the software that controls the Porter arm? | multi-hop | correct | declined (passage missing) |  |
| What colour is the Porter arm painted? | unanswerable | correct | correct |  |
| Compare the roles of Mara Velling and Teodor Kask. | comparative | correct | correct |  |
| What links Teodor Kask and Ines Halloran? | relationship | correct | correct |  |
| Compare Harbor Ventures and the Baltic Science Fund as sources of money. | comparative | correct | correct |  |
| What did the study led by Marek Soo blame? | factual | correct | correct |  |
| How much money did Lumen Robotics raise? | factual | correct | correct |  |
| Who advised the engineer who leads engineering at the maker of the Porter arm? | multi-hop | declined (passage missing) | declined (passage missing) |  |
| Summarise the role of Virtus Optics across the organisations. | global | partly (passage missing) | correct (passage missing) | misses that Virtus Optics makes the DepthSense camera |
| What are the main problems caused by cold weather across these documents? | global | wrong (passage missing) | partly (passage missing) | gives the fund's priority list as the problems and says their effects are not explained; misses the frost on the lens that made the arm drop vaccines |
| Who funds the institute that Liisa Tamm asked for help? | multi-hop | correct | correct |  |
| Which investor's partner sits on the board of the company that supplies Baltic Freight Group? | multi-hop | declined (passage missing) | correct |  |
| Who runs the company that manufactures the camera used on the Porter arm? | multi-hop | declined (passage missing) | declined (passage missing) |  |
| How many turbines does the Skerry Wind Cooperative operate? | factual | correct | correct |  |
| Which supplier of the Skerry Wind Cooperative's inspector also makes the DepthSense camera? | multi-hop | declined (passage missing) | correct (passage missing) | right, but the supplier link comes from a graph fact and the cited passages do not state it |
| Who won the football championship? | unanswerable | correct | correct |  |
| How are the Northgate Institute and the Baltic Science Fund related? | relationship | correct | correct |  |
| How does Priya Raman relate to Virtus Optics? | relationship | correct | correct |  |
| Compare what OpenGrip versions 4 and 5 added. | comparative | correct | correct |  |
| Where is the Baltic Science Fund based? | factual | correct | correct |  |
| How is Virtus Optics connected to Marlin Offshore Systems? | relationship | correct | correct |  |
| Who is the managing director of Virtus Optics? | factual | correct | correct |  |
| When was Zephyr Dynamics acquired? | unanswerable | correct | correct |  |
| Which university did the head of the DepthSense manufacturer attend? | multi-hop | declined (passage missing) | declined (passage missing) |  |
| Where was Lumen Robotics founded? | factual | correct | correct |  |
| Which version of OpenGrip added a frost warning? | factual | correct | correct |  |
| What caused the failure at the logistics customer of Lumen Robotics? | multi-hop | declined (passage missing) | declined (passage missing) |  |
| What did the Porter arm drop in March? | factual | correct | correct |  |
| What is the share price of Harbor Ventures? | unanswerable | correct | correct |  |
| What technique did Ines Halloran's team publish? | factual | correct | correct |  |
| Compare the problems reported by Jonas Petrauskas and Oskar Berg. | comparative | correct | correct |  |
| What is the relationship between Jonas Petrauskas and the DepthSense camera? | relationship | correct | correct |  |
| Give an overview of the research funded in these documents. | global | partly (passage missing) | correct | misses the foundation study the fund paid half of |
| What is the name of the underwater drone? | factual | correct | correct |  |
| What is the boiling point of mercury? | unanswerable | correct | correct |  |
