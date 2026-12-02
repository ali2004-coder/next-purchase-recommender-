# Experiment log: what was tried during the hackathon

The production model is a hand-tuned heuristic. Before settling on it, 13 alternatives were tested with the
same discipline: **tune on one half of the held-out clients, confirm on the other, disjoint half**, and never ship
something that only looked better on the data it was tuned on.

The numbers below were logged during the hackathon. They are not all re-run by this repository: only the models in
`src/` are. They are kept because the negative results are part of the work.

| # | Technique | Result |
|---|---|---|
| 1 | Grid search on the heuristic's own hyperparameters | Plateau at Hit@5 ≈ 0.285–0.286. A "winning" config from a wider sweep did not reproduce on an identical retrain |
| 2 | More training data / longer history windows | No consistent gain once the weights were fixed *before* looking at results |
| 3 | item2vec (Word2Vec skip-gram on purchase sequences) | Worse than the heuristic |
| 4 | ALS matrix factorization | Hit@5 ≈ 0.197 standalone |
| 5 | Ensemble: heuristic + ALS + item-item + segment/country popularity + LightGBM ranker (200 negatives per client), rank-averaged | The best confirmed blend collapsed to almost pure heuristic. A 0.75/0.10/0.15 blend was submitted once and scored **worse** on the real leaderboard, so it was reverted |
| 6 | XGBoost / CatBoost / logistic-regression rankers on the same features | All in 0.28–0.29, none above the heuristic |
| 7 | Order-1 Markov chain on purchase sequences | 0.067 Hit@5, even after fixing a float64 ProductID-precision bug in the transition table |
| 8 | Markov transitions blended into the heuristic | Best weight found: 0 |
| 9 | Different parameters per client segment (LOYAL / TOP / INACTIVE_1Y) | Net −0.0011 vs one global config, weighted by the real client mix |
| 10 | Replenishment timing ("is this product overdue for repurchase?") | Worse the more it was weighted. The median repurchase gap of 6 days is too short and noisy |
| 11 | Genetic algorithm over the heuristic's 5 hyperparameters | Looked better on the tuning half, **worse (−0.0031) on the disjoint half**: overfitting to sampling noise from evaluating too many candidates |
| 12 | Wider candidate generation (ALS + segment and country popularity), Recall@200 diagnostic | Candidate recall ceiling ≈ 0.42–0.45. Even a regularized ranker could not extract the extra reachable items |
| 13 | Leave-one-out evaluation as an independent cross-check | Hit@5 = 0.2606, consistent with the 14-day protocol |

## Personalized PageRank, leave-last-out harness

The PageRank model (`src/pagerank.py`) was first tuned with a different protocol. For 2,000 random clients with at
least 2 transactions, the last transaction was held out, and Recall@5 measured whether its product was in the top 5:

| alpha (restart probability) | 0.15 | 0.25 | 0.30 | 0.40 | 0.55 |
|---|---:|---:|---:|---:|---:|
| Recall@5 | 0.251 | 0.255 | 0.257 | 0.256 | 0.258 |

The curve is flat: within ±1 point, any restart probability works. The default 0.30 is kept. A difference of
0.007 on 2,000 clients (about 14 hits) is within sampling noise.
