# Next-purchase recommender: predicting the 5 products a client will buy next

**ENPC × eleven hackathon, "The Next Purchase".** A sports retailer, 1.18 million transactions, 7 countries, 2023–2025.
For each client, recommend the 5 products they are most likely to buy next.

**Result: Hit@5 = 0.2667 on the real leaderboard, 0.287 offline.** The model is a transparent heuristic:
recency-weighted repeat purchases, plus "clients who bought A also bought B", plus a soft stock-availability boost.
No heavier model beat it: ALS, item2vec, LightGBM/XGBoost rankers, Markov chains and a genetic algorithm did worse
out of sample, and personalized PageRank only tied with it.

![Model comparison](results/figures/01_model_comparison.png)

## What the data says

- **Most clients have very little history.** 53% of clients bought a single distinct product, and 79% bought 3 or
  fewer. Collaborative-filtering methods have little to learn from them.
- **Repeat purchases dominate.** Among clients who buy in the final two weeks, 28.7% rebuy a product they already
  bought. Recommending a client's own recent purchases alone reaches Hit@5 = 0.273, close to that repeat "ceiling".
  Any further gain has to come from predicting *new* products, and that is where every sophisticated model failed
  to add skill.
- **The stock file is a partial snapshot.** Only 49% of transactions concern a (country, product) pair listed in
  `stocks.csv`. Using it as a hard filter would have removed 42% of the correct answers, so it is only a soft
  15% boost.
- **One wholesale account** (≈ 2,990 distinct products, 44k rows) is removed. Clients with more than 50 distinct
  products are kept for their own recommendations but left out of the co-purchase statistics.

![Client history](results/figures/02_client_history.png)

## The model

For a client `c` and a candidate product `p` (`src/heuristic.py`):

```
w(p)     = Σ over c's purchases of p   0.5 ^ (days_ago / 30)          recency-weighted repeat signal
s(q, p)  = #clients who bought q and p / #clients who bought q        co-purchase (top 30 neighbours of q)
score(p) = 1.0 · w(p)  +  0.5 · Σ_q w(q) · s(q, p)
score(p) ×= 1.15   if p is in stock in c's country
```

The 5 best scores are recommended, padded with best-sellers when a client has fewer than 5 candidates. The 30-day
half-life means a purchase from a month ago counts half as much as one from today.

## Evaluation: calibrating offline on the leaderboard

The leaderboard was limited, so an offline protocol had to predict it. The model is trained on everything before
the last 14 days. A client counts as a hit if at least one product they actually bought in those 14 days is in
their top 5. **The 14-day horizon was chosen because it reproduces the leaderboard**: a first 90-day guess gave
0.08 offline vs 0.26 on the platform. A leave-one-out check gave 0.261, consistent with this protocol.

All 5,834 clients who bought something in the final window are evaluated. Confidence intervals come from a
2,000-sample bootstrap.

| Model | Hit@5 | 95% CI |
|---|---:|---:|
| Global popularity | 0.034 | [0.029, 0.039] |
| Country popularity | 0.039 | [0.033, 0.044] |
| Repeat purchases only | 0.273 | [0.261, 0.284] |
| Repeat + co-purchase | 0.286 | [0.274, 0.297] |
| **Repeat + co-purchase + stock (production)** | **0.287** | **[0.276, 0.298]** |
| Personalized PageRank (`src/pagerank.py`) | 0.285 | [0.273, 0.296] |

The stock boost adds only 0.001 here. The co-purchase signal adds 0.013, the only clear gain over repeats.

**By client segment** (production model):

| Segment | Clients evaluated | Hit@5 |
|---|---:|---:|
| LOYAL | 5,187 | 0.301 |
| TOP (best clients) | 496 | 0.190 |
| INACTIVE_1Y | 151 | 0.106 |

The best clients are *harder* to predict than loyal ones: they buy across many products, so the next one is less
often among their top 5.

## An alternative: personalized PageRank

`src/pagerank.py` builds a product → client → product random walk from the purchase matrix and runs a random walk
with restart from each client's recency-weighted history. It unifies the repeat and co-purchase signals in one
matrix, `M = P2C · C2P`: repeat purchases show up as mass on the diagonal. Its restart probability was tuned on a
separate leave-last-out harness (see [`docs/experiments.md`](docs/experiments.md)), where Recall@5 stayed within
0.251–0.258 for every value. On the calibrated 14-day protocol it reaches **Hit@5 = 0.285**, statistically tied with the
heuristic (0.287, overlapping intervals), but it takes about 10 minutes instead of 20 seconds and is harder to
explain. Simplicity wins the tie.

## What did not work

Thirteen alternatives were tested, each tuned on one half of the held-out clients and confirmed on the other half.
Among them: ALS (0.197), item2vec, LightGBM/XGBoost/CatBoost rankers, Markov chains (0.067), per-segment parameters
and a genetic algorithm. A genetic algorithm "improved" the tuning half and was −0.003 worse on the disjoint half,
a textbook case of overfitting to evaluation noise. An ensemble submitted once scored lower on the real leaderboard
and was rolled back. Full log: [`docs/experiments.md`](docs/experiments.md).

**Takeaway:** with short, sparse purchase histories, a well-validated simple model beats complex ones. The work
that paid off was building an offline evaluation that agrees with the leaderboard, not adding model complexity.

## Reproduce

The data belong to the hackathon organizers and are not included: see [`data/README.md`](data/README.md).

```bash
pip install -r requirements.txt
python -m src.evaluate                  # offline Hit@5 for all models (PageRank takes a while)
python -m src.evaluate --skip-pagerank  # about 1 minute
python -m src.figures                   # README figures
python -m src.make_submission           # outputs/submission_validation.csv (+ --final)
```

```
├── src/
│   ├── data.py             loading, cleaning (wholesale account, timezones)
│   ├── heuristic.py        production model
│   ├── pagerank.py         personalized PageRank alternative
│   ├── baselines.py        popularity baselines
│   ├── evaluate.py         14-day temporal hold-out, Hit@5, bootstrap CIs, per-segment results
│   ├── figures.py
│   └── make_submission.py  submission file + format checks
├── notebooks/hackathon_submission.ipynb   original end-to-end notebook from the hackathon
├── docs/experiments.md     the 13 alternatives that were tried
└── results/                metrics and figures
```

## Author

Ali Ait Lahcen, engineering student in applied mathematics (École des Ponts ParisTech / EHTP).
