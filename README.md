# Adaptive recommendation with bandits and RL in a drifting world

[![tests](https://github.com/Aranya2801/Adaptive-Recommendation-Systems-using-Reinforcement-Learning-in-Dynamic-Environments/actions/workflows/tests.yml/badge.svg)](https://github.com/Aranya2801/Adaptive-Recommendation-Systems-using-Reinforcement-Learning-in-Dynamic-Environments/actions/workflows/tests.yml) [![live demo](https://img.shields.io/badge/live%20demo-open-b5401f)](https://aranya2801.github.io/Adaptive-Recommendation-Systems-using-Reinforcement-Learning-in-Dynamic-Environments/)

Most recommender benchmarks assume users keep the same taste and the catalog
stays fixed. Real ones don't: tastes wander, a new trend pulls half the user
base somewhere else overnight, items are added and retired every day, and people
get bored of seeing the same kind of thing. This repo is a small, fully
reproducible study of how online learners (contextual bandits and deep RL)
cope when all of that happens at once.

It has three parts:

1. A session-based simulator (`adarec/env.py`) with gradual preference drift,
   abrupt population-wide trend shifts, catalog churn and in-session fatigue.
   It can be driven by random clustered vectors or by factors fitted on
   MovieLens-100K.
2. Eleven agents: baselines, LinUCB, LinTS, discounted LinUCB, a drift-detector
   variant, double DQN, a drift-aware DQN, and ST-LinUCB, a shared-trend
   LinUCB I wrote for this setting.
3. A benchmark with 5 environment settings x 5 seeds, ablations, and the raw
   CSVs behind every number below.

![Expected CTR over time with every drift source on](docs/img/curves_all.png)

The full write-up, with the method details and the negative results, is in
[docs/report.md](docs/report.md).

[Live demo](https://aranya2801.github.io/Adaptive-Recommendation-Systems-using-Reinforcement-Learning-in-Dynamic-Environments/): run the simulator and the linear agents in your
browser, pick a drift setting, and watch the CTR curves build up. It also has
an interactive version of the benchmark results below.

## Results

Expected CTR is the true click probability of the item each agent showed,
averaged over the 20k steps of a run. It is much less noisy than counting
realised clicks. Mean ± std over seeds 0-4; seed 100 was used for all tuning
and is not in these numbers.

| agent | stationary | gradual | abrupt | churn | all |
|---|---:|---:|---:|---:|---:|
| Oracle (myopic, cheats) | 0.644 | 0.634 | 0.647 | 0.646 | 0.629 |
| Random | 0.237 ± 0.016 | 0.228 ± 0.012 | 0.225 ± 0.007 | 0.233 ± 0.017 | 0.214 ± 0.007 |
| Popularity | 0.362 ± 0.019 | 0.352 ± 0.012 | 0.382 ± 0.030 | 0.336 ± 0.025 | 0.356 ± 0.009 |
| Static ridge | 0.337 ± 0.016 | 0.300 ± 0.017 | 0.294 ± 0.016 | 0.329 ± 0.018 | 0.273 ± 0.017 |
| eps-greedy ridge | 0.438 ± 0.015 | 0.406 ± 0.012 | 0.366 ± 0.025 | 0.431 ± 0.018 | 0.355 ± 0.011 |
| LinUCB | 0.458 ± 0.012 | 0.415 ± 0.010 | 0.404 ± 0.018 | 0.448 ± 0.012 | 0.361 ± 0.018 |
| LinTS | 0.448 ± 0.012 | 0.409 ± 0.010 | 0.378 ± 0.031 | 0.444 ± 0.018 | 0.367 ± 0.017 |
| D-LinUCB | 0.455 ± 0.014 | 0.421 ± 0.010 | 0.406 ± 0.006 | 0.444 ± 0.016 | 0.384 ± 0.017 |
| PH-D-LinUCB | 0.438 ± 0.003 | 0.408 ± 0.011 | 0.396 ± 0.008 | 0.428 ± 0.012 | 0.369 ± 0.009 |
| DQN | 0.429 ± 0.017 | 0.396 ± 0.010 | 0.399 ± 0.025 | 0.422 ± 0.023 | 0.385 ± 0.025 |
| PH-DQN | 0.427 ± 0.016 | 0.394 ± 0.012 | 0.422 ± 0.020 | 0.416 ± 0.021 | 0.383 ± 0.022 |
| ST-LinUCB | 0.481 ± 0.014 | 0.445 ± 0.009 | 0.443 ± 0.028 | 0.475 ± 0.015 | 0.419 ± 0.018 |

What came out of it:

- ST-LinUCB had the highest expected CTR in every setting. Compared seed by seed
  on the same environment, it beat LinUCB and D-LinUCB in all 25 pairs and DQN
  in 24 of 25. With everything drifting it gets 0.419 against 0.384 for the
  next best (D-LinUCB, DQN), about 9% more.
- The ablations say the gain is mostly about pooling, less about forgetting. A
  shared term that never forgets scores 0.418 in the `all` setting, the same as
  the tuned one. Forgetting only helps a bit in the abrupt case, and that is
  inside one standard deviation.
- A model trained once and frozen (Static ridge) falls from 0.337 to 0.273 when
  the world drifts. Every online learner loses less than that.
- DQN did not get anything out of planning across the session here. The same
  network with gamma=0, so a plain contextual bandit, scored 0.438 / 0.395
  against 0.429 / 0.385 for gamma=0.8 (stationary / all). The fatigue feature is
  already visible to the agent, so a myopic choice handles most of it.
- The Page-Hinkley drift detector was a mixed result. On top of D-LinUCB it made
  things slightly worse everywhere, mostly from false alarms (about 2 per run
  even with no drift at all). On DQN it helped in one case: abrupt shifts,
  +0.023, and it was ahead on all five seeds there.

![Expected CTR per agent, all drift sources](docs/img/bars_all.png)

Clicks per session, session length, recovery after each shift, alarm counts,
runtimes and the ablation tables are in [results/summary.md](results/summary.md).
Every run is a row in [results/raw.csv](results/raw.csv).

## The simulator

Each step a user in an ongoing session is shown one item picked from 30 random
candidates out of a live catalog of 300. The click probability is

```
logit = 3 * <theta_user, z_item> + quality_item - 0.9 * fatigue[category] - 1.6
```

where fatigue goes up by 1 each time a category is shown and decays by 0.6 per
step. After a click the user leaves with probability 0.08, after a skip with
0.30, so bad recommendations also make sessions shorter.

The agent only sees noisy item features, a noisy quality score, the item
category, the fatigue of that category and the user id. It never sees
`theta_user`.

Drift sources, each switchable in `adarec/scenarios.py`:

| setting | what changes |
|---|---|
| stationary | nothing |
| gradual | every user's taste vector does a random walk (sigma 0.003 per step) |
| abrupt | at steps 7000 and 14000, 60% of users move 75% of the way towards a new shared trend vector |
| churn | each step, with prob. 0.05, an item retires and an unseen one from the pool takes its slot |
| all | all three at once |

## Agents

| agent | idea |
|---|---|
| Random, Popularity | floor and the usual non-personalised baseline (decayed item CTR) |
| Static ridge | per-user ridge trained on the first 3000 random steps, then frozen |
| eps-greedy ridge | per-user ridge updated online, 5% random |
| LinUCB, LinTS | Li et al. 2010; Agrawal and Goyal 2013. One model per user |
| D-LinUCB | Russac et al. 2019, discount 0.99 per user visit |
| PH-D-LinUCB | D-LinUCB plus a Page-Hinkley test on the prediction error; on alarm every user's evidence is shrunk towards the prior |
| DQN | double DQN that scores (state, item) pairs, so it works with a changing candidate set. Extra head predicts the click |
| PH-DQN | same DQN; on alarm it re-opens exploration and drops most of the replay buffer |
| ST-LinUCB | per-user D-LinUCB plus one shared linear term fit to everyone's residuals and forgotten quickly (0.998 per step) |

The reasoning behind ST-LinUCB: when a trend moves many users at once, each
user's own model only finds out after that user has come back a few times.
A shared term sees every click from every user, so it moves within a few
hundred steps. In the stationary case it also lends the per-user models the
signal they have in common (quality, fatigue), which turns out to matter more
than I expected.

## Running it

```bash
pip install -r requirements.txt      # CPU torch is enough
pytest -q                            # 26 tests, a few seconds

python -m experiments.run_benchmark --quick     # 2 seeds, 5k steps, no DQN, ~1 min
python -m experiments.run_benchmark             # full benchmark, ~30 min on 2 cores
python -m experiments.run_ablations             # ~5 min
python -m experiments.make_report               # tables + figures
```

On my machine the linear agents take about 3 s per 20k-step run and the DQNs
about 37 s (single CPU thread).

### MovieLens-calibrated world

Download [MovieLens-100K](https://grouplens.org/datasets/movielens/100k/), unzip
it to `data/ml-100k/`, then

```bash
python -m experiments.run_benchmark --world movielens --ml-path data/ml-100k
```

User and item vectors then come from an 8-factor ALS fit on the real ratings,
item quality from the item bias, and categories from the first genre. The
drift and session mechanics stay the same. The results above are from the
synthetic world only.

## Layout

```
adarec/
  world.py        hidden user/item vectors (synthetic)
  movielens.py    the same, fitted on MovieLens-100K
  env.py          the simulator
  scenarios.py    the five settings
  agents/         baselines, linear bandits, Page-Hinkley, DQN
  runner.py, metrics.py
experiments/      benchmark, ablations, report/figure script
results/          raw CSVs and summary.md from the runs above
docs/             report and figures
site/             the live demo page (JS port of the simulator), deployed to GitHub Pages
tests/
```

## Limitations

- It is a simulator. The conclusions hold for the mechanics written into it,
  and the linear-in-features click model favours linear learners.
- One item per step, no slates, no position bias.
- 5 seeds. Most gaps in the table are bigger than the spread, but the ones
  around 0.01 (DQN vs D-LinUCB, the detector results) are not.
- The Page-Hinkley thresholds were tuned on a single calibration seed.

## License

Apache 2.0, see [LICENSE](LICENSE).
