# Pooling beats forgetting: online recommendation under drift

Aranya Ghosh

## 1. Question

Online recommenders are usually evaluated in a fixed world. In practice three
things change under them at once: individual tastes drift, a trend can move a
large part of the user base in one go, and the catalog turns over. On top of
that, what we show now changes how the user reacts next (boredom), which is
the usual argument for using RL instead of a bandit.

I wanted to know, in one controlled setting with all of these switched on:

1. How much do standard contextual bandits lose when the world drifts, and
   which forgetting mechanism helps most?
2. Does a DQN that plans over the session do better than myopic bandits?
3. Does an explicit drift detector (Page-Hinkley) help either family?

## 2. Simulator

Users have hidden unit vectors `theta_u` in R^8. Items have hidden unit vectors
`z_i` drawn around 10 category centroids, and a quality offset `q_i`. The click
probability for user u and item i is

    sigma( 3 <theta_u, z_i> + q_i - 0.9 f_u[c_i] - 1.6 )

`f_u` is a per-session fatigue vector: the category of the shown item gets +1,
everything decays by 0.6 per step. Users leave after a click with probability
0.08 and after a skip with 0.30, capped at 30 steps. 200 users, a pool of 1200
items, 300 live at any time, 30 random candidates offered per step.

Agents observe `[z_i + noise(0.1), q_i + noise(0.3), f_u[c_i], 1]` for each
candidate, plus the user id and the session's fatigue vector. They never see
`theta_u` or the true click probability.

Drift settings (20k steps per run):

- gradual: `theta_u <- normalise(theta_u + 0.003 * N(0, I))` for every user, every step
- abrupt: at steps 7000 and 14000, a random 60% of users get
  `theta_u <- normalise(0.25 theta_u + 0.75 v)` for a new shared trend `v`
- churn: with probability 0.05 per step, one live item is replaced by an unused one from the pool, under a new id
- all: the three together

The pool can also come from MovieLens-100K (`adarec/movielens.py`): an 8-factor
ALS with biases gives the user and item vectors, the item bias gives quality,
and the first genre gives the category. The numbers in this report are from
the synthetic pool, because I ran these experiments without the dataset at
hand.

## 3. Methods

All linear agents use the same features and keep one model per user, which
gets about 100 updates over a run.

LinUCB, LinTS and D-LinUCB are textbook versions. For D-LinUCB the discount is
applied each time that user is updated, and the confidence width uses the
`V^-1 V~ V^-1` form from Russac et al. (2019).

PH-D-LinUCB runs a Page-Hinkley test on the signed error `prediction - click`
across all users. A model that has gone stale over-predicts, so the stream
moves up. On an alarm, each user's statistics are shrunk towards the prior:
`V <- lam I + k (V - lam I)`, `b <- k b`.

DQN scores `(state, item)` pairs with a 2x64 MLP, because the candidate set
changes every step and the catalog changes with churn. The state is a moving
average of the embeddings the user clicked (across sessions), the mean of this
session's clicks, the fatigue vector and two session counters. The pair input
also has elementwise products of those profiles with the item embedding. It is
double DQN with gamma 0.8, Huber loss, a 20k replay buffer, and a second head
that predicts the click (BCE, weight 0.5). PH-DQN runs Page-Hinkley on that
head's error; on an alarm, epsilon goes back to 0.15 and the buffer is cut to
the last 2000 transitions.

ST-LinUCB splits the parameter into a per-user part and a shared part:

    r ~ x . (theta_u + beta)

`theta_u` is a per-user D-LinUCB fit to `r - x.beta`. `beta` is a ridge
estimate over every user's data, fit to `r - x.theta_u` and discounted per
global step (0.998, so it remembers roughly the last 500 interactions). The
two are updated alternately online (backfitting). The exploration bonus comes
from the per-user part only. The cost is one extra d x d solve per step.

Tuning was done on seed 100 only: UCB alpha {0.2, 0.4, 0.6, 1.0}, D-LinUCB
gamma {0.98, 0.99, 0.995}, ST shared gamma and lambda, LinTS scale, DQN
learning rate, hidden size and gamma, and the Page-Hinkley delta and
threshold. Evaluation uses seeds 0-4, and agents are compared on the same
environment seed.

## 4. Results

Full tables: `results/summary.md`. Headline metric: expected CTR, the mean true
click probability of the shown items.

| | stationary | all drift |
|---|---:|---:|
| LinUCB | 0.458 | 0.361 |
| D-LinUCB | 0.455 | 0.384 |
| DQN | 0.429 | 0.385 |
| ST-LinUCB | 0.481 | 0.419 |
| myopic oracle | 0.644 | 0.629 |

Drift costs LinUCB 0.10 and D-LinUCB 0.07 of expected CTR. Discounting recovers about
a quarter of that for LinUCB. ST-LinUCB is ahead in every setting and on every
paired seed against both LinUCB variants.

![abrupt shifts](img/curves_abrupt.png)

Around a trend shift, everyone drops by a similar amount in the first 1000
steps. ST-LinUCB starts from a higher level and gets back to 95% of it sooner
(about 1400 steps on average in the abrupt setting, against 1770 for D-LinUCB
and 1870 for DQN).

### Ablations

Shared-term forgetting (expected CTR, 5 seeds):

| shared gamma | abrupt | all |
|---|---:|---:|
| 0.99 | 0.437 | 0.394 |
| 0.995 | 0.439 | 0.405 |
| 0.998 (used) | 0.443 | 0.419 |
| 0.999 | 0.466 | 0.427 |
| 1.0 (never forgets) | 0.435 | 0.418 |

Forgetting too fast hurts. Not forgetting at all is about as good as the
tuned value. So most of the gain over D-LinUCB is pooling: a shared estimate of
how much quality and fatigue matter, and of the population's average taste,
which each per-user model would otherwise have to learn from ~100 samples. 0.999
looks a little better than the 0.998 I picked on the tuning seed, but the gap
is inside the seed spread and I did not switch to it after seeing test seeds.

DQN with gamma=0 (same network and features, no bootstrapping) scored 0.438 in
the stationary setting and 0.395 with all drift, against 0.429 and 0.385 with
gamma=0.8. Planning over the session did not help. In this simulator the
fatigue of each candidate's category is in its features, so the myopic choice
already avoids most repeats, and the remaining long-term effect (leave
probability) is small next to the noise in TD targets.

Page-Hinkley on D-LinUCB, threshold x evidence kept on alarm:

| threshold / keep | abrupt | all |
|---|---:|---:|
| 10 / 0.25 | 0.366 | 0.358 |
| 15 / 0.25 (used) | 0.396 | 0.369 |
| 25 / 0.6 | 0.407 | 0.376 |
| no detector (D-LinUCB) | 0.406 | 0.384 |

The fewer and gentler the resets, the better, and none of these settings beat
having no detector. The pooled error stream is a poor signal here: UCB optimism
keeps the error biased upwards all the time, and a shift that moves 60% of users
adds only a few hundredths to its mean. With no drift at all it still raised
about 2 alarms per run. On DQN the same detector helped for abrupt shifts
(0.422 vs 0.399, ahead on all 5 seeds) and was neutral elsewhere, probably
because DQN's own exploration decays to 2% and an alarm is the only thing that
re-opens it.

## 5. Takeaways

- In this setting, the most useful thing to add to a per-user bandit is a
  shared component, not a better forgetting rule or a change detector.
- Value-based RL was competitive under drift (tied with D-LinUCB on `all`) but
  its advantage did not come from planning.
- A drift detector is useful when the learner has no other way to start
  exploring again, and harmful when it just throws away good evidence.

## 6. Limits and next steps

The click model is linear in the features before the sigmoid, which suits
linear learners. One item per step, no slates or position bias. Five seeds.
Next I would run the MovieLens-calibrated world, add a slate version where
diversity has to be planned within one screen, and try per-user detectors with
a hierarchical prior so that alarms only reset the users who actually moved.

## References

- Li, Chu, Langford, Schapire. A contextual-bandit approach to personalized news article recommendation. WWW 2010.
- Agrawal, Goyal. Thompson sampling for contextual bandits with linear payoffs. ICML 2013.
- Russac, Vernade, Cappé. Weighted linear bandits for non-stationary environments. NeurIPS 2019.
- Page. Continuous inspection schemes. Biometrika 41, 1954.
- Mnih et al. Human-level control through deep reinforcement learning. Nature 2015.
- van Hasselt, Guez, Silver. Deep reinforcement learning with double Q-learning. AAAI 2016.
- Harper, Konstan. The MovieLens datasets: history and context. ACM TiiS 2015.
