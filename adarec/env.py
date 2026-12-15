"""Session-based recommendation simulator with non-stationary users and catalog.

One call to step() = one recommendation. A user arrives, gets one item at a
time from a random candidate set, clicks or not, and eventually leaves.

What makes it "dynamic":
  - gradual drift: every user's taste vector does a slow random walk
  - abrupt shifts: at fixed steps a fraction of users move towards a shared
    trend direction (think: a new genre blows up)
  - catalog churn: items retire and fresh ones from the pool replace them
  - fatigue: showing the same category over and over lowers the click
    probability for that category for a while, and unhappy users leave
    earlier. This is the part a myopic bandit cannot plan for.

Click model:
    logit = scale * <theta_u, z_i> + quality_i - fatigue_w * fatigue[c_i] + bias
"""
from dataclasses import dataclass, field

import numpy as np

from .world import World, _unit


@dataclass
class EnvConfig:
    n_active: int = 300          # items live in the catalog at any time
    n_candidates: int = 30       # items offered to the agent per step
    feat_noise: float = 0.1      # noise on the item features the agent sees
    quality_noise: float = 0.3
    logit_scale: float = 3.0
    logit_bias: float = -1.6
    fatigue_w: float = 0.9
    fatigue_decay: float = 0.6
    leave_on_click: float = 0.08
    leave_on_skip: float = 0.30
    max_session: int = 30
    # drift
    gradual_sigma: float = 0.0          # per global step, applied to all users
    shift_steps: tuple = ()             # global steps with an abrupt trend shift
    shift_frac: float = 0.6
    shift_strength: float = 0.75
    churn_rate: float = 0.0             # prob. of replacing one item per step


@dataclass
class Obs:
    user: int
    cand_ids: np.ndarray      # global item ids (stable across churn, never reused)
    feats: np.ndarray         # (K, f) observable features per candidate
    cats: np.ndarray          # (K,)
    session: np.ndarray       # session state vector, see _session_vec
    t_in_session: int
    new_session: bool


@dataclass
class StepInfo:
    p_chosen: float
    p_best: float             # best click prob among the candidates (myopic oracle)
    item_id: int
    cat: int
    session_id: int
    session_done: bool
    step: int
    extra: dict = field(default_factory=dict)


class DriftingRecEnv:
    def __init__(self, world: World, cfg: EnvConfig, seed: int = 0):
        self.world = world
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.n_cat = world.n_cat
        self.dim = world.dim
        self.feat_dim = self.dim + 3   # [z_obs, q_obs, fatigue of its category, 1]
        self.session_dim = self.n_cat + 2
        self._shift_set = set(int(s) for s in cfg.shift_steps)
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self):
        cfg, w, rng = self.cfg, self.world, self.rng
        self.theta = w.users.copy()
        n_active = min(cfg.n_active, w.n_pool)
        order = rng.permutation(w.n_pool)
        self.slot_pool = order[:n_active].copy()     # pool index living in each slot
        self.unused = list(order[n_active:])
        self.slot_gid = np.arange(n_active)           # global ids
        self.next_gid = n_active
        # agent-visible features are fixed per item once it enters the catalog
        self.slot_obs = self._observe(self.slot_pool)
        self.trend = None
        self.t = 0
        self.session_id = -1
        self._new_session()
        return self._obs()

    def _observe(self, pool_idx):
        w, cfg = self.world, self.cfg
        z = w.items[pool_idx] + cfg.feat_noise * self.rng.normal(size=(len(pool_idx), self.dim))
        q = w.item_quality[pool_idx] + cfg.quality_noise * self.rng.normal(size=len(pool_idx))
        return np.column_stack([z, q])

    def _new_session(self):
        self.session_id += 1
        self.user = int(self.rng.integers(self.world.n_users))
        self.fatigue = np.zeros(self.n_cat)
        self.t_sess = 0
        self.miss_streak = 0
        self._draw_candidates()

    def _draw_candidates(self):
        k = min(self.cfg.n_candidates, len(self.slot_pool))
        self.cand_slots = self.rng.choice(len(self.slot_pool), size=k, replace=False)

    # ------------------------------------------------------------ observation
    def _session_vec(self):
        return np.concatenate([self.fatigue / 3.0,
                               [self.t_sess / self.cfg.max_session, min(self.miss_streak, 5) / 5.0]])

    def _obs(self):
        s = self.cand_slots
        cats = self.world.item_cat[self.slot_pool[s]]
        feats = np.column_stack([self.slot_obs[s], self.fatigue[cats] / 3.0, np.ones(len(s))])
        return Obs(user=self.user, cand_ids=self.slot_gid[s].copy(), feats=feats, cats=cats,
                   session=self._session_vec(), t_in_session=self.t_sess,
                   new_session=self.t_sess == 0)

    def click_probs(self, slots=None):
        """True click probabilities for the current user (hidden from agents)."""
        if slots is None:
            slots = self.cand_slots
        w, cfg = self.world, self.cfg
        pool = self.slot_pool[slots]
        logit = (cfg.logit_scale * w.items[pool] @ self.theta[self.user]
                 + w.item_quality[pool]
                 - cfg.fatigue_w * self.fatigue[w.item_cat[pool]]
                 + cfg.logit_bias)
        return 1.0 / (1.0 + np.exp(-logit))

    # ------------------------------------------------------------------- step
    def step(self, action: int):
        cfg = self.cfg
        probs = self.click_probs()
        p = float(probs[action])
        slot = self.cand_slots[action]
        cat = int(self.world.item_cat[self.slot_pool[slot]])
        click = float(self.rng.random() < p)

        info = StepInfo(p_chosen=p, p_best=float(probs.max()), item_id=int(self.slot_gid[slot]),
                        cat=cat, session_id=self.session_id, session_done=False, step=self.t)

        self.fatigue *= cfg.fatigue_decay
        self.fatigue[cat] += 1.0
        self.t_sess += 1
        self.miss_streak = 0 if click else self.miss_streak + 1

        leave_p = cfg.leave_on_click if click else cfg.leave_on_skip
        done = self.rng.random() < leave_p or self.t_sess >= cfg.max_session
        info.session_done = done

        self.t += 1
        self._evolve()
        if done:
            self._new_session()
        else:
            self._draw_candidates()
        return self._obs(), click, done, info

    def _evolve(self):
        cfg, rng = self.cfg, self.rng
        if cfg.gradual_sigma > 0:
            self.theta = _unit(self.theta + cfg.gradual_sigma * rng.normal(size=self.theta.shape))
        if self.t in self._shift_set:
            self.trend = _unit(rng.normal(size=self.dim))
            n = self.theta.shape[0]
            who = rng.random(n) < cfg.shift_frac
            s = cfg.shift_strength
            self.theta[who] = _unit((1 - s) * self.theta[who] + s * self.trend)
        if cfg.churn_rate > 0 and rng.random() < cfg.churn_rate and self.unused:
            slot = int(rng.integers(len(self.slot_pool)))
            # don't swap out something that is on screen right now
            if slot not in set(self.cand_slots.tolist()):
                new = self.unused.pop(int(rng.integers(len(self.unused))))
                self.unused.append(int(self.slot_pool[slot]))   # can come back later
                self.slot_pool[slot] = new
                self.slot_gid[slot] = self.next_gid
                self.next_gid += 1
                self.slot_obs[slot] = self._observe(np.array([new]))[0]
