"""Per-user linear bandits on the candidate features.

Each user gets their own ridge model over x = [item features, quality,
fatigue of the item's category, 1]. With ~100+ visits per user over a run
this is enough data, and it keeps the comparison with the DQN honest: same
inputs, different learner.

DiscountedLinUCB follows Russac, Vernade & Cappe (NeurIPS 2019). With
gamma=1 it is plain LinUCB (Li et al., WWW 2010). The discount is applied
per update of that user, not per global step, since a user's model only
changes when they show up.
"""
import numpy as np

from .base import Agent
from .drift import PageHinkley


class _UserStats:
    __slots__ = ("V", "Vt", "b", "n")

    def __init__(self, d, lam):
        self.V = lam * np.eye(d)
        self.Vt = lam * np.eye(d)
        self.b = np.zeros(d)
        self.n = 0


class DiscountedLinUCB(Agent):
    def __init__(self, dim, alpha=0.4, lam=1.0, gamma=1.0, detector=None, keep=0.25,
                 name=None, seed=0):
        super().__init__(seed)
        self.d = dim
        self.alpha = alpha
        self.lam = lam
        self.gamma = gamma
        self.detector = detector
        self.keep = keep           # how much of the old evidence survives an alarm
        self.users = {}
        self.alarms = []
        self.t = 0
        if name:
            self.name = name
        elif gamma < 1:
            self.name = f"D-LinUCB(g={gamma})"
        else:
            self.name = "LinUCB"

    def _stats(self, u):
        st = self.users.get(u)
        if st is None:
            st = self.users[u] = _UserStats(self.d, self.lam)
        return st

    def act(self, obs):
        st = self._stats(obs.user)
        X = obs.feats
        Vinv = np.linalg.inv(st.V)
        theta = Vinv @ st.b
        if self.gamma < 1:
            M = Vinv @ st.Vt @ Vinv
        else:
            M = Vinv
        width = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, M, X), 0.0))
        return self._argmax(X @ theta + self.alpha * width)

    def predict(self, user, x):
        st = self._stats(user)
        return float(x @ np.linalg.solve(st.V, st.b))

    def update(self, obs, action, reward, next_obs, done):
        x = obs.feats[action]
        st = self._stats(obs.user)
        if self.detector is not None:
            # signed: a stale model over-predicts, so this drifts upwards
            err = self.predict(obs.user, x) - reward
            if self.detector.update(err):
                self._soft_reset()
                self.alarms.append(self.t)
        g = self.gamma
        I = np.eye(self.d)
        st.V = g * st.V + np.outer(x, x) + (1 - g) * self.lam * I
        st.Vt = g * g * st.Vt + np.outer(x, x) + (1 - g * g) * self.lam * I
        st.b = g * st.b + reward * x
        st.n += 1
        self.t += 1

    def _soft_reset(self):
        # Shrink everybody's evidence towards the prior instead of wiping it.
        # A full reset throws away the users that did not change.
        I = self.lam * np.eye(self.d)
        k = self.keep
        for st in self.users.values():
            st.V = I + k * (st.V - I)
            st.Vt = I + k * k * (st.Vt - I)
            st.b = k * st.b


def ph_linucb(dim, gamma=0.99, delta=0.03, threshold=15.0, keep=0.25, seed=0, **kw):
    """The drift-aware variant used in the experiments: discounting for slow
    drift plus a Page-Hinkley soft reset for sudden shifts."""
    det = PageHinkley(delta=delta, threshold=threshold)
    return DiscountedLinUCB(dim, gamma=gamma, detector=det, keep=keep,
                            name="PH-D-LinUCB", seed=seed, **kw)


class LinTS(Agent):
    """Linear Thompson sampling (Agrawal & Goyal, ICML 2013), per user."""

    name = "LinTS"

    def __init__(self, dim, v=0.1, lam=1.0, seed=0):
        super().__init__(seed)
        self.d, self.v, self.lam = dim, v, lam
        self.A = {}
        self.b = {}

    def act(self, obs):
        u = obs.user
        A = self.A.get(u, self.lam * np.eye(self.d))
        b = self.b.get(u, np.zeros(self.d))
        Ainv = np.linalg.inv(A)
        mu = Ainv @ b
        L = np.linalg.cholesky(self.v ** 2 * Ainv + 1e-10 * np.eye(self.d))
        theta = mu + L @ self.rng.normal(size=self.d)
        return self._argmax(obs.feats @ theta)

    def update(self, obs, action, reward, next_obs, done):
        u, x = obs.user, obs.feats[action]
        self.A[u] = self.A.get(u, self.lam * np.eye(self.d)) + np.outer(x, x)
        self.b[u] = self.b.get(u, np.zeros(self.d)) + reward * x


class RidgeGreedy(Agent):
    """Per-user ridge regression, epsilon-greedy.

    With freeze_after set, it explores at random until that step, then stops
    learning and plays greedy forever. That is the "train once offline and
    ship it" setup that most course projects end up with.
    """

    def __init__(self, dim, eps=0.05, lam=1.0, freeze_after=None, seed=0):
        super().__init__(seed)
        self.d, self.eps, self.lam = dim, eps, lam
        self.freeze_after = freeze_after
        self.A = {}
        self.b = {}
        self.t = 0
        self.name = "Static ridge" if freeze_after else "eps-greedy ridge"

    def _theta(self, u):
        A = self.A.get(u)
        if A is None:
            return np.zeros(self.d)
        return np.linalg.solve(A, self.b[u])

    def act(self, obs):
        warming_up = self.freeze_after is not None and self.t < self.freeze_after
        if warming_up or (self.freeze_after is None and self.rng.random() < self.eps):
            return int(self.rng.integers(len(obs.cand_ids)))
        return self._argmax(obs.feats @ self._theta(obs.user))

    def update(self, obs, action, reward, next_obs, done):
        self.t += 1
        if self.freeze_after is not None and self.t > self.freeze_after:
            return
        u, x = obs.user, obs.feats[action]
        self.A[u] = self.A.get(u, self.lam * np.eye(self.d)) + np.outer(x, x)
        self.b[u] = self.b.get(u, np.zeros(self.d)) + reward * x


class SharedTrendLinUCB(DiscountedLinUCB):
    """D-LinUCB per user plus one shared, fast-forgetting linear term.

        r ~ x . (theta_u + beta)

    theta_u: per user, discounted per visit (slow; each user is seen rarely)
    beta:    shared by everyone, discounted per global step (fast)

    The two are fit by online backfitting: theta_u learns the residual after
    beta, beta learns the residual after theta_u. When a trend hits many users
    at once, beta sees every one of their clicks and moves within a few
    hundred steps, long before each user's own model has enough visits.
    Exploration bonus comes from the per-user part only.
    """

    def __init__(self, dim, alpha=0.4, lam=1.0, gamma=0.99, shared_gamma=0.998,
                 shared_lam=5.0, name="ST-LinUCB", seed=0):
        super().__init__(dim, alpha=alpha, lam=lam, gamma=gamma, name=name, seed=seed)
        self.sg = shared_gamma
        self.slam = shared_lam
        self.G = shared_lam * np.eye(dim)
        self.h = np.zeros(dim)
        self.beta = np.zeros(dim)

    def act(self, obs):
        st = self._stats(obs.user)
        X = obs.feats
        Vinv = np.linalg.inv(st.V)
        theta = Vinv @ st.b
        M = Vinv @ st.Vt @ Vinv
        width = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, M, X), 0.0))
        return self._argmax(X @ (theta + self.beta) + self.alpha * width)

    def predict(self, user, x):
        return super().predict(user, x) + float(x @ self.beta)

    def update(self, obs, action, reward, next_obs, done):
        x = obs.feats[action]
        st = self._stats(obs.user)
        theta = np.linalg.solve(st.V, st.b)
        # shared part: residual after the user's own model
        g = self.sg
        self.G = g * self.G + np.outer(x, x) + (1 - g) * self.slam * np.eye(self.d)
        self.h = g * self.h + (reward - x @ theta) * x
        # user part: residual after the shared model (before it moved this step)
        super().update(obs, action, reward - float(x @ self.beta), next_obs, done)
        self.beta = np.linalg.solve(self.G, self.h)
