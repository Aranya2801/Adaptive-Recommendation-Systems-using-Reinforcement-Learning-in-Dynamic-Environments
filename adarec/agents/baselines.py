import numpy as np

from .base import Agent


class RandomAgent(Agent):
    name = "Random"

    def act(self, obs):
        return int(self.rng.integers(len(obs.cand_ids)))


class PopularityAgent(Agent):
    """Item CTR with exponential forgetting. Ignores who the user is."""

    name = "Popularity"

    def __init__(self, half_life=3000, eps=0.05, seed=0):
        super().__init__(seed)
        self.decay = 0.5 ** (1.0 / half_life)
        self.eps = eps
        self.clicks = {}
        self.shows = {}
        self.t = 0

    def act(self, obs):
        if self.rng.random() < self.eps:
            return int(self.rng.integers(len(obs.cand_ids)))
        # counts are stored un-decayed together with the step they were last
        # touched, so we only pay for decay on the items we look at
        scores = np.empty(len(obs.cand_ids))
        for k, gid in enumerate(obs.cand_ids):
            c, s = self._get(int(gid))
            scores[k] = (c + 1.0) / (s + 4.0)
        return self._argmax(scores)

    def _get(self, gid):
        if gid not in self.shows:
            return 0.0, 0.0
        c, t0 = self.clicks[gid]
        s, _ = self.shows[gid]
        f = self.decay ** (self.t - t0)
        return c * f, s * f

    def update(self, obs, action, reward, next_obs, done):
        gid = int(obs.cand_ids[action])
        c, s = self._get(gid)
        self.clicks[gid] = (c + reward, self.t)
        self.shows[gid] = (s + 1.0, self.t)
        self.t += 1


class MyopicOracle(Agent):
    """Reads the true click probabilities from the simulator and takes the max.

    Not a real method, it is the reference line. "Myopic" because it ignores
    what its choice does to fatigue later in the session.
    """

    name = "Oracle (myopic)"

    def __init__(self, env, seed=0):
        super().__init__(seed)
        self.env = env

    def act(self, obs):
        return self._argmax(self.env.click_probs())
