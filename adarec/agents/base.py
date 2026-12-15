import numpy as np


class Agent:
    """act() picks an index into obs.cand_ids, update() sees the outcome."""

    name = "agent"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs) -> int:
        raise NotImplementedError

    def update(self, obs, action, reward, next_obs, done):
        pass

    def _argmax(self, scores):
        # random tie-break, matters a lot at the start when everything is 0
        best = np.flatnonzero(scores >= scores.max() - 1e-12)
        return int(self.rng.choice(best))
