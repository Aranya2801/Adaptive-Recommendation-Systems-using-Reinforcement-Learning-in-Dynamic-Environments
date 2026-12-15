"""Ground-truth "worlds" for the simulator.

A world is just the hidden part of the simulation: true user taste vectors,
true item vectors, item categories and an item quality offset. The simulator
draws its live catalog from the item pool, so a larger pool means more room
for catalog churn.

Two sources:
  * synthetic_world: clustered Gaussian items, random users
  * movielens.calibrated_world: factors fitted on MovieLens-100K ratings
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class World:
    users: np.ndarray        # (n_users, dim), rows have unit norm
    items: np.ndarray        # (n_pool, dim), rows have unit norm
    item_cat: np.ndarray     # (n_pool,) int
    item_quality: np.ndarray  # (n_pool,) logit offset
    n_cat: int

    @property
    def dim(self):
        return self.users.shape[1]

    @property
    def n_users(self):
        return self.users.shape[0]

    @property
    def n_pool(self):
        return self.items.shape[0]


def _unit(x, axis=-1):
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-12)


def synthetic_world(n_users=200, n_pool=1200, dim=8, n_cat=10, cat_spread=0.45,
                    quality_std=0.5, seed=0):
    rng = np.random.default_rng(seed)
    centroids = _unit(rng.normal(size=(n_cat, dim)))
    item_cat = rng.integers(0, n_cat, size=n_pool)
    items = _unit(centroids[item_cat] + cat_spread * rng.normal(size=(n_pool, dim)))

    # Users lean towards one or two categories instead of being uniform noise,
    # otherwise every user looks the same to a population-level model.
    fav = rng.integers(0, n_cat, size=(n_users, 2))
    w = rng.uniform(0.3, 1.0, size=(n_users, 1))
    users = _unit(w * centroids[fav[:, 0]] + (1 - w) * centroids[fav[:, 1]]
                  + 0.35 * rng.normal(size=(n_users, dim)))

    quality = quality_std * rng.normal(size=n_pool)
    return World(users=users, items=items, item_cat=item_cat, item_quality=quality, n_cat=n_cat)
