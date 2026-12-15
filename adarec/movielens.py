"""Build a simulator world from MovieLens-100K.

Instead of random vectors, user and item vectors come from a small matrix
factorisation fitted on the real ratings, item quality comes from the item
bias, and an item's category is its first listed genre. The drift, churn and
fatigue mechanics stay the same.

Get the data from https://grouplens.org/datasets/movielens/100k/ and unzip it
so that data/ml-100k/u.data exists, then:

    python -m experiments.run_benchmark --world movielens --ml-path data/ml-100k
"""
import os

import numpy as np

from .world import World, _unit


def load_ratings(path):
    """u.data: user \t item \t rating \t timestamp, ids start at 1."""
    raw = np.loadtxt(os.path.join(path, "u.data"), dtype=np.int64)
    return raw[:, 0] - 1, raw[:, 1] - 1, raw[:, 2].astype(float)


def load_genres(path, n_items):
    """First genre flag of each movie from u.item, or None if the file is missing."""
    f = os.path.join(path, "u.item")
    if not os.path.exists(f):
        return None
    cats = np.zeros(n_items, dtype=np.int64)
    with open(f, encoding="latin-1") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("|")
            if len(parts) < 6:
                continue
            i = int(parts[0]) - 1
            flags = [int(x) for x in parts[5:]]
            # index 0 is "unknown"; skip it when the movie has a real genre
            on = [k for k, v in enumerate(flags) if v == 1 and k > 0]
            if i < n_items:
                cats[i] = on[0] if on else 0
    return cats


def fit_mf(users, items, ratings, dim=8, reg=0.1, iters=15, seed=0):
    """Plain ALS with user and item biases on explicit ratings."""
    rng = np.random.default_rng(seed)
    nu, ni = users.max() + 1, items.max() + 1
    mu = ratings.mean()
    P = 0.1 * rng.normal(size=(nu, dim))
    Q = 0.1 * rng.normal(size=(ni, dim))
    bu = np.zeros(nu)
    bi = np.zeros(ni)
    by_user = [np.flatnonzero(users == u) for u in range(nu)]
    by_item = [np.flatnonzero(items == i) for i in range(ni)]
    I = np.eye(dim + 1)
    for _ in range(iters):
        for u, idx in enumerate(by_user):
            if len(idx) == 0:
                continue
            X = np.column_stack([Q[items[idx]], np.ones(len(idx))])
            y = ratings[idx] - mu - bi[items[idx]]
            sol = np.linalg.solve(X.T @ X + reg * len(idx) * I, X.T @ y)
            P[u], bu[u] = sol[:-1], sol[-1]
        for i, idx in enumerate(by_item):
            if len(idx) == 0:
                continue
            X = np.column_stack([P[users[idx]], np.ones(len(idx))])
            y = ratings[idx] - mu - bu[users[idx]]
            sol = np.linalg.solve(X.T @ X + reg * len(idx) * I, X.T @ y)
            Q[i], bi[i] = sol[:-1], sol[-1]
    pred = mu + bu[users] + bi[items] + np.sum(P[users] * Q[items], axis=1)
    rmse = float(np.sqrt(np.mean((pred - ratings) ** 2)))
    return P, Q, bi, rmse


def calibrated_world(path, dim=8, min_ratings=20, n_users=None, quality_std=0.5, seed=0):
    users, items, ratings = load_ratings(path)
    P, Q, bi, rmse = fit_mf(users, items, ratings, dim=dim, seed=seed)

    counts = np.bincount(items, minlength=Q.shape[0])
    keep = np.flatnonzero(counts >= min_ratings)
    cats = load_genres(path, Q.shape[0])
    if cats is None:
        cats = _kmeans(_unit(Q[keep]), k=10, seed=seed)
        cat_keep = cats
    else:
        cat_keep = cats[keep]
    # relabel categories to 0..n_cat-1
    uniq, cat_keep = np.unique(cat_keep, return_inverse=True)

    U = _unit(P)
    if n_users is not None and n_users < len(U):
        U = U[np.random.default_rng(seed).choice(len(U), n_users, replace=False)]
    q = bi[keep]
    q = quality_std * (q - q.mean()) / (q.std() + 1e-9)
    world = World(users=U, items=_unit(Q[keep]), item_cat=cat_keep, item_quality=q,
                  n_cat=len(uniq))
    world.fit_rmse = rmse
    return world


def _kmeans(X, k, iters=30, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        lab = np.argmax(X @ C.T, axis=1)
        for j in range(k):
            if np.any(lab == j):
                C[j] = X[lab == j].mean(0)
        C = _unit(C)
    return lab
