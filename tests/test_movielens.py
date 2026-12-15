"""The real dataset is not in the repo, so this writes a tiny fake one in the
same format and checks the calibration code end to end."""
import numpy as np

from adarec.env import DriftingRecEnv, EnvConfig
from adarec.movielens import calibrated_world, fit_mf


def _fake_ml(tmp_path, n_users=40, n_items=60, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(n_users, 3))
    Q = rng.normal(size=(n_items, 3))
    rows = []
    for u in range(n_users):
        for i in rng.choice(n_items, 30, replace=False):
            r = int(np.clip(np.round(3 + P[u] @ Q[i]), 1, 5))
            rows.append(f"{u + 1}\t{i + 1}\t{r}\t881250949")
    (tmp_path / "u.data").write_text("\n".join(rows) + "\n")
    lines = []
    for i in range(n_items):
        flags = ["0"] * 19
        flags[1 + i % 5] = "1"
        lines.append(f"{i + 1}|Movie {i}|01-Jan-1995||http://x|" + "|".join(flags))
    (tmp_path / "u.item").write_text("\n".join(lines) + "\n", encoding="latin-1")
    return tmp_path


def test_mf_fits_training_data(tmp_path):
    from adarec.movielens import load_ratings
    u, i, r = load_ratings(_fake_ml(tmp_path))
    _, _, _, rmse = fit_mf(u, i, r, dim=3, iters=10)
    assert rmse < r.std()


def test_calibrated_world_runs_in_env(tmp_path):
    w = calibrated_world(_fake_ml(tmp_path), dim=4, min_ratings=5)
    assert w.n_cat == 5
    assert np.allclose(np.linalg.norm(w.items, axis=1), 1.0)
    env = DriftingRecEnv(w, EnvConfig(n_active=30, n_candidates=10), seed=0)
    env.reset()
    for _ in range(50):
        env.step(0)
