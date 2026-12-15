import numpy as np

from adarec.env import DriftingRecEnv, EnvConfig
from adarec.world import synthetic_world


def make(cfg=None, seed=0):
    return DriftingRecEnv(synthetic_world(n_users=30, n_pool=200, seed=seed), cfg or EnvConfig(n_active=60), seed=seed)


def test_same_seed_same_trajectory():
    a, b = make(), make()
    oa, ob = a.reset(), b.reset()
    for _ in range(200):
        assert np.array_equal(oa.cand_ids, ob.cand_ids)
        oa, ra, _, _ = a.step(0)
        ob, rb, _, _ = b.step(0)
        assert ra == rb


def test_obs_shapes():
    env = make()
    obs = env.reset()
    k = env.cfg.n_candidates
    assert obs.feats.shape == (k, env.feat_dim)
    assert obs.session.shape == (env.session_dim,)
    assert np.allclose(obs.feats[:, -1], 1.0)


def test_fatigue_lowers_click_prob():
    env = make()
    env.reset()
    p0 = env.click_probs().copy()
    cat = env.world.item_cat[env.slot_pool[env.cand_slots[0]]]
    env.fatigue[cat] += 3.0
    p1 = env.click_probs()
    same = env.world.item_cat[env.slot_pool[env.cand_slots]] == cat
    assert np.all(p1[same] < p0[same])
    assert np.allclose(p1[~same], p0[~same])


def test_abrupt_shift_moves_users():
    cfg = EnvConfig(n_active=60, shift_steps=(50,), shift_frac=1.0, shift_strength=0.9)
    env = make(cfg)
    env.reset()
    before = env.theta.copy()
    for _ in range(60):
        env.step(0)
    cos = np.sum(before * env.theta, axis=1)
    assert cos.mean() < 0.9
    # everyone moved towards the same trend
    assert np.mean(env.theta @ env.trend) > 0.8


def test_stationary_users_stay_put():
    env = make()
    env.reset()
    before = env.theta.copy()
    for _ in range(300):
        env.step(0)
    assert np.allclose(before, env.theta)


def test_churn_keeps_catalog_size_and_new_ids():
    cfg = EnvConfig(n_active=60, churn_rate=1.0)
    env = make(cfg)
    env.reset()
    for _ in range(300):
        env.step(0)
    assert len(env.slot_pool) == 60
    assert env.next_gid > 60
    assert len(np.unique(env.slot_gid)) == 60


def test_sessions_end():
    env = make()
    env.reset()
    ends = sum(env.step(0)[2] for _ in range(500))
    assert ends > 10
