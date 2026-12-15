import numpy as np
import pytest

from adarec.agents import AGENTS, make_agent
from adarec.agents.drift import PageHinkley
from adarec.agents.linear import DiscountedLinUCB, SharedTrendLinUCB
from adarec.env import DriftingRecEnv, EnvConfig
from adarec.runner import run
from adarec.world import synthetic_world


@pytest.fixture
def env():
    return DriftingRecEnv(synthetic_world(n_users=20, n_pool=150, seed=1), EnvConfig(n_active=60), seed=1)


@pytest.mark.parametrize("name", ["Oracle (myopic)"] + AGENTS)
def test_every_agent_runs(env, name):
    kw = dict(warmup=50, batch_size=16) if "DQN" in name else {}
    agent = make_agent(name, env, seed=0, **kw)
    log = run(env, agent, 300)
    assert len(log["reward"]) == 300
    assert np.all((log["p"] >= 0) & (log["p"] <= 1))


def test_oracle_is_best_myopically(env):
    log = run(env, make_agent("Oracle (myopic)", env), 500)
    assert np.allclose(log["p"], log["p_best"])


def test_dlinucb_gamma_one_is_linucb():
    rng = np.random.default_rng(0)
    a = DiscountedLinUCB(5, gamma=1.0)
    st = a._stats(0)
    xs = rng.normal(size=(50, 5))
    ys = rng.random(50)

    class O:
        user = 0
    for x, y in zip(xs, ys):
        o = O()
        o.feats = x[None, :]
        a.update(o, 0, y, None, False)
    ridge = np.linalg.solve(xs.T @ xs + np.eye(5), xs.T @ ys)
    assert np.allclose(np.linalg.solve(st.V, st.b), ridge)
    assert np.allclose(st.V, st.Vt)


def test_shared_term_picks_up_a_common_signal():
    # every user has the same true weights; the shared term should carry
    # most of it after a while, even though each user is seen rarely
    rng = np.random.default_rng(0)
    w = np.array([1.0, -0.5, 0.0, 0.3])
    a = SharedTrendLinUCB(4, shared_gamma=0.999)

    class O:
        pass
    for t in range(3000):
        o = O()
        o.user = int(rng.integers(500))
        o.feats = rng.normal(size=(1, 4))
        a.update(o, 0, float(o.feats[0] @ w), None, False)
    assert np.linalg.norm(a.beta - w) < 0.3


def test_page_hinkley_fires_on_shift_not_before():
    rng = np.random.default_rng(0)
    ph = PageHinkley(delta=0.03, threshold=15.0, min_samples=300)
    calm = rng.normal(0, 0.4, 3000)
    hits = [t for t, x in enumerate(calm) if ph.update(x)]
    assert hits == []
    shifted = rng.normal(0.3, 0.4, 1000)
    hits = [t for t, x in enumerate(shifted) if ph.update(x)]
    assert hits and hits[0] < 300


def test_popularity_prefers_clicked_item():
    from adarec.agents.baselines import PopularityAgent
    a = PopularityAgent(eps=0.0)

    class O:
        cand_ids = np.array([10, 11, 12])
    for _ in range(20):
        a.update(O, 1, 1.0, None, False)
        a.update(O, 0, 0.0, None, False)
    assert a.act(O) == 1
