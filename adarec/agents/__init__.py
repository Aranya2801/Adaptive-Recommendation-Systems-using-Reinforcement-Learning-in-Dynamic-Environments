from .baselines import MyopicOracle, PopularityAgent, RandomAgent
from .dqn import DQNAgent
from .linear import DiscountedLinUCB, LinTS, RidgeGreedy, SharedTrendLinUCB, ph_linucb

AGENTS = [
    "Random", "Popularity", "Static ridge", "eps-greedy ridge", "LinUCB", "LinTS",
    "D-LinUCB", "PH-D-LinUCB", "ST-LinUCB", "DQN", "PH-DQN",
]


def make_agent(name, env, seed=0, **overrides):
    f = env.feat_dim
    if name == "Oracle (myopic)":
        return MyopicOracle(env, seed=seed)
    if name == "Random":
        return RandomAgent(seed=seed)
    if name == "Popularity":
        return PopularityAgent(seed=seed, **overrides)
    if name == "Static ridge":
        return RidgeGreedy(f, freeze_after=overrides.pop("freeze_after", 3000), seed=seed, **overrides)
    if name == "eps-greedy ridge":
        return RidgeGreedy(f, seed=seed, **overrides)
    if name == "LinUCB":
        return DiscountedLinUCB(f, gamma=1.0, seed=seed, **overrides)
    if name == "LinTS":
        return LinTS(f, seed=seed, **overrides)
    if name == "D-LinUCB":
        return DiscountedLinUCB(f, gamma=overrides.pop("gamma", 0.99), name="D-LinUCB",
                                seed=seed, **overrides)
    if name == "PH-D-LinUCB":
        return ph_linucb(f, seed=seed, **overrides)
    if name == "ST-LinUCB":
        return SharedTrendLinUCB(f, seed=seed, **overrides)
    if name in ("DQN", "PH-DQN", "DQN (gamma=0)"):
        kw = dict(drift_aware=name == "PH-DQN")
        if name == "DQN (gamma=0)":
            kw["gamma"] = 0.0
        kw.update(overrides)
        return DQNAgent(env.dim, f, env.session_dim, seed=seed, name=name, **kw)
    raise ValueError(f"unknown agent {name!r}")
