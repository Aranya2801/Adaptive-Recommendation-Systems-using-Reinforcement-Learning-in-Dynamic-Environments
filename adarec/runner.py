import time

import numpy as np


def run(env, agent, steps):
    """Run one agent for `steps` recommendations. Returns a dict of arrays."""
    obs = env.reset()
    log = {k: np.zeros(steps) for k in ("reward", "p", "p_best")}
    log["item"] = np.zeros(steps, dtype=np.int64)
    log["done"] = np.zeros(steps, dtype=bool)
    t0 = time.perf_counter()
    for t in range(steps):
        a = agent.act(obs)
        next_obs, r, done, info = env.step(a)
        agent.update(obs, a, r, next_obs, done)
        log["reward"][t] = r
        log["p"][t] = info.p_chosen
        log["p_best"][t] = info.p_best
        log["item"][t] = info.item_id
        log["done"][t] = done
        obs = next_obs
    log["seconds"] = time.perf_counter() - t0
    log["n_items_seen"] = env.next_gid
    log["alarms"] = list(getattr(agent, "alarms", []))
    return log
