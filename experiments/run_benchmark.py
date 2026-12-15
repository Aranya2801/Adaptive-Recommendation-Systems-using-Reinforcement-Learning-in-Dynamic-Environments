"""Run agents x scenarios x seeds and write results/raw.csv + results/curves.csv.

    python -m experiments.run_benchmark                    # full benchmark (~25 min on 2 cores)
    python -m experiments.run_benchmark --quick            # 2 seeds, 5k steps, no DQN
    python -m experiments.run_benchmark --scenarios all --agents LinUCB,ST-LinUCB

Seed 100 was used for all tuning. The reported numbers use seeds 0-4.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from adarec import scenarios
from adarec.agents import AGENTS, make_agent
from adarec.env import DriftingRecEnv
from adarec.metrics import rolling, summarize
from adarec.world import synthetic_world

CURVE_EVERY = 250
CURVE_WINDOW = 500


def _world(args, seed):
    if args["world"] == "movielens":
        from adarec.movielens import calibrated_world
        return calibrated_world(args["ml_path"], n_users=200, seed=seed)
    return synthetic_world(seed=seed)


def one_run(job):
    scen, agent_name, seed, steps, args, overrides, tag = job
    cfg = scenarios.get(scen)
    env = DriftingRecEnv(_world(args, seed), cfg, seed=seed)
    agent = make_agent(agent_name, env, seed=seed, **overrides)
    from adarec.runner import run
    log = run(env, agent, steps)
    shifts = tuple(s for s in cfg.shift_steps if s < steps)
    row = dict(scenario=scen, agent=tag or agent_name, seed=seed, steps=steps)
    row.update(summarize(log, shifts, burn_in=min(2000, steps // 4)))
    row["alarms"] = json.dumps(log["alarms"])
    roll = rolling(log["p"], CURVE_WINDOW)
    idx = np.arange(0, len(roll), CURVE_EVERY)
    curve = pd.DataFrame(dict(scenario=scen, agent=row["agent"], seed=seed,
                              step=idx + CURVE_WINDOW, exp_ctr=roll[idx]))
    return row, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=",".join(scenarios.SCENARIOS))
    ap.add_argument("--agents", default="Oracle (myopic)," + ",".join(AGENTS))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--steps", type=int, default=scenarios.STEPS)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="results")
    ap.add_argument("--world", default="synthetic", choices=["synthetic", "movielens"])
    ap.add_argument("--ml-path", default="data/ml-100k")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    if a.quick:
        a.seeds, a.steps = "0,1", 5000
        a.agents = ",".join(x for x in a.agents.split(",") if "DQN" not in x)

    args = dict(world=a.world, ml_path=a.ml_path)
    jobs = []
    for scen in a.scenarios.split(","):
        for name in a.agents.split(","):
            for seed in map(int, a.seeds.split(",")):
                jobs.append((scen, name, seed, a.steps, args, {}, None))
    # slow ones first so the pool doesn't end on a single long DQN run
    jobs.sort(key=lambda j: "DQN" not in j[1])

    run_jobs(jobs, a.out, a.jobs, prefix="" if a.world == "synthetic" else "movielens_")


def run_jobs(jobs, out, n_jobs, prefix=""):
    os.makedirs(out, exist_ok=True)
    rows, curves = [], []
    with ProcessPoolExecutor(n_jobs) as ex:
        for k, (row, curve) in enumerate(ex.map(one_run, jobs), 1):
            rows.append(row)
            curves.append(curve)
            print(f"[{k}/{len(jobs)}] {row['scenario']:<10} {row['agent']:<18} seed={row['seed']} "
                  f"exp_ctr={row['exp_ctr']:.3f} ({row['seconds']:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, prefix + "raw.csv"), index=False)
    pd.concat(curves).to_csv(os.path.join(out, prefix + "curves.csv"), index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
