"""Ablations, written to results/ablations.csv.

1. ST-LinUCB: how fast should the shared term forget? (1.0 = never)
2. PH-D-LinUCB: detector threshold and how much evidence survives an alarm
3. DQN: does planning over the session help? gamma=0 turns it into a
   contextual bandit with the same network and features.
"""
import os

import pandas as pd

from experiments.run_benchmark import one_run

SEEDS = [0, 1, 2, 3, 4]
STEPS = 20000
ARGS = dict(world="synthetic", ml_path=None)


def main(out="results", n_jobs=2):
    jobs = []
    for scen in ["abrupt", "all"]:
        for sg in [0.99, 0.995, 0.998, 0.999, 1.0]:
            for s in SEEDS:
                jobs.append((scen, "ST-LinUCB", s, STEPS, ARGS, dict(shared_gamma=sg),
                             f"ST shared_gamma={sg}"))
        for thr in [10.0, 15.0, 25.0]:
            for keep in [0.25, 0.6]:
                for s in SEEDS:
                    jobs.append((scen, "PH-D-LinUCB", s, STEPS, ARGS, dict(threshold=thr, keep=keep),
                                 f"PH thr={thr:g} keep={keep}"))
    for scen in ["stationary", "all"]:
        for s in SEEDS:
            jobs.append((scen, "DQN (gamma=0)", s, STEPS, ARGS, {}, "DQN gamma=0"))
    jobs.sort(key=lambda j: "DQN" not in j[1])

    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(n_jobs) as ex:
        for k, (row, _) in enumerate(ex.map(one_run, jobs), 1):
            rows.append(row)
            print(f"[{k}/{len(jobs)}] {row['scenario']:<10} {row['agent']:<26} "
                  f"seed={row['seed']} exp_ctr={row['exp_ctr']:.3f}", flush=True)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "ablations.csv"), index=False)


if __name__ == "__main__":
    main()
