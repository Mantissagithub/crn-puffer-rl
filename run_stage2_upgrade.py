"""
Upgrades Stage 2 to 5 PufferLib Ocean environments with multi-seed statistical power:
  - Reuses existing 60 runs (blastar, grid, breakout; seeds 0, 1) from results/stage2_results.json
  - Adds seeds 2, 3 for blastar, grid, breakout (4 seeds total on core 3 envs)
  - Adds seeds 0, 1, 2 for enduro (ICC=0.262) and freeway (ICC=0.033)
Saves incrementally to results/stage2_full.json.
"""
import json
import os
import time
from stage2_crn_experiment import run_single_experiment

OUT_PATH = "results/stage2_full.json"

def main():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            all_runs = json.load(f)
    else:
        with open("results/stage2_results.json") as f:
            all_runs = json.load(f)

    done_keys = {(r["env"], r["algo"], r["K"], r["seed"]) for r in all_runs}

    plan = []
    for env in ["blastar", "grid", "breakout"]:
        for algo in ["rloo", "ppo"]:
            for K in [1, 2, 4, 8, 16]:
                for seed in [0, 1, 2, 3]:
                    if (env, algo, K, seed) not in done_keys:
                        plan.append((env, algo, K, seed))

    for env in ["enduro", "freeway"]:
        for algo in ["rloo", "ppo"]:
            for K in [1, 2, 4, 8, 16]:
                for seed in [0, 1, 2]:
                    if (env, algo, K, seed) not in done_keys:
                        plan.append((env, algo, K, seed))

    print(f"Loaded {len(all_runs)} existing runs. Remaining to run: {len(plan)}", flush=True)
    print(f"{'#':>4s} | {'Env':10s} | {'Algo':4s} | {'K':>2s} | {'Seed':>4s} | {'EvalRet':>8s} | {'CosSim':>7s} | {'SNR':>7s} | {'SignFlip':>8s} | {'Time':>5s}", flush=True)
    print("-" * 82, flush=True)

    t_all = time.time()
    for idx, (env, algo, K, seed) in enumerate(plan, 1):
        res = run_single_experiment(
            env_name=env,
            algo=algo,
            group_size=K,
            seed=seed,
            total_steps_budget=100000,
        )
        all_runs.append(res)
        f = res["final"]
        print(
            f"{idx:4d} | {env:10s} | {algo:4s} | {K:2d} | {seed:4d} | "
            f"{f['eval_return']:8.2f} | {f['grad_cos_sim']:7.3f} | {f['grad_snr']:7.3f} | "
            f"{f['sign_flip_rate']:8.3f} | {res['elapsed_sec']:4.1f}s",
            flush=True,
        )
        with open(OUT_PATH, "w") as fh:
            json.dump(all_runs, fh, indent=2)

    print(f"\nAll done! Total runs in {OUT_PATH}: {len(all_runs)} (elapsed {(time.time()-t_all)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
