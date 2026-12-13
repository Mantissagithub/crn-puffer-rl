"""
Stage 1: Luck-vs-Skill (ICC) Diagnostic across PufferLib Ocean environments.

Decomposes total episodic return variance into:
  - Between-seed variance (environmental luck, removable by CRN)
  - Within-seed variance (policy/action stochasticity + unsynced step RNG)

Tests BOTH:
  1. Reset-only CRN (same seed passed to env.reset(seed=s))
  2. Full CRN (reset seed + synchronized C srand(hash(s, t)) per timestep)
"""
import ctypes
import json
import os
import signal
import time
import numpy as np
import pufferlib.ocean as ocean

libc = ctypes.CDLL(None)
libc.srand.argtypes = [ctypes.c_uint]


class EnvTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise EnvTimeout("env timed out (>10s)")


signal.signal(signal.SIGALRM, _alarm_handler)


def run_episode(env, seed: int, max_steps: int, action_rng: np.random.Generator, sync_step_rng: bool):
    env.reset(seed=seed)
    total_reward = 0.0
    steps = 0
    act_space = env.single_action_space

    for t in range(max_steps):
        if hasattr(act_space, "n"):
            action = np.array([int(action_rng.integers(0, act_space.n))], dtype=env.action_space.dtype)
        else:
            # MultiDiscrete
            action = np.array([[int(action_rng.integers(0, n)) for n in act_space.nvec]], dtype=env.action_space.dtype)

        if sync_step_rng:
            step_seed = ((seed * 2654435761) ^ (t * 2246822519)) & 0x7FFFFFFF
            libc.srand(step_seed)

        _, rew, term, trunc, _ = env.step(action)
        total_reward += float(rew[0])
        steps += 1
        if bool(term[0]) or bool(trunc[0]):
            break

    return total_reward, steps


def compute_icc(returns_2d: np.ndarray):
    """
    returns_2d: shape (M_seeds, K_rollouts)
    Uses unbiased one-way random-effects ANOVA variance components:
      MS_within = mean_m( var(R_m, ddof=1) )
      MS_between = K * var( mean_k(R_m), ddof=1 )
      var_seed = max(0, (MS_between - MS_within) / K)
      ICC = var_seed / (var_seed + MS_within)
    """
    M, K = returns_2d.shape
    group_means = returns_2d.mean(axis=1)
    ms_within = float(np.mean(np.var(returns_2d, axis=1, ddof=1)))
    ms_between = float(K * np.var(group_means, ddof=1))
    var_seed = max(0.0, (ms_between - ms_within) / K)
    total_var = var_seed + ms_within
    icc = (var_seed / total_var) if total_var > 1e-12 else 0.0
    return {
        "mean_return": float(returns_2d.mean()),
        "std_return": float(returns_2d.std()),
        "var_seed": var_seed,
        "var_within": ms_within,
        "icc": icc,
    }


def main():
    os.makedirs("results", exist_ok=True)
    candidates = [
        "squared",
        "grid",
        "tetris",
        "freeway",
        "trash_pickup",
        "cartpole",
        "breakout",
        "pong",
        "pacman",
        "enduro",
        "blastar",
        "tower_climb",
    ]
    M_seeds = 48
    K_rollouts = 8
    max_steps = 300

    results = {}
    print(f"Running Stage 1 ICC Diagnostic: {len(candidates)} PufferLib Ocean envs | M={M_seeds} seeds x K={K_rollouts} rollouts (max_steps={max_steps})\n")
    header = f"{'Env':14s} | {'MeanRet':8s} | {'StdRet':7s} | {'AvgLen':6s} | {'ICC(Reset)':10s} | {'ICC(Full)':10s} | {'Delta':7s} | {'Time':5s}"
    print(header)
    print("-" * len(header))

    for name in candidates:
        t0 = time.time()
        try:
            signal.alarm(10)
            make_fn = ocean.env_creator("puffer_" + name)
            env = make_fn(num_envs=1)

            mode_stats = {}
            avg_len = 0.0
            for mode, sync_step in [("reset_only", False), ("full_crn", True)]:
                returns = np.zeros((M_seeds, K_rollouts), dtype=np.float64)
                lengths = np.zeros((M_seeds, K_rollouts), dtype=np.float64)
                for m in range(M_seeds):
                    env_seed = 10000 + m * 17
                    for k in range(K_rollouts):
                        # Independent policy randomness across every rollout
                        act_rng = np.random.default_rng(100000 + m * 100 + k)
                        r, l = run_episode(env, env_seed, max_steps, act_rng, sync_step_rng=sync_step)
                        returns[m, k] = r
                        lengths[m, k] = l
                stats = compute_icc(returns)
                stats["avg_len"] = float(lengths.mean())
                mode_stats[mode] = stats
                avg_len = stats["avg_len"]

            env.close()
            signal.alarm(0)
            elapsed = time.time() - t0
            r_icc = mode_stats["reset_only"]["icc"]
            f_icc = mode_stats["full_crn"]["icc"]
            results[name] = mode_stats
            print(
                f"{name:14s} | {mode_stats['reset_only']['mean_return']:8.3f} | "
                f"{mode_stats['reset_only']['std_return']:7.3f} | {avg_len:6.1f} | "
                f"{r_icc:10.3f} | {f_icc:10.3f} | {f_icc - r_icc:+7.3f} | {elapsed:4.1f}s",
                flush=True,
            )
        except Exception as e:
            signal.alarm(0)
            print(f"{name:14s} | ERROR: {e}", flush=True)
            results[name] = {"error": str(e)}

    out_path = os.path.join("results", "stage1_icc.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
