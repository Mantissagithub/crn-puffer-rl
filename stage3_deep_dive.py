"""
Stage 3A & 3B Deep Dive on Credit Assignment:
  - Stage 3A: Temporal Decay of Shared Randomness (State Similarity & Return-to-Go ICC vs timestep t)
              on puffer_blastar and puffer_grid.
  - Stage 3B: Reset-Only CRN vs Step-Synced CRN on puffer_grid across K in {2, 4, 8} (RLOO & PPO).

Generates:
  - results/stage3_results.json
  - plots/stage3_temporal_decay.png
  - plots/stage3_reset_vs_step.png
"""
import ctypes
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import pufferlib.ocean as ocean

from stage2_crn_experiment import (
    ActorCritic,
    CRNPufferPool,
    compute_advantages,
    evaluate_credit_assignment_probe,
    explained_variance,
    set_all_seeds,
)

libc = ctypes.CDLL(None)
libc.srand.argtypes = [ctypes.c_uint]

os.makedirs("results", exist_ok=True)
os.makedirs("plots", exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")


class StepSyncedCRNPufferPool(CRNPufferPool):
    """Extends CRNPufferPool with optional per-timestep synchronized C srand(hash(seed, t))."""
    def __init__(self, env_name: str, num_envs: int, group_size: int, max_ep_steps: int = 200, sync_step_rng: bool = False):
        super().__init__(env_name, num_envs, group_size, max_ep_steps)
        self.sync_step_rng = sync_step_rng

    def collect_episodes(self, policy: ActorCritic, device: torch.device, seed_start: int):
        if not self.sync_step_rng:
            return super().collect_episodes(policy, device, seed_start)

        N = self.num_envs
        K = self.group_size
        obs_list = []
        for i in range(N):
            g = i // K
            env_seed = seed_start + g
            o, _ = self.envs[i].reset(seed=env_seed)
            obs_list.append(o.reshape(-1).astype(np.float32).copy())
        obs = np.stack(obs_list, axis=0)

        ep_obs = [[] for _ in range(N)]
        ep_act = [[] for _ in range(N)]
        ep_logp = [[] for _ in range(N)]
        ep_val = [[] for _ in range(N)]
        ep_rew = [[] for _ in range(N)]
        ep_done = [[] for _ in range(N)]
        active = np.ones(N, dtype=bool)
        total_steps = 0

        with torch.no_grad():
            for t in range(self.max_ep_steps):
                if not active.any():
                    break
                active_idx = np.nonzero(active)[0]
                obs_t = torch.from_numpy(obs[active_idx]).to(device)
                act_t, logp_t, _, val_t = policy.act(obs_t)
                acts_np = act_t.cpu().numpy()
                logp_np = logp_t.cpu().numpy()
                val_np = val_t.cpu().numpy()

                for j, idx in enumerate(active_idx):
                    ep_obs[idx].append(obs[idx].copy())
                    ep_act[idx].append(int(acts_np[j]))
                    ep_logp[idx].append(float(logp_np[j]))
                    ep_val[idx].append(float(val_np[j]))

                    g = idx // K
                    env_seed = seed_start + g
                    step_seed = ((env_seed * 2654435761) ^ (t * 2246822519)) & 0x7FFFFFFF
                    libc.srand(step_seed)

                    a_arr = np.array([acts_np[j]], dtype=self.act_dtype)
                    no, r, term, trunc, _ = self.envs[idx].step(a_arr)
                    total_steps += 1
                    done = bool(term[0]) or bool(trunc[0])
                    ep_rew[idx].append(float(r[0]))
                    ep_done[idx].append(done)

                    if done:
                        active[idx] = False
                    else:
                        obs[idx] = no.reshape(-1).astype(np.float32).copy()

            last_vals = np.zeros(N, dtype=np.float32)
            if active.any():
                active_idx = np.nonzero(active)[0]
                obs_t = torch.from_numpy(obs[active_idx]).to(device)
                lv = policy.get_value(obs_t).cpu().numpy()
                for j, idx in enumerate(active_idx):
                    last_vals[idx] = float(lv[j])

        episodes = []
        for i in range(N):
            episodes.append({
                "group": i // K,
                "seed": seed_start + (i // K),
                "obs": np.asarray(ep_obs[i], dtype=np.float32),
                "act": np.asarray(ep_act[i], dtype=np.int64),
                "logp": np.asarray(ep_logp[i], dtype=np.float32),
                "val": np.asarray(ep_val[i], dtype=np.float32),
                "rew": np.asarray(ep_rew[i], dtype=np.float32),
                "done": np.asarray(ep_done[i], dtype=np.bool_),
                "last_val": float(last_vals[i]),
                "return": float(np.sum(ep_rew[i])),
                "length": len(ep_rew[i]),
            })
        return episodes, total_steps


def compute_icc_1d(vals_2d: np.ndarray) -> float:
    M, K = vals_2d.shape
    group_means = vals_2d.mean(axis=1)
    ms_within = float(np.mean(np.var(vals_2d, axis=1, ddof=1)))
    ms_between = float(K * np.var(group_means, ddof=1))
    var_seed = max(0.0, (ms_between - ms_within) / K)
    tot = var_seed + ms_within
    return (var_seed / tot) if tot > 1e-12 else 0.0


def run_stage3a_temporal_decay(device: torch.device):
    """
    Train a quick 40k-step PPO policy on blastar and grid, then measure:
      - Normalized State Similarity (1 - within_dist / between_dist) vs timestep t
      - Return-to-Go ICC(t) vs timestep t
    """
    print("\n=== STAGE 3A: Temporal Decay of Shared Randomness ===", flush=True)
    results_3a = {}

    for env_name, max_t in [("blastar", 160), ("grid", 120)]:
        set_all_seeds(42)
        pool = CRNPufferPool(env_name, num_envs=32, group_size=2, max_ep_steps=max_t)
        policy = ActorCritic(pool.obs_dim, pool.act_dim, hidden=128).to(device)
        opt = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)

        # Quick 30k-step warmup so policy is non-trivial
        steps = 0
        seed_c = 1
        while steps < 30000:
            eps, bs = pool.collect_episodes(policy, device, seed_start=seed_c)
            seed_c += pool.num_groups
            steps += bs
            obs_np, act_np, logp_np, adv_np, ret_np, _ = compute_advantages(eps, "ppo", 2)
            adv_norm = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)
            obs_t = torch.from_numpy(obs_np).to(device)
            act_t = torch.from_numpy(act_np).to(device)
            old_lp = torch.from_numpy(logp_np).to(device)
            adv_t = torch.from_numpy(adv_norm).to(device)
            ret_t = torch.from_numpy(ret_np).to(device)
            inds = np.arange(len(obs_np))
            for _ in range(3):
                np.random.shuffle(inds)
                for st in range(0, len(inds), 256):
                    mb = inds[st : st + 256]
                    dist = policy.get_dist(obs_t[mb])
                    ratio = (dist.log_prob(act_t[mb]) - old_lp[mb]).exp()
                    pg = torch.max(-adv_t[mb] * ratio, -adv_t[mb] * torch.clamp(ratio, 0.8, 1.2)).mean()
                    vf = 0.5 * F.mse_loss(policy.get_value(obs_t[mb]), ret_t[mb])
                    loss = pg - 0.01 * dist.entropy().mean() + 0.5 * vf
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    opt.step()
        pool.close()

        # Collect M=32 seeds x K=8 rollouts per seed
        M, K = 32, 8
        probe_pool = CRNPufferPool(env_name, num_envs=K, group_size=K, max_ep_steps=max_t)
        all_obs = np.zeros((M, K, max_t, probe_pool.obs_dim), dtype=np.float32)
        all_rtg = np.zeros((M, K, max_t), dtype=np.float32)
        alive = np.zeros((M, K, max_t), dtype=bool)

        for m in range(M):
            eps, _ = probe_pool.collect_episodes(policy, device, seed_start=700000 + m * 19)
            for k, ep in enumerate(eps):
                T = min(ep["length"], max_t)
                all_obs[m, k, :T] = ep["obs"][:T]
                alive[m, k, :T] = True
                # Remaining return-to-go G_t
                running = 0.0
                for t in reversed(range(T)):
                    running = ep["rew"][t] + 0.99 * running
                    all_rtg[m, k, t] = running
        probe_pool.close()

        # Compute metrics at selected timesteps
        timesteps = list(range(0, max_t, 5))
        rows = []
        for t in timesteps:
            # Only use seeds where all K rollouts are still alive (or pad with last state)
            alive_frac = float(alive[:, :, t].mean())
            if alive_frac < 0.25:
                break
            obs_t = all_obs[:, :, t, :]  # (M, K, D)
            # Within-group pairwise L2 distance
            within_dists = []
            for m in range(M):
                x = obs_t[m]  # (K, D)
                diff = x[:, None, :] - x[None, :, :]
                dmat = np.linalg.norm(diff, axis=-1)
                within_dists.append(dmat[np.triu_indices(K, k=1)].mean())
            within_d = float(np.mean(within_dists))

            # Between-group pairwise L2 distance (first rollout of each seed)
            x0 = obs_t[:, 0, :]  # (M, D)
            diff_b = x0[:, None, :] - x0[None, :, :]
            dmat_b = np.linalg.norm(diff_b, axis=-1)
            between_d = float(dmat_b[np.triu_indices(M, k=1)].mean()) + 1e-12

            sim_ratio = max(0.0, 1.0 - within_d / between_d)
            rtg_icc = compute_icc_1d(all_rtg[:, :, t])
            rows.append({
                "t": t,
                "state_similarity": sim_ratio,
                "rtg_icc": rtg_icc,
                "alive_frac": alive_frac,
            })

        results_3a[env_name] = rows
        print(f"  {env_name:10s} | t=0: sim={rows[0]['state_similarity']:.3f}, ICC={rows[0]['rtg_icc']:.3f} | "
              f"t={rows[len(rows)//2]['t']}: sim={rows[len(rows)//2]['state_similarity']:.3f}, ICC={rows[len(rows)//2]['rtg_icc']:.3f} | "
              f"t={rows[-1]['t']}: sim={rows[-1]['state_similarity']:.3f}, ICC={rows[-1]['rtg_icc']:.3f}", flush=True)

    return results_3a


def run_stage3b_reset_vs_step(device: torch.device):
    """Compare Reset-Only CRN vs Step-Synced CRN on puffer_grid across K in {2, 4, 8}."""
    print("\n=== STAGE 3B: Reset-Only vs Step-Synced CRN on puffer_grid ===", flush=True)
    print(f"{'Mode':11s} | {'Algo':4s} | {'K':>2s} | {'Seed':>4s} | {'EvalRet':>7s} | {'SNR':>6s} | {'SignFlip':>8s} | {'EvalEV':>6s} | {'Time':>5s}", flush=True)
    print("-" * 74, flush=True)

    rows = []
    for sync_step in [False, True]:
        mode = "step_synced" if sync_step else "reset_only"
        for algo in ["rloo", "ppo"]:
            for K in [2, 4, 8]:
                for seed in [0, 1]:
                    t0 = time.time()
                    set_all_seeds(seed)
                    train_pool = StepSyncedCRNPufferPool("grid", num_envs=32, group_size=K, max_ep_steps=200, sync_step_rng=sync_step)
                    eval_pool = CRNPufferPool("grid", num_envs=32, group_size=1, max_ep_steps=200)
                    policy = ActorCritic(train_pool.obs_dim, train_pool.act_dim, hidden=128).to(device)
                    opt = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)

                    steps_done = 0
                    seed_cursor = seed * 100000 + 1
                    total_budget = 80000
                    while steps_done < total_budget:
                        eps, bs = train_pool.collect_episodes(policy, device, seed_start=seed_cursor)
                        seed_cursor += train_pool.num_groups
                        steps_done += bs
                        obs_np, act_np, logp_np, adv_np, ret_np, _ = compute_advantages(eps, algo, K)
                        adv_norm = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)
                        obs_t = torch.from_numpy(obs_np).to(device)
                        act_t = torch.from_numpy(act_np).to(device)
                        old_lp = torch.from_numpy(logp_np).to(device)
                        adv_t = torch.from_numpy(adv_norm).to(device)
                        ret_t = torch.from_numpy(ret_np).to(device)
                        inds = np.arange(len(obs_np))
                        for _ in range(4):
                            np.random.shuffle(inds)
                            for st in range(0, len(inds), 256):
                                mb = inds[st : st + 256]
                                dist = policy.get_dist(obs_t[mb])
                                ratio = (dist.log_prob(act_t[mb]) - old_lp[mb]).exp()
                                pg = torch.max(-adv_t[mb] * ratio, -adv_t[mb] * torch.clamp(ratio, 0.8, 1.2)).mean()
                                if algo == "ppo":
                                    vf = 0.5 * F.mse_loss(policy.get_value(obs_t[mb]), ret_t[mb])
                                    loss = pg - 0.01 * dist.entropy().mean() + 0.5 * vf
                                else:
                                    loss = pg - 0.01 * dist.entropy().mean()
                                opt.zero_grad()
                                loss.backward()
                                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                                opt.step()

                    probe = evaluate_credit_assignment_probe(policy, eval_pool, train_pool, algo, K, device)
                    elapsed = time.time() - t0
                    train_pool.close()
                    eval_pool.close()

                    row = {
                        "mode": mode,
                        "algo": algo,
                        "K": K,
                        "seed": seed,
                        "eval_return": probe["eval_return"],
                        "grad_snr": probe["grad_snr"],
                        "grad_cos_sim": probe["grad_cos_sim"],
                        "sign_flip_rate": probe["sign_flip_rate"],
                        "eval_critic_ev": probe["eval_critic_ev"],
                        "elapsed_sec": round(elapsed, 1),
                    }
                    rows.append(row)
                    print(
                        f"{mode:11s} | {algo:4s} | {K:2d} | {seed:4d} | "
                        f"{row['eval_return']:7.3f} | {row['grad_snr']:6.3f} | "
                        f"{row['sign_flip_rate']:8.3f} | {row['eval_critic_ev']:6.3f} | {elapsed:4.1f}s",
                        flush=True,
                    )
    return rows


def make_plots(results_3a, rows_3b):
    # Plot 3A: Temporal Decay
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, env_name in enumerate(["blastar", "grid"]):
        ax = axes[i]
        df = pd.DataFrame(results_3a[env_name])
        ax.plot(df["t"], df["state_similarity"], label="State Similarity (1 - within/between dist)", marker="o", linewidth=2.2)
        ax.plot(df["t"], df["rtg_icc"], label="Remaining Return-to-Go ICC(t)", marker="s", linewidth=2.2)
        ax.set_title(f"puffer_{env_name}: Temporal Decay of Shared Randomness", fontweight="bold")
        ax.set_xlabel("Timestep t inside Episode")
        ax.set_ylabel("Coupling / Luck Fraction")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper right")
    plt.suptitle("Stage 3A: Episode-Start CRN Loses Counterfactual Coupling as Trajectories Drift", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("plots/stage3_temporal_decay.png", dpi=160, bbox_inches="tight")
    plt.close()

    # Plot 3B: Reset-Only vs Step-Synced on grid
    df3b = pd.DataFrame(rows_3b)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for i, (metric, title) in enumerate([
        ("eval_return", "Unseen-Seed Eval Return (↑)"),
        ("grad_snr", "Policy Gradient SNR (↑)"),
        ("eval_critic_ev", "PPO Critic Eval EV (↑)"),
    ]):
        ax = axes[i]
        sub = df3b[df3b["algo"] == "ppo"] if metric == "eval_critic_ev" else df3b
        sns.barplot(data=sub, x="K", y=metric, hue="mode", errorbar="sd", ax=ax)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Shared-Seed Group Size K")
        if i != 2 and ax.get_legend():
            ax.get_legend().remove()
    plt.suptitle("Stage 3B: Reset-Only CRN vs. Step-Synced CRN on puffer_grid", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("plots/stage3_reset_vs_step.png", dpi=160, bbox_inches="tight")
    plt.close()
    print("\nSaved plots/stage3_temporal_decay.png and plots/stage3_reset_vs_step.png", flush=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_3a = run_stage3a_temporal_decay(device)
    rows_3b = run_stage3b_reset_vs_step(device)
    with open("results/stage3_results.json", "w") as f:
        json.dump({"stage3a_temporal_decay": res_3a, "stage3b_reset_vs_step": rows_3b}, f, indent=2)
    make_plots(res_3a, rows_3b)
    print("Stage 3A & 3B complete!", flush=True)


if __name__ == "__main__":
    main()
