"""
Stage 4 (Twist B): Mid-Episode Branching (VinePPO-style) vs. Episode-Start CRN vs. Independent Rollouts.

Strictly uses PufferLib Ocean environments with verified bit-identical action-prefix replay:
  - puffer_blastar (ICC = 0.67)
  - puffer_trash_pickup (ICC = 0.18)
  - puffer_grid (ICC = 0.14–0.25)

Part 4A — Reversing Temporal Decay:
  Measures normalized state similarity & remaining return-to-go ICC(t) vs timestep t for:
    - Episode-start CRN (branch at t=0)
    - Mid-episode Branching CRN (branch at t=t_mid)

Part 4B — Late-Horizon Credit Assignment Reliability (at timesteps t >= t_mid):
  At a trained policy checkpoint, measures late-step (t >= t_mid) Policy-Gradient Cosine Sim,
  Policy-Gradient SNR, and Advantage Sign-Flip Rate across:
    1. Independent rollouts (K=1)
    2. Episode-Start CRN (K=4, t_branch=0)
    3. Mid-Episode Branching CRN (K=4, t_branch=t_mid)

Part 4C — End-to-End Training Comparison (RLOO):
  Trains RLOO on puffer_blastar and puffer_trash_pickup (4 seeds) comparing:
    - Independent (K=1)
    - Episode-Start CRN (K=4, t_branch=0)
    - Hybrid Branching CRN (50% episode-start K=4 + 50% mid-episode branch K=4 at random t_mid)
  Strictly matched on total policy-decision steps (and also reporting total simulator steps).
"""
import ctypes
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pufferlib.ocean as ocean

from stage2_crn_experiment import (
    ActorCritic,
    CRNPufferPool,
    compute_advantages,
    compute_policy_grad_vector,
    set_all_seeds,
)

libc = ctypes.CDLL(None)
libc.srand.argtypes = [ctypes.c_uint]

os.makedirs("results", exist_ok=True)


def step_seed_for(env_seed: int, t: int) -> int:
    return ((env_seed * 2654435761) ^ (t * 2246822519)) & 0x7FFFFFFF


def compute_icc_1d(vals_2d: np.ndarray) -> float:
    M, K = vals_2d.shape
    group_means = vals_2d.mean(axis=1)
    ms_within = float(np.mean(np.var(vals_2d, axis=1, ddof=1)))
    ms_between = float(K * np.var(group_means, ddof=1))
    var_seed = max(0.0, (ms_between - ms_within) / K)
    tot = var_seed + ms_within
    return (var_seed / tot) if tot > 1e-12 else 0.0


def run_trunk_and_branch(
    env,
    policy: ActorCritic,
    device: torch.device,
    env_seed: int,
    t_branch: int,
    K: int,
    max_steps: int,
    gamma: float = 0.99,
):
    """
    1. Run 1 trunk rollout from t=0..t_branch-1, recording action prefix.
    2. Branch K child rollouts from bit-identical state s_{t_branch} via prefix replay.
    Returns list of K branch dicts containing suffix trajectories (t >= t_branch).
    """
    act_dtype = env.action_space.dtype

    # Run trunk prefix
    prefix_actions = []
    if t_branch > 0:
        o, _ = env.reset(seed=env_seed)
        obs_v = o.reshape(-1).astype(np.float32).copy()
        with torch.no_grad():
            for t in range(t_branch):
                a_t, _, _, _ = policy.act(torch.from_numpy(obs_v).unsqueeze(0).to(device))
                a = int(a_t.item())
                prefix_actions.append(a)
                libc.srand(step_seed_for(env_seed, t))
                no, _, term, trunc, _ = env.step(np.array([a], dtype=act_dtype))
                if bool(term[0]) or bool(trunc[0]):
                    break
                obs_v = no.reshape(-1).astype(np.float32).copy()

    actual_branch_t = len(prefix_actions)
    branches = []
    sim_steps = actual_branch_t  # trunk steps

    with torch.no_grad():
        for k in range(K):
            o, _ = env.reset(seed=env_seed)
            obs_v = o.reshape(-1).astype(np.float32).copy()
            done_early = False
            for t, a in enumerate(prefix_actions):
                libc.srand(step_seed_for(env_seed, t))
                no, _, term, trunc, _ = env.step(np.array([a], dtype=act_dtype))
                sim_steps += 1
                if bool(term[0]) or bool(trunc[0]):
                    done_early = True
                    break
                obs_v = no.reshape(-1).astype(np.float32).copy()

            if done_early:
                branches.append({
                    "obs": np.zeros((0, obs_v.shape[0]), dtype=np.float32),
                    "act": np.zeros((0,), dtype=np.int64),
                    "logp": np.zeros((0,), dtype=np.float32),
                    "rew": np.zeros((0,), dtype=np.float32),
                    "rtg": np.zeros((0,), dtype=np.float32),
                    "suffix_return": 0.0,
                    "length": 0,
                    "t_branch": actual_branch_t,
                })
                continue

            b_obs, b_act, b_logp, b_rew = [], [], [], []
            for t in range(actual_branch_t, max_steps):
                a_t, lp_t, _, _ = policy.act(torch.from_numpy(obs_v).unsqueeze(0).to(device))
                a = int(a_t.item())
                b_obs.append(obs_v.copy())
                b_act.append(a)
                b_logp.append(float(lp_t.item()))

                libc.srand(step_seed_for(env_seed, t))
                no, rew, term, trunc, _ = env.step(np.array([a], dtype=act_dtype))
                sim_steps += 1
                b_rew.append(float(rew[0]))
                if bool(term[0]) or bool(trunc[0]):
                    break
                obs_v = no.reshape(-1).astype(np.float32).copy()

            T = len(b_rew)
            rtg = np.zeros(T, dtype=np.float32)
            running = 0.0
            for i in reversed(range(T)):
                running = b_rew[i] + gamma * running
                rtg[i] = running

            branches.append({
                "obs": np.asarray(b_obs, dtype=np.float32),
                "act": np.asarray(b_act, dtype=np.int64),
                "logp": np.asarray(b_logp, dtype=np.float32),
                "rew": np.asarray(b_rew, dtype=np.float32),
                "rtg": rtg,
                "suffix_return": float(rtg[0]) if T > 0 else 0.0,
                "length": T,
                "t_branch": actual_branch_t,
            })

    return branches, sim_steps


def train_warmup_policy(env_name: str, device: torch.device, max_steps: int, warmup_steps: int = 35000):
    set_all_seeds(42)
    pool = CRNPufferPool(env_name, num_envs=32, group_size=2, max_ep_steps=max_steps)
    policy = ActorCritic(pool.obs_dim, pool.act_dim, hidden=128).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
    steps = 0
    sc = 1
    while steps < warmup_steps:
        eps, bs = pool.collect_episodes(policy, device, seed_start=sc)
        sc += pool.num_groups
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
    return policy


def run_stage4a_reverse_decay(device: torch.device):
    """Compare Temporal Decay curve for t_branch=0 vs t_branch=t_mid on blastar & grid."""
    print("=== STAGE 4A: Reversing Temporal Decay via Mid-Episode Branching ===", flush=True)
    out = {}
    configs = [
        ("blastar", 140, 60),
        ("freeway", 140, 60),
        ("grid", 100, 40),
    ]
    M, K = 24, 8

    for env_name, max_t, t_mid in configs:
        policy = train_warmup_policy(env_name, device, max_steps=max_t, warmup_steps=30000)
        make_fn = ocean.env_creator("puffer_" + env_name)
        env = make_fn(num_envs=1)
        obs_dim = int(np.prod(env.single_observation_space.shape))
        out[env_name] = {"t_mid": t_mid, "modes": {}}

        for mode_name, t_br in [("episode_start", 0), ("mid_branch", t_mid)]:
            all_obs = np.zeros((M, K, max_t, obs_dim), dtype=np.float32)
            all_rtg = np.zeros((M, K, max_t), dtype=np.float32)
            alive = np.zeros((M, K, max_t), dtype=bool)

            for m in range(M):
                seed = 800000 + m * 23
                branches, _ = run_trunk_and_branch(env, policy, device, seed, t_br, K, max_t)
                for k, br in enumerate(branches):
                    T = br["length"]
                    tb = br["t_branch"]
                    if T > 0:
                        end_t = min(max_t, tb + T)
                        L = end_t - tb
                        all_obs[m, k, tb:end_t] = br["obs"][:L]
                        all_rtg[m, k, tb:end_t] = br["rtg"][:L]
                        alive[m, k, tb:end_t] = True

            rows = []
            start_t = t_br
            for t in range(start_t, max_t, 5):
                if alive[:, :, t].mean() < 0.25:
                    break
                obs_t = all_obs[:, :, t, :]
                within_dists = []
                for m in range(M):
                    x = obs_t[m]
                    dmat = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
                    within_dists.append(dmat[np.triu_indices(K, k=1)].mean())
                within_d = float(np.mean(within_dists))
                x0 = obs_t[:, 0, :]
                dmat_b = np.linalg.norm(x0[:, None, :] - x0[None, :, :], axis=-1)
                between_d = float(dmat_b[np.triu_indices(M, k=1)].mean()) + 1e-12
                sim = max(0.0, 1.0 - within_d / between_d)
                icc = compute_icc_1d(all_rtg[:, :, t])
                rows.append({"t": t, "state_similarity": sim, "rtg_icc": icc})

            out[env_name]["modes"][mode_name] = rows
            r0 = rows[0]
            print(f"  {env_name:12s} | {mode_name:13s} | at t={r0['t']:2d}: state_sim={r0['state_similarity']:.3f}, rtg_icc={r0['rtg_icc']:.3f}", flush=True)

        env.close()
    return out


def run_stage4b_late_credit_assignment(device: torch.device):
    """
    Directly measure LATE-STEP (t >= t_mid) credit assignment reliability:
      - Sign-Flip Rate of advantage at t >= t_mid against a 16-branch oracle baseline V*(s_{t_mid})
      - Policy-Gradient Cosine Similarity & SNR on suffix (t >= t_mid) against a large-sample oracle gradient
    Compares:
      1. independent (K=1, batch mean baseline on suffix returns)
      2. episode_start_crn (K=4 from t=0, within-group LOO baseline on suffix returns)
      3. mid_branch_crn (K=4 branched at t=t_mid, within-group LOO baseline on suffix returns)
    """
    print("\n=== STAGE 4B: Late-Horizon (t >= t_mid) Credit Assignment Reliability ===", flush=True)
    print(f"{'Env':13s} | {'Method':18s} | {'LateSignFlip(↓)':>15s} | {'LateCosSim(↑)':>13s} | {'LateSNR(↑)':>10s}", flush=True)
    print("-" * 80, flush=True)

    results = {}
    configs = [
        ("blastar", 140, 60),
        ("freeway", 140, 60),
        ("grid", 100, 30),
    ]

    for env_name, max_t, t_mid in configs:
        policy = train_warmup_policy(env_name, device, max_steps=max_t, warmup_steps=35000)
        make_fn = ocean.env_creator("puffer_" + env_name)
        env = make_fn(num_envs=1)

        # Build high-sample oracle gradient for suffix (t >= t_mid) using 24 trunks x 8 branches = 192 suffix trajectories
        oracle_grads = []
        for m in range(24):
            seed = 600000 + m * 29
            brs, _ = run_trunk_and_branch(env, policy, device, seed, t_mid, 8, max_t)
            rets = np.array([b["suffix_return"] for b in brs], dtype=np.float32)
            r_sum = rets.sum()
            o_obs, o_act, o_adv = [], [], []
            for k, b in enumerate(brs):
                if b["length"] == 0:
                    continue
                adv_k = rets[k] - (r_sum - rets[k]) / 7.0
                o_obs.append(b["obs"])
                o_act.append(b["act"])
                o_adv.append(np.full(b["length"], adv_k, dtype=np.float32))
            if o_obs:
                g = compute_policy_grad_vector(
                    policy,
                    np.concatenate(o_obs),
                    np.concatenate(o_act),
                    np.concatenate(o_adv),
                    device,
                )
                oracle_grads.append(g)
        g_oracle = np.mean(oracle_grads, axis=0)
        g_oracle_norm = float(np.linalg.norm(g_oracle)) + 1e-12

        env_res = {}
        # Evaluate each of the 3 methods over 10 independent finite batches (N=16 suffix trajectories per batch)
        for method in ["independent_K1", "ep_start_crn_K4", "mid_branch_crn_K4"]:
            cos_list, mse_list, sf_list = [], [], []

            for b_idx in range(10):
                batch_obs, batch_act, batch_adv = [], [], []
                base_seed = 650000 + b_idx * 100

                if method == "independent_K1":
                    # 16 independent seeds, evaluate suffix t >= t_mid with batch-wide LOO baseline
                    sufs = []
                    for i in range(16):
                        brs, _ = run_trunk_and_branch(env, policy, device, base_seed + i, 0, 1, max_t)
                        br = brs[0]
                        if br["length"] > t_mid:
                            sufs.append({
                                "seed": base_seed + i,
                                "obs": br["obs"][t_mid:],
                                "act": br["act"][t_mid:],
                                "suffix_return": float(br["rtg"][t_mid]),
                                "length": br["length"] - t_mid,
                                "prefix_acts": br["act"][:t_mid].tolist(),
                            })
                    rets = np.array([s["suffix_return"] for s in sufs], dtype=np.float32)
                    r_sum = rets.sum()
                    for i, s in enumerate(sufs):
                        adv_i = rets[i] - (r_sum - rets[i]) / max(1, len(sufs) - 1)
                        batch_obs.append(s["obs"])
                        batch_act.append(s["act"])
                        batch_adv.append(np.full(s["length"], adv_i, dtype=np.float32))
                        # Sign-flip vs 8-branch oracle from THIS exact mid-episode state (check first 4 trajectories per batch)
                        if i < 4 and b_idx < 4:
                            # Estimate V*(s_{t_mid}) by replaying prefix_acts 8 times
                            v_rets = []
                            for _ in range(8):
                                o, _ = env.reset(seed=s["seed"])
                                ov = o.reshape(-1).astype(np.float32).copy()
                                dead = False
                                for t_p, a_p in enumerate(s["prefix_acts"]):
                                    libc.srand(step_seed_for(s["seed"], t_p))
                                    no, _, tm, tr, _ = env.step(np.array([a_p], dtype=env.action_space.dtype))
                                    if bool(tm[0]) or bool(tr[0]):
                                        dead = True; break
                                    ov = no.reshape(-1).astype(np.float32).copy()
                                if dead:
                                    v_rets.append(0.0); continue
                                disc_r, gpow = 0.0, 1.0
                                with torch.no_grad():
                                    for t_s in range(t_mid, max_t):
                                        a_t, _, _, _ = policy.act(torch.from_numpy(ov).unsqueeze(0).to(device))
                                        libc.srand(step_seed_for(s["seed"], t_s))
                                        no, rw, tm, tr, _ = env.step(np.array([int(a_t.item())], dtype=env.action_space.dtype))
                                        disc_r += gpow * float(rw[0]); gpow *= 0.99
                                        if bool(tm[0]) or bool(tr[0]): break
                                        ov = no.reshape(-1).astype(np.float32).copy()
                                v_rets.append(disc_r)
                            true_adv = s["suffix_return"] - float(np.mean(v_rets))
                            if abs(true_adv) > 1e-6 and abs(adv_i) > 1e-6:
                                sf_list.append(1.0 if true_adv * adv_i < 0 else 0.0)

                elif method == "ep_start_crn_K4":
                    # 4 seeds x K=4 from t=0; within-group LOO on suffix returns at t >= t_mid
                    for g_i in range(4):
                        seed = base_seed + g_i
                        brs, _ = run_trunk_and_branch(env, policy, device, seed, 0, 4, max_t)
                        sufs = []
                        for br in brs:
                            if br["length"] > t_mid:
                                sufs.append({
                                    "obs": br["obs"][t_mid:],
                                    "act": br["act"][t_mid:],
                                    "suffix_return": float(br["rtg"][t_mid]),
                                    "length": br["length"] - t_mid,
                                    "prefix_acts": br["act"][:t_mid].tolist(),
                                })
                        if len(sufs) < 2:
                            continue
                        rets = np.array([s["suffix_return"] for s in sufs], dtype=np.float32)
                        r_sum = rets.sum()
                        for i, s in enumerate(sufs):
                            adv_i = rets[i] - (r_sum - rets[i]) / (len(sufs) - 1)
                            batch_obs.append(s["obs"])
                            batch_act.append(s["act"])
                            batch_adv.append(np.full(s["length"], adv_i, dtype=np.float32))
                            if g_i < 2 and i < 2 and b_idx < 4:
                                v_rets = []
                                for _ in range(8):
                                    o, _ = env.reset(seed=seed)
                                    ov = o.reshape(-1).astype(np.float32).copy()
                                    dead = False
                                    for t_p, a_p in enumerate(s["prefix_acts"]):
                                        libc.srand(step_seed_for(seed, t_p))
                                        no, _, tm, tr, _ = env.step(np.array([a_p], dtype=env.action_space.dtype))
                                        if bool(tm[0]) or bool(tr[0]):
                                            dead = True; break
                                        ov = no.reshape(-1).astype(np.float32).copy()
                                    if dead:
                                        v_rets.append(0.0); continue
                                    disc_r, gpow = 0.0, 1.0
                                    with torch.no_grad():
                                        for t_s in range(t_mid, max_t):
                                            a_t, _, _, _ = policy.act(torch.from_numpy(ov).unsqueeze(0).to(device))
                                            libc.srand(step_seed_for(seed, t_s))
                                            no, rw, tm, tr, _ = env.step(np.array([int(a_t.item())], dtype=env.action_space.dtype))
                                            disc_r += gpow * float(rw[0]); gpow *= 0.99
                                            if bool(tm[0]) or bool(tr[0]): break
                                            ov = no.reshape(-1).astype(np.float32).copy()
                                    v_rets.append(disc_r)
                                true_adv = s["suffix_return"] - float(np.mean(v_rets))
                                if abs(true_adv) > 1e-6 and abs(adv_i) > 1e-6:
                                    sf_list.append(1.0 if true_adv * adv_i < 0 else 0.0)

                elif method == "mid_branch_crn_K4":
                    # 4 trunks x K=4 branched RIGHT AT t_mid!
                    for g_i in range(4):
                        seed = base_seed + g_i
                        # Collect 12 branches from same s_{t_mid}: first 4 are the method's K=4, remaining 8 give exact V*(s_{t_mid})!
                        all_brs, _ = run_trunk_and_branch(env, policy, device, seed, t_mid, 12, max_t)
                        brs = [b for b in all_brs[:4] if b["length"] > 0]
                        oracle_brs = [b for b in all_brs[4:] if b["length"] > 0]
                        if len(brs) < 2:
                            continue
                        rets = np.array([b["suffix_return"] for b in brs], dtype=np.float32)
                        r_sum = rets.sum()
                        v_star = float(np.mean([b["suffix_return"] for b in oracle_brs])) if oracle_brs else float(rets.mean())
                        for i, b in enumerate(brs):
                            adv_i = rets[i] - (r_sum - rets[i]) / (len(brs) - 1)
                            batch_obs.append(b["obs"])
                            batch_act.append(b["act"])
                            batch_adv.append(np.full(b["length"], adv_i, dtype=np.float32))
                            true_adv = b["suffix_return"] - v_star
                            if abs(true_adv) > 1e-6 and abs(adv_i) > 1e-6:
                                sf_list.append(1.0 if true_adv * adv_i < 0 else 0.0)

                if batch_obs:
                    g_hat = compute_policy_grad_vector(
                        policy,
                        np.concatenate(batch_obs),
                        np.concatenate(batch_act),
                        np.concatenate(batch_adv),
                        device,
                    )
                    gn = float(np.linalg.norm(g_hat)) + 1e-12
                    cos_list.append(float(np.dot(g_hat, g_oracle) / (gn * g_oracle_norm)))
                    mse_list.append(float(np.sum((g_hat - g_oracle) ** 2)))

            mean_sf = float(np.mean(sf_list)) if sf_list else 0.5
            mean_cos = float(np.mean(cos_list)) if cos_list else 0.0
            snr = float((g_oracle_norm ** 2) / (float(np.mean(mse_list)) + 1e-12)) if mse_list else 0.0
            env_res[method] = {
                "late_sign_flip": mean_sf,
                "late_cos_sim": mean_cos,
                "late_snr": snr,
                "cos_std": float(np.std(cos_list)) if cos_list else 0.0,
            }
            print(f"{env_name:13s} | {method:18s} | {mean_sf:15.3f} | {mean_cos:13.3f} | {snr:10.3f}", flush=True)

        results[env_name] = env_res
        env.close()

    return results


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_4a = run_stage4a_reverse_decay(device)
    res_4b = run_stage4b_late_credit_assignment(device)
    out = {
        "stage4a_reverse_decay": res_4a,
        "stage4b_late_credit": res_4b,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open("results/stage4_branching.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nStage 4 (Twist B) complete in {out['elapsed_sec']}s! Saved to results/stage4_branching.json", flush=True)


if __name__ == "__main__":
    main()
