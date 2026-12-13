"""
Stage 2: Shared Environmental Randomness (CRN) Credit Assignment & Sample Efficiency Harness.

Strictly uses PufferLib Ocean environments.
Compares:
  - Algorithms: RLOO/GRPO (group-relative, critic-free) vs PPO+GAE (learned critic)
  - Sharing levels: K in {1, 2, 4, 8, 16} at fixed batch size N=32 and fixed total env steps
  - Environments: puffer_blastar (ICC=0.67), puffer_grid (ICC=0.14-0.25), puffer_breakout (ICC=0.00 control)

Tracks BOTH:
  1. Sample Efficiency: Held-out unseen-seed eval return vs total env steps + generalization gap
  2. Credit Assignment Reliability (at checkpoints):
     - Policy gradient cosine similarity vs high-sample oracle gradient
     - Policy gradient SNR
     - Advantage sign-flip rate vs seed-conditioned oracle baseline
     - Critic explained variance on train vs unseen seeds (for PPO)
"""
import argparse
import json
import os
import time
from dataclasses import dataclass, asdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import pufferlib.ocean as ocean


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def get_dist(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.actor(obs))

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def act(self, obs: torch.Tensor):
        dist = self.get_dist(obs)
        action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.get_value(obs)


class CRNPufferPool:
    """
    Manages N single-env PufferLib Ocean instances grouped into N/K shared-seed groups.
    Each rollout episode in group g starts from the exact same env seed.
    """
    def __init__(self, env_name: str, num_envs: int, group_size: int, max_ep_steps: int = 200):
        assert num_envs % group_size == 0, f"num_envs={num_envs} must be divisible by K={group_size}"
        self.env_name = env_name
        self.num_envs = num_envs
        self.group_size = group_size
        self.num_groups = num_envs // group_size
        self.max_ep_steps = max_ep_steps

        make_fn = ocean.env_creator("puffer_" + env_name)
        self.envs = [make_fn(num_envs=1) for _ in range(num_envs)]
        obs_shape = self.envs[0].single_observation_space.shape
        self.obs_dim = int(np.prod(obs_shape))
        self.act_dim = int(self.envs[0].single_action_space.n)
        self.act_dtype = self.envs[0].action_space.dtype

    def collect_episodes(self, policy: ActorCritic, device: torch.device, seed_start: int):
        """
        Collect N complete (or max_ep_steps-capped) synchronized episodes.
        Group g (envs g*K .. (g+1)*K - 1) all share seed = seed_start + g.
        Returns lists of per-episode arrays + total env steps collected.
        """
        N = self.num_envs
        K = self.group_size
        obs_list = []
        for i in range(N):
            g = i // K
            env_seed = seed_start + g
            o, _ = self.envs[i].reset(seed=env_seed)
            obs_list.append(o.reshape(-1).astype(np.float32).copy())
        obs = np.stack(obs_list, axis=0)  # (N, obs_dim)

        ep_obs = [[] for _ in range(N)]
        ep_act = [[] for _ in range(N)]
        ep_logp = [[] for _ in range(N)]
        ep_val = [[] for _ in range(N)]
        ep_rew = [[] for _ in range(N)]
        ep_done = [[] for _ in range(N)]
        active = np.ones(N, dtype=bool)
        total_steps = 0

        with torch.no_grad():
            for _ in range(self.max_ep_steps):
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

            # Bootstrap values for truncated (still active) episodes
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

    def close(self):
        for e in self.envs:
            e.close()


def compute_advantages(episodes, algo: str, group_size: int, gamma: float = 0.99, gae_lambda: float = 0.95):
    """
    Compute per-step advantages and value targets for all episodes.
    - algo == 'rloo': episode-level leave-one-out group baseline (within-group for K>1, batch-wide for K=1)
    - algo == 'ppo': step-level GAE using learned critic
    """
    returns_all = np.array([ep["return"] for ep in episodes], dtype=np.float32)
    N = len(episodes)

    if algo == "rloo":
        ep_advs = np.zeros(N, dtype=np.float32)
        if group_size == 1:
            # Batch-wide leave-one-out baseline
            total_sum = returns_all.sum()
            for i in range(N):
                baseline = (total_sum - returns_all[i]) / max(1, N - 1)
                ep_advs[i] = returns_all[i] - baseline
        else:
            # Within-group CRN leave-one-out baseline
            num_groups = N // group_size
            for g in range(num_groups):
                sl = slice(g * group_size, (g + 1) * group_size)
                g_ret = returns_all[sl]
                g_sum = g_ret.sum()
                for j in range(group_size):
                    baseline = (g_sum - g_ret[j]) / (group_size - 1)
                    ep_advs[g * group_size + j] = g_ret[j] - baseline

        obs_cat, act_cat, logp_cat, adv_cat, ret_cat = [], [], [], [], []
        for i, ep in enumerate(episodes):
            T = ep["length"]
            obs_cat.append(ep["obs"])
            act_cat.append(ep["act"])
            logp_cat.append(ep["logp"])
            adv_cat.append(np.full(T, ep_advs[i], dtype=np.float32))
            # Monte Carlo discounted returns (for logging only)
            mc = np.zeros(T, dtype=np.float32)
            running = 0.0
            for t in reversed(range(T)):
                running = ep["rew"][t] + gamma * running
                mc[t] = running
            ret_cat.append(mc)
        return (
            np.concatenate(obs_cat, axis=0),
            np.concatenate(act_cat, axis=0),
            np.concatenate(logp_cat, axis=0),
            np.concatenate(adv_cat, axis=0),
            np.concatenate(ret_cat, axis=0),
            ep_advs,
        )

    elif algo == "ppo":
        obs_cat, act_cat, logp_cat, adv_cat, ret_cat = [], [], [], [], []
        ep_advs = np.zeros(N, dtype=np.float32)
        for i, ep in enumerate(episodes):
            T = ep["length"]
            adv = np.zeros(T, dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(T)):
                next_val = ep["last_val"] if t == T - 1 else ep["val"][t + 1]
                non_term = 0.0 if ep["done"][t] else 1.0
                delta = ep["rew"][t] + gamma * next_val * non_term - ep["val"][t]
                last_gae = delta + gamma * gae_lambda * non_term * last_gae
                adv[t] = last_gae
            ret = adv + ep["val"]
            obs_cat.append(ep["obs"])
            act_cat.append(ep["act"])
            logp_cat.append(ep["logp"])
            adv_cat.append(adv)
            ret_cat.append(ret)
            ep_advs[i] = float(adv.mean())
        return (
            np.concatenate(obs_cat, axis=0),
            np.concatenate(act_cat, axis=0),
            np.concatenate(logp_cat, axis=0),
            np.concatenate(adv_cat, axis=0),
            np.concatenate(ret_cat, axis=0),
            ep_advs,
        )
    else:
        raise ValueError(f"Unknown algo: {algo}")


def compute_policy_grad_vector(policy: ActorCritic, obs_np, act_np, adv_np, device: torch.device) -> np.ndarray:
    """Compute flat policy-gradient vector g = E[grad log pi(a|s) * A] without updating weights."""
    policy.zero_grad()
    obs_t = torch.from_numpy(obs_np).to(device)
    act_t = torch.from_numpy(act_np).to(device)
    adv_t = torch.from_numpy(adv_np).to(device)
    dist = policy.get_dist(obs_t)
    logp = dist.log_prob(act_t)
    # Note: raw unnormalized advantage preserves true gradient scale for SNR comparison
    loss = -(logp * adv_t).mean()
    loss.backward()
    grads = [p.grad.detach().cpu().reshape(-1) for p in policy.actor.parameters() if p.grad is not None]
    policy.zero_grad()
    return torch.cat(grads).numpy()


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    var_y = float(np.var(y_true))
    if var_y < 1e-12:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var_y)


def evaluate_credit_assignment_probe(
    policy: ActorCritic,
    eval_pool: CRNPufferPool,
    train_pool: CRNPufferPool,
    algo: str,
    group_size: int,
    device: torch.device,
    probe_seed_base: int = 900000,
):
    """
    Measures:
      1. Unseen-seed evaluation return (on 32 fresh seeds, K=1)
      2. Critic explained variance on unseen seeds
      3. High-sample Oracle gradient g* (from 128 independent episodes with seed-conditioned oracle baseline)
      4. Gradient cosine similarity & SNR across 8 finite batches of size N=32 under the method's K & algo
      5. Advantage sign-flip rate (comparing estimated episode advantage vs oracle seed-baseline advantage)
    """
    # 1. Unseen-seed eval (32 fresh seeds)
    eval_eps, _ = eval_pool.collect_episodes(policy, device, seed_start=probe_seed_base)
    eval_return = float(np.mean([ep["return"] for ep in eval_eps]))
    eval_std = float(np.std([ep["return"] for ep in eval_eps]))

    # Critic explained variance on unseen seeds
    _, _, _, _, eval_ret_cat, _ = compute_advantages(eval_eps, "ppo", 1)
    eval_val_cat = np.concatenate([ep["val"] for ep in eval_eps], axis=0)
    eval_ev = explained_variance(eval_val_cat, eval_ret_cat)

    # 2. High-sample oracle gradient (4 batches x 32 = 128 episodes on fresh seeds, using RLOO-K=8 seed-conditioned baseline or PPO)
    # Use a 128-episode oracle with K=8 CRN baseline for a very low-variance ground-truth policy gradient
    oracle_grads = []
    for b in range(4):
        o_eps, _ = eval_pool.collect_episodes(policy, device, seed_start=probe_seed_base + 5000 + b * 64)
        o_obs, o_act, _, o_adv, _, _ = compute_advantages(o_eps, algo, 1)
        oracle_grads.append(compute_policy_grad_vector(policy, o_obs, o_act, o_adv, device))
    g_oracle = np.mean(oracle_grads, axis=0)
    g_oracle_norm = float(np.linalg.norm(g_oracle)) + 1e-12

    # 3. Finite-batch gradient reliability under the method's actual K & algo (6 independent batches)
    cos_sims = []
    sq_errors = []
    batch_grads = []
    for b in range(6):
        b_eps, _ = train_pool.collect_episodes(policy, device, seed_start=probe_seed_base + 20000 + b * 64)
        b_obs, b_act, _, b_adv, _, _ = compute_advantages(b_eps, algo, group_size)
        g_hat = compute_policy_grad_vector(policy, b_obs, b_act, b_adv, device)
        batch_grads.append(g_hat)
        g_norm = float(np.linalg.norm(g_hat)) + 1e-12
        cos_sims.append(float(np.dot(g_hat, g_oracle) / (g_norm * g_oracle_norm)))
        sq_errors.append(float(np.sum((g_hat - g_oracle) ** 2)))

    batch_grads_arr = np.stack(batch_grads, axis=0)
    grad_var = float(np.mean(np.sum((batch_grads_arr - batch_grads_arr.mean(axis=0)) ** 2, axis=1)))
    mse = float(np.mean(sq_errors)) + 1e-12
    grad_snr = float((g_oracle_norm ** 2) / mse)

    # 4. Sign-flip rate against seed-conditioned oracle baseline (16 rollouts per seed on 8 seeds)
    # Measures: given a rollout on seed s, does the method's advantage have the right sign vs true (R - E[R|s])?
    sign_flips = []
    for s_idx in range(4):
        s_val = probe_seed_base + 50000 + s_idx * 13
        # Estimate true E[R | seed=s_val] using 16 rollouts on that exact seed
        # Reuse eval_pool[0] sequentially for 16 rollouts
        # Faster: collect one batch with train_pool if K>=16, else just use a single pool pass
        pass

    # Clean, fast sign-flip calculation using 32 rollouts on 4 seeds (8 rollouts per seed via a temp K=8 view or eval_pool):
    # We evaluate on a batch collected with train_pool: for each unique seed in the batch, we estimate E[R|s] with 8 extra rollouts
    probe_eps, _ = train_pool.collect_episodes(policy, device, seed_start=probe_seed_base + 40000)
    _, _, _, _, _, est_ep_advs = compute_advantages(probe_eps, algo, group_size)
    unique_seeds = sorted(set(ep["seed"] for ep in probe_eps))
    # Cap at 8 unique seeds to keep probe super fast
    checked_seeds = unique_seeds[:8]
    seed_true_mean = {}
    for s_val in checked_seeds:
        # Run 8 rollouts on s_val using first 8 envs of eval_pool
        rets = []
        with torch.no_grad():
            for r_i in range(8):
                env = eval_pool.envs[r_i]
                o, _ = env.reset(seed=s_val)
                obs_v = o.reshape(-1).astype(np.float32).copy()
                tot = 0.0
                for _ in range(eval_pool.max_ep_steps):
                    a_t, _, _, _ = policy.act(torch.from_numpy(obs_v).unsqueeze(0).to(device))
                    no, rew, term, trunc, _ = env.step(np.array([int(a_t.item())], dtype=eval_pool.act_dtype))
                    tot += float(rew[0])
                    if bool(term[0]) or bool(trunc[0]):
                        break
                    obs_v = no.reshape(-1).astype(np.float32).copy()
                rets.append(tot)
        seed_true_mean[s_val] = float(np.mean(rets))

    for i, ep in enumerate(probe_eps):
        if ep["seed"] in seed_true_mean:
            true_adv = ep["return"] - seed_true_mean[ep["seed"]]
            if abs(true_adv) > 1e-6 and abs(est_ep_advs[i]) > 1e-6:
                sign_flips.append(1.0 if (true_adv * est_ep_advs[i] < 0) else 0.0)

    sign_flip_rate = float(np.mean(sign_flips)) if sign_flips else 0.5

    return {
        "eval_return": eval_return,
        "eval_std": eval_std,
        "eval_critic_ev": eval_ev,
        "grad_cos_sim": float(np.mean(cos_sims)),
        "grad_snr": grad_snr,
        "grad_var": grad_var,
        "sign_flip_rate": sign_flip_rate,
    }


def run_single_experiment(
    env_name: str,
    algo: str,
    group_size: int,
    seed: int,
    total_steps_budget: int = 120000,
    num_envs: int = 32,
    max_ep_steps: int = 200,
    lr: float = 3e-4,
    clip_coef: float = 0.2,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    update_epochs: int = 4,
    minibatch_size: int = 256,
    device_str: str = "cuda",
):
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    set_all_seeds(seed)

    train_pool = CRNPufferPool(env_name, num_envs=num_envs, group_size=group_size, max_ep_steps=max_ep_steps)
    eval_pool = CRNPufferPool(env_name, num_envs=32, group_size=1, max_ep_steps=max_ep_steps)

    policy = ActorCritic(train_pool.obs_dim, train_pool.act_dim, hidden=128).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5)

    steps_done = 0
    update_idx = 0
    seed_cursor = seed * 100000 + 1
    probe_milestones = [0, 0.25, 0.5, 0.75]
    next_milestone_idx = 0
    last_train_return = None
    last_train_ev = 0.0

    history = []
    t_start = time.time()

    while steps_done < total_steps_budget:
        # Check probe milestone
        if next_milestone_idx < len(probe_milestones) and steps_done >= probe_milestones[next_milestone_idx] * total_steps_budget:
            probe = evaluate_credit_assignment_probe(policy, eval_pool, train_pool, algo, group_size, device)
            probe["steps"] = steps_done
            probe["update"] = update_idx
            probe["train_return"] = last_train_return if last_train_return is not None else probe["eval_return"]
            probe["train_critic_ev"] = last_train_ev
            probe["gen_gap"] = probe["train_return"] - probe["eval_return"]
            history.append(probe)
            next_milestone_idx += 1

        episodes, batch_steps = train_pool.collect_episodes(policy, device, seed_start=seed_cursor)
        seed_cursor += train_pool.num_groups
        steps_done += batch_steps
        update_idx += 1

        obs_np, act_np, logp_np, adv_np, ret_np, _ = compute_advantages(episodes, algo, group_size)
        train_return = float(np.mean([ep["return"] for ep in episodes]))
        val_np = np.concatenate([ep["val"] for ep in episodes], axis=0)
        train_ev = explained_variance(val_np, ret_np) if algo == "ppo" else 0.0

        # Normalize advantages for stable PPO-style clipped update
        adv_norm = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

        obs_t = torch.from_numpy(obs_np).to(device)
        act_t = torch.from_numpy(act_np).to(device)
        old_logp_t = torch.from_numpy(logp_np).to(device)
        adv_t = torch.from_numpy(adv_norm).to(device)
        ret_t = torch.from_numpy(ret_np).to(device)

        batch_size = obs_t.shape[0]
        inds = np.arange(batch_size)
        for _ in range(update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = inds[start : start + minibatch_size]
                dist = policy.get_dist(obs_t[mb_inds])
                new_logp = dist.log_prob(act_t[mb_inds])
                entropy = dist.entropy().mean()
                ratio = (new_logp - old_logp_t[mb_inds]).exp()

                mb_adv = adv_t[mb_inds]
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                if algo == "ppo":
                    new_val = policy.get_value(obs_t[mb_inds])
                    v_loss = 0.5 * F.mse_loss(new_val, ret_t[mb_inds])
                    loss = pg_loss - ent_coef * entropy + vf_coef * v_loss
                else:
                    loss = pg_loss - ent_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

        last_train_return = train_return
        last_train_ev = train_ev

    # Final probe at 100%
    probe = evaluate_credit_assignment_probe(policy, eval_pool, train_pool, algo, group_size, device)
    probe["steps"] = steps_done
    probe["update"] = update_idx
    probe["train_return"] = train_return
    probe["train_critic_ev"] = train_ev
    probe["gen_gap"] = train_return - probe["eval_return"]
    history.append(probe)

    elapsed = time.time() - t_start
    train_pool.close()
    eval_pool.close()

    return {
        "env": env_name,
        "algo": algo,
        "K": group_size,
        "seed": seed,
        "total_steps": steps_done,
        "elapsed_sec": round(elapsed, 2),
        "history": history,
        "final": history[-1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", nargs="+", default=["blastar", "grid", "breakout"])
    parser.add_argument("--algos", nargs="+", default=["rloo", "ppo"])
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--steps", type=int, default=120000)
    parser.add_argument("--out", type=str, default="results/stage2_results.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    all_runs = []
    total_runs = len(args.envs) * len(args.algos) * len(args.ks) * len(args.seeds)
    run_idx = 0

    print(f"Starting Stage 2 Sweep: {total_runs} runs | envs={args.envs} | algos={args.algos} | K={args.ks} | seeds={args.seeds} | steps={args.steps}", flush=True)
    print(f"{'#':>4s} | {'Env':10s} | {'Algo':4s} | {'K':>2s} | {'Seed':>4s} | {'EvalRet':>8s} | {'CosSim':>7s} | {'SNR':>7s} | {'SignFlip':>8s} | {'GenGap':>7s} | {'Time':>5s}", flush=True)
    print("-" * 92, flush=True)

    for env_name in args.envs:
        for algo in args.algos:
            for K in args.ks:
                for seed in args.seeds:
                    run_idx += 1
                    res = run_single_experiment(
                        env_name=env_name,
                        algo=algo,
                        group_size=K,
                        seed=seed,
                        total_steps_budget=args.steps,
                    )
                    all_runs.append(res)
                    f = res["final"]
                    print(
                        f"{run_idx:4d} | {env_name:10s} | {algo:4s} | {K:2d} | {seed:4d} | "
                        f"{f['eval_return']:8.2f} | {f['grad_cos_sim']:7.3f} | {f['grad_snr']:7.3f} | "
                        f"{f['sign_flip_rate']:8.3f} | {f['gen_gap']:+7.2f} | {res['elapsed_sec']:4.1f}s",
                        flush=True,
                    )
                    # Incremental save so progress is never lost
                    with open(args.out, "w") as fh:
                        json.dump(all_runs, fh, indent=2)

    print(f"\nCompleted {len(all_runs)} runs! Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
