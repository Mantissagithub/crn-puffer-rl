# crn-puffer-rl

> **Blog post:** [Sharing Environmental Randomness in RL: When Common Random Numbers Help Credit Assignment (and When They Don't)](https://www.pradheep.dev/blogs/crn-credit-assignment)

Controlled experiments on **PufferLib 3.0.0 Ocean** environments testing how sharing environmental randomness across rollouts (Common Random Numbers, **CRN**) affects **credit assignment reliability** and **sample efficiency** in PPO+GAE and RLOO/GRPO.

## Major Results

1. **Credit assignment reliability and sample efficiency decouple.**  
   On high-luck `puffer_blastar` (`ICC = 0.67`, 4 seeds), increasing shared-seed group size $K$ from `1 -> 16` cuts advantage sign-flip rate by **3x** (`PPO: 0.309 -> 0.104`, `RLOO: 0.320 -> 0.121`) and boosts policy-gradient SNR (`+43%` PPO, `+78%` RLOO). Yet unseen-seed sample efficiency peaks early at **$K = 2$ for PPO** and **$K = 4$ for RLOO**, then degrades as seed diversity drops ($N/K$ unique seeds per batch) and PPO's critic overfits (`puffer_grid` unseen Critic EV drops `0.510 -> 0.334`).

![Credit Assignment Reliability vs Sample Efficiency](figures/fig02_crn_reliability_vs_efficiency.png)

2. **Pre-training ICC predicts where CRN helps (180 runs across 5 envs).**  
   Every environment with `ICC >= 0.14` (`grid`, `enduro`, `blastar`) gains from CRN on both PPO and RLOO (up to `+6.7%` AUC and `+13.0%` final return on `blastar`). Low-ICC environments (`freeway` `0.033`, `breakout` `0.000`) lose to independent $K=1$ rollouts.

| Env | Stage 1 ICC | PPO Best $K$ (AUC vs $K=1$) | RLOO Best $K$ (AUC vs $K=1$) |
|---|---:|---:|---:|
| `puffer_blastar` | `0.669` | `K=2` (`+2.4%`, final `+13.0%`) | `K=4` (`+6.7%`) |
| `puffer_enduro` | `0.262` | `K=8` (`+1.4%`, final `+3.9%`) | `K=8` (`+0.1%`) |
| `puffer_grid` | `0.141` | `K=2` (`+0.9%`) | `K=4` (`+5.3%`) |
| `puffer_freeway` | `0.033` | `K=1` wins (`-1.1%`) | `K=1` wins (`-5.7%`) |
| `puffer_breakout` | `0.000` | Flat (`+0.7%` at `K=16`) | `K=1` wins (`-7.3%`) |

![Stage 1 ICC vs Best CRN Gain](figures/fig04_icc_vs_crn_gain.png)

3. **Step-RNG sync and mid-episode branching fix temporal decay.**  
   Episode-start CRN loses counterfactual coupling as trajectories drift (`puffer_grid` state similarity drops `1.000 -> 0.063`; `puffer_blastar` RTG ICC decays `0.181 -> 0.003`). Syncing per-step C `rand()` on `puffer_grid` nearly doubles PPO gradient SNR (`0.197 -> 0.368`), and **mid-episode branching** via bit-identical action-prefix replay restores RTG ICC above kickoff (`0.610` on `grid`, `0.656` on `freeway`, `0.371` on `blastar`) while cutting late-horizon sign flips across all three envs.

![Mid-Episode Branching](figures/fig07_mid_episode_branching.png)

## Reproducing

```bash
uv venv --python 3.11
uv pip install -r requirements.txt

# Stage 1: Luck-vs-skill ICC diagnostic across 12 PufferLib Ocean envs
.venv/bin/python stage1_icc_diagnostic.py

# Stage 2: 5-env, multi-seed CRN sweep (PPO+GAE & RLOO across K in {1,2,4,8,16})
.venv/bin/python stage2_crn_experiment.py
.venv/bin/python run_stage2_upgrade.py

# Stage 3: Temporal decay & reset-only vs step-synced CRN
.venv/bin/python stage3_deep_dive.py

# Stage 4: Mid-episode branching (VinePPO-style state cloning)
.venv/bin/python stage4_mid_episode_branching.py
```
