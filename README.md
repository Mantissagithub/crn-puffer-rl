# crn-puffer-rl

Blog post: [Sharing Environmental Randomness in RL: When Common Random Numbers Help Credit Assignment (and When They Don't)](https://www.pradheep.dev/blogs/crn-credit-assignment)

These are experiments on PufferLib 3.0.0 Ocean environments. They test what happens when rollouts share environmental randomness (common random numbers, or CRN). The question is whether sharing a seed makes credit assignment more reliable and learning faster, for PPO with GAE and for RLOO.

## Results

### 1. Cleaner credit does not mean faster learning

On `puffer_blastar` (ICC 0.67, 4 seeds), I grew the shared-seed group size $K$ from 1 to 16. The advantage sign-flip rate fell by about 3x (PPO 0.309 to 0.104, RLOO 0.320 to 0.121). Policy-gradient SNR rose 43% for PPO and 78% for RLOO.

Returns on unseen seeds still peaked early, at $K = 2$ for PPO and $K = 4$ for RLOO, and then fell. A batch of $N$ rollouts holds only $N/K$ distinct seeds, so a larger $K$ means fewer maps to learn from. PPO's critic suffers first. On `puffer_grid`, its explained variance on unseen seeds fell from 0.510 to 0.334.

![Credit assignment reliability vs. sample efficiency](figures/fig02_crn_reliability_vs_efficiency.png)

### 2. ICC measured before training predicts where CRN helps

Across 180 runs on 5 environments, every environment with ICC of 0.14 or more (`grid`, `enduro`, `blastar`) gained from CRN with both PPO and RLOO. The largest gain was on `blastar`, with +6.7% AUC and +13.0% final return. The two low-ICC environments, `freeway` (0.033) and `breakout` (0.000), did better with independent $K = 1$ rollouts.

| Env | Stage 1 ICC | PPO best $K$ (AUC vs. $K=1$) | RLOO best $K$ (AUC vs. $K=1$) |
|---|---:|---:|---:|
| `puffer_blastar` | 0.669 | $K=2$ (+2.4%, final +13.0%) | $K=4$ (+6.7%) |
| `puffer_enduro` | 0.262 | $K=8$ (+1.4%, final +3.9%) | $K=8$ (+0.1%) |
| `puffer_grid` | 0.141 | $K=2$ (+0.9%) | $K=4$ (+5.3%) |
| `puffer_freeway` | 0.033 | $K=1$ wins (−1.1%) | $K=1$ wins (−5.7%) |
| `puffer_breakout` | 0.000 | flat (+0.7% at $K=16$) | $K=1$ wins (−7.3%) |

![Stage 1 ICC vs. best CRN gain](figures/fig04_icc_vs_crn_gain.png)

### 3. A shared seed wears off, and two ways to fix it

Rollouts that start from the same seed drift apart once they take different actions. On `puffer_grid`, state similarity within a group fell from 1.000 at the start to 0.063 by step 100. On `puffer_blastar`, the ICC of return-to-go fell from 0.181 to 0.003.

Re-seeding the C `rand()` with the step number on every step nearly doubled PPO's gradient SNR on `puffer_grid` (0.197 to 0.368). Branching all $K$ rollouts from a cloned mid-episode state, rebuilt by replaying the action prefix bit for bit, pushed return-to-go ICC above its value at the start of the episode (0.610 on `grid`, 0.656 on `freeway`, 0.371 on `blastar`). It also lowered the late-episode sign-flip rate on all three.

![Mid-episode branching](figures/fig07_mid_episode_branching.png)

## Reproducing

```bash
uv venv --python 3.11
uv pip install -r requirements.txt

# Stage 1: ICC diagnostic across 12 PufferLib Ocean envs
.venv/bin/python stage1_icc_diagnostic.py

# Stage 2: CRN sweep on 5 envs, PPO+GAE and RLOO, K in {1, 2, 4, 8, 16}
.venv/bin/python stage2_crn_experiment.py
.venv/bin/python run_stage2_upgrade.py

# Stage 3: temporal decay, and reset-only vs. step-synced CRN
.venv/bin/python stage3_deep_dive.py

# Stage 4: mid-episode branching with state cloning, as in VinePPO
.venv/bin/python stage4_mid_episode_branching.py
```
