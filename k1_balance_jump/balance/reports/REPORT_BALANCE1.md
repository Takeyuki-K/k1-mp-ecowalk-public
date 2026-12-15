# Stage 1 – CoM-command balance policy (T-6) — report

Date: 2026-12-03 (JST). Everything is in `/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/`. No git or GitHub writes were made. The walk, run and jump code and the public repo were not modified.

## Summary
- **Built:** a new env (`balance_env.py`), PPO (`ppo_bal.py`), an evaluator (`eval_bal.py`), the same push protocol run on walk F1 (`eval_walk_push.py`), a video tool (`vid_bal.py`) and a figure script (`plot_push.py`). Runs use maker torque limits and the passive ankle spring.
- **What works:** a quiet stand. CoM error is 10 mm mean (p95 17 mm) at 4 W mean power, with no maker-limit violations. It survives small pushes by ankle and hip strategy.
- **What did not emerge:**
  - **Stepping.** There are 0 steps after a push.
  - **CoM tracking that needs the feet to move.** Forward/back velocity commands give 0 falls, but the CoM does not move at all. A lateral 0.15 m/s command makes all 32 robots fall.
  - **Push recovery.** It is below the walk F1 baseline at every impulse: 0.2 m/s gives 24/32 vs 32/32, and 0.4 m/s gives 8/32 vs 31/32. From 0.6 m/s up, d1 survives 0/32 and F1 survives 6–16/32.
- **Verdict:** stage 1 goal 3 (CoM command → dynamic, stable stepping) is **not achieved**. Goal 1 (GRF–CoM moment control) is achieved only for the standing ankle strategy.

## Method
- **Model:** K1 (`jump_env.build_model`), MuJoCo 3.14, M = 35.7 kg, standing CoM height z0 = 0.66 m.
  - Ankle pitch has a spring (K = 20, D = 0.3); ankle roll is passive.
  - Maker leg limits are 72.6 / 30 Nm (`MAKER_LIM=1`).
- **Action:** 12 leg residuals (scale 0.4) plus Kp/Kd scales, at 50 Hz.
- **Observations (100):**
  - proprioception and IMU;
  - CoM-target error, velocity command, CoM velocity and height;
  - feet relative to the CoM, and contacts;
  - GRF–CoM moment-arm vector |Mo|/|F|, Fz/mg, and angular momentum L;
  - the ICP (c + v/ω) relative to the CoM and to the feet.
- **Commands:** piecewise-constant CoM-target velocities (stand 40 %, then forward/back/lateral). The curriculum is vmax 0.10 → 0.5 and push 0.3 → 1.4 m/s; it never advanced, because the fall gate was not met.
- **Rewards:** CoM position and velocity tracking (the main terms), small moment arm, small |L|, a step-to-ICP reward at touchdown, upright, alive, regularization (power, torque saturation, action rate) and impact.
- **ICP ankle prior (`BAL_KICP=10`):** ankle-pitch target += 10·(ICP_x − (ankle mid + 3.5 cm)).
  - It is needed because the default ankle stiffness (2 × 40 × 1.5 Nm/rad) is far below m·g·h ≈ 227 Nm/rad. Without it, no run ever learned to stand (c1: 110 iterations, never stood).

## Runs and ablations

| run | change | result |
|---|---|---|
| b0–b3 | sym loss | lr collapsed to 1e-5, episodes ~1.6 s |
| c0/c1 | no ICP prior | never stood |
| **d1** (init/d1_it140.pt) | ICP ankle prior | **best**: stands, falls from pushes ≥ 0.4 m/s; training plateaued at fall/ep 0.82–0.89 |
| d0/d2 | seeds / weights | same plateau |
| e-series | AMASK (passive ankle-roll dims masked), per-minibatch KL stop | lr 1e-4 or std reset → collapse; e0 (it120) degraded to falls while standing |
| e1/e2 | + swing shaping (BW_SWING) | collapsed (fall/ep 1.0, P 360–420 W): lifting a foot = falling |
| s1 | + hand-written capture-point stepping prior (`stepprior.py`, exact leg IK) + RL residual | fall/ep 1.0 at it60 → stopped |

### Stepping-prior diagnosis
I tested the prior alone, with zero residual:
- **Result:** 0.3 m/s pushes gave 6/32 survived; 0.5 m/s and above gave 0/32.
- **What happens:** within about 0.2 s of lift-off, the pelvis rolls toward the swing side.
- **Cause:** the ankle roll is passive, so the stance foot cannot make any lateral moment. Stance hip roll also droops: about 44 Nm of gravity torque against hip-roll Kp of 100.
- **Partial fix:** a stance hip-roll offset of −0.4 rad delays the roll to about 0.28 s. That is still not enough for a stable step (feedforward 0.3–0.4 plus feedback tried).

## Key numbers (32 robots, deterministic, MAKER_LIM=1)

### CoM-command tracking (d1)

| case | falls | CoM err mean (mm) | notes |
|---|---|---|---|
| stand | 0/32 | 10 (p95 17) | P 4 W, tilt ≤ 3.1° |
| fwd 0.2 / 0.35 / 0.5 m/s | 0/32 | 408 / 448 / 464 (saturates at 0.5 m clip) | measured v ≈ 0: it does not move |
| back 0.2 | 0/32 | 414 | does not move |
| left 0.15 | 32/32 | – | falls |
| shift 0.3 m (step target) | 0/32 | 272 | stays put |
| side shift 0.15 m | 0/32 | 129 | stays put |

### Push recovery: success out of 32

| Δv (m/s) | impulse (N·s) | balance d1 | walk F1 (Gait55, cmd 0) |
|---|---|---|---|
| 0.2 | 7 | 24 (front 0, back/left/right 8) | 32 |
| 0.4 | 14 | 8 (back only) | 31 |
| 0.6 | 21 | 0 | 16 |
| 0.8 | 29 | 0 | 11 |
| 1.0 | 36 | 0 | 8 |
| 1.2 | 43 | 0 | 8 |
| 1.4 | 50 | 0 | 8 |
| 1.6 | 57 | 0 | 6 |

- **Steps after a push:** 0. The touchdowns that were logged are the fall itself, at 220–470 mm from the ICP.
- **Maker limits:** n_over_maker = 0 in every case. Torque saturates (tau_frac 1.0) only during falls.

## Files
- **Code:** `balance_env.py`, `ppo_bal.py`, `launch.sh`, `eval_bal.py`, `eval_walk_push.py`, `run_walk_push.sh`, `stepprior.py`, `vid_bal.py`, `plot_push.py`.
- **Model:** `init/d1_it140.pt`. Evaluate with `ANKLE_SPRING=1 ANK_K=20 ANK_D=0.3 MAKER_LIM=1 BAL_KICP=10`.
- **Evaluation:** `eval/d1/eval.json` (full), `eval/e0/` (degraded e0), `eval/walkF1_push.json`.
- **Media (0.25x):**
  - `media/push0.4_back_recover_{side,front}.mp4`
  - `media/push0.4_front_fall_side.mp4`
  - `media/push0.4_left_fall_front.mp4`
  - `media/shift0.3_{side,front}.mp4`
  - `media/push_success_vs_impulse.png`
- **Logs:** `INTERIM.md`; stopped runs are in `runs/_stopped/`.

## Problems (honest)
1. **No stepping emerged.** Reward shaping toward the ICP never got a foot lifted without a fall. A hand-written prior plus RL residual collapsed too.
2. **The main physical obstacle is the passive ankle roll.** In single support, lateral balance must come entirely from the hip roll and the torso (hip strategy), plus a pre-lift weight shift. The policy never found that from random exploration.
3. **Front pushes fail even at 0.2 m/s.** The ICP ankle prior biases the ankle to resist backward motion better (asymmetric toe/heel support: the CoM is 3.6 cm ahead of the ankle).
4. **PPO with a 30-dim action and std 0.2** is fragile: raising the learning rate or the noise breaks the stand.

## Recommendation (next step toward stage 2)
- **Do not start stage 2 (fall detection and catch) on this policy.** It cannot step, so a catch step would be impossible.
- **First, bootstrap stepping from the existing walk F1 instead of from scratch.** F1 already does single support with the passive ankle roll.
  - (a) Warm-start or distil the balance policy from F1's Gait55 output: F1 plus a CoM-target/ICP observation, then fine-tune with CoM-tracking and ICP-placement rewards. This is a teacher–student or residual-on-F1 setup.
  - (b) Or add a weight-shift and hip-roll feedforward phase to `stepprior.py` (the LIPM lateral shift before lift) and train the residual. This is cheaper but less certain.
- **Stage 2 then becomes:** use the IMU and the lack of GRF to detect a fall, run ICP-based catch-step targets, and train with large pushes and drops.
