# Stage 1c — the policy decides when to step (no constant stepping in place)

Final (2026-12-04 ~02:00 JST, time-boxed). Best model: **M1_200** = `f1learn/runs/M1/model_200.pt`
(evaluate with `source f1learn/envset.sh; BW_CP=0.6 BW_ST=1.0` defaults of f1learn_env: BAL_GLP=0.8, MINON 0.4).
Maker torque limits on (MAKER_LIM=1) in all training and evaluation; sat_frac = 0.000 in every tracking case. No git writes.

## What was built (balance/f1learn/)
* User request (t64u): 「常時足踏みはやめてね」. Stage-1b C2 needed an external trigger rule; F1 baseline steps all the time.
* `f1learn_env.py` `F1LearnBatch(F1BalBatch)`: the policy has **42 outputs = 41 F1 actions + a step gate**.
  gate (low-pass 0.8) > 0 → F1 gait on, speed from the CoM target; ≤ 0 → F1's own stop → quiet stand. Min on-time 0.4 s.
  An ongoing re-stance is handed over to the gait when the gate opens. **No rule switches the gait.**
  The theory quantities (ICP vs support, ICP−CoM, CoM error/velocity, moment arm, L, "need" flag) are observations only.
* `ppo_f1learn.py` `GateAC`: C2 actor (frozen in the final runs) + separate gate MLP 64-64 on the same obs; `--gate_only 1`.
* `bc_gate2.py` → `init_gate.pt` ("BCgate"): gate imitates the 1b trigger rule (acc 0.98). Then RL decides.
* Gate RL rewards on top of the 1b CoM/ICP terms: quiet standing (BW_QUIET), touchdown without need (−BW_USTEP),
  gate switching (−BW_GATE), need but gate closed (−BW_MISS), broad CoM reward exp(−|e|/0.25), precise stand exp(−|e|²/0.0025).
  M1: MISS 2.0, QUIET 0.3, USTEP 0.5, 200 it from init_gate.pt.

## Results (32 robots, deterministic actions)
| model | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 | 1.6 | back 0.4 |
|---|---|---|---|---|---|---|---|---|---|
| F1 always stepping | 32 | 32 | 28 | 20 | 14 | 11 | 5 | 5 | 8/8 |
| F1 standing | 32 | 24 | 18 | 12 | 9 | 8 | 3 | 0 | 0/8 |
| C2 (1b, rule) | 32 | 24 | 21 | 14 | 13 | 5 | 2 | 1 | 0/8 |
| BCgate | 32 | 24 | 21 | 14 | 10 | 8 | 2 | 1 | 0/8 |
| M1_200 | 32 | 24 | 21 | 15 | 12 | 7 | 2 | 2 | 0/8 |
| Q3f | 32 | 24 | 20 | 15 | 13 | 8 | 3 | 2 | 0/8 |

| model | case | steps | stepping frac | v meas | CoM err mean / final (mm) | P (W) | sat |
|---|---|---|---|---|---|---|---|
| C2 (1b, rule) | stand | 0 | - | - | 6 / 6 | 28 | 0.000 |
| C2 (1b, rule) | fwd0.2 | 10 | - | 0.20/0.03 | 82 / 20 | 82 | 0.000 |
| C2 (1b, rule) | fwd0.35 | 9 | - | 0.36/-0.03 | 210 / 311 | 86 | 0.000 |
| C2 (1b, rule) | fwd0.5 | 10 | - | 0.50/-0.09 | 276 / 405 | 96 | 0.000 |
| C2 (1b, rule) | left0.15 | 8 | - | 0.10/0.00 | 374 / 404 | 70 | 0.000 |
| C2 (1b, rule) | shift0.3 | 6 | - | - | 118 / 194 | 73 | 0.000 |
| C2 (1b, rule) | shift_side0.15 | 5 | - | - | 170 / 230 | 66 | 0.000 |
| BCgate | stand20 | 0 | 0.00 | - | 6 / 6 | 28 | 0.000 |
| BCgate | stand | 0 | 0.00 | - | 6 / 6 | 28 | 0.000 |
| BCgate | fwd0.2 | 10 | 0.86 | 0.20/0.04 | 82 / 25 | 82 | 0.000 |
| BCgate | fwd0.35 | 9 | 0.95 | 0.34/0.01 | 61 / 57 | 87 | 0.000 |
| BCgate | fwd0.5 | 11 | 0.95 | 0.51/-0.07 | 136 / 316 | 95 | 0.000 |
| BCgate | left0.15 | 8 | 0.95 | 0.11/-0.01 | 394 / 400 | 68 | 0.000 |
| BCgate | shift0.3 | 3 | 0.90 | - | 107 / 96 | 52 | 0.000 |
| BCgate | shift_side0.15 | 5 | 0.82 | - | 115 / 161 | 67 | 0.000 |
| M1_200 | stand20 | 0 | 0.00 | - | 6 / 6 | 28 | 0.000 |
| M1_200 | stand | 0 | 0.00 | - | 6 / 6 | 28 | 0.000 |
| M1_200 | fwd0.2 | 9 | 0.84 | 0.20/0.01 | 86 / 40 | 80 | 0.000 |
| M1_200 | fwd0.35 | 9 | 0.85 | 0.36/-0.02 | 198 / 262 | 87 | 0.000 |
| M1_200 | fwd0.5 | 10 | 0.85 | 0.51/-0.07 | 235 / 381 | 95 | 0.000 |
| M1_200 | left0.15 | 4 | 0.84 | 0.00/0.02 | 376 / 402 | 46 | 0.000 |
| M1_200 | shift0.3 | 5 | 0.72 | - | 75 / 48 | 56 | 0.000 |
| M1_200 | shift_side0.15 | 3 | 0.78 | - | 96 / 93 | 42 | 0.000 |
| Q3f | stand20 | 0 | 0.00 | - | 6 / 6 | 28 | 0.000 |
| Q3f | stand | 0 | 0.00 | - | 6 / 6 | 28 | 0.000 |
| Q3f | fwd0.2 | 10 | 0.86 | 0.20/0.02 | 84 / 7 | 81 | 0.000 |
| Q3f | fwd0.35 | 9 | 0.86 | 0.36/-0.03 | 213 / 313 | 86 | 0.000 |
| Q3f | fwd0.5 | 10 | 0.86 | 0.50/-0.09 | 243 / 389 | 96 | 0.000 |
| Q3f | left0.15 | 8 | 0.85 | 0.09/0.00 | 373 / 405 | 70 | 0.000 |
| Q3f | shift0.3 | 6 | 0.81 | - | 118 / 186 | 71 | 0.000 |
| Q3f | shift_side0.15 | 2 | 0.81 | - | 100 / 99 | 44 | 0.000 |

| model | case (12 s) | steps | stepping in last 2 s | final err (mm) |
|---|---|---|---|---|
| BCgate | shift0.3_12s | 9 | 1.00 | 294 |
| BCgate | shift_side0.15_12s | 9 | 1.00 | 398 |
| BCgate | fwd0.2_stop_12s | 10 | 0.92 | 301 |
| M1_200 | shift0.3_12s | 6 | 0.42 | 42 |
| M1_200 | shift_side0.15_12s | 6 | 1.00 | 64 |
| M1_200 | fwd0.2_stop_12s | 8 | 0.74 | 142 |
| Q3f | shift0.3_12s | 8 | 0.68 | 165 |
| Q3f | shift_side0.15_12s | 9 | 1.00 | 266 |
| Q3f | fwd0.2_stop_12s | 8 | 1.00 | 192 |


Figure: `f1learn/media/balance1c_summary.png`. Videos (0.25x) in `f1learn/media/M1_200/`:
quiet_stand_side.mp4, push0.6_right_side.mp4, push0.6_right_front.mp4, push0.6_front_side.mp4, shift0.3_side.mp4.

## Findings
* **No stepping when nothing happens:** 0 steps in 20 s, CoM error 6 mm, 28 W (F1 always-stepping ≈ 29 steps / 20 s).
  0 steps before every push in all 256 push trials.
* **Push recovery from quiet standing** (32/24/21/15/12/7/2/2) ≈ C2 with the rule (32/24/21/14/13/5/2/1), better than
  F1 standing, still below F1 that is already stepping (32/32/28/20/14/11/5/5). Back pushes ≥ 0.4 m/s: 0/8 in every version.
* **CoM targets:** gait starts promptly; walking speed is tracked (0.20 / 0.36 / 0.51 m/s for 0.2 / 0.35 / 0.5) — no
  under-tracking. Forward shift 0.3 m: 75 mm mean / 48 mm final (C2 118/194); after 12 s it stops near the target (42 mm),
  58 % of robots already quiet. Side shift 0.15 m: 96/93 mm (C2 170/230).
* **Not yet good:** after a push or a lateral/backward target error the robot keeps stepping for a long time
  (push 0.6: 75 % still stepping 6.5 s after the push, 0.33 m away from the target; side target: never stops) because
  F1 can only walk forward, so it cannot remove a lateral/backward error and the gate keeps asking to step.
  fwd 0.35/0.5 overshoot the end (262/381 mm, F1 stop distance).

## RL problems met (all in INTERIM.md)
1. Fine-tuning all 41 locomotion outputs ruined the quiet stance (CoM crept 2 cm/s → steps, 0.2–0.3 m drift) → gate-only RL.
2. Train/eval mismatch: noisy gate + latch opened the gait in training but not deterministically → low-pass on the gate.
3. The gate repeatedly drifted to "never step" (under-tracking; runs G/H/J/K/L/M-final/N1/P/Q1/R): F1's own walk rewards pay
   more for standing, and the MISS penalty was masked because re-stance steps kept alpha > 0. Fixed MISS, tried F1R=0;
   the collapse still came back after 100–300 iterations. Only the 200-it snapshot M1_200 kept all three properties.
4. A reward "need" containing "ICP out of support" is self-sustaining while stepping (N2/Q2/Q3: never back to quiet).

## Next
* Option 2 (mirrored/rotated F1 references → back and side steps) is required to stop the endless stepping after pushes /
  lateral targets and to survive back pushes.
* Make the gate RL stable (e.g. KL/BC regulariser toward the rule-imitating gate, or early stopping by the eval criteria).
