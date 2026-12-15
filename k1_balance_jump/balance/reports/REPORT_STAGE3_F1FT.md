# Stage 3 — F1 fine-tuning (F1FT) for sideways / diagonal walking — STOPPED AT STAGE A

Date: 2026-12-10 (JST). No git writes. Stage B (side/diagonal pushes) was NOT started, by rule:
"stage A cannot walk sideways or breaks standard checks -> report, don't go to B".

## What was tried (all KL-constrained PPO on the F1 stack, ppo_f1ft.py, push-free)
| run | key settings | result |
|---|---|---|
| FA/FB/FC | w_trk, narrow tracking kernel | ~0 lateral, forward drift |
| FD1/FD2 (200 it) | + F1W_GATE (force F1 gate on side cmds), F1W_LEASH 0.15 | ±90: 0.00–0.05 m/s for cmd 0.1–0.4 |
| FE1 (400 it) | + F1W_FF=-0.3 constant hip-roll prior, kl_c2 0.2, w_trk 5, trk_s2 0.1 | best; see below |
| FE2 | no prior, kl_c2 0.05, trk_s2 0.2 | no lateral -> killed at 150 |
| FE3 (500 it, still finishing) | FE1 + kl_c2 0.1, w_trk 8 | it300 no better than FE1, 3/3 falls at -90° 0.4 |
Probe (no training): constant hip-roll bias of 0.05 rad on untrained F1 gives ~0.08 m/s sideways, so the body CAN move sideways.

## Stage A numbers — walkdir, v_along along the commanded direction (m/s), 12 robots per cell
| cmd | FE1_400 +90 | FE1_400 -90 | FE1_400 +45 | FE1_400 -45 | FE1_400 without FF +90/-90 | FE3_300 +90/-90 |
|---|---|---|---|---|---|---|
| 0.1 | 0.07 | 0.03 | 0.09 | 0.07 | 0.06/0.01 | 0.05/0.06 |
| 0.2 | 0.09 | 0.05 | 0.16 | 0.13 | 0.07/0.01 | 0.07/0.07 |
| 0.3 | 0.14 | 0.08 | 0.29 | 0.25 | 0.07/0.03 | 0.10/0.11 |
| 0.4 | 0.15 | 0.11 | 0.41 | 0.30 | 0.10/0.05 | 0.13/falls 3/3 |
Pure sideways: 25–50 % of command, plus 0.04–0.05 m/s forward drift (perpendicular error). Diagonal 45° is roughly met at 0.3–0.4.
0 falls (FE1), 0 leg crossings, min foot gap >= 170 mm, walking power 73–133 W.

## Standard checks (32 robots; B2c = current BGF2c baseline)
| check | B2c | FE1_400 (gate on + FF) | FE1_400 (gate off) | FE3_300 |
|---|---|---|---|---|
| quiet stand: steps / W / knee | 0 / 11.8 / 10° | 0 / 12.5 / 10° | same | 0 / 15.6 W, CoM err 30 mm |
| fwd 0.2/0.35/0.5 | .199/.359/.507 | .192/.358/.509 (lat drift .058 at 0.2) | same | .167/.360/.506 |
| back 0.15 | .163 | .181 | .181 | .211 |
| left 0.15 (lat) / CoM err | .146 / 52 mm | .113 (+.042 fwd) / 320 mm | .017 / 362 mm | .060 / 347 mm |
| right 0.15 (lat) / CoM err | .153 / 27 mm | .045 (+.070 fwd) / 361 mm | .018 / 391 mm | .098 / 338 mm |
| stop tests: falls | 0 | 0 | 0 | 0 |
| still stepping in last 2 s (back0.2_12s / side0.25_12s / back0.15_stop) | 0 / 0 / 0 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 0 / 0 |
FE1_150 push test (32 robots): 0.8: 24 (B2c 26), 1.0: 20 (23), 1.2: 10 (9), 1.4: 3 (2); side L/R at 1.0: 1/3 (B2c 4/3) — no side gain.
Torque limits (MAKER_LIM=1) and ankle spring K20/D0.3 were on in all runs.

## Verdict
FAIL on both conditions -> stage B not started, no 128-robot comparison, no videos.
1. Sideways walking not learned: F1 reaches only 0.03–0.15 m/s for 0.1–0.4 commands, much of it from the hand-set hip-roll prior.
2. Standard checks regress: sideways speed tracking is far worse than B2c (which uses the CX2 crab skill), and residual stepping after stops/shifts appears (stepping in the last 2 s = 100 % in several tests where B2c is 0).

## Foot placement and weight shift
- Step rhythm is unchanged (15–16 steps per run, same as F1). Sideways progress comes from a constant hip-roll lean, not from wider placement of the leading foot: foot gap stays 170–230 mm, no crossing, no lengthened lateral step. Weight is not shifted to the trailing leg before the lead leg lifts, so the "loaded leg cannot lift" wall seen in side pushes is not touched.
- Fine-tuning also moved the stack's selector output (a[42], OM_SEL=policy): side commands are no longer handed to the CX2 crab skill (omni_frac .85 -> 0). That is the main cause of the sideways-tracking regression and must be frozen in any future run.

## Problems / next options
- KL-bounded PPO from F1 does not discover lateral placement; the F1 action manifold around its gait has almost no lateral component.
- Options: (a) freeze the selector and keep CX2 for sideways commands, train only F1's push response; (b) distill CX2 crab steps into F1 (behaviour cloning on side commands) instead of RL discovery; (c) add a lateral reference gait to the imitation library (REF_LIB) before fine-tuning.
- FE3 is still finishing its last iterations (training only, no eval queued).

Files: runs/FE1/model.pt (=it400), runs/FE3/, eval/wd/FE1_400*.out, eval/FE1_400ff_*.out, eval/FE1_400g0_*.out, eval/FE3_300ff_*.out, eval/FE1_150_*.out. Videos: none (stage B not reached).
