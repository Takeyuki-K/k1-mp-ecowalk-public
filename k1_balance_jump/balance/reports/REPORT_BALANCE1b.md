# Stage 1b – CoM-command balance built on walking F1 (REPORT_BALANCE1b)
2026-12-03 JST. Dir: `/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/f1base/`. No git writes; public repo and F1 files untouched (K1Walk4Batch is subclassed, `motor.motor_limit` is replaced at run time by `jump/maker_lim.motor_limit_maker`, i.e. maker caps 72.6/30 Nm; ankle K20 D0.3).

## Method
- `f1bal_env.py`: CoM target (position + velocity) command. A gait trigger switches F1's gait on when the target moves/is far or the ICP leaves the support area; F1 v_cmd = target forward speed + P term. `BAL_TRIG=2`: no stepping for targets behind the CoM (F1 cannot walk backwards).
- 17 new observations (CoM error, target/CoM velocity, ICP−CoM, ICP−feet, GRF–CoM moment-arm vector, angular momentum, need/hold flags) appended with **zero-initialised weights** → starts exactly as F1.
- Extra rewards: CoM position/velocity tracking, foothold at ICP while recovering, small moment arm, fall penalty; F1's own rewards kept. Random pushes with curriculum (`ppo_f1bal.py`, F1 PPO settings + mirror loss).
- Variants: A (trig1), B2/D2 (stopped, no gain), C2 (trig2, BW_ST=1, BW_CP=.6), E (+`BAL_BOOST` start gait at once with falling-side leg, `BAL_ICPFF` swing-foot IK toward ICP, 30 % extra backward pushes), F (E + fall penalty 10).
- Eval: 32 robots, deterministic; push = root Δv at t≈2.0–2.5 s, 4 directions × 8 with ±20° jitter, success = no fall within 4 s. `eval_f1bal.py`, `eval_f1_push.py`.

## Push recovery (survivors of 32)
| Δv m/s | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 | 1.6 |
|---|---|---|---|---|---|---|---|---|
| impulse N·s | 7 | 14 | 21 | 29 | 36 | 43 | 50 | 57 |
| F1 always stepping | 32 | 32 | 28 | 20 | 14 | 11 | 5 | 5 |
| F1 zero-shot + trigger | 32 | 24 | 16 | 12 | 10 | 7 | 3 | 1 |
| d1 (stage 1, scratch; slightly different push draw) | 24 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| A | 32 | 26 | 22 | 12 | 9 | 4 | 0 | 0 |
| **C2 (best)** | 32 | 24 | 21 | 14 | 13 | 5 | 2 | 1 |
| E | 32 | 32 | 20 | 8 | 4 | 2 | 0 | 1 |
| F | 32 | 31 | 12 | 6 | 2 | 1 | 0 | 0 |
Figure: `media/push_success_vs_impulse_f1base.png`.

## CoM tracking (C2; 32 robots, no falls in any case)
Stand: 6 mm. fwd 0.2 m/s: v 0.20, mean err 82 mm, final 20 mm. fwd 0.35 / 0.5: v 0.36 / 0.50 (speed tracked), final position error 311 / 405 mm (it overshoots ahead; error saturates at the 0.4 m leash). Lateral 0.15 m/s: v_lat ≈ 0 and err 374 mm – lateral walking is not achieved (F1 only walks forward). Shift +0.3 m: err 118 mm mean / 194 final; side shift 0.15: 170 / 230 mm. Power 70–96 W while stepping; torque saturation of maker caps ≤ 5 % of substeps in pushes (0 in tracking). Maker-limit compliance: caps enforced at run time in every case.
Variant F tracked forward position best (fwd 0.35/0.5 err ≈ 70 mm) but is worst at pushes.
Other variants' tables: `eval/{A,C2,E,F}_final/eval.json`, `summ.py`.

## Stepping vs ICP
Catch steps occur (3.8–9 steps after pushes ≥0.4). Median foothold-to-ICP-target distance of recovery touchdowns: C2 ≈ 80 mm at 0.6, 187 mm at 0.8, ≈ 450–600 mm for ≥1.0 (those are mostly falls); F1 zero-shot ≈ 77/308 mm → no clear improvement.

## Honest summary
- Stepping/push recovery **does not beat F1**: the fine-tuned policies are about equal to "F1 zero-shot + trigger" and clearly below F1 that is already stepping (28 vs 21 at 0.6 m/s). Gain over d1 (scratch) is large (21 vs 0 at 0.6). Always stepping gets F1 most of its robustness; the stand→step transition is the weak point (reaction delay).
- **Backward pushes ≥0.4 m/s fall in all variants** (F1 has no backward step; E's back-push training only helped at 0.4: 7–8/8).
- Zero-shot ICP foot-placement feed-forward and boost did not help (tested 0.5/1.0 gain).
- Lateral CoM commands are not followed.
- PPO fine-tuning plateaued (falls/push ≈ 0.2–0.25 at push_max 0.5–0.8) for all seeds.

## Files
Env/trainer: `f1bal_env.py`, `ppo_f1bal.py`, `launch.sh`, `envset.sh`. Models: `eval/C2_final.pt` (best), `A_final.pt`, `E_final.pt`, `F_final.pt`, runs in `runs/`. Eval env vars: `envset.sh` + `BAL_TRIG=2` (C2); E/F also `BAL_BOOST=1 BAL_ICPFF=0.5`.
Videos 0.25x (C2): `media/push0.6_right_recover_{side,front}.mp4`, `media/push0.6_back_fall_side.mp4`, `media/shift0.3_walk_{side,front}.mp4`.

## Next step toward stage 2
Make stepping a policy-decided mode rather than a trigger: train from F1-always-stepping (a "stand-stepping" start, alternating legs from t=0, no re-stance wait) with the CoM obs so reaction delay vanishes; add a backward/lateral step primitive (F1 reference mirrored/rotated, since F1 cannot step backwards/sideways) before fall detection and catching (stage 2).
