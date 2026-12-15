# Stage 8 report — strong FRONT-push catch with "land further forward + flat sole" (tried, REVERTED)

Result: **no improvement on 1.2–1.4 m/s front pushes → front catch reverted. F8 = F7** (`stage8/final_env.txt` = `stage7/final_env.txt`).
All F7 evaluation numbers therefore stand unchanged (no new config was adopted; K1 XML untouched, passive MP + ankle-roll spring K20/D0.3 untouched).

## 1. Why Stage 7's front catch (FR1) failed (diagnosis on stage7 recs, 1.4 m/s front)
* Target was not the problem: the catch foot displacement `cat_D` was saturated at DMAX 0.6 m forward (target = DCM propagated to touchdown + margin), and the catch foot did reach +0.24..0.28 m ahead of the CoM at 14–18 steps (F7's natural step: only +0.09 m).
* What killed it: during the long forward swing the **stance leg buckles** (pelvis z 0.79 → 0.59 m, stance-knee torque only 10–30 Nm) and the **torso pitches** 12° → 25° → 44° within 0.2 s, so the robot collapses ~22 steps after the push, earlier than F7's natural stepping (24–60 steps).
* Left-leg front catches barely moved (skill trained un-mirrored, mostly right-leg catches); the reward had no torso-pitch / pelvis-height / sole-flat terms; ppo7 missed touchdowns of ftwostep follow-up steps.

## 2. What was tried (stage 8)
* `footrew.py`: world sole pitch from pelvis quaternion + leg FK (verified identical to MuJoCo body orientation).
* `ppo8.py`: + torso-pitch penalty (`--w_pitch`, > 0.08 rad), pelvis-height penalty (`--w_h`, z < 0.74), **flat-sole touchdown reward** (`--w_flat`, exp(−(sole/7°)²) at each catch touchdown — this rewards the slight plantarflexion you proposed), landing-target reward toward DCM+margin (w_tgt 3), touchdown detection also for multi-step re-catches; canonical mirrored training (left catches mirrored), multi-step front catch (T7_FTS).
* Gated as in Stage 7: only big front pushes (|DCM−CoM| > 0.225 m right after the push = exactly the robots F7 loses), so 0.6–1.0 m/s and back/left/right are untouched.
* Runs: FA (init TB2_140), FB (init Stage-7 FR1 m120), FC (no multi-step); 1.1–1.55 m/s front pushes. Training survival flat (1.1 bin 0.68, 1.3 bin 0.42) for 80 episodes.

## 3. Results (p128 seed 3, survivors F/B/L/R)
| config | 1.2 m/s | 1.4 m/s |
|---|---|---|
| F7 (kept) | 111 (21/31/28/31) | 78 (14/30/24/10) |
| FA m40 / m80 | 110 (20/32/28/30) | 75 (10/31/25/9) |
| FB m40 / m80 | 110 (20/32/28/30) | 75 (10/31/25/9) |
Front 1.4: 14 → 10 (worse); 1.2: 21 → 20. (Back/side differences ±1 = run noise.) → **reverted**. Seed 5 not run for the rejected candidates; F7 seed 5 = 126/117/114/114 (22/32/30/30)/82 (16/30/25/11).

## 4. Foot landing (robot 10, 1.4 m/s front)
| | 1st catch touchdown: x − CoM | x − DCM | sole pitch at contact | torso pitch | pelvis z | falls at |
|---|---|---|---|---|---|---|
| F7 (natural step) | +0.09 m | −0.26 m | −10..−20° (heel-first) | 10° | 0.73 | 60 steps |
| FB m40 (new front catch) | **+0.31 m** | **+0.03 m (reaches DCM)** | −11..−14° (still heel-first, slightly flatter) | 17° | **0.63** | 35 steps |
So the "further forward" part happened (foot reaches the DCM), the flat-sole part only partly (−20° → −12°), but the robot sinks into a deep squat on the stance leg and pitches forward during the 0.3 s swing, and dies earlier.

## 5. Constraints / checks
Nothing adopted → standard checks, 12 s tests, plong, walk-off and torque peaks are F7's (all identical to F6/B2c; applied torque ≤ 72.6 Nm, ankle-roll motor 0 Nm). No git writes. All jobs killed and verified.

## 6. Weak points / next proposals
1. The limit is the **stance leg during a long fast swing** (knee/hip cannot hold height + torso), not the target or the toe joint. Ideas: (a) a short quick first step (land ~+0.15 m) followed immediately by a long second step (two-step front catch, curriculum 1.0→1.4); (b) add stance-knee/hip extension reward or a height-hold PD bias on the stance leg during the catch; (c) arm swing backward / trunk extension reflex to counter the pitch; (d) longer training with more front-catch samples (only ~40% of robots catch per episode).
2. Hardware-side option to discuss: a stiffer MP spring or a toe stop would reduce the toe-pivot roll of the support foot (not tested; XML not modified per instruction).

## Media (`stage8/media/`)
* `cmp_front1.4_r10_F7_vs_FBcand.mp4` — top: F7, bottom: FB m40 candidate; each = full body + feet zoom, side view, 0.25×, 26 s, 1600×1048 (ffprobe-checked).
* `F8cand_FB40_front1.4_r10_side_zoom.mp4` — candidate alone (2200×720, 26 s).
