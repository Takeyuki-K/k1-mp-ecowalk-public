# Stage 5: computed-target catch + margin + mirrored side skill (12/11 JST)

## Result at a glance
- **Final configuration "TCM"** (on top of BGF2c, runtime patches only, no git writes):
  `T5=1 T5_B=0.06 CFX_R=-0.7 T5_MIR=1 CAT_SKILL_SIDE=stage5/runs/TC2/model_80.pt` (T5_DIR=1 default).
  - The passive ankle-roll spring is unchanged (K20/D0.3). There is no motorised ankle roll and no knee change.
- **p128 at 1.0 m/s: 119/128**, against the target of ≥102. BGF2c scores 78.
- On a held-out push set (seed 5): 119/128, against BGF2c 76.
- Standard checks:
  - Quiet stand, tracking and the 12 s stops are identical to BGF2c.
  - Walk-off survival: 58/64 vs 37/64.
  - Applied torque never exceeds the maker caps.
- Small costs:
  - At 0.6 m/s it scores 120 vs 122 (2 right pushes lost by the side skill).
  - Slightly more lingering stepping at the end of 12 s: 5.6 % vs 2.1 % of robot-time.

Code (all in stage5/):

| File | What it does |
|---|---|
| tcatch.py | Margin, direction latch, re-trigger cool-down, world target for the reward |
| tcmirror.py | L/R mirror of the side skill |
| ppo_tc.py | RL with landing-to-target reward |
| ppo_tcL.py | Left-biased variant (not used in the final config) |
| rec5.py | p128 recorder (`PSEED` env sets the push set) |
| evw5.py | Standard evals with tcatch installed |
| trq5.py | Applied-torque peak recorder |
| hops.py | Hop / flight counter |
| sweep.sh, sum.sh | Sweep runner and survival summary |
| r5.sh | Runner in a clean env |
| rend.sh | Video renderer (wraps stage4/vid4.py) |

## 1. How it works
1. **Target.** The touchdown target is catch.py's LIPM formula: xi_td = p + (xi − p)·e^{ωT_rem}. It is fed to the trained catch skills through the CAT_OBS command slots (no IK).
2. **Margin, phase a (while the push acts).**
   - The target is xi_td + b·unit(xi_td − p), with b = 0.06 m.
   - The landed CMP therefore lies beyond the DCM, so the force line passes outside the CoM and creates a restoring moment.
3. **Phase b (recovery).** catch.py's post-catch capture command brings CMP → DCM → CoM, and the robot stops where it was caught.
4. **Direction from the push (proposal 5 bug fix).** Side vs back is latched from the initial DCM jump (xi − c), not from the running DCM.
   - Back pushes go to G1_180, big back pushes to TB2_140, and side pushes to the new side skill.
   - CFX_R=−0.7 lets side catches through. Front catches are still cancelled.
5. **Side skill (RL, ppo_tc).**
   - Fine-tuned from G1_180 with the GRF/CMP capture and stop terms plus a landing-to-target bonus: w_tgt·exp(−(|foot − target|/6 cm)²).
   - Training is anchored at the init, so it starts from the same skill as the 78 baseline.
   - Run TC2 (w_tgt 4, lr 2e-4), checkpoint model_80.
6. **L/R mirror (tcmirror.py).**
   - The RL skill learned the right-push catch but not the left.
   - For left catches, the same network is evaluated on mirrored observations and catch features, and its action is mirrored back. The mirror maps come from k1 `mirror.build`, the same maps the mirror losses use.

## 2. Margin sweep (BGF2c routing, back catches only, p128 back survivors of 32 shown where informative)

| b | 0.8 | 1.0 | 1.2 | 1.4 |
|---|---|---|---|---|
| BGF2c (b=0.03) | 91 | 78 | 44 (B24) | 16 |
| 0 (land on the DCM) | 81 (B20) | 78 | 38 | 17 |
| 0.06 | 93 | 78 | 46 (B26) | 16 |
| 0.10 | 93 | 78 | 38 | 18 |
| 0.15 | 93 | 78 | 44 | 18 |
| k·\|DCM−CoM\|, k=0.3 / 0.5 | 93 / 91 | 78 | 42 / 43 | 17 |

- Landing exactly on the DCM is clearly worse: at 0.8 m/s back, survivors drop from 32 to 20. This confirms the idea of landing beyond the DCM.
- Any margin from 3 to 15 cm is equivalent up to 1.0 m/s. At 1.2 m/s back, 6 cm is best (26 vs 24), but that is within noise.
- On side pushes the target saturates at DMAX (0.6 m), so the margin has no effect there.
- **Chosen value: b = 0.06 m (fixed).**

## 3. Survival p128, per direction (F/B/L/R, 32 each)

| dv m/s | BGF2c | margin only (b .06) | + RL side skill (TC2 m80) | **TCM (+ mirror)** |
|---|---|---|---|---|
| 0.6 | 122 (32/32/27/31) | 122 (32/32/27/31) | – | **120 (32/32/27/29)** |
| 0.8 | 91 (31/32/13/15) | 93 | 99 (31/32/12/24) | **117 (31/32/29/25)** |
| 1.0 | 78 (29/32/10/7) | 78 | 97 (29/32/9/27) | **119 (29/32/31/27)** |
| 1.2 | 44 (20/24/0/0) | 46 | 55 (20/26/0/9) | **59 (20/26/3/10)** |
| 1.4 | 16 (14/2/0/0) | 16 | – | **18 (16/2/0/0)** |

**Held-out push set (seed 5).** The checkpoint and mirror were chosen on seed 3, so this is an independent check:

| dv m/s | TCM | BGF2c |
|---|---|---|
| 0.8 | 119 (30/32/31/26) | 94 (30/32/14/18) |
| 1.0 | 119 (31/32/29/27) | 76 (31/32/5/8) |
| 1.2 | 62 (22/26/6/8) | 39 (22/16/1/0) |

RL progress at 1.0 m/s (TC2 checkpoints without the mirror):

| Checkpoint | 40 | 60 | 80 | 100 | 120 |
|---|---|---|---|---|---|
| Survivors | 70 | 90 | 97 | 91 | 91 |

- Left pushes stayed at exactly 9 in every checkpoint, including the left-biased run TC3.
- The mirror took left from 9 to 31.

## 4. What the robot does (and hopping)
- **Successful side catch, the learned strategy:**
  1. Within about 0.04 s, the robot throws its weight onto the trail leg. The catch-leg load drops from about 180 N to 0, sometimes with a short flight phase.
  2. The unloaded catch leg goes 0.28 m outward in 0.12 s and lands (880 N peak).
  3. The capture command then stops the robot.
- **Why the left side failed before the mirror:** the catch leg stayed loaded (about 250 N), so it could not lift. The trail leg crossed under instead, and the robot fell. This is the stage-3/4 "loaded lead leg cannot lift" problem, which the right-hand skill solves by unloading first.
- **Hopping at 1.0 m/s:**
  - 28 side survivors (9 left, 19 right) have a both-feet-unloaded phase in the first 0.5 s of the catch. This is a jump-out to the side.
  - Repeated same-leg hops (けんけん) appear in 3 left survivors (4 hops).
  - BGF2c shows none of either.
  - So hopping does appear, mostly as a single hop-out rather than a sustained けんけん.

## 5. Standard checks (TCM config, evw5.py → omni/eval_f1omni.py)
- **Track and long (12 s stop) suites.** Every metric is identical to B2c (stage3/eval/B2c_track.out, B2c_long.out). The only difference is the `legcol` log flag line.
  - Quiet stand: 0 steps, 12.0 W, CoM error 2.9 mm, 0 falls. Straight-knee stand is unchanged, because the stand outputs are identical to B2c.
  - Tracking: side 0.146 / 0.153 m/s, back 0.163 m/s (unchanged).
  - 12 s stop tests (shift/back/side/fwd stop): 0 falls, stepping in the last 2 s = 0 (unchanged).
  - This is expected: no catch triggers in these tests, so the stage-5 code is inactive.
- **Push 10 s (32 robots, eval_f1omni, the B2c_plong protocol):**

  | dv m/s | TCM | B2c |
  |---|---|---|
  | 0.4 | 32 | 32 |
  | 0.6 | 31 | 32 |
  | 0.8 | 31 | 26 |

  Stepping in the last 1 s at 0.8 m/s: 5 % (TCM) vs 0 % (B2c).
- **12 s after a p128 push** (rec5 --T 12):

  | dv m/s | Survivors | Late falls after 6.5 s | Stepping in last 1 s | BGF2c 12 s |
  |---|---|---|---|---|
  | 1.0 | 117/128 | 1 | 5.6 % of robot-time (10 robots: 6 back, 4 side) | 75/128, stepping 2.1 % |
  | 0.8 | 116/128 | 1 | 2.8 % | 92/128, stepping 1.1 % |

  At 1.0 m/s the median final CoM speed is 0.001 m/s, so the robots stop where caught. The few that still step are mostly the extra survivors that BGF2c would have lost.
- **Walk-off** (stage3/walkoff.py, dv 1.0, 64 robots): TCM 58 survived vs B2c 37.
  - At the walk command 59 robots are alive, and 1 back robot falls during the walk-off (B2c: 0 walk-off falls).
  - Walk-off speeds are fine: fwd 0.37, back −0.21, side +0.19 / −0.18 m/s.
  - Quiet power before the command: 27.9 W vs 31.5 W. Knee at the command: 12.2° vs 12.4°.
- **Torque** (trq5.py records the torque the motors actually deliver after the maker limiter; p128 at 0.6/0.8/1.0, all 128 robots):
  - Applied peaks reach the cap of 72.6 Nm on hip, knee and ankle pitch during hard catches, and never exceed it. This is the same in BGF2c.
  - The motorised ankle roll is 0 Nm, since the ankle roll is the passive spring (cap 30 Nm).
  - The PD demand saturates the cap in both configurations (sat_frac 0.5–1.5 % in the push evals).
  - So torque stays within the maker limits, but catches run at the limit.

## 6. Videos (0.25×, front view, ffprobe: 1100×720, 50 fps, 801 frames, 16.02 s = sim 1.0–5.0 s)
- Left push 1.0 m/s, robot 95 (near-pure side push, +0.02 rad). This is typical: 22 of 32 left robots are BGF2c-fall / TCM-survive.
  - `stage5/media/tcm_left1.0_r95_front.mp4`: TCM stands.
  - `stage5/media/bgf2c_left1.0_r95_front.mp4`: BGF2c falls at about 3 s.
  - `stage5/media/cmp_left1.0_r95_bgf2c_vs_tcm.mp4`: side by side (1760×576, 16.02 s).
- Right push 1.0 m/s, robot 100 (−0.01 rad). Typical: 25 of 32 right robots are BGF2c-fall / TCM-survive.
  - `stage5/media/tcm_right1.0_r100_front.mp4`
  - `stage5/media/bgf2c_right1.0_r100_front.mp4`
  - `stage5/media/cmp_right1.0_r100_bgf2c_vs_tcm.mp4`
- Overlay note: the green X is the computed touchdown target (the vid4 legend still says "IK catch"), the yellow X is the DCM, and the red dot is the CoM.

## 7. Open issues / next proposals
1. **Retrain the side skill with a mirror-symmetry loss** (as in ppo_cat / ppo_f1omni), instead of mirroring at eval time. This gives one symmetric network, and the remaining right-side 0.6 m/s losses may go away.
2. **Gate the side skill by push size**, e.g. use it only when the initial |DCM jump| exceeds a threshold. This would recover the 2 lost 0.6 m/s right pushes (robots 99 and 115, both lost via the side skill).
3. **Lingering stepping after big catches** (5.6 % at 12 s). Add the stop/quiet term on the post-catch window to the side and back skills, or hand over to gfreeze earlier.
4. **1.2–1.4 m/s side pushes** are still ≤10/32. Options:
   - Allow a second catch (re-step / けんけん). T5_COOL exists, and TC1 trained with it but was not better.
   - Train on 1.0–1.4 m/s.
   - Use a larger DMAX once torque allows. Catches already hit the 72.6 Nm cap, so the gain is limited without more torque.
5. **Merge the 1.2 m/s back gain** (margin b=0.06: +2, noise-level) only if a larger test confirms it.
