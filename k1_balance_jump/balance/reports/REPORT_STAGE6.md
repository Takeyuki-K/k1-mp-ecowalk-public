# Stage 6: the 4 Stage-5 proposals, applied in order and cumulatively (12/11 JST, t81u "まとめて順に試して！トルクは守って！")

## Final configuration "F6"
- **Configuration.** `stage6/final_env.txt`, layered on BGF2c:
  ```
  T5=1 T5_B=0.06 CFX_R=-0.7 T5_MIR=1 T6_GATE=0.13 CAT_SKILL_SIDE=stage5/runs/TC2/model_80.pt T6_SBIG=stage6/runs/S4b/model_100.pt
  ```
  - All of it is runtime patches in stage6/. No git writes.
  - The ankle-roll spring is unchanged (K20/D0.3). There is no motorised ankle roll and no knee change.
- **Step summary.** Step 2 (gate) and step 4 (big-push side skill with hop-outs) were kept. Steps 1 and 3 were reverted.
- **Survival (p128).**

  | dv m/s | TCM | F6 |
  |---|---|---|
  | 1.2 | 59 | **106** |
  | 1.4 | 18 | **50** |
  | 0.6 | 120 | 122 |
  | 1.0 | 119 | 118 (noise) |

  - The held-out push set (seed 5) confirms it: 1.2 m/s 108 vs 57, 1.4 m/s 54 vs 17.
- **Checks.** The standard checks are identical to B2c. Applied torque never exceeds the maker caps.

## Per-step results (p128 seed 3, F/B/L/R = 32 each; 12 s = survivors / stepping fraction in the last 1 s)

| Step | Config | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 | 12 s @1.0 | Decision |
|---|---|---|---|---|---|---|---|---|
| base | TCM (stage 5) | 120 (32/32/27/29) | 117 | 119 (29/32/31/27) | 59 (20/26/3/10) | 18 | 117 / 5.6 % | – |
| 1a | Symmetry-loss side skill, no runtime mirror (S1a m100) | – | 120 | 97 (L11/R25) | 55 | – | – | reverted |
| 1b | Canonical-frame (mirrored-episode) training, S1d m80 + mirror | – | 106 | 112 | 86 | – | – | reverted as the main skill (reused in step 4) |
| 2 | TCM + gate T6_GATE=0.13 (G2) | **122 (32/32/27/31)** | 117 | 119 | 59 | 16 | 118 / 5.6 % | **kept** |
| 3a | G2 + side skill with stop terms (S3a m60) | – | 121 | 114 (R22) | – | – | 114 / 7.3 % | reverted |
| 3b | G2 + back skill with stop terms (S3b m40) | – | 116 | 118 | – | – | 118 / 4.7 % (noise) | reverted |
| 4a | G2 + big-push side skill S1d m100 (G4) | 122 | 117 | 118 | 89 | 21 | 117 / 5.6 % | superseded |
| 4b | G2 + big-push side skill S4b m100 (**F6**) | **122** | **117** | **118** | **106 (21/26/28/31)** | **50 (14/2/24/10)** | 117 / 5.6 % | **kept = final** |

Held-out push set (PSEED=5):

| dv m/s | F6 | TCM (rerun) |
|---|---|---|
| 0.6 | 126 | 125 |
| 0.8 | 117 | 116 |
| 1.0 | 114 | 115 |
| 1.2 | 108 | 57 |
| 1.4 | 54 | 17 |

Run-to-run noise (same config, rerun) is about ±3 robots.

### Step 1: symmetric training (reverted; runtime mirror kept)
- **Symmetry loss (ppo6 `--w_sym` 1/3/10).** The asymmetry loss fell from 0.30 to 0.05, but the network's own left catch at 1.0 m/s stayed at 9–11 of 32. The right catch also degraded (R 27 → 12–25, or 0 with w_sym 10).
- **The same S1a network with the runtime mirror** gets L31. So the right-hand behaviour is fine, and the symmetry loss simply does not transfer it.
- **Canonical-frame training (`--mir_roll`).** Left catches are mirrored in and out during the rollout, so a single skill learns from both sides. It drifted toward big pushes: 0.8 = 106 and 1.0 = 112, both worse, but 1.2 = 86. That made it the seed for step 4.
- **Conclusion:** keep TC2 m80 with runtime mirroring for normal pushes.

### Step 2: gate (kept)
- **Rule.** tcatch `T6_GATE=0.13`: the first side catch of an episode is cancelled when |DCM − CoM| < 0.13 m at the trigger. The robot then keeps BGF2c's natural recovery.
- **Why it works.** The two robots lost at 0.6 m/s triggered at 0.11 m, while 0.8 m/s side catches trigger at ≥ 0.15 m.
- **Result.** 0.6 m/s goes from 120 to 122, the same as BGF2c. 0.8 and 1.0 are unchanged.
- **Detail.** Gating every catch, not just the first, cost 2 at 1.0 m/s because re-catches got gated.

### Step 3: stop-and-stand (reverted; not solved by reward)
- **Training.** ppo6 terms:
  - `--w_q`: stepping after touchdown.
  - `--w_v`: |v_CoM|.
  - `--w_stop`: stepping fraction in the last 2 s, with 9 s episodes.
- **Side skill (S3a).** At 0.8 m/s, stepping dropped to 0.9–2.5 %. At 1.0 m/s it did not (5.1–7.3 %), and right-side catches dropped (26 → 18–22).
- **Back skill (S3b).** Within noise.
- **Diagnosis** (robots 36/53, 1.0 m/s back push):
  1. They are caught, re-anchored (CoM target = CoM) and frozen by gfreeze, standing still at v ≈ 0.02 m/s.
  2. The CoM then creeps about 1 cm/s toward the edge of the frozen, irregular stance for about 4 s.
  3. At about 10.5 s the DCM leaves the soles, gfreeze releases, and the robot stumbles forward at about 0.5 m/s.
- So the lingering stepping comes from an unstable post-catch stance, not from the catch reward.
- A rule that re-anchors when standing still (stopfix.py, T6_QA) had no effect, because these robots are already re-anchored.
- See proposal 1.

### Step 4: re-step / hop for 1.2–1.4 m/s side pushes (kept)
- **Big-push side skill.** tcmirror `T6_SBIG`: a second side skill is used when |DCM − CoM| > 0.235 m at the trigger.
  - Separation is clean: 1.0 m/s triggers at 0.207–0.216, 1.2 m/s at 0.25–0.26, 1.4 m/s at 0.30.
  - The choice is latched per catch, and it is mirrored for left pushes like the normal skill.
- **Training.** Canonical-frame training from S1d m100 on 1.0–1.5 m/s side pushes (S4b), with the landing-to-target reward and margin b = 0.06 m.
- **Progress by checkpoint:**

  | Checkpoint | 1.2 m/s | 1.4 m/s |
  |---|---|---|
  | m20 | 102 | 25 |
  | m40 | 107 | 41 |
  | m60 | 105 | 46 |
  | m80 | 105 | 47 |
  | **m100** | **105** | **48** |
  | m120 | 103 | 50 |

  Training plateaued here.
- **Re-step with a short cool-down** (S4a, T5_COOL 0.05, which allows an immediate second catch): 1.2 = 72, worse. Dropped.
- **How it survives (side survivors):**

  | dv | Side survivors | Flight phase (hop-out on the loaded leg) | Same-leg hop (けんけん) | Second catch |
  |---|---|---|---|---|
  | 1.2 | 58 | 28 | 5 | 2 |
  | 1.4 | 32 | all 32 | 8 | 7 |
- **Margin idea, measured** (1.2 m/s side survivors, in the push direction):
  - First 0.3 s after the catch foot lands: CMP − CoM = +0.151 m (DCM − CoM = +0.145). The GRF line passes outside the CoM on the push side, which gives the counter-moment.
  - 1.5–2.5 s later: CMP − CoM = −0.015 m, so it is back at the CoM during recovery.

## Standard checks (F6, evw5 → omni/eval_f1omni.py, cmp6.py)
- **Track and long suites.** Identical to B2c on every metric.
  - Quiet stand: 0 steps, 12.0 W, 0 falls. Straight knees are unchanged, since the stand outputs are identical.
  - Tracking: side 0.146 / 0.153 m/s, back 0.163 m/s.
  - 12 s stop tests: 0 falls. Stepping in the last 2 s is 0 except shift0.3_12s at 0.55, which is identical to B2c.
- **Push 10 s (32 robots), 0.4/0.6/0.8 m/s:**

  | Config | Survivors | Stepping in last 1 s |
  |---|---|---|
  | F6 | 32 / 32 / 31 | 1.8 / 3.6 / 5.2 % |
  | TCM | 32 / 31 / 31 | – |
  | B2c | 32 / 32 / 26 | – |
- **12 s after a p128 push:**

  | dv | Survivors | Late falls | Stepping in last 1 s | Robots still stepping | Median final speed |
  |---|---|---|---|---|---|
  | 1.0 | 117 | 1 | 5.6 % | 10 | 0.001 m/s |
  | 0.8 | 116 | 1 | 2.8 % | 5 | 0.000 m/s |

  - BGF2c: 75 and 92 survivors, with 2.1 and 1.1 % stepping.
- **Walk-off** (dv 1.0, 64 robots): F6 58 vs B2c 37. One back robot falls during the walk-off, the same as TCM.

## Torque (trq5.py: torque the motors actually deliver, after the maker limiter)
- **Never above the caps.** QC080 joints (hip pitch/roll/yaw, knee, ankle pitch) peak at ≤ 72.6 Nm. The motorised ankle roll is 0 Nm, because the ankle roll is the passive spring (cap 30 Nm).
- **Survivors only, F6, joint order L hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll | R same:**

  | dv | Measure | Left leg | Right leg |
  |---|---|---|---|
  | 1.0 | max | 72.6 72.6 43.1 72.6 72.6 0 | 72.6 72.6 62.0 72.6 72.6 0 |
  | 1.0 | median robot | 49.1 70.9 20.6 56.5 44.0 0 | 54.1 72.6 21.8 59.0 48.2 0 |
  | 1.0 | time at cap | ≤ 0.76 % per joint | |
  | 1.2 | max | 72.6 on all QC080 joints except yaw | |
  | 1.2 | median robot | 52.7 72.6 26.4 72.6 46.9 0 | 59.6 72.6 28.7 72.6 57.4 0 |
  | 1.2 | time at cap | ≤ 1.1 % (hip roll, knee) | |

- **Margin.** None on hip roll and knee during hard side catches: they touch the 72.6 Nm cap for up to about 1 % of the time. Hip yaw has 10–30 Nm of margin, and ankle pitch has margin in the median robot. Quiet stand is about 12 W.
- **Interpretation.** 1.4 m/s side pushes are torque-limited: the hop-out needs hip roll and knee at the cap. More reach needs more torque than the maker allows, so I did not exceed the limits; the remaining failures are partly a torque limit.
- **Demand.** The PD demand exceeds the caps before limiting in both TCM and F6 (peaks of 130–800 Nm). The limiter clips it, as in all earlier stages.

## Videos (0.25×, front view, sim 1.0–5.0 s → 16 s; ffprobe-checked, see below)
- `stage6/media/final_left1.2_r95_front.mp4` and `stage6/media/tcm_left1.2_r95_front.mp4`: left 1.2 m/s push, robot 95 (near-pure side push). TCM falls; F6 hops out and stands.
- `stage6/media/final_right1.2_r100_front.mp4` and `stage6/media/tcm_right1.2_r100_front.mp4`: right 1.2 m/s push, robot 100.
- `stage6/media/cmp_left1.2_r95_tcm_vs_final.mp4` and `stage6/media/cmp_right1.2_r100_tcm_vs_final.mp4`: side by side, TCM on the left and F6 on the right.
- These are typical: 25 of 32 left and 21 of 32 right robots at 1.2 m/s are TCM-fall / F6-survive.

## Weak points
1. **Lingering stepping after big back catches** (5.6 % at 12 s after a 1.0 m/s push; BGF2c 2.1 %), plus 1 walk-off fall (back). The cause is the frozen post-catch stance creeping and then releasing. The catch reward does not fix it.
2. **1.4 m/s:** 50/128.
   - Back is 2/32 and front 14/32. Step 4 only covered side pushes.
   - Sides are 24/10, limited by hip-roll and knee torque at the cap.
3. **Right side at 1.4 m/s** is weaker than left (10 vs 24), even though one network serves both via the mirror. The trigger timing and gait phase at the push differ between sides.
4. **Three side skills** (normal, big, mirrored) replace one symmetric network. Symmetry-loss training failed to transfer the catch.

## Next proposals
1. **Post-catch stance stabilisation (rule).** After gfreeze re-anchors, take one small settling step that brings the feet under the CoM within 1 s, or re-freeze with a wider stance, instead of creeping until release. Evaluate on the 12 s and walk-off tests.
2. **Big-push back skill.** Back 1.4 m/s is 2/32. Apply the step-4 recipe to the back catch: a second back skill switched by DCM jump, with a hop-out or long step.
3. **Torque-aware landing target.** Cap the computed target by the reachable distance at 72.6 Nm (hip roll and knee), so the skill does not ask for unreachable steps at 1.4 m/s.
4. **Single symmetric skill.** Retrain one network fully in the canonical frame across all push sizes (normal + big). Step 1b showed it learns, but it needs the 0.8–1.0 m/s performance kept, e.g. a KL anchor to TC2 m80 on 0.6–1.0 m/s pushes.
5. **Ankle 6-axis F/T sensor test** (deferred from stage 5): run F6 with CoP/GRF estimated from simulated ankle F/T, with noise and delay.

## Code (stage6/)
| File | What it does |
|---|---|
| tcatch.py | + `T6_GATE` / `T6_GFIRST` gate, `t6_big` latch, stopfix hook |
| tcmirror.py | + `T6_SBIG` big-push side-skill switch (`SideSwitch`) |
| ppo6.py | `--w_sym`, `--mir_roll`, `--pleft`, stop terms `--w_q` / `--w_v` / `--w_stop` / `--stop_win` |
| stopfix.py | `T6_QA`; tested, not used |
| trq5.py | + per-robot peaks and time at cap |
| evalall.sh | Full eval set |
| cmp6.py | Summary of the full eval set |
| step12.py | 12 s stepping summary |
| evbig.sh | Checkpoint evals for the big-push skill |

- Runs: `runs/S1a`–`S1d`, `S3a`, `S3b`, `S4a`, `S4b` (final: `S4b/model_100.pt`).
- Outputs: `out/`.
