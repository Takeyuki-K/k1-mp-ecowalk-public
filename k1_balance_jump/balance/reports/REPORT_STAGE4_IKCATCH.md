# Stage 4: IK catch (computed DCM foot target + leg IK + RL only on the redundancy): result = PLATEAU, target not reached

Code: balance/stage4/ (ikcatch.py, kin4.py, ikrl.py, ppo_ikc.py, rec4.py, verify1.py, ikstats.py, ikstats2.py, evw.py, vid4.py).
No git writes. All numbers: p128 protocol (push_set seed 3, 4 dirs x 32, +-0.35 rad, push 2.0-2.5 s, 6.5 s), LEGCOL=0 harness.

## 1. Formula checks (Step 1)
| check | result |
|---|---|
| DCM prediction, 0.1 s ahead (LIPM, CMP/CoP fixed) | median error 2-7 cm. Good. |
| DCM prediction, 0.3 s ahead (one swing) | constant-CMP LIPM over-predicts: 15-46 cm error at 0.6-1.4 m/s. Best = CoP saturated at the sole edge (10-28 cm). Used in the target, with retargeting during the swing. |
| computed target vs BGF2c real steps | BGF2c side survivors do NOT land on the DCM (27 cm away at 1.0 m/s). They cross the unloaded leg ~0.5 m and keep stepping (multi-step), keeping CoM height. |
| IK accuracy (4 DOF ankle point, human ranges) | random reachable targets: median 0.03 mm, 88 % < 1 cm (the rest are range clamps). |
| IK reach from the straight-knee stand | < 1 cm error only up to 0.25 m step (pelvis drop 4-8 cm); 0.35 m needs 8-12 cm drop; 0.45 m unreachable. |
| joint speed (Jacobian, min-jerk Ts 0.25 s, 5 cm lift) | peak 18-24 rad/s (limit 11.5): lift-off from a straight knee is near-singular. 8-24 % of the swing is over the limit. |
| torque on the landed leg | <= 72.6 Nm up to 0.25 m; 79-122 Nm at >= 0.35 m forward/outward = over the maker cap. |
Conclusion: the formulas are right, but the feasible one-step catch is only ~0.25-0.35 m, while a 1.0 m/s side push needs ~0.5 m+ (the DCM is already 0.25 m out at 20 ms and keeps moving).

## 2. Survival (survivors /128, F/B/L/R)
| push m/s | BGF2c | IK catch, scripted (no RL) | IK catch + RL (K5 ep60) |
|---|---|---|---|
| 0.6 | 122 (32/32/27/31) | 108 (32/32/25/19) | - |
| 0.8 | 91 (31/32/13/15) | 69 (31/26/12/0) | 71 (31/26/10/4) |
| 1.0 | **78 (29/32/10/7)** | 59 (29/23/7/0) | **58 (29/24/5/0)** (K6: 57) |
| 1.2 | 41 (21/20/0/0) | 25 (21/4/0/0) | - |
| 1.4 | 16 (14/2/0/0) | 14 (14/0/0/0) | - |
Target was >= 102 at 1.0. Not reached; the new method is worse than BGF2c.
- Robots the IK catch takes over on side pushes: 0 survivors at 0.8, 1.0, and 1.2 m/s (57/57 and 64/64 triggered at 1.0/1.2 all fell).
  The only wins over BGF2c were 3 right pushes at 1.0 (robots 107/119/122, straight crossover path).
- Back is worse because the lateral rule also fires during BGF2c's own back catch (the DCM goes sideways) and IK takes over mid-step.
- The RL (style Ts/h/hip-yaw null space/landing ankle kp/pelvis drop + small stance residual; 6 runs, up to 67 episodes x 64 robots)
  stayed flat at every setting. With no IK-handled success at all, there was no learning signal.

## 3. Standard checks with the IK catch ON: unchanged (identical to BGF2c, IK never fires in normal use)
- Stand: 0 steps, err 3 mm, 12.0 W.
- Sideways tracking: left .146, right .153; back .163 m/s.
- 12 s tests: 0 falls, stepping in the last 2 s 0 (shift0.3 .55 = same as BGF2c).

## 4. Why it fails (evidence from traces)
1. **Single support with the passive ankle-roll spring (20 Nm/rad):**
   - Lifting a foot without a weight shift tips the body over the stance foot (needs ~240 Nm/rad).
   - Pelvis 0.794 -> 0.713 m in 0.2 s even with the stance knee commanded straight (dbg_hz).
   - The policy's stance leg (BGF2c) never learned to carry the body while another controller moves the other leg.
2. **Reach and speed (layer b binds):** from straight knees, a 0.45-0.6 m crossing step is out of the human-range IK and needs > 11.5 rad/s. The swing lands 0.30-0.35 s after the push versus BGF2c's ~0.2 s, often unloaded (foot hovering).
3. **The DCM keeps running** (CoM drops, body rolls): at touchdown it is 15-20 cm beyond the new foot. A second step is always needed, and it starts late.

## 5. Proposals (concrete)
1. **Weight-shift-first phase before lift (≈60-80 ms):**
   - Stance-ankle pitch and hip roll drive the CoP/CoM toward the stance foot, then lift.
   - Or make the ankle roll an active motor (QC060 30 Nm) during a catch only: the spring cannot hold single support.
2. **Bent-knee "ready" posture during a catch:** knee ~0.3-0.4 rad at trigger.
   - Removes the straight-knee singularity: qd peak 18-24 -> within 11.5 rad/s.
   - Gives 8-12 cm of pelvis-drop reach, so 0.35-0.45 m steps become feasible.
   - It costs torque only during the catch, so the quiet stand keeps straight knees.
3. **Plan a 2-step sequence for side pushes from the start** (crossover then out-step, as BGF2c survivors do), with N-step capturability instead of 1-step LIPM + margin.
   - Targets come from the edge-CoP model.
   - Step 2 starts on load, not on timeout.
4. **Use the computed target as the INPUT of BGF2c's trained catch/crab skills** (cat_D / crab target) instead of replacing them with IK.
   - The physics-computed target stays non-learned.
   - Stance support and leg dynamics stay with the policy that knows them.
   - RL then fine-tunes only tracking of the given target (reward = touchdown error + DCM captured).
5. **Trigger only for true lateral pushes** (direction at the push, not the running DCM). This stops IK from hijacking back catches (-9 to -16 robots at 1.0-1.2).

## 6. Videos (0.25x, ffprobe 1100x720, 901 frames, 18.02 s)
- stage4/media/ikc_right1.0_r119_front.mp4, ikc_right1.0_r119_side.mp4: IK crossover + second step, survives.
- stage4/media/bgf2c_right1.0_r119_front.mp4: same push, BGF2c falls.
(Robot 119 is one of only 3 cases where the IK catch beats BGF2c. It is not representative.)
