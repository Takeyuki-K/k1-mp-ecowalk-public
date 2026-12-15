# Stage 2 round 2: catch-step skill, arms, 0.8 m/s, pose switch (2026-12-06 JST)

Base: FIN (straight-leg stand, knee 10°). No git writes. Public repo untouched (runtime patches only). Max 4 jobs.

## Best version: FINC11
FIN + learned catch-step skill `stage2/runs/C11_160_keep.pt` (CatchNet = omni actor + zero-init delta MLP,
PPO on back/side pushes, switched in by the fall predictor p_fall > 0.7, back-direction only).
Env: `CAT=1 CAT_OBS=1 CAT_TRIGANY=1 CAT_THR=.7 CAT_GAIN=1.3 CAT_POST=2.5 CAT_DIR=back CAT_SKILL=runs/C11_160_keep.pt` + fin_env.sh, `runp2.py`.

### Push survival (32 robots, standard eval, 6.5 s)
| dv m/s | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 | 1.6 |
|---|---|---|---|---|---|---|---|---|
| H7 (bent stand) | 32 | 32 | 22 | 16 | 13 | 7 | 2 | 0 |
| FIN | 32 | 31 | 23 | 12 | 13 | 6 | 3 | 0 |
| FINC7 (catch C7_220) | 32 | 31 | 28 | 12 | 13 | 7 | 3 | 0 |
| FINC9 (catch C9_200) | 32 | 31 | 30 | 15 | 13 | 6 | 3 | 0 |
| **FINC11** | 32 | 31 | **31** | **18** | 13 | 7 | 3 | 0 |

Back pushes only: 0.6 m/s 0/8 -> 8/8, 0.8 m/s 0/8 -> 6/8.

### Robust 0.8 m/s test (isolated, 128 robots = 32 per direction)
| model | total | front | back | left | right |
|---|---|---|---|---|---|
| FIN | 52 | 25 | 0 | 17 | 10 |
| C7_220 | 51 | 25 | 0 | 17 | 9 |
| C9_300 | 66 | 25 | 15 | 17 | 9 |
| C11_160 (catch on back+side) | 67 | 26 | 28 | 11 | 2 |
| **C11_160, back only** | **78** (=19.5/32) | 25 | 27 | 17 | 9 |
At 0.6 m/s (128): FIN 88 -> C7 106. Target >= 16/32 at 0.8: met (18/32 standard, 19.5/32 robust; 10 s plong 16/32 vs FIN 12).

### Constraints check (FINC11 vs FIN)
- Quiet stand 20 s: 0 steps, 12 W, straight knee (same as FIN).
- All 12 s stop tests: stepping in last 2 s = 0 (same as FIN).
- Speed tracking unchanged: fwd 0.20/0.36/0.51, side 0.18-0.19, back 0.17 m/s.
- Maker limits are hard clips (QC080 72.6 / QC060 30 Nm); time at limit 4.7 % at 0.8 m/s (FIN 3.7 %).

## (2) Arm stiffness for hand support
Same falls, protective arms + squat, arm stiffness scale KF 1/4/8 (torque still <= 30 Nm):
| fall | head impact KF1 | KF4 | KF8 | hands first KF1/4/8 |
|---|---|---|---|---|
| back 1.2 | 4.38 | 4.40 | 4.49 | 0/0/0 |
| front 1.6 | 3.77 | 3.67 | 3.81 | 0.94/1.0/1.0 |
| side 1.4 | 4.38 | 4.30 | 4.44 | 0.12/0.06/0.19 |
No effect: the 30 Nm shoulder cannot carry the falling trunk, whatever the gain. Squat (lower CoM) is what lowers trunk impact (front 2.7 -> 2.3, side 3.0 -> 2.3 m/s). Arm-gain randomization in training not pursued.

## (4) Learned pose switch
Tried crouch-when-p_fall > PF (predictor decides). Looked like +5 at 0.8 in a multi-speed screen, but isolated runs were identical robot-by-robot: p_fall rises at the same moment as the existing ICP > 2 cm trigger, so it adds nothing. The 17-vs-14 difference was carry-over between speed blocks (eval noise about ±3/32 at 0.8). Switch stays rule-based (FIN). Not solved.

## Remaining issues (honest)
- Back pushes >= 1.0 m/s: still 0-1/16. Side catching with the skill hurts (right 2/32), so the skill is used for back only.
- Lateral pushes answered by a crossover step with the unloaded leg; right side 9-10/32 at 0.8 (left 17). Not fixed.
- After big pushes stepping lasts long: in 10 s tests 81 % still stepping in the last 1 s at 0.8 m/s (FIN 75 %). Quiet/stop tests are fine.
- Pose switch not learned (see above).
- Eval noise ±3/32; robust 128-robot numbers given for 0.8.

## Files
- stage2/catchskill.py, ppo_catch.py (--init added), catch.py (CAT_DIR none/nofront), launchc.sh, evfull.sh, p128.sh, ps.sh, dbgside.py
- runs: C6-C11 (C11_160_keep.pt best), eval/FINC7, FINC9, FINC11, *_128.out, fall_H{1,4,8}s.out
- videos (0.25x): stage2/media/r2/back06_fin_side.mp4 (FIN falls), back06_catch_side.mp4 (C9 catch), back08_catch_side.mp4 (C11 catch, 0.8 m/s)
