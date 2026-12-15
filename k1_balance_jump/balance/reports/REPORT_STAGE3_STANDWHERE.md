# Stage 3, step 1 (t70u): stop where captured, any walkable stance — interim report (2026-12-06 ~16:45 JST)

No git writes. Runtime patches only (public repo untouched).

## Method (stage3/gfreeze.py, on top of GF180 = FINC11 + GRF/CMP catch G1_180 + gs11 capture)
- Freeze entry: robot captured by gs11 (DCM inside soles, |L| small, |v_CoM| < 0.25 m/s for 0.15 s), DCM margin > 4 cm, CoM speed low,
  and the stance is *walkable*: |dx| < 15 cm, foot separation not < nominal - 5 cm, yaw difference small. Feet are NOT re-aligned.
- While frozen: gait ends at once; the stand pose is reshaped by IK to the current foot placement (blended with the pre-flex pose,
  so knees stay straight when quiet); CoM target = support centre.
- Release: velocity command / target change / DCM margin drops > 5 cm since freeze / fall predictor / catch skill.
  On release by drift or a new command: 0.4 s pre-flex, then 0.8 s in-place steps (less-loaded leg first; each leg's stance offset
  removed only while it swings), then normal walking.
- Env: `stage3/fz5_env.txt` (FZ5).

## Results (128 robots per speed, back/front/left/right 32 each)
| push | survived GF180 → FZ5 | steps after push | robots stepping 3–6 s after push | P after push | knee |
|---|---|---|---|---|---|
| 0.6 m/s | 115*/121 → 121 | 8.6 → 7.3 | 86% → 55% | 37 → 39 W | 21.5 → 15.9° |
| 0.8 m/s | 87 → 87 | 8.4 → 6.0 | 72% → 23% | 35 → 29 W | 21.4 → 12.9° |
| 1.0 m/s | 66 → 66 | 9.2 → 6.7 | 91% → 42% | 40 → 32 W | 20.4 → 14.1° |
| 1.2 m/s | 19 → 20 | 9.5 → 9.8 | 100% → 95% | 34 → 37 W | 19.6 → 20.5° |
(*walk-off test base 115; standard p128 121.)

Walk-off (command 8 s after the push, 0.3 fwd / -0.15 back / ±0.15 side): falls GF180 6/0/1/1 (0.6/0.8/1.0/1.2) → FZ5 0/0/0/0.
Measured walk-off speed: fwd 0.31–0.34, back -0.18/-0.19 (GF180 -0.13/-0.15), side ±0.13–0.16.

Standard eval (FZ5 vs GF180):
- p128 survived 0.6/0.8/1.0 = 121/87/69 (same). Stepping in last 1 s at 6.5 s: 45/21/19% (GF180 68/56/63%).
- 0.8 m/s, 10 s: 87 survived, still stepping in last 1 s: 5.0% (GF180 6.9%, FINC11 75%), steps after push 6.2 (8.6).
- Quiet stand 20 s: 0 steps, 12 W, knee 10°. Tracking (fwd .2/.35/.5, side/back .15) and 12 s stop tests identical to GF180, 0 falls.
- push 32 robots 0.2–1.6: 32/31/31/24/15/4/2/0.

## Videos
- `stage3/media/back08_standwhere_walkoff_side.mp4` (FZ5: back 0.8 push → stands where caught, feet not aligned → back-walk command at 8 s)
- `stage3/media/back08_GF180_walkoff_side.mp4` (GF180 for comparison: keeps stepping to re-align)

## Limits
- 1.2 m/s back pushes still all fail (step 3, two-step catch, later).
- Sideways pushes unchanged (step 2: crab walk first).
