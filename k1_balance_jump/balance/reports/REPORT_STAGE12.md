# Stage 12: pre-exit grf_arm trigger + absolute lateral-target clamp + tighter GRF finetune (t93u), 13/12 JST

**Verdict: F12 kept, with a robustness caveat.**
F12 = F11 + left big-side net `runs/UL_20.pt` + right big-side net `runs/UF_20.pt` (`final_env.txt`). Both were fine-tuned with a stronger GRF counter-moment term and a tighter recovery grf_arm / pelvis-height term.
- The pre-exit grf_arm trigger was **REJECTED**.
- The absolute lateral-target clamp was **REJECTED**.
- No git writes.

## Part 1: grf_arm onset (F11; `onset.py`, `out/onset_F11.txt`, `armlog.py`)
| state | grf_arm |
|---|---|
| quiet stand (128 robots, 1.3 s) | p50 0.04, p99 0.33, max 0.33 mm; DCM never out; \|DCM-CoM\| <= 0.8 mm |
| standard tests, standing / shifting (no gait) | p99 13-21 mm, max 31 mm (track) / 264 mm (12 s long tests, during shifts) |
| walking (gait on) | p50 18-22, p90 68-75, p99 130-140, max 270 mm |
| push tick (first 20 ms) | 120-350 mm for every push 0.6-1.4 m/s |

When "out" fires and when the catch starts after the push (median):
- **0.6 side** (L/R): out at 220 / 160 ms, while grf_arm > 60 mm already at 0 ms. This is the only case where grf_arm leads, by **160-220 ms**. The catch starts at 740 ms in 1 robot, never in the rest (p_fall stays low).
- **All F/B pushes and every side push >= 0.8 m/s**: out fires at 0 ms and the catch at 20 ms. The push is an instant velocity change, so the DCM is already outside the support at the first tick, and grf_arm cannot fire earlier than that.
- A pure grf_arm threshold cannot separate pushes from walking (walking p99 is 140 mm) or from commanded shifts (max 264 mm). A guard is required: no velocity command, no catch running, \|DCM-CoM\| > 8 cm, 2 consecutive ticks.

## Part 2
### Pre-exit grf_arm catch trigger (`armtrig.py`)
The catch may start when grf_arm > T for N ticks, bypassing out and the p_fall threshold.

| variant | 0.6 / 0.8 / 1.0 / 1.2 / 1.4 (seed 3) |
|---|---|
| F11 | 121 / 119 / 118 / 122 / 108 |
| A1: 60 mm x2, \|ic\| > .08, bypass p_fall | 113 / 116 / **102** / 121 / 106 |
| A3: same, bypass only while out is false | 118 / 111 / 109 / 121 / 105 |
| A2: 40 mm x1 | killed (job limit) |

-> **REJECTED.** It hurts 0.6-1.0 m/s. It mostly fires during the post-catch recovery (where grf_arm is 70-150 mm), which starts extra catch steps. At 0.6 m/s side it still did not start a catch: the side-direction gate (CAT_THRS) blocks it.

### Absolute lateral landing clamp (`sidecap.py` T12_TRAVEL; reward w_tgt to the clamped target)
- Swing foot travel from lift-off capped at 0.25 m: right-push training survival 0.00 at ep 25.
- Capped at 0.32 m: 0.07 / 0.01 at ep 13.
- -> **REJECTED.** Physically, a 1.4 m/s lateral push needs about v/w0 = 1.4/3.5 = **0.40 m** of lateral capture. A 0.25-0.32 m first step plus the other-leg re-step cannot absorb that within one swing of about 0.2 s. The observed 0.44-0.45 m reach is close to the physical minimum.

### Kept: GRF-tight side finetunes
- UF: right-only, from TA_20. UL: left-only, from TB_20.
- F11 env (cap .25, side multi-step), w_cm 1.0, w_arm 1.5, h1 .76, ep 20.
- Seed 3, both nets: 1.2 123, 1.4 122 (31/31/31/29). Right net only: 1.4 119.

## F11 vs F12 (survivors; F/B/L/R)
| seed | dv | F11 | F12 |
|---|---|---|---|
| 3 | 0.6 | 121 (32/32/26/31) | 121 (32/32/26/31) |
| 3 | 0.8 | 119 (32/32/30/25) | 119 (32/32/30/25) |
| 3 | 1.0 | 118 (29/32/31/26) | 118 (29/32/31/26) |
| 3 | 1.2 | 122 (32/31/28/31) | 122 (32/31/28/31) |
| 3 | 1.4 | 108 (31/30/26/21) | **122 (31/30/31/30)** |
| 5 | 0.6 | 123 (32/32/27/32) | 123 (32/32/27/32) |
| 5 | 0.8 | 116 (30/32/30/24) | 116 (30/32/30/24) |
| 5 | 1.0 | 116 (31/32/29/24) | 115 (31/32/28/24) |
| 5 | 1.2 | 125 (32/32/30/31) | 125 (32/32/30/31) |
| 5 | 1.4 | 110 (32/30/28/20) | **122 (32/30/31/29)** |

**Robustness caveat:** the video-recording configuration (`--vid`, repeatable run-to-run) gives F11 117 (32/32/31/22) and **F12 110 (32/32/32/14)** at 1.4 m/s, seed 3. In that configuration right pushes are worse with F12. Right-push outcomes at 1.4 m/s are very sensitive to tiny numerical differences, so the +12-14 gain is not robust yet.

## Landing / GRF at 1.4 m/s, seed 3 (`grfaudit.py`; F11 = dF11 run, F12 = eU run)
| group | first TD | lateral reach | counter-moment, push | recovery grf_arm | recovery L_h |
|---|---|---|---|---|---|
| F11 right survivors (21) | 200 ms | 0.449 m | -1.0 Nm | 90.4 mm | 1.80 |
| F12 right survivors (29) | 197 ms | 0.440 m | +6.2 Nm | **74.1 mm** | 1.46 |
| F11 left survivors (26) | 200 ms | 0.453 m | +8.5 Nm | 76.2 mm | 1.64 |
| F12 left survivors (31) | 200 ms | 0.450 m | +4.2 Nm | **67.9 mm** | 1.57 |
| F11 right fallers (11) | 191 ms | 0.405 m | +8.4 Nm | 102 mm | 2.80 |
| F12 right fallers (3) | 187 ms | 0.400 m | +2.6 Nm | 69 mm | 1.33 |
Touchdown time and reach are unchanged. The recovery GRF line is 15-16 mm closer to the CoM.

## Standard checks (F12 = F11)
- Quiet stand: 0 steps, 12.0 W, straight knees.
- Tracking: L .146 / R -.153 / back -.163. 12 s long tests: 0 falls.
- Plong: 32/32/31. Walk-off: 58/64.
- 12 s post-push: 0.8 -> 116 (2.8 %), 1.0 -> 117 (5.6 %).

## Torque (trq5, applied, survivors of 1.0 + 1.2 + 1.4)
- F12 (106 robots): peak 72.6 on hip pitch/roll, knee and ankle pitch; hip yaw L 49.3 / R 62.0; ankle roll 0.
- Mean % at cap <= 1.01 (R hip roll); worst robot 3.7 % (R knee).
- F11 (102 robots): worst robot 3.1 %.
- Never over the maker limit. K1 XML unchanged.

## Weak points / next
1. The right 1.4 m/s gain is not robust across numerical configurations (vid config: R 14 vs 22). Next: evaluate over several physics configs / seeds, and train with more push-timing and phase randomisation.
2. "Bracing before the DCM leaves the support" only matters for the slow 0.6 m/s side pushes. Using it as a catch trigger hurts. A better route is a non-stepping brace response (ankle / hip strategy: CoP shift and torso counter-rotation driven by grf_arm) instead of starting a catch step.
3. A shorter lateral step needs more, faster steps (swing time is fixed by the gait phase of about 0.2 s), not a clamp.

## Media
`stage12/media/cmp_right1.4_r111_F11_vs_F12_grf.mp4`
- Front view, 0.25x. Top F11 (falls), bottom F12 (survives).
- Overlays: cyan GRF line from the CoP, red CoM, yellow X DCM.
- HUD: grf_arm (mm), and grf_arm > 60 mm / DCM-out / catch start / first touchdown times after the push.
