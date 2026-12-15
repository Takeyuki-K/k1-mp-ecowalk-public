# Stage 9: front-push catch (upright torso, short early step, knee bracing), t88u, 12/12 JST

**Verdict: KEPT.** F9 = F7 + big-front catch skill `runs/SB_20_keep.pt` (`stage9/final_env.txt`):
`T7_FRONT=1 T7_FGATE=0.225 T7_FTS=1 T7_FMIR=1 T9_FDMAX=0.20 T7_SFRONT=.../stage9/runs/SB_20_keep.pt`. No git writes.

## What changed vs Stage 8
- `tcatch.py`: new `T9_FDMAX`, which caps |cat_D| of big-front catches at 0.20 m. Stage 8 saturated at 0.6 m and landed +0.31 m ahead of the CoM. The first control tick is still uncapped (0.59); after that it is 0.20.
- `ppo9.py`: `--w_prate` penalises forward pitch rate. `--w_back` rewards pitch near -0.02 rad (slightly back). `--w_pitch` uses pitch0=0, so any forward pitch is penalised. `--w_h` with h0 0.77 rewards keeping pelvis height (knee bracing). `w_tgt 0` removes the DCM target. Front pushes were 1.25-1.6 m/s, so catch_frac went up to 0.64-0.78 (Stage 8: about 0.4).
- Runs: SA started from TB2_140; **SB started fresh** (no init); SC started from G1_180 with FDMAX 0.15 and was killed early (lowest training survival).
  Seed 3 at model 20: SA 1.2/1.4 front 27/10. **SB front 32/31.** SB_40 gave about the same result (121/95).

## F7 vs F9, p128 (survivors; F/B/L/R)
| seed | dv | F7 | F9 |
|---|---|---|---|
| 3 | 0.6 | 122 (32/32/27/31) | 121 (32/32/26/31) |
| 3 | 0.8 | 117 (31/32/30/24) | 119 (32/32/30/25) |
| 3 | 1.0 | 118 (29/32/31/26) | 118 (29/32/31/26) |
| 3 | 1.2 | 111 (21/31/28/31) | **122 (32/31/28/31)** |
| 3 | 1.4 | 78 (14/30/24/10) | **94 (31/30/24/9)** |
| 5 | 0.6 | 126 (32/32/30/32) | 123 (32/32/27/32) |
| 5 | 0.8 | 117 (30/32/31/24) | 117 (30/32/31/24) |
| 5 | 1.0 | 114 (30/32/28/24) | 116 (31/32/29/24) |
| 5 | 1.2 | 114 (22/32/30/30) | **125 (32/32/30/31)** |
| 5 | 1.4 | 82 (16/30/25/11) | **98 (32/30/25/11)** |

Repeated runs of the same configuration are not bit-identical: vF9 gave 97 at 1.4 m/s against 94 for F9_p. Differences of ±1-3 in B/L/R (seed 3 at 1.4: R 10→9; seed 5 at 0.6: L 30→27) are within that run-to-run noise.
Lingering stepping (stepping_last1s) at 1.2 / 1.4: seed 3 F7 .32/.42 vs F9 .37/.42; seed 5 F7 .29/.45 vs F9 .31/.41.

## r10, 1.4 m/s front push (footdiag; same rel-step units as Stage 8)
| | F7 | F9 |
|---|---|---|
| touchdown (rel step) | 14 (R) | 14 (R) |
| landing x vs CoM / DCM-CoM | +0.09 / +0.35 | +0.12 / +0.27 |
| 2nd step | (dies) | rel ~30-32, +0.14 m ahead |
| torso pitch peak | 54 deg, falls | **12 deg**, back to about 0 deg by rel 32 |
| pelvis z min (alive) | 0.47 (collapse) | **0.736** (pre-push 0.794, back to 0.79) |
| knee torque | commanded peak 96.9, applied clipped at 72.6 | commanded peak 96.9 at touchdown, applied clipped at 72.6 |
| outcome | falls at rel 60 | **survives 6.5 s** |
The improvement comes from the torso staying upright, the pelvis staying high and an immediate 2nd step. Touchdown is not earlier than F7. The step reach is modest, as intended.

## Standard checks (F9, identical to F7)
Quiet stand: 0 steps, 12.0 W, 0 falls. Tracking L .146 / R -.153 / back -.163. 12 s long tests: 0 falls. Plong T10: 32/32/31.
Walk-off 58/64. 12 s post-push: 0.8 → 116 (1 late fall, 2.8 % stepping), 1.0 → 117 (1 late fall, 5.6 %).
All of these match F7 exactly.

## Peak torque (trq5, applied, dv 1.0/1.2/1.4)
72.6 Nm on every hip, knee and ankle-pitch joint, which is clipped exactly at the maker cap; 0 on ankle roll (passive spring). No joint over its limit. Commanded demand is higher (knees up to ~700 Nm), but the motor model clips it.
K1 XML is unchanged.

## Weak points / next
- Right pushes at 1.4 m/s are still weak (9-11/32), and left pushes at 1.4 are 24-25. This is now the dominant failure.
- Torso still pitches about 12 deg forward on r10. There is no backward lean yet, so the w_back term had little effect. A torso-pitch residual or arm swing could be tried.
- The first control tick of a front catch is uncapped (0.59). The cap could be moved to inside the catch scheduler.
- The torque cap is saturated during catches (as in F7); demand far exceeds 72.6 Nm.
- Next: (1) the same recipe for big right/left pushes; (2) git push together with the jump skills, if the user approves.

## Media
- `stage9/media/cmp_front1.4_r10_F7_vs_F9.mp4` (top F7, bottom F9; 0.25x, side + feet zoom)
- `stage9/media/F9_front1.4_r10_side_zoom.mp4`
