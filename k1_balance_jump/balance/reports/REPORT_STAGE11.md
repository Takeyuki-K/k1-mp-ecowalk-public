# Stage 11: lateral step cap + side multi-step + GRF-vector rewards (t90u/t91u), 12/12 JST

**Verdict: KEPT.** F11 = F10 + `T11_SDMAX=0.25 T11_STICK=1 T11_STS=1`, left big-side net `runs/TB_20.pt` (T6_SBIG) and right big-side net `runs/TA_20.pt` (T10_SBIG_R), both trained with the GRF terms. See `stage11/final_env.txt`. No git writes.

**Important caveat:** capping `cat_D` did **NOT** make the lateral step shorter or earlier. First touchdown is still 180-200 ms after the push, and the lateral foot travel is 0.40-0.45 m. The swing is driven by the skill net and the IK target, not by `cat_D` alone. The gain came from re-training side-specific nets (a left-only net for the first time, and the right net), with the GRF counter-moment and recovery terms, inside the capped / multi-step environment.

## Part 1: GRF audit, F10 seed 3, 1.4 m/s (`grfaudit.py`, `out/audit_F10_s3_1.4.txt`)
How grfcap measures it (`stage3/grfcap.py`):
- CoP = contact-force-weighted contact points.
- CMP = c_xy - F_xy/F_z * c_z.
- L = subtree angular momentum about the CoM.
- `g_dline` = |moment about CoM| / |F| = grf_arm.
How the catch policy uses it: as reward terms only (|DCM - CMP|, |L_h|, touchdown near the CMP). There is no explicit counter-moment term and no "GRF through CoM in recovery" term before Stage 11.

The table recomputes grf_arm and a counter-moment (GRF moment about the CoM that opposes L_h; + = braking the fall) from the recordings, assuming m = 35.7 kg.
Phases: push+swing = push to first catch touchdown; TD = the 0.2 s after touchdown; recovery = 0.5-1.5 s after the push.

| F10 group | first TD | lateral foot travel / foot-CoM at TD | grf_arm push / TD / recovery (mm) | counter-moment push / TD / rec (Nm) | CMP-CoM, CMP-DCM recovery (mm) | L_h push / rec |
|---|---|---|---|---|---|---|
| right survivors (16) | 180 ms | 0.40 / 0.29 m | 228 / 122 / 100 | +1 / +8 / -5 | 170, 207 | 4.2 / 2.2 |
| right fallers (16) | 165 ms | 0.36 / 0.27 m | 257 / 125 / 156 | **-43** / +19 / -20 | 204, 307 | 4.8 / 3.8 |
| left survivors (23) | 180 ms | 0.39 / 0.28 m | 224 / 118 / 85 | +11 / +12 / -3 | 144, 170 | 3.9 / 1.8 |
| left fallers (9) | 180 ms | 0.39 / 0.27 m | 206 / 110 / 85 | +8 / +18 / 0 | 137, 187 | 3.7 / 1.9 |
| front survivors (31) | 282 ms | - | 139 / 165 / 82 | -10 / -1 / -5 | 138, 187 | 2.5 / 1.4 |
| back survivors (30) | 237 ms | - | 220 / 130 / 80 | +2 / +13 / +1 | 93, 127 | 3.6 / 2.0 |

r101 (F10): TD 180 ms, foot travel 0.43 m (0.32 m from the CoM). grf_arm push / stance / recovery = 211 / 109 / 112 mm; counter-moment -36 / +26 / -1 Nm.

**Answer to "is the GRF controlled near the CoM?":** only loosely. Even survivors still have 80-100 mm grf_arm in recovery. In the push phase, right fallers' GRF moment ADDED to the fall (-43 Nm on average) instead of opposing it. That is the clearest failure signature.

## Part 2: what was tried
- `sidecap.py`: T11_SDMAX caps |cat_D| for big side catches (T11_STICK 1 = from the trigger tick, 2 = from the 2nd tick). T11_STS is a side multi-step: at touchdown, if the DCM is still > 5 cm outward of the new foot, the next catch step starts at once with the other leg.
- Eval only, F10 nets (seed 3, 1.4 m/s): SD .20 tick1 79 (L4/R13); SD .25 tick1 92 (L14/R16); SD .20 tick2 89 (L20/R7). So the cap alone HURTS. STS on vs off gave identical results.
- `ppo11` GRF terms:
  - `--w_cm`: when |L_h| > 1.5, reward clip(counter-moment / 30 Nm, ±1).
  - `--w_arm`: after touchdown with |L_h| < 1.5, penalise grf_arm / 5 cm and pelvis below 0.75 m.
- Trainings with cap .25 + STS (lr 5e-5, mirrored canonical frame):
  - TA: right-only from RE_40 with GRF terms.
  - TB: **left-only** from S4b with GRF terms.
  - TC: right-only from RE_40, cap only.
- Combined at checkpoint 20 (seed 3): TB(L)+TC(R) 1.2 123, 1.4 108 (31/31/28/18). **TB(L)+TA(R) 1.2 123, 1.4 109 (31/31/28/19)** -> chosen.
- F11 audit (`out/audit_F11_s3_1.4.txt`): right fallers' push-phase counter-moment went from -43 to +8 Nm. Right-survivor recovery grf_arm 90 mm, |L_h| 1.8 (F10: 100 mm, 2.2). TD 191-200 ms, foot travel 0.41-0.45 m (no earlier, no shorter).

## F10 vs F11, p128 (survivors; F/B/L/R)
| seed | dv | F10 | F11 |
|---|---|---|---|
| 3 | 0.6 | 121 (32/32/26/31) | 121 (32/32/26/31) |
| 3 | 0.8 | 119 (32/32/30/25) | 119 (32/32/30/25) |
| 3 | 1.0 | 118 (29/32/31/26) | 118 (29/32/31/26) |
| 3 | 1.2 | 122 (32/31/28/31) | 122 (32/31/28/31) |
| 3 | 1.4 | 100 (31/30/23/16) | **108 (31/30/26/21)** |
| 5 | 0.6 | 123 (32/32/27/32) | 123 (32/32/27/32) |
| 5 | 0.8 | 117 (30/32/31/24) | 116 (30/32/30/24) |
| 5 | 1.0 | 116 (31/32/29/24) | 116 (31/32/29/24) |
| 5 | 1.2 | 124 (32/32/30/30) | 125 (32/32/30/31) |
| 5 | 1.4 | 102 (32/30/25/15) | **110 (32/30/28/20)** |
Other runs: video rec 1.4 117 (L31/R22); eval-only check 109. Runs are not bit-repeatable (about ±3).

## Standard checks (F11, identical to F10)
- Quiet stand: 0 steps, 12.0 W, straight knees.
- Tracking: L .146 / R -.153 / back -.163. 12 s long tests: 0 falls.
- Plong: 32/32/31. Walk-off: 58/64.
- 12 s post-push: 0.8 -> 116 (2.8 % stepping), 1.0 -> 117 (5.6 %).

## Torque (trq5, applied, survivor-filtered = alive at the end of 1.0, 1.2 and 1.4)
| | F10 (88 surv) | F11 (102 surv) |
|---|---|---|
| peak | 72.6 on hip/knee/ankle-pitch (L hip yaw 56.3), ankle roll 0 | 72.6 (R hip yaw 62.0), ankle roll 0 |
| mean % at cap hipP/hipR/knee L / R | .27/.64/.91 / .52/1.14/.86 | .20/.65/.88 / .44/1.07/.89 |
| worst robot % at cap | 3.9 | 3.1 |
Never over the maker limit. K1 XML unchanged.

## Weak points / next
- The lateral step is still about 0.4 m and about 190 ms, not short or early. To really shorten it, the cap must act on the swing target that the skill net and IK actually track (t5_tgt / iktgt, or a residual clamp), not on cat_D.
- GRF in recovery still about 90 mm off the CoM; side fallers still have a negative counter-moment in recovery (-5 to -9 Nm).
- Right 1.4 is 20-21/32, still below left (26-28) and front/back (30-32).

## Media (front view, 0.25x, top F10 / bottom F11; cyan = GRF line of action from CoP, red = CoM, yellow X = DCM)
- `stage11/media/cmp_right1.4_r103_F10_vs_F11_grf.mp4`: F10 falls, F11 survives.
- `stage11/media/cmp_right1.4_r101_F10_vs_F11_grf.mp4`: both survive.
