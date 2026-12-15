# Stage 10: strong RIGHT/side pushes (t89u), 12/12 JST

**Verdict: KEPT (modest gain).** F10 = F9 + `T10_SBIG_R=stage10/runs/RE_40_keep.pt` (`stage10/final_env.txt`).
For big-side catches, RIGHT (native-frame) catches now use the right-tuned net RE_40. LEFT catches (mirrored) keep S4b/model_100.
No git writes.

## Why Right was weaker than Left at 1.4 m/s (F9)
- **The trigger is symmetric.** Both sides catch 1 control step after the push, take the big-side route and swing the push-side leg. catD saturates at 0.6 on both sides.
- **The weakness is in pure-lateral and back-diagonal right pushes.** Seed 3 + seed 5 combined: right forward-ish (dx>0.1) survived 20/21, but right lateral-only 0/19 and right back-ish 0/24. The same groups for left: lateral-only 9/9, back-ish 20/33.
- **How right pushes fail.** The torso pitches BACKWARD (-40 to -60 deg) and rolls up to about 37 deg. The pelvis drops from 0.79 to 0.46 m or lower, and the robot falls 0.4-0.8 s after the push. Hip-roll and knee commands hit the cap (applied 72.6 Nm).
- **Routing.** With T5_MIR=1, left catches are mirrored into the S4b canonical frame and right catches run S4b natively. I tested swapping the mirror (T5_MIR=2): L 0 and R 0, so the nets are frame-specific and there is no simple sign or trigger bug to flip. The gap already existed in Stage 6 (S4b at 1.4: L23 / R9). The likely cause is the shared canonical net fitting the mirrored-left states better than the native-right states, which are slightly asymmetric (standing CoM offset about 3 cm).

## What was tried
| run | init / data | result (seed 3, 1.2 / 1.4) |
|---|---|---|
| RA / RB | fresh init, side 1.25-1.6, Stage-9 upright/roll/height rewards | training survival 0 at ep 25 -> killed (a fresh start does NOT work for side) |
| RC | S4b + full recipe, L+R | 96 (R11) / 75 (R1) -> worse, killed |
| RD | S4b, right-only, half-weight recipe, lr 5e-5 | 123 / 94 (R8) = F9 |
| RE (as shared big-side net) | S4b, right-only, survival reward only | 120 / 95: R 14 but L 24->19 |
| **RE as RIGHT-only net (T10_SBIG_R)** | S4b left + RE right | m20 122 / 101 (R14); **m40 121 / 104 (R17)** |
The Stage-9 torso/height reward terms did not help for side pushes. The gain came from fine-tuning on right pushes only and routing that net to right catches only.

## F9 vs F10, p128 (survivors; F/B/L/R)
| seed | dv | F9 | F10 |
|---|---|---|---|
| 3 | 0.6 | 121 (32/32/26/31) | 121 (32/32/26/31) |
| 3 | 0.8 | 119 (32/32/30/25) | 119 (32/32/30/25) |
| 3 | 1.0 | 118 (29/32/31/26) | 118 (29/32/31/26) |
| 3 | 1.2 | 122 (32/31/28/31) | 122 (32/31/28/31) |
| 3 | 1.4 | 94 (31/30/24/9) | **100 (31/30/23/16)** |
| 5 | 0.6 | 123 (32/32/27/32) | 123 (32/32/27/32) |
| 5 | 0.8 | 117 (30/32/31/24) | 117 (30/32/31/24) |
| 5 | 1.0 | 116 (31/32/29/24) | 116 (31/32/29/24) |
| 5 | 1.2 | 125 (32/32/30/31) | 124 (32/32/30/30) |
| 5 | 1.4 | 98 (32/30/25/11) | **102 (32/30/25/15)** |
Seed 3 at 1.4: rescued right robots 96, 101, 103, 104, 116, 118, 120; none lost.
Runs are not bit-repeatable. Repeat 1.4 runs gave F9 97 (R8) and F10 100 (R11), so the real right-push gain is about +3 to +7 / 32, not more.

## r101, 1.4 m/s right push (dv [0.04,-1.40]), seed 3
| | F9 | F10 |
|---|---|---|
| right-foot touchdowns (ctrl steps after push) | 8, 40 | 9, 36, 59 |
| landing y vs CoM | -0.27, -0.36 | -0.32, -0.51, -0.15 (wider 1st, plus a big 2nd step) |
| left re-step | 4, 33 | 4, **7**, 36 (quick inside re-step) |
| torso roll max / pitch min | 37 / -24 deg | 31 / -21 deg |
| pelvis z min | 0.46 (collapse) | 0.625 |
| hip-roll / knee command | at cap (applied 72.6) | at cap (applied 72.6) |
| outcome | falls 0.7 s after push | survives |

## Standard checks (F10, identical to F9)
- Quiet stand: 0 steps, 12.0 W, straight knees.
- Tracking: L .146 / R -.153 / back -.163. 12 s long tests: 0 falls.
- Plong: 32/32/31. Walk-off: 58/64.
- 12 s post-push: 0.8 -> 116 (2.8 % stepping), 1.0 -> 117 (5.6 %).

## Torque (trq5; applied, survivor-filtered = robots alive at the end of 1.0, 1.2 and 1.4 m/s)
| | F9 (80 survivors) | F10 (88 survivors) |
|---|---|---|
| peak per joint | 72.6 on all hip/knee/ankle-pitch, ankle roll 0 | same, except L hip yaw 56.3; ankle roll 0 |
| mean % of ctrl steps at cap (hipP/hipR/knee, L|R) | .29/.49/.99 \| .56/1.20/.62 | .27/.64/.91 \| .52/1.14/.86 |
| worst robot % at cap | <= 3.2 | <= 3.9 (R knee) |
No joint exceeds its maker limit. K1 XML unchanged.

## Weak points / next
- Right at 1.4 m/s is still only 15-16/32 (left 23-25). Pure-lateral and back-diagonal right pushes remain the hard case: torso rolls about 30 deg and pitches back about 20 deg.
- Left at 1.4 is unchanged (23-25). A left-specific net trained the same way (right-only data is mirrored, so it would need left-only data) could add a few more.
- Knee and hip roll sit at the cap during big side catches; there is no torque headroom left.
- Next options: (1) train RE longer or with a back-diagonal-heavy right push mix; (2) hop / re-step support specific to side catches (similar to ftwostep); (3) stop here and git push with the jump skills.

## Media
- `stage10/media/cmp_right1.4_r101_F9_vs_F10.mp4`: front view, 0.25x, top F9 (falls) / bottom F10 (recovers).
- Single clips: `stage10/media/F9_right1.4_r101_front.mp4`, `stage10/media/F10_right1.4_r101_front.mp4`
