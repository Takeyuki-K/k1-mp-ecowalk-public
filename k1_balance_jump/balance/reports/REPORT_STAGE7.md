# Stage 7 report — strong-push BACK catch (kept) / strong-push FRONT catch (tried, reverted)

Base: F6 (`stage6/final_env.txt`). **F7 = F6 + `T7_SBXL=stage7/runs/BX1/model_260.pt`** (`stage7/final_env.txt`).
Nothing else changes: with `T7_SBXL` unset the code is bit-identical to F6 (check run F6chk reproduces F6: 1.0 117 / 1.2 105 / 1.4 48).

## What F7 is
* `tcatch.py` latches `env.t7_bxl` at the start of a BACK catch when |DCM−CoM| > `T7_BXR` = 0.235 m (the trigger |ic| separates cleanly: 0.8: .165, 1.0: .21, 1.2: .257, 1.4: .30 median), so 0.6–1.0 m/s never uses the new skill.
* `tcmirror.FlagSwitch` replaces the big-back skill (TB2_140, `cbig`) by the XL back skill for those robots (all catch steps of that robot, including re-catches).
* XL back skill BX1: PPO (ppo7, canonical back pushes angle π±0.35, 1.05→1.55 m/s, push time like the eval (kp 100–125), T 300, w_tgt 3 (landing target with the margin idea: GRF offset from the CoM during the disturbance, back to CoM in recovery), w_sep 0, init TB2_140, 300 episodes ×64 robots). Selected m260.
* Torque cap: maker limiter unchanged (applied torque never above 72.6 Nm / ankle-roll motor 0). Ankle roll = passive spring K20/D0.3.

## F6 vs F7, p128 push protocol, survivors out of 128 (F/B/L/R = front/back/left/right, 32 each)
Seed 3
| dv | F6 total | F6 F/B/L/R | F7 total | F7 F/B/L/R |
|---|---|---|---|---|
| 0.6 | 122 | 32/32/27/31 | 122 | 32/32/27/31 |
| 0.8 | 117 | 31/32/30/24 | 117 | 31/32/30/24 |
| 1.0 | 118 | 29/32/31/26 | 118 | 29/32/31/26 |
| 1.2 | 106 | 21/26/28/31 | 111 | 21/**31**/28/31 |
| 1.4 | 50 | 14/2/24/10 | **78** | 14/**30**/24/10 |

Seed 5
| dv | F6 total | F6 F/B/L/R | F7 total | F7 F/B/L/R |
|---|---|---|---|---|
| 0.6 | 126 | 32/32/30/32 | 126 | 32/32/30/32 |
| 0.8 | 117 | 30/32/31/24 | 117 | 30/32/31/24 |
| 1.0 | 114 | 30/32/28/24 | 114 | 30/32/28/24 |
| 1.2 | 108 | 22/26/30/30 | 114 | 22/**32**/30/30 |
| 1.4 | 54 | 16/2/25/11 | **82** | 16/**30**/25/11 |

(Re-running the same config moves totals by about ±3 robots; the back gains are 5–6 at 1.2 and 28 at 1.4 on both seeds. Front/left/right are unchanged by construction.)

## Post-push 12 s survival and lingering stepping (p128 seed 3, T = 12 s)
| dv | F6 surv (F/B/L/R) | F6 stepping last 1 s | F7 surv (F/B/L/R) | F7 stepping last 1 s |
|---|---|---|---|---|
| 0.8 | 116 | 2.8 % | 116 (unchanged) | 2.8 % |
| 1.0 | 117 | 5.6 % | 117 (unchanged) | 5.6 % |
| 1.2 | 105 (20/28/27/30) | 5.9 % | 109 (20/32/27/30) | 8.5 % |
| 1.4 | 49 (11/3/26/9) | 0.1 % | 74 (11/31/23/9) | 1.5 % |
At 6.5 s the F7 stepping fraction at 1.2/1.4 is higher (0.32/0.42 vs 0.18/0.31) — the extra survivors are still re-stepping after a big push — but by 12 s it has settled (≤ 8.5 %, 1.5 %). No late-fall increase at 0.8/1.0 (1 each, same as F6).

## Standard checks (identical to F6 / B2c; `cmp7.py F7`)
* Standard checks: keys differing from B2c: **NONE**. Quiet stand: 0 steps, 12.0 W, 0 falls. Tracking: left 0.146, right −0.153, back −0.163 m/s. 12 s stop tests: 0 falls (6 cases).
* plong T10 (0.4/0.6/0.8): 32/32/31, stepping last 1 s 1.8/3.6/5.2 %.
* Walk-off dv 1.0 n64: 58 survived (1 fall at walk-off, same as F6), stepping 4.9 % before cmd, P 27.9 W.
* 0.6–1.0 push results are byte-identical to F6 (the XL skill is never triggered there).

## Applied torque peaks, survivors only (trq5 per-robot, p128 seed 3)
Applied torque peak = 72.6 Nm on hip roll/knee/hip pitch/hip yaw/ankle pitch (cap, never above, `over limit: False` in all runs); ankle-roll motor 0 Nm (passive spring).
Median-robot peak per joint (hipP L, hipR L, hipY L, knee L, ankP L | hipP R, hipR R, hipY R, knee R, ankP R) and mean time at cap:
| dv | survivors | median peak (Nm) | time at cap (mean over survivors) |
|---|---|---|---|
| 1.0 | 117 | L 49/71/21/57/44; R 54/73/22/59/48 | hipR 0.6–0.8 %, knee 0.6–0.7 %, others ≤ 0.25 % (max single robot 4.2 %) |
| 1.2 | 110 | L 68/73/26/73/47; R 60/73/29/72/54 | hipR 0.65–1.0 %, knee 1.1 % (max single robot 6.5 %) |
| 1.4 | 75 | L 73/73/20/73/53; R 57/73/26/73/62 | hipR 1.0–1.9 %, knee 1.1–1.6 % (max single robot 4.6 %) |
(F6 1.0 identical; F6 1.2: left hipP median 53 vs 68 for F7, hipR/knee at cap ≈ 1.0–1.1 %.) The XL back catches push the left/right hip-pitch medians up at 1.2/1.4 (bigger steps) but not the time-at-cap beyond ~2 %.

## Kept / reverted
* **Kept:** back-XL gating (`T7_BXR` .235) + BX1 m260 as XL back skill. Back 1.4: 2→30/32 on both seeds; back 1.2: 26→31–32; totals 1.4: 50→78 / 54→82; 1.2: 106→111 / 108→114.
* **Checkpoint choice:** BX1 improved to m180 (1.4 back 27), plateau m220–m300 (back 1.4 26–30 on seed 3, 20–30 on seed 5; 1.2 back 31–32); m260 picked (s3 111/76, s5 110/82; m300 111/73, s5 111/81 = same within noise). Earlier checkpoints m100–m160 and m200 were worse/unstable.
* **Reverted: FRONT strong-push catch (T7_FRONT, FR1/FR2, `ftwostep.py` multi-step front catch).** Front catches can be switched on cleanly for big front pushes (|DCM−CoM| > 0.225 right after the push picks exactly the robots F6 loses: 1.2: 12 triggers incl. 11/11 F6 deaths; 1.4: 23 incl. 18/18), but neither the side skill, nor a skill trained for 120 episodes on 0.95–1.55 m/s front pushes (from TB2 and from S4b), nor a forced second front step improved survival (front 1.2 20 vs 21, 1.4 10 vs 14). They die by torso pitch runaway earlier (~20 steps) than F6's natural stepping (24–60 steps). Training curve was flat (1.1 bin 0.66, 1.3 bin 0.37). Code stays in tcatch/ftwostep/tcmirror but is off (`T7_FRONT=0`).
* Tried and dropped: XL skill only for the first catch (`T7_BXF=1`): 1.4 back back to 2–3 → the XL skill must drive re-catches too. `T7_BXR` .26 = same as .235.

## Media (`stage7/media/`, side view, 0.25×, 26 s, 1100×720 / side-by-side 1760×576, ffprobe-checked)
* `cmp_back1.4_r35_F6_vs_F7.mp4` (left F6 falls ~0.4 s after the 1.4 m/s back push, right F7 recovers), plus the single videos `F6_back1.4_r35_side.mp4`, `F7_back1.4_r35_side.mp4`.
* No front comparison video: the front skill was reverted (F6 = F7 for front pushes).

## Weak points / next proposals
1. **Front pushes ≥1.2 m/s (1.4: 14/32)** and right pushes 1.4 (10–11/32) are now the weakest cases (left 1.4: 24–27/32). Diagnosis: front catches start fine, but the torso pitches forward (17° by 12 steps) before the 2nd touchdown; steps reach only +0.1 m ahead of the CoM while DCM is +0.3–0.4 m ahead. Proposals: (a) train the front skill with a torso-pitch/angular-momentum term and a longer step (DMAX/step reach for front), (b) a trunk-lean-back/arm-swing reflex before the step (reaction-wheel effect), (c) first-step landing farther ahead (the existing margin idea with the GRF offset toward the fall) before relying on re-steps, (d) larger-hop (飛び出し) front catch.
2. **Right-side 1.4** (9–11/32) vs left (23–27): side asymmetry remains (stage 6 left it mirrored from the left skill; right = the learned one).
3. Lingering stepping at 6.5 s after 1.2/1.4 pushes is higher with F7 (32 %/42 % of survivors stepping in the last second) but gone by 12 s (≤ 8.5 %); a stop-term for the XL skill could shorten that.
4. XL checkpoints are noisy (back 1.4 26–30); a checkpoint-averaging or a longer, lower-LR run would stabilise it.
5. Real hardware: ankle 6-axis F/T sensor tests remain "later" (per user).

Files: `final_env.txt`, `runs/BX1/model_{180..300}.pt`, `out/F7_*`, `out/F7s5`, `out/F7_p12b`, `out/F7trq{1.0,1.2,1.4}`, `cmp7.py F7` for the standard summary. No git writes.
