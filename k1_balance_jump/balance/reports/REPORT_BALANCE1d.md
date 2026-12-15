# Stage 1d: re-stance OFF -> gate retrain w/ KL-to-init -> side/back steps (2026-12-04 JST)
No git writes. Public repo / F1 untouched. Maker limits on in every run/eval. Figure: f1dir/media/balance1d_summary.png

## Step 1 — v5.6 time-based re-stance OFF (RS_MAX=0): DONE, works
M1_200 + RS_MAX=0: unpushed 0 steps/20 s, push 32/24/21/17/13/7/2/1 (0.2..1.6 m/s), speed 0.20/0.36/0.51,
lingering stepping gone after push / fwd shift / walk-stop (last-2 s stepping 0 %). Side-shift still lingers (100 %).

## Step 2 — gate retrain with KL-to-init (S1 kl 1, S2 kl 4; gate-only, re-stance off): no collapse, but worse tracking
S1f/S2f: quiet stand OK, starts promptly, never lingers (0 % in all 12 s cases) BUT final CoM error after
shift0.3 / side0.15 / walk-stop = 257 / 200-318 / 279 mm (M1_200_rsoff 40 / 61 / 136 mm) -> gate shuts too late
(overshoot), counts as under-tracking. Push 32/24/17/16/12-13. => M1_200 + RS_MAX=0 remains the best model.

## Step 3 — side/back steps: NOT achieved (5 variants)
f1dir/: F1DirBatch (IK swing-foot shift to side/back target + ICP capture, BAL_BACKREF time-reversed F1 ref),
DirAC (frozen C2 when standing, trainable actor_w while stepping, learned gate, KL-to-init gate).
| run | change | result |
|---|---|---|
| D1/D2 | actor_w free (IK on/off) | reward hack: gait "on" but no foot lift; push 0.8: 6/4 |
| D3/D4 | + BW_NOSTEP + KL to C2 (1 / 4) | D3: side shift 39 mm but never stops stepping; back 0.2 m err 337 mm; D4 falls on fwd0.2 (32/32) |
| D5 | + backward ref, KL 0.3 | back 0.2 m err 401 mm, side 0.25 m err 378 mm, stepping 100 % at the end of every 12 s case |
Back pushes >= 0.4 m/s: 0/8 in every model (M1_200, S1f, D3, D5). High push survival dropped (1.0 m/s: 3-4 vs 13).
Failure video: f1dir/media/D5_300/back0.2_fail_side.mp4
Diagnosis: fine-tuning a forward walker's residuals + an IK prior can't produce real backward/sideways stepping;
when the target is unreachable the need flag stays on -> constant stepping (violates the user's rule).

## Proposal (needs user OK)
A. Train a dedicated omni-directional stepping skill (vx<0, vy commands; backward/lateral references built with IK,
   full RL from F1 weights, several hours), then put the existing learned gate over {stand(C2), F1 forward, omni}.
B. Add a "give up after N s without progress -> stand still" safety to the gate so an unreachable target never
   causes endless stepping (target error is then reported, not hidden).
Then stage 2 (fall prediction + catching with feet/hands).
