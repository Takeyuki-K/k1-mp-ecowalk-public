# Is the lingering stepping caused by the v5.6 re-stance? (user t65u) — YES for pushes / forward shifts / stops

Model: stage-1c M1_200 (`f1learn/runs/M1/model_200.pt`), maker limits on, 32 robots, deterministic. No git writes;
the public repo was only read. Scripts: `balance/restance/diag_rs.py`, `run_diag.sh`; results `restance/diag_*.json`.

## The mechanism (k1_mp_gait56_ankle_spring/k1env_walk4.py, stage w56e, in all v5.6.x incl. v5.6.3)
* `misaligned()`: foot offsets from leg-joint FK (legkin): front-back |dx| > RS_DX 2.5 cm, relative yaw > 4°, or
  separation |dy − sep0| > RS_DSEP 3 cm, where sep0 = 0.25 m = the initial standing stance.
* `restance_update()`: robot idle and standing (alpha = 0) for RS_DELAY = 1 s and misaligned → rs = 1: gait on with
  v = 0 (stepping in place with foot placement toward the home stance) until the gait amplitude is full → rs = 2: stop with
  alignment check (≥ 2 steps, continue up to 6 steps until |dx| < 4 cm and |yaw| < 5°) → back to standing.
  RS_MAX = 2 per standing period; in stage 1c the gate hand-over (`restance_cancel`) resets that counter.
* Enabled in the F1 training env (RESTANCE_ENV=1, P_STAGGER=0.5) and therefore in stage 1b/1c.

## Why it loops
After any walking/recovery steps the F1 stance is ~6–10 cm narrower than sep0 (F1 walks on the narrowed 11 cm reference;
in-place stepping only widens to ~21 cm), so `misaligned` is true in 92–100 % of the final 2 s. The re-stance cannot
restore the 25 cm stance by stepping in place → it re-triggers (≈3 triggers/robot after a 0.6 m/s push) or stays in its
alignment stepping. A wider tolerance (6 cm / 8 cm / 10°) or ignoring the width (RS_DSEP 15 cm) does not stop it.

## Evidence: share of the stepping in the last 2 s of a 12 s episode (who keeps the gait on)
| case | baseline stepping (gate / re-stance / wind-down) | RS_MAX=0 (re-stance off) | survival base → off |
|---|---|---|---|
| quiet stand 20 s | 0 | 0 | 32 → 32 |
| push 0.4 m/s | 0.70 (0.23 / 0.29 / 0.18) | 0.07 | 24 → 24 |
| push 0.6 m/s | 0.62 (0.09 / 0.42 / 0.11) | **0.00** | 21 → 21 |
| CoM shift fwd 0.3 m | 0.90 (0 / **0.90** / 0) | **0.00** | 32 → 32 |
| walk 0.2 m/s then stop | 0.75 (0 / **0.75** / 0) | **0.00** | 32 → 32 |
| CoM shift side 0.15 m | 0.98 (0.55 / 0 / 0.44) | 1.00 (unchanged) | 32 → 32 |
(rswide 6/8 cm/10°: push0.6 0.21 but survival 17; shift0.3 0.97. rsnosep: shift0.3 0.97.)

## Full evaluation, re-stance off (RS_MAX=0) vs baseline
* Push survival (0.2…1.6 m/s): base 32/24/21/15/12/7/2/2 → off **32/24/21/17/13/7/2/1**.
* By direction at 0.6 m/s: left 5→8, right 8→5 (left/right swap = deterministic-trial noise; total equal). Back pushes still 0/8.
* Quiet stand: 0 steps / 6 mm in both. Speed tracking unchanged (0.20/0.36/0.51 m/s), short tracking cases identical.
* 12 s: shift0.3 final 42 → 40 mm, stepping at the end 0.42 → **0.00**; walk-then-stop 142 → 136 mm, 0.74 → **0.00**.
* Push 0.6 (9 s): still stepping 1 s before the end 75 % → **0 %**, steps after the push 5.8 → 4.1.
* Cost: the feet are left untidy (after push 0.6: front-back 50 mm, width −39 mm, yaw 5°; after stop: yaw ~9–11°).

## Remaining stepping (not the re-stance)
Side targets: the policy's gate keeps the gait on because F1 cannot step sideways (needs side-step references).

## Videos (0.25x) `f1learn/media/restance/`
push0.6_right_restanceON_side.mp4 (baseline, keeps stepping) vs push0.6_right_restanceOFF_side.mp4 (recovers, then still).

## Suggested fix
Disable the time-based re-stance in the balance policy (RS_MAX=0), or make it one-shot with a width target equal to the
actual walking/standing stance and an IK placement in 1–2 steps (not in-place stepping), triggered only if the feet are
really unsafe (e.g. |dx| > 6 cm). Then train the gate with the re-stance off (it was trained with it on).
