# Stage 3 (GRF/CMP-based push recovery): interim report (2026-12-06 ~09:00 JST)

Base: FINC11 (straight-knee stand + catch skill C11). No git writes. Public repo untouched (runtime patches only).

## 1. Diagnosis: GRF, CoP, CMP and ICP in FINC11
Tool: `stage3/grfdiag.py` (+`gd.sh`, `ana.py`, `ana_td.py`). Contact wrenches come from re-running mj_forward + mj_contactForce on each state, the same method as grf_proof.
- CMP = CoM − F_xy/F_z · z_CoM.
- GRF line distance = |moment about CoM| / |F|.
- L = centroidal angular momentum.

Check (quiet stand): ΣFz = mg (350.3 N), and CoP = CMP = CoM within 1 mm.

### (a) Lingering stepping is a limit cycle around the target, caused by position-based stop logic
In the last 1 s of a 12 s run, robots still stepping vs robots standing still:

| | stepping | still |
|---|---|---|
| \|ICP − CoP\| | 36–56 mm | 2–4 mm |
| GRF line off CoM | 14–28 mm | ~1 mm |
| \|L_xy\| | 0.4–0.75 | 0.06–0.09 |
| CoM-target error | 15–80 mm | – |

Cause: omni has a 3 cm dead band (error > 3 cm → command ≥ 0.05 m/s), and the CoM target is leashed to 0.4 m. The robot keeps stepping to remove a few cm of position error. Its own steps then create that error again, even though the DCM (ICP) is already inside the soles. "Captured or not" is judged by position, not by forces/dynamics.

### (b) Backward catch steps land short of the DCM
- First catch touchdown is at 0.28 s after the push.
- At touchdown, the ICP is behind the catch foot by: 10 cm (0.8 m/s), 16 cm (1.0 m/s), 23 cm (1.2 m/s). Falls happen above about 12 cm.
- After touchdown the CMP sits on the foot. Almost no moment (trunk/arm rotation) is used to move the CMP toward the DCM.
- Figure: `stage3/media/fig_grf_back.png`.

### (c) Sideways
- First touchdown is late: 0.44–0.55 s (back: 0.28 s).
- Both directions use a crossover step with the unloaded leg.
- In failures, the ICP is 13–23 cm beyond the foot.

### (d) Early phase (first 0.6 s)
CMP − CoP is about 8–10 cm, i.e. momentum is being used. It is similar in survivors and falls, so it does not decide the outcome; the touchdown position relative to the DCM does.

## 2. Fix 1: capture-based stopping from GRF / dynamics (`stage3/grfcap.py`)
- **Captured** = DCM inside the convex hull of both soles (from the contact geoms) & |L_xy| < 1.5 & |v_CoM| < 0.25 m/s, held 0.15 s.
- **Disturbance** = predictor p_fall > 0.5, catch active, or the DCM leaves the soles while standing with no velocity command.
- **Action** (only after a disturbance): the CoM target is re-anchored to where the robot was captured, and the gait command is latched to zero until the legs close (GSTOP).
- **Commanded targets/speeds are never touched:** all shift and velocity tests give the same numbers as FINC11.

A bool/int bug made the first sweep invalid; it is fixed and everything below was re-measured.

| 0.8 m/s, 10 s | FINC11 | +GRF stop (gs11) |
|---|---|---|
| survived, 128 robots | 70 | **82** |
| still stepping in last 1 s, 128 robots | 75 % | **6.5 %** |
| still stepping in last 1 s, 32-robot 10 s test | 81 % | **0 %** |
| survived, 32-robot 10 s test | 16 | **21** |

- 0.6 m/s 10 s test: 30/32 survived, 9 % stepping (FINC11: 29/32, 71 %).
- 1.0 / 1.2 m/s, 128 robots: unchanged (41 / 20).
- Quiet stand: 0 steps, 12 W, knee 10°. All 12 s stop tests: stepping stops (same as FIN).
- Maker torque limits are hard clips, so they are always respected.

## 3. Fix 2 (training now): GRF/CMP reward for the catch skill (`stage3/ppo_grf.py`)
Reward:
- −|DCM − CMP| in contact (the DCM must converge onto the CMP);
- −|L_xy|;
- touchdown bonus on |DCM − CMP| (not foot-to-ICP distance);
- bonus for ending captured.

Training runs with GCAP/GSTOP on.

| run | pushes | weights |
|---|---|---|
| G1 | back 0.8–1.4 m/s | default |
| G3 | back 0.8–1.4 m/s | stronger CMP/L weights |
| G2 | back + side 0.6–1.3 m/s | default |

All three are initialized from C11. Results pending.

## Videos (0.25x, rendering): `stage3/media/`
- back08_grfstop_side.mp4 (new, stops)
- back08_fincc11_side.mp4 (old, keeps stepping)
- front08_grfstop_side.mp4
