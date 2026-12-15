# Stage 3: push recovery based on GRF, CMP and DCM (final)

Date: 2026-12-06 (JST). No git writes. Public repo untouched (runtime patches only: stage3/grfcap.py, stage3/runp3.py).
Final stack **GF180** = FINC11 (straight-knee stand) + GRF capture/stop (gs11) + catch skill G1_180 (trained with GRF/CMP reward).
Run it with: `CAT_SKILL=stage3/runs/G1_180_keep.pt XENV="GCAP=1 GSTOP=1 GC_L=1.5 GC_M=-0.01 GC_V=0.25 GC_HOLD=0.15"` via `stage3/ev3.sh`.

## 1. Diagnosis (FINC11)
The contact wrench comes from mj_contactForce on each state.
- CMP = CoM_xy − F_xy/F_z·z.
- GRF line distance = |τ_CoM|/|F|.
- L = angular momentum about the CoM.
- Sanity check on quiet stand: Fz = mg, and CoP = CoM to within 1 mm.

| 10 s after a 0.8 m/s push | still stepping | standing still |
|---|---|---|
| \|ICP − CoP\| | 36–56 mm | 2–4 mm |
| GRF line off the CoM | 14–28 mm | ~1 mm |
| \|L_xy\| | 0.4–0.75 | 0.06–0.09 |

- The lingering steppers had already captured their DCM. They kept stepping only because the controller tried to walk back to the old position target (omni dead band plus the 0.4 m leash). That makes a self-sustained in-place gait.
- **Back push:** the first catch touchdown comes 0.28 s after the push. At that moment the ICP is still 10, 16 and 23 cm behind the foot at 0.8, 1.0 and 1.2 m/s. The robot falls when this gap is more than about 12 cm. The CMP stays on the foot (no moment use).
- **Side push:** the first touchdown is late (0.44–0.55 s) and is a crossover step. The ICP ends up 13–23 cm past the foot.
- Early CMP − CoP (hip/upper-body moment) is about 8–10 cm in both survivors and falls.

## 2. Method
1. **Capture by GRF/DCM, then stop where captured (gs11, `stage3/grfcap.py`).**
   - The robot counts as captured when all of these hold for 0.15 s:
     - the DCM is inside the convex hull of both soles (margin > −1 cm);
     - |L_xy| < 1.5;
     - |v_CoM| < 0.25 m/s;
     - the GRF line passes close to the CoM.
   - When captured, the target is re-anchored to the current CoM and the speed latches to 0 until the gait closes.
   - This only acts while there is no velocity command and a disturbance has been detected. Commanded speeds and targets are untouched.
2. **Catch-step reward based on GRF/CMP (`stage3/ppo_grf.py`).** The foot-to-ICP position reward is replaced by:
   - −|DCM − CMP| while in contact;
   - −|L_xy|;
   - a touchdown bonus exp(−(|DCM − CMP|/8 cm)²);
   - a DCM-margin bonus;
   - terminal terms: survived, gait closed, no stepping in the last 1 s, captured.
   - Training run G1: back pushes 0.8–1.4 m/s, initialised from C11. Best checkpoint is ep 180; later checkpoints get worse (ep 240: 48 survived at 1.0).

## 3. Results
### 128 robots per speed (isolated, 6.5 s, 32 per direction)
| dv m/s | FIN | FINC11 | gs11 | **GF180** | GF180 by direction F/B/L/R |
|---|---|---|---|---|---|
| 0.6 | 89 | 121 | 121 | **121** | 32/32/27/30 |
| 0.8 | 56 | 83 | 83 | **87** | 29/**32**/17/9 |
| 1.0 | 42 | 41 | 41 | **69** | 28/**28** (was 0)/11/2 |
| 1.2 | 20 | 20 | 20 | 20 | 20/0/0/0 |
| 1.4 | 10 | 10 | 10 | 10 | 10/0/0/0 |

### 32-robot multi-speed table (old protocol)
Speeds run one after another, so state carries over between them; read as ±3.

| dv | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 | 1.6 |
|---|---|---|---|---|---|---|---|---|
| H7 (bent knees, 28 W) | 32 | 32 | 22 | 16 | 13 | 7 | 2 | 0 |
| FIN | 32 | 31 | 23 | 12 | 13 | 6 | 3 | 0 |
| FINC11 | 32 | 31 | 31 | 18 | 13 | 7 | 3 | 0 |
| **GF180** | 32 | 31 | 31 | **23** | **17** | 4 | 2 | 0 |

### Stepping that keeps going after a push
| | FINC11 | GF180 |
|---|---|---|
| 0.8 m/s, 128 robots, 10 s: survived | 70 | **87** |
| still stepping in last 1 s (10 s after the push) | 75 % | **6.9 %** |
| 32-robot 10 s test at 0.8: stepping / survived | 81 % / 16 | **0 % / 23** |
| 32-robot 10 s test at 0.6: stepping / survived | 71 % / 29 | **9 % / 30** |

### Quiet stand and tracking (same as FINC11)
- Quiet stand (straight knees): 0 steps, 12 W, err 3 mm.
- Forward speed tracking: 0.199 / 0.359 / 0.507 at commands 0.2 / 0.35 / 0.5.
- Side 0.176 / 0.191; back 0.17.
- All 12 s stop tests: stepping in the last 2 s = 0, no falls.

## 4. Videos (side view, 0.25x), in stage3/media/
- `back08_fincc11_side.mp4`: FINC11, back push at 0.8 m/s, keeps stepping in place.
- `back08_grfstop_side.mp4`: gs11, back push at 0.8 m/s, captured, then stops and stands.
- `front08_grfstop_side.mp4`: gs11, front push at 0.8 m/s.
- `back10_grfcatch_side.mp4`: G1 catch (ep 160; ep 180 behaves the same), back push at 1.0 m/s, survives and stops.
- Figure: `fig_grf_back.png` (ICP/CMP/CoP time series).

## 5. Open issues
- **Side pushes:** not improved (0.8: L17 R9; 1.0: L11 R2). There is also a left/right asymmetry. Things tried that gave no gain or made it worse:
  - side catch skill training (G2);
  - side trigger gating by p_fall at 0.95 and 0.99;
  - early standing trigger;
  - OM_SIDEIC = 0.
  The crossover step from the walking policy is the limit. Next idea: train a dedicated lateral (non-crossover) step with the same CMP reward.
- **Back pushes ≥ 1.2 m/s:** 0/32. One catch step cannot reach far enough (ICP is 23 cm past the foot). Needs a two-step catch or a faster first step. A focused training run (G4: 0.95–1.3, stronger CMP weight) made it worse (1.0: 47).
- **"Stop where captured" instead of walking back to the original spot:** this is a design choice and needs the user's OK.
