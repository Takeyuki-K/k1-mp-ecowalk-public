# Stage 14: rule change for right forward-oblique failures (on top of F13)

**Final pick: F14S** = F13 + `legsel.py` (early right catch + reach cap), `F14S_env.txt`:
F13_env + `L14_MODE=none L14_EARLY=1 L14_FX=0.25 L14_ETHR=-1 L14_EIC=0.125 L14_EWIN=15 L14_SD=0.30`.
No physical/XML change. Same policies as F13. Not pushed to git.

## Problem (from F13)
The remaining right failures were pushes 12–18° forward of pure right, at 0.8–1.0 m/s. Right after the push the gait lifts the LEFT foot, so the right foot carries ≥90% of the weight while the CoM drifts right past it. p_fall stays < 0.3 for about 8–12 ticks, so the catch starts too late. The result is a short step and a late catch.

## Mechanism (`legsel.py`, installed last in tcatch)
- **Selection** (body-yaw frame):
  - the catch leg is right;
  - `ic_y < 0` and `ic_x > FX·|ic_y|`;
  - right load share > LD (0.9).
- **Early trigger.** The catch fires without waiting for p_fall (`CA.THR → ETHR = -1` only for these robots) when all of the following hold:
  - `ic_y < -EIC (0.125)`;
  - the forward-oblique condition (FX 0.25);
  - right load > 0.9 and left load < 20 N;
  - within EWIN = 15 ticks of the lift-off.

  The EWIN limit removes false triggers during normal recovery stepping at 0.6.
- **L14_SD.** For early-triggered right catches, the DCM step target is recomputed during FREEZE and capped at 0.30 instead of the `T11_SDMAX` 0.25 side cap. This fixes the short right step (−0.19 m from the CoM vs −0.28 in the successes).
- Leg re-choice modes (`L14_MODE` front / cross / pre) are implemented but not used, because they did not help.

## Variants (right pushes, survivors /32, 0.6/0.8/1.0/1.2/1.4 m/s)

### Seed 3

| run | change | right s3 |
|---|---|---|
| F13 | ref | 32/28/27/31/28 |
| vF | (a) front catch | 32/28/27/31/29 |
| vC | (a) crossover (left leg) | 32/27/27/31/29 |
| vCb | crossover + generic net | 32/27/27/31/29 |
| vP | (b) weight-shift pre-step | 32/27/27/31/29 |
| vE0 | early trigger, EIC .17 | 32/28/29/31/30 |
| vEP/vEC/vEF | early + pre / cross / front | 32/27/26/30/28, 32/27/26/30/28, 32/28/26/30/28 |
| vE1 | EIC .12 | 28/32/29/31/28 (false triggers at 0.6) |
| vE2–vE4 | FX / LD / ELA variants | 28/32/26–29/30–31/28–30 |
| vE5/vE6 | ETHR .005/.01 | 31/32/29/30/30 |
| vE8/vE9 | EWIN 15/8 | 31/32/29/30/30 |
| **F14 (vE10)** | EIC .125 EWIN 15 | **32/32/29/30/30** |
| **F14S (s30)** | F14 + L14_SD .30 | **32/32/30/30/30** |
| s35 | F14 + L14_SD .35 | 32/32/31/31/29 |

### Seed 5

| run | right s5 |
|---|---|
| F14 | 32/32/28/31/29 |
| s30 (F14S) | 32/32/32/31/28 |
| s35 | 32/32/32/31/28 |

### Right, seeds 3+5 (/64)

| run | right s3+5 | % |
|---|---|---|
| F13 | 64/56/53/62/57 | 100/87.5/82.8/96.9/89.1 |
| F14 | 64/64/57/61/59 | 100/100/89.1/95.3/92.2 |
| **F14S** | **64/64/62/61/58** | **100/100/96.9/95.3/90.6** |
| s35 | 64/64/63/62/57 | 100/100/98.4/96.9/89.1 |

**Conclusions.**
- Changing the catch leg (front, crossover or pre-step) changed nothing. Timing was the bottleneck, not leg choice.
- Combining the leg change with the early trigger made results worse.
- The early trigger plus the reach cap give right >90% at every speed (F14S).

## F14S vs F13, all directions, seeds 3+5 (/64)

| dir | F13 | F14S |
|---|---|---|
| front | 64/62/60/64/63 | 64/62/60/64/63 (same) |
| back | 64/64/64/63/60 | 64/64/64/63/60 (same) |
| left | 53/60/59/58/62 | 53/60/59/58/62 (same) |
| right | 64/56/53/62/57 | **64/64/62/61/58** |
| total /256 | 245/242/236/247/242 | 245/250/245/246/243 |

- The selection is right-side only, so front, back and left are bit-identical to F13.
- `--vid 111` rerun (F14Sv) is identical to seed 3.

## Standard checks (F14S, `cmp13.py F14S`, `trqsurv.py`)

| check | F13 | F14S |
|---|---|---|
| quiet stand | 0 steps, 12.0 W, 0 falls, straight knees | same (stand keys identical to B2c) |
| tracking L / R / B | 0.146 / −0.153 / −0.163 | same |
| long 12 s run | 0 falls | 0 falls |
| plong T10, 0.4/0.6/0.8 | 32/32/31 | 32/32/31 |
| walk-off, dv 1.0, n 64 | 59 | **61** |
| 12 s push, dv 0.8 | 111 (right 20) | **115 (right 24)** |
| 12 s push, dv 1.0 | 116 (right 24) | **120 (right 28)** |
| torque peak | 72.6 Nm, no overshoot | 72.6 Nm, no overshoot (RhipY 48.0), ankle roll 0 |

The early trigger never fires in quiet stand or tracking: `l14_cnt` = 0 at 0.6, and there is no stand stepping.

## Failure-pattern change (right)
- **1.0 m/s.** F14 had 7 failures; F14S has 2:
  - s3 robot 121 is a late catch (t_cat 122, KP+3, which is outside the trigger window);
  - s3 robot 110 is a new failure (dies at 248, a late multi-step).

  All other early-caught robots now land far enough and survive.
- **1.2 m/s.** 3 failures: s3 robots 117 and 120, s5 robot 115. All are forward-oblique (D ≈ (0.35, −1.15)), with 2–3 catches and fast falls (about 45 ticks after the catch). The first right step is not enough at this speed, and the next step does not come in time.
- **1.4 m/s.** 6 failures:
  - mostly pure-side big pushes, D ≈ (0.05, −1.40): s3 robots 116 and 118, s5 robot 106;
  - s5 robots 101 and 127 (oblique);
  - s5 robot 115, a late fall at 319 with no side catch.

  For the pure-side ones, the big-side multi-step (sidecap/STS) is the limit.
- **12 s push.** Some right robots still fall late (>6.5 s) at 0.8. This is better than F13 but not zero.

## Recommended next step
1. **Left 0.6 (82.8%) is now the weakest cell overall.** Mirror the analysis that was done for the right side: the same light/heavy-foot timing issue is likely.
2. **Right 1.2/1.4 forward-oblique and big-side pushes.** Allow a second early step: a quick left cross-in, or a second right step with a larger reach for the early-caught robots.
3. **Learned option.** Retrain the right catch skill longer with F14S routing, so the early-trigger states are in-distribution.

## Files
- `legsel.py`; `F14_env.txt`, `F14S_env.txt`
- `res/{vF..vE12, F14_p, F14s5, F14v, s30, s30s5, s35, s35s5, F14S_*}`
- `rec13.py` records `l14` and `l14_cnt`
