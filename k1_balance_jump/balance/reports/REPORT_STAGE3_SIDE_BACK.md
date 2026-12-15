# Stage 3, step 2/3: crab walk → side catch, and big back pushes (1.2 m/s) — 2026-12-06 ~19:20 JST

No git writes. Everything is runtime patches in balance/stage3 (public repo untouched). Maker torque limits, ankle spring K20/D0.3 unchanged.

## Final configuration BGF2
`stage3/bgf_env.txt` + `CAT_SKILL=stage3/runs/G1_180_keep.pt CAT_SKILL_BIG=stage3/runs/TB2_140_keep.pt` (via ev3.sh / runp3.py)
= FZ5 (stop where captured) + crab skill CX2 in the stack (SKILL_OVR) + CFX (catch fix) + big-push back catch skill TB2 (used when a back
catch starts with |DCM − CoM| > 0.20 m, else G1_180) + TS (2nd catch step rule, no measurable effect) + CAT_DMAX 0.6.

## Results — p128 (128 robots, 32 per direction; push at 2.0–2.5 s from the straight-knee stance)
| push | GF180 | FZ5 | CXF2 (crab) | CFX | **BGF2** | BGF2 back / L / R |
|---|---|---|---|---|---|---|
| 0.6 | 121 | 121 | 119 | 123 | **123** | 32 / 27 / 32 |
| 0.8 | 87 | 87 | 90 | 95 | **95** | 32 / 14 / 17 |
| 1.0 | 69 | 69 | 67 | 78 | **78** | 32 / 10 / 7 |
| 1.2 | 20 | 20 | 20 | 20 | **44** | **24** (was 0) / 0 / 0 |
| 1.4 | 10 | – | – | – | **12** | 2 / 0 / 0 |
Side pushes 0.8 (L/R): GF180 17/9 → BGF2 14/17. 1.0: 11/2 → 10/7.
Note: checkpoint-to-checkpoint noise is large at 1.2 back (TB2 ep60/80/100/120/140/150 → 9/14/10/9/24/24 of 32).

Standard checks (BGF and BGF2 full runs; identical except push 1.0/1.2): quiet stand 20 s 0 steps 12 W (knee 10°); tracking fwd .2/.35/.5 → .199/.359/.507,
side .15 → .146/.153, back .15 → .163; all 12 s stop tests 0 falls, 0 stepping in the last 2 s. push 32: 32/32/32/26/23/10/2/0 (BGF2, 0.2–1.6) vs
FZ5 32/31/31/24/15/4/2/0. 0.8 m/s 10 s (pl08): 95 survived, still stepping in last 1 s 6.3% (FZ5 5.0%, FINC11 75%).

## What was found / done
1. **Crab walk (CX2)** — no crossover, sep ≥ 13 cm, 0.4 m/s cmd → 0.42–0.44 m/s, 0 falls (old O4 skill saturated at 0.19 m/s).
   Eval bug fixed on the way: the stack checkpoint overwrote the crab weights (SKILL_OVR patch).
2. **Right-push weakness was a bug** (diagnosis tool stage3/sidediag.py): right side pushes started the BACK catch skill 0.02 s after the
   push (catch.py judges direction from the ICP relative to the support centre). The back skill then fell. catchfix.py (CFX) cancels a
   newly started back catch unless the DCM is really behind the CoM. Right 0.8: 9 → 17, right 1.0: 0 → 7, total 1.0: 67 → 78.
3. **Side catch with the crab step — not solved.** In a hard side push the body tips over the lead (fall-side) foot; the trail foot unloads
   and lifts passively within 0.1 s, the lead foot carries all the weight and cannot lift for 0.5–0.9 s. Tried:
   - rule: force the crab skill + capture command (sidecatch.py SC=1): 0.8 → 73–75 (worse; left 6).
   - learned side catch skill on the crab base, GRF/CMP reward + no-crossing penalty (SG1, SG3): training survival flat (≈0.37 at 0.7 m/s); eval 0.8 L11 R3.
   - "unload first": trail leg steps inside next to the lead foot (sep 13 cm), then the lead leg crab-steps out (sidetwo.py ST2):
     lead step commanded at 0.3 s but the lead foot only lifts at 0.8 s — the inside foot never takes the weight, CoM is already moving out.
   - same, learned (SG4, 120 eps): 0.8 → 82 (L12 R6), worse than the crossover.
   So the surviving side catches are still F1 crossover steps (trail leg first at 0.10 s, crossing ≈ 17–20 cm).
4. **Back 1.2 m/s.** Found a train/eval mismatch: catch training pushed at 0.8–1.2 s (still bent-knee pose), eval at 2.0–2.5 s (straight-knee pose);
   with eval timing the training survival at 1.1 m/s dropped from 0.76 to 0.20 — the straight stance is much harder to catch from.
   TB2 = GRF/CMP catch training with eval timing, dv 0.9–1.5, CAT_DMAX 0.6, init TB1 (ep100). Alone it forgets small pushes (0.6 back 12/32),
   hence the size switch to G1_180 below 0.20 m DCM offset. The hand-written 2nd catch step (twostep.py) fires but changes nothing (with/without
   identical) — the gain is one longer, better-placed catch step, not a two-step catch.

## Videos (ffprobe-checked)
- `stage3/media/crab_left0.4_front.mp4` (34 s) crab walk left 0.4 m/s
- `stage3/media/right08_cfx_front.mp4` (18 s) right push 0.8 with CFX, survives; `right08_before_front.mp4` (18 s) same robot before the fix, falls
- `stage3/media/back12_bigcatch_side.mp4` (20 s) back 1.2 with the big-push catch (TB2 ep80), survives; `back12_before_side.mp4` (20 s) same robot with G1_180, falls
- `stage3/media/back12_bgf2_side.mp4` (20 s) BGF2 (TB2 ep140), back 1.2, same robot 20, survives

## Open
- Crab-style (no crossover) side catch above ~0.6 m/s: needs a real weight-transfer strategy — e.g. a hip/trunk roll that moves the CMP
  outward before lift-off, a hop-type lead step, or training from bent-knee / ready stance; or accepting crossover for big pushes.
- Back ≥ 1.4 m/s: 2/32. A true two-step catch needs learning of the 2nd step (rule 2nd step has no effect).
- Skill switching is rule-based (DCM-size threshold, CFX direction test).
