"""cmp6.py NAME : summary of evalall.sh outputs (standard checks vs B2c, plong, walk-off, 12 s, torque)."""
import json, re, sys, numpy as np
B = '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code'; N = sys.argv[1]; O = f'{B}/stage13/res'
def parse(f):
    R = {}
    for l in open(f):
        m = re.match(r'^(\S+) (\{.*\})$', l.strip())
        if m:
            try: R[m.group(1)] = json.loads(m.group(2))
            except Exception: pass
    return R
nd = []
for a, b in ((f'{B}/stage3/eval/B2c_track.out', f'{O}/{N}_track.out'), (f'{B}/stage3/eval/B2c_long.out', f'{O}/{N}_long.out')):
    A, Bb = parse(a), parse(b)
    for k in A:
        if k == 'legcol': continue
        if json.dumps(A[k], sort_keys=True) != json.dumps(Bb.get(k), sort_keys=True): nd.append(k)
T = parse(f'{O}/{N}_track.out'); L = parse(f'{O}/{N}_long.out')
st = T.get('stand', {}); print('standard: keys differing from B2c:', nd or 'NONE')
print(f"  stand steps {st.get('steps_per_robot')} P {st.get('P_mean_W', 0):.1f} W falls {st.get('falls')}; track left {T['left0.15']['v_meas'][1]:.3f} right {T['right0.15']['v_meas'][1]:.3f} back {T['back0.15']['v_meas'][0]:.3f}")
print('  long 12 s: falls', [L[k]['falls'] for k in L if k != 'legcol'], 'stepping last2s', [round(L[k].get('stepping_frac_last2s', 0), 2) for k in L if k != 'legcol'])
P = [json.loads(l[5:]) for l in open(f'{O}/{N}_plong.out') if l.startswith('push ')]
print('  plong T10:', [(p['dv'], p['survived'], round(p['stepping_frac_last1s'], 3)) for p in P])
w = json.load(open(f'{O}/wo/{N}/walkoff.json'))
print(f"  walk-off dv1.0 n64: survived {w['survived']} alive_at_cmd {w['alive_at_cmd']} walkoff_falls {w['fell_walkoff_by_cmd']} stepFr1s_before_cmd {w['stepping_frac_last1s_before_cmd']:.3f} P {w['quiet_P_W_last1s_before_cmd']:.1f}")
for dv in ('0.8', '1.0'):
    r = np.load(f'{O}/{N}_p12/rec_{dv}.npz'); al = r['alive']; wk = r['walk']; vc = r['vc']; s = al[-1]
    sp = np.linalg.norm(vc[-1, :, :2], axis=1)[s]
    print(f"  12 s dv{dv}: surv {s.sum()} late falls(>6.5 s) {int((al[325] & ~al[-1]).sum())} stepping last1s {wk[-50:, s].mean() * 100:.1f}% robots stepping last1s {int(wk[-50:, s].any(0).sum())} median v {np.median(sp):.3f}")
t = json.load(open(f'{O}/{N}_trq.json'))
print('  torque applied peak', t['applied_peak'], 'over limit:', any(t['over']))
