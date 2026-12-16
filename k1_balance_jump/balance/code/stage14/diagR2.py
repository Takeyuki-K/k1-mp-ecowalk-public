import numpy as np, sys
# per right robot: routing at catch start (side flag at t0+3, |ic| at t0 -> small/big), survival
for v in sys.argv[2:]:
    d = np.load(f'{sys.argv[1]}/rec_{v}.npz'); al = d['alive']; cat = d['cat']; ic = d['icp'] - d['com'][..., :2]
    agg = {}
    for r in range(96, 128):
        cf = cat[:, r] > 0.5
        if not cf.any(): k = 'nocatch'
        else:
            t0 = np.argmax(cf); s = d['catside'][min(t0 + 3, len(cf) - 1), r] > 0.5; n = np.linalg.norm(ic[t0, r])
            k = ('side-' + ('big' if n > 0.235 else 'small')) if s else 'nonside'
        a = agg.setdefault(k, [0, 0]); a[0] += 1; a[1] += al[-1, r] > 0.5
    print(v, {k: f'{b}/{a}' for k, (a, b) in agg.items()})
