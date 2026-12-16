import numpy as np, sys
for v in sys.argv[2:]:
    d = np.load(f'{sys.argv[1]}/rec_{v}.npz'); al = d['alive']; cat = d['cat']; ic = d['icp'] - d['com'][..., :2]
    print('== v', v)
    for r in range(96, 128):
        surv = al[-1, r] > 0.5; tdie = np.argmax(al[:, r] < 0.5) if not surv else -1
        icm = np.abs(ic[:, r, 1]).max(); cf = cat[:, r] > 0.5; t0 = np.argmax(cf) if cf.any() else -1
        side = d['catside'][t0, r] if t0 >= 0 else np.nan; leg = d['catleg'][t0, r] if t0 >= 0 else np.nan
        ncat = int(((cf[1:]) & (~cf[:-1])).sum())
        print(r, 'S' if surv else f'F@{tdie}', f'icmax={icm:.3f} t_cat={t0} leg={leg} side={side} ncat={ncat} KP={d["KP"][r]:.0f} D={d["D"][r]}')
