"""onset.py RECDIR [dv..] : grf_arm vs out / p_fall / catch onset after each push (ticks = 20 ms)."""
import sys, numpy as np
R = sys.argv[1]; dvs = sys.argv[2:] or ['0.6', '0.8', '1.0', '1.2', '1.4']; TH = [0.03, 0.04, 0.05, 0.06, 0.08]
names = ['F', 'B', 'L', 'R']
for dv in dvs:
    try: d = np.load(f'{R}/rec_{dv}.npz')
    except Exception: continue
    arm, out, pf, cat, KP, A = d['arm'] * 1e3, d['out'].astype(bool), d['pf'], d['cat'].astype(bool), d['KP'], d['alive'].astype(bool)
    ic = np.linalg.norm(d['icp'] - d['com'][:, :, :2], axis=2)
    if dv == dvs[0]:
        q = arm[30:95].ravel(); print(f'quiet stand (ticks 30-95, all 128): grf_arm p50 {np.percentile(q,50):.2f} p99 {np.percentile(q,99):.2f} max {q.max():.2f} mm; out {out[30:95].mean():.3f}; |DCM-CoM| max {ic[30:95].max()*1e3:.1f} mm')
    print(f'--- dv {dv}')
    for g in range(4):
        ids = range(32 * g, 32 * g + 32)
        tr = np.array([[arm[KP[i] + k, i] for k in range(6)] for i in ids])
        def first(mask, i):
            w = np.where(mask[KP[i]:KP[i] + 60, i])[0]; return w[0] if len(w) else np.nan
        fo = np.array([first(out, i) for i in ids]); fp = np.array([first(pf > 0.7, i) for i in ids]); fc = np.array([first(cat, i) for i in ids])
        fa = {th: np.array([first(arm > th * 1e3, i) for i in ids]) for th in TH}
        s = ' '.join(f'{k*20}ms:{np.nanmedian(tr[:, k]):5.1f}' for k in range(6))
        lead = ' '.join(f'>{int(th*1e3)}mm@{np.nanmedian(fa[th])*20:.0f}ms(n{np.isfinite(fa[th]).sum()})' for th in TH)
        print(f' {names[g]} surv {A[-1, ids].sum():2d} arm med {s} | out@{np.nanmedian(fo)*20:.0f}ms(n{np.isfinite(fo).sum()}) pf>.7@{np.nanmedian(fp)*20:.0f}ms(n{np.isfinite(fp).sum()}) catch@{np.nanmedian(fc)*20:.0f}ms(n{np.isfinite(fc).sum()}) | {lead}')
