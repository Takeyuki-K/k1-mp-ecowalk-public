"""grfaudit.py REC.npz : GRF line-of-action audit (stage 11). grf_arm = perpendicular distance CoM <-> GRF line through CoP with direction
(CoM - CMP) (exactly env.g_dline up to the free moment); counter = moment about CoM opposing the horizontal angular momentum (Nm, + = opposes)."""
import sys, numpy as np
d = np.load(sys.argv[1]); com, cop, cmp_, icp, L, A, load, feet, KP, D = (d[k] for k in ('com', 'cop', 'cmp', 'icp', 'Lam', 'alive', 'load', 'feet', 'KP', 'D'))
cat, leg = d['cat'], d['catleg']; T, N = A.shape; m = 35.7
def metrics(i, a, b):
    s = slice(a, b); al = A[s, i] > 0; c = com[s, i]; p = cop[s, i]; q = cmp_[s, i]
    u = np.c_[c[:, :2] - q, c[:, 2]]; r = c - np.c_[p, np.zeros(len(p))]
    arm = np.linalg.norm(np.cross(r, u), axis=1) / np.linalg.norm(u, axis=1)
    F = u / u[:, 2:3] * (m * 9.81)                                    # GRF approx (vertical = mg) along u
    tau = np.cross(np.c_[p, np.zeros(len(p))] - c, F)[:, :2]; Lh = L[s, i, :2]
    cnt = -np.sum(tau * Lh, 1) / np.maximum(np.linalg.norm(Lh, axis=1), 1e-6)
    ok = al & np.isfinite(arm)
    f = lambda x: float(np.nanmean(x[ok])) if ok.any() else np.nan
    return dict(arm=f(arm) * 1e3, cop=f(np.linalg.norm(p - c[:, :2], axis=1)) * 1e3, cmp=f(np.linalg.norm(q - c[:, :2], axis=1)) * 1e3,
                cmpdcm=f(np.linalg.norm(q - icp[s, i], axis=1)) * 1e3, Lh=f(np.linalg.norm(Lh, axis=1)), counter=f(cnt))
def td_info(i):
    k0 = KP[i]; w = np.where(cat[k0:, i])[0]
    if not len(w): return None, None, None
    t0 = k0 + w[0]; lg = leg[t0, i]
    for k in range(t0 + 2, min(t0 + 60, T)):
        if load[k, i, lg] > 50 and load[k - 1, i, lg] <= 50:
            reach = abs(feet[k, i, lg, 1] - feet[k0, i, lg, 1]); return (k - k0) * 20, reach, abs(feet[k, i, lg, 1] - com[k, i, 1])
    return None, None, None
grp = dict(front=range(0, 32), back=range(32, 64), left=range(64, 96), right=range(96, 128))
for g, rr in grp.items():
    for surv in (True, False):
        ids = [i for i in rr if bool(A[-1, i]) == surv]
        if not ids: continue
        ph = {}
        for name in ('push+swing', 'touchdown/stance', 'recovery'):
            vals = []
            for i in ids:
                ms, reach, _ = td_info(i); k0 = KP[i]; tdk = k0 + (ms // 20 if ms else 15)
                a, b = {'push+swing': (k0, tdk), 'touchdown/stance': (tdk, tdk + 10), 'recovery': (k0 + 25, k0 + 75)}[name]
                vals.append(metrics(i, a, min(b, T)))
            ph[name] = {k: np.nanmean([v[k] for v in vals]) for k in vals[0]}
        tds = [td_info(i) for i in ids]; ms = [t[0] for t in tds if t[0] is not None]; re = [t[1] for t in tds if t[0] is not None]; rc = [t[2] for t in tds if t[0] is not None]
        print(f'{g:5s} {"surv" if surv else "fall"} n={len(ids):2d} first TD {np.mean(ms) if ms else np.nan:4.0f} ms (n {len(ms)}), lat reach {np.mean(re) if re else np.nan:.3f} m, foot-CoM y at TD {np.mean(rc) if rc else np.nan:.3f}')
        for k, v in ph.items(): print('   %-17s grf_arm %5.1f mm | CoP-CoM %5.0f | CMP-CoM %5.0f | CMP-DCM %5.0f mm | |L_h| %5.2f | counter-moment %+6.1f Nm' % (k, v['arm'], v['cop'], v['cmp'], v['cmpdcm'], v['Lh'], v['counter']))
for i in (101,):
    print('robot', i, 'alive', bool(A[-1, i]), td_info(i), {k: {kk: round(vv, 1) for kk, vv in metrics(i, a, b).items()} for k, (a, b) in dict(push=(KP[i], KP[i] + 10), stance=(KP[i] + 10, KP[i] + 20), rec=(KP[i] + 25, KP[i] + 75)).items()})
