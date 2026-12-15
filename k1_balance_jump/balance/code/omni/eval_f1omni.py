"""[stage 1c: policy step gate] Stage-1b evaluation (32 robots, deterministic actions, no randomisation), same protocol as balance/eval_bal.py.
usage: python3 eval_f1bal.py MODEL OUTDIR [--only track|push] [--dv ...] [--rec CASE] [--f1]
MODEL may be the raw F1 checkpoint (81 inputs): new inputs are padded with zero weights (= F1 + gait-trigger rule)."""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/f1learn'); sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/f1base')
import numpy as np, torch
from f1omni_env import F1OmniBatch as F1BalBatch, stand_all
from omni_stack import load_stack, M1
ap = argparse.ArgumentParser(); ap.add_argument('model', help='omni skill ckpt, or stack ckpt with --stack'); ap.add_argument('--stack', default=''); ap.add_argument('out'); ap.add_argument('--n', type=int, default=32)
ap.add_argument('--dv', type=float, nargs='+', default=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
ap.add_argument('--only', default=''); ap.add_argument('--T', type=float, default=6.5); ap.add_argument('--long', type=int, default=0); ap.add_argument('--rec', default='')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(1)
N = a.n; nper = N // 4
env = F1BalBatch(N, stage=2, randomize=False, seed=7, ep_len=10 ** 9, w_energy=0.004, nthread=4, pushes=False)
env.kv_walk = 40
net = load_stack(M1, a.model, env)
if a.stack:
    net.load_state_dict(torch.load(a.stack, map_location='cpu')['model'])
net.eval()
DIRS = {'front': (1, 0), 'back': (-1, 0), 'left': (0, 1), 'right': (0, -1)}


def act(oa):
    with torch.no_grad():
        return net.dist(torch.from_numpy(oa)).mean.numpy().astype(np.float64)


def run(T, vfun=None, shift=None, push=None, rec=False):
    stand_all(env); env.cmd_fixed = vfun; env.td_log = []; env.log_td = True
    oa, _ = env.obs(); alive = np.ones(N, bool); L = dict(omni=[], t=[], com=[], tgt=[], icp=[], feet=[], en=[], P=[], sat=[], arm=[], qpos=[], need=[], on=[], walk=[])
    for k in range(int(T * 50)):
        t = k / 50
        if shift is not None and k == 50:
            hv = np.stack([np.cos(env.hd), np.sin(env.hd)], 1); lv = np.stack([-hv[:, 1], hv[:, 0]], 1)
            env.p_tgt = env.c[:, :2] + hv * shift[0] + lv * shift[1]
        if push is not None:
            hit = np.where(push[0] == k)[0]
            if len(hit): env.apply_push(hit, push[1][hit])
        _, term, _, info = env.step(act(oa)); alive &= ~term
        if term.any():   # keep fallen robots frozen at reset pose (excluded from stats)
            pass
        oa, _ = env.obs()
        for kk, v in (('t', t + 0.02), ('com', env.c.copy()), ('tgt', env.p_tgt.copy()), ('icp', env.icp()), ('feet', env.feet()),
                      ('en', info['en']), ('P', env.P_elec.copy()), ('sat', info['sat']), ('arm', info['arm']), ('need', info['need']), ('on', env.on.astype(float)), ('walk', (env.alpha > 0.05).astype(float)), ('omni', env.mode.astype(float))):
            L[kk].append(np.where(alive, v, np.nan) if np.ndim(v) == 1 and kk not in ('t',) else v)
        if rec:
            L['qpos'].append(env.st_out[:, :, 1:1 + env.m.nq].copy())   # 4 substeps = 200 Hz
    return {k: np.array(v) for k, v in L.items() if len(v)}, alive


def push_set(dv, seed=3):
    """4 base directions x 8 robots; per robot direction jitter +-20 deg and push time 2.0-2.5 s (same draw for every model)"""
    rg = np.random.default_rng(seed)
    base = np.repeat([0.0, np.pi, np.pi / 2, -np.pi / 2], nper)
    ang = base + rg.uniform(-0.35, 0.35, N); kp = 100 + rg.integers(0, 26, N)
    return np.stack([np.cos(ang), np.sin(ang)], 1) * dv, kp


def placement(td, t0=None):
    sel = [x for x in td if (t0 is None or x[1] >= t0)]
    rs = [x for x in sel if x[5]]
    out = dict(n=len(sel), n_recovery=len(rs))
    if rs:
        d = np.hypot([x[3] for x in rs], [x[4] for x in rs])
        out.update(d_mean_mm=float(d.mean() * 1e3), d_med_mm=float(np.median(d) * 1e3),
                   dx_mean_mm=float(np.mean([x[3] for x in rs]) * 1e3), dy_absmean_mm=float(np.mean(np.abs([x[4] for x in rs])) * 1e3))
    return out


res = json.load(open(os.path.join(a.out, 'eval.json'))) if os.path.exists(os.path.join(a.out, 'eval.json')) else {}
if a.only in ('', 'track'):
    cases = {'stand20': (20, None, None), 'stand': (8, None, None), 'fwd0.2': (8, lambda t: (0.2 if t >= 1 else 0, 0), None),
             'fwd0.35': (8, lambda t: (0.35 if t >= 1 else 0, 0), None), 'fwd0.5': (8, lambda t: (0.5 if t >= 1 else 0, 0), None),
             'left0.15': (8, lambda t: (0, 0.15 if t >= 1 else 0), None), 'shift0.3': (6, None, (0.3, 0)),
             'shift_side0.15': (6, None, (0, 0.15)), 'shift_back0.2': (6, None, (-0.2, 0)), 'shift_diag': (6, None, (-0.1, 0.1)),
             'back0.15': (8, lambda t: (-0.15 if t >= 1 else 0, 0), None), 'right0.15': (8, lambda t: (0, -0.15 if t >= 1 else 0), None)}
    if a.long:
        cases = {'shift0.3_12s': (12, None, (0.3, 0)), 'shift_side0.15_12s': (12, None, (0, 0.15)), 'fwd0.2_stop_12s': (12, lambda t: (0.2 if 1 <= t < 5 else 0, 0), None), 'back0.2_12s': (12, None, (-0.2, 0)), 'side0.25_12s': (12, None, (0, -0.25)), 'back0.15_stop_12s': (12, lambda t: (-0.15 if 1 <= t < 5 else 0, 0), None)}
    res.setdefault('track', {})
    for nm, (T, vf, sh) in cases.items():
        L, al = run(T, vf, sh, rec=(a.rec == nm))
        k3 = int(3 * 50)
        en = L['en'][k3:]; vm = None
        if vf is not None:
            c = L['com'][:, al, :2]; k5 = int((T - 4) * 50)
            vv = (c[-1] - c[k5]) / (len(c) - 1 - k5) * 50
            hv = np.stack([np.cos(env.hd[al]), np.sin(env.hd[al])], 1)
            vm = [float(np.mean((vv * hv).sum(1))), float(np.mean(vv[:, 0] * -hv[:, 1] + vv[:, 1] * hv[:, 0]))]
            vc_ = vf(T)
        r = dict(n=N, falls=int((~al).sum()), com_err_mean_mm=float(np.nanmean(en) * 1e3) if al.any() else None,
                 com_err_p95_mm=float(np.nanpercentile(en, 95) * 1e3) if al.any() else None, com_err_final_mm=float(np.nanmean(L['en'][-1]) * 1e3) if al.any() else None,
                 v_meas=vm, v_cmd=list(vf(T)) if vf else [0, 0], steps_per_robot=float(env.nstep.mean()),
                 P_mean_W=float(np.nanmean(L['P'])), sat_frac=float(np.nanmean(L['sat'])), grf_arm_mean_mm=float(np.nanmean(L['arm']) * 1e3),
                 placement=placement(env.td_log), gate_on_frac=float(np.nanmean(L['on'][:, al])), stepping_frac=float(np.nanmean(L['walk'][:, al])),
                 stepping_frac_last2s=float(np.nanmean(L['walk'][-100:, al])), omni_frac=float(np.nanmean(L['omni'][:, al])) if al.any() else None)
        res['track'][nm] = r; print(nm, json.dumps(r), flush=True)
        if a.rec == nm:
            np.savez_compressed(os.path.join(a.out, f'rec_{nm}.npz'), qpos=L['qpos'], **{k: L[k] for k in ('t', 'com', 'tgt', 'icp', 'feet')})
if a.only in ('', 'push'):
    res.setdefault('push', {})
    for dv in a.dv:
        D, KP_ = push_set(dv)
        L, al = run(a.T, None, None, push=(KP_, D), rec=(a.rec == f'push{dv}'))
        st = env.nstep.copy()
        r = dict(dv=dv, impulse_Ns=float(env.M * dv), success=float(al.mean()), survived=int(al.sum()),
                 by_dir={d: int(al[j * nper:(j + 1) * nper].sum()) for j, d in enumerate(DIRS)},
                 steps_after_push=float(np.mean([sum(1 for x in env.td_log if x[0] == i and x[1] >= 2.0) for i in np.where(al)[0]])) if al.any() else None,
                 max_disp_m=float(np.nanmean(np.nanmax(L['en'][125:], 0))) if al.any() else None,
                 final_err_mm=float(np.nanmean(L['en'][-1]) * 1e3) if al.any() else None,
                 sat_frac=float(np.nanmean(L['sat'][125:])), steps_before_push=float(np.mean([sum(1 for x in env.td_log if x[0] == i and x[1] < 2.0) for i in range(N)])),
                 stepping_frac_last1s=float(np.nanmean(L['walk'][-50:, al])) if al.any() else None, placement_after_push=placement(env.td_log, 2.0))
        res['push'][str(dv)] = r; print('push', json.dumps(r), flush=True)
        if a.rec == f'push{dv}':
            np.savez_compressed(os.path.join(a.out, f'rec_push{dv}.npz'), qpos=L['qpos'], dv=D, tpush=KP_ / 50.0, **{k: L[k] for k in ('t', 'com', 'tgt', 'icp', 'feet')})
json.dump(res, open(os.path.join(a.out, 'eval.json'), 'w'), indent=1)
