"""walkoff.py OUTDIR [--dv 0.8] [--n 64] : push from standing at ~2 s (4 dirs), stand until T1, then each robot gets a
velocity command (fwd 0.3 / back 0.15 / left 0.15 / right 0.15, cycled) for 4 s, then stop and stand 3 s.
Reports: survival, steps after push before the command, stepping in the 1 s before the command, stance offsets
(front-back, separation, yaw) and knee angle at the command time, quiet power, walk-off tracking per command,
falls during walk-off, steps/stepping in the last 1.5 s after the final stop.  --dv 0 = no push (control)."""
import os, sys, json, argparse
import numpy as np, torch
from f1omni_env import F1OmniBatch, stand_all
import f1omni_env
from omni_stack import load_stack, M1
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--dv', type=float, default=0.8); ap.add_argument('--n', type=int, default=64)
ap.add_argument('--T1', type=float, default=8.0); ap.add_argument('--TW', type=float, default=4.0); ap.add_argument('--TS', type=float, default=3.0); ap.add_argument('--rec', type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(1)
N = a.n; nper = N // 4
env = F1OmniBatch(N, stage=2, randomize=False, seed=7, ep_len=10 ** 9, w_energy=0.004, nthread=4, pushes=False); env.kv_walk = 40
net = load_stack(M1, os.environ['SKILL'], env); net.load_state_dict(torch.load(os.environ.get('STACK', os.environ['FIN_STACK']), map_location='cpu')['model']); net.eval()
rg = np.random.default_rng(3)
base = np.repeat([0.0, np.pi, np.pi / 2, -np.pi / 2], nper); ang = base + rg.uniform(-0.35, 0.35, N); KP = 100 + rg.integers(0, 26, N)
D = np.stack([np.cos(ang), np.sin(ang)], 1) * a.dv
CMDS = [(0.3, 0.0), (-0.15, 0.0), (0.0, 0.15), (0.0, -0.15)]
ci = (np.arange(N) // 1) % 4      # command cycles within each push direction block
VC = np.array([CMDS[c] for c in ci])
stand_all(env); env.cmd_fixed = None; env.seg_end[:] = 1e9; env.td_log = []; env.log_td = True
oa, _ = env.obs(); alive = np.ones(N, bool)
K1 = int(a.T1 * 50); K2 = K1 + int(a.TW * 50); K3 = K2 + int(a.TS * 50)
walk = np.zeros((K3, N)); P = np.zeros((K3, N)); com = np.zeros((K3, N, 2)); knee = np.zeros((K3, N)); qa = []
LEGQ = env.qadr[:12]; DB = {}; RT = dict(t=[], tgt=[], icp=[], com3=[], fz=[])
for k in range(K3):
    hv = np.stack([np.cos(env.hd), np.sin(env.hd)], 1); lv = np.stack([-hv[:, 1], hv[:, 0]], 1)
    if K1 <= k < K2: env.v_tgt = hv * VC[:, :1] + lv * VC[:, 1:]
    else: env.v_tgt = np.zeros((N, 2))
    if a.dv > 0:
        hit = np.where(KP == k)[0]
        if len(hit): env.apply_push(hit, D[hit])
    with torch.no_grad(): act = net.dist(torch.from_numpy(oa)).mean.numpy().astype(np.float64)
    _, term, _, info = env.step(act); alive &= ~term; oa, _ = env.obs()
    walk[k] = env.alpha > 0.05; P[k] = env.P_elec; com[k] = env.c[:, :2]
    q = env.qpos()[:, LEGQ]; knee[k] = np.degrees(0.5 * (q[:, 3] + q[:, 9]))
    if k == K1 - 1:
        dx, dy, dyaw = env.legfk.foot_offsets(q); st_off = (dx.copy(), dy.copy() - env.sep0, np.degrees(dyaw))
        hd1 = env.hd.copy(); alive_T1 = alive.copy()
    if k == K2 - 1: alive_T2 = alive.copy()
    if a.rec:
        qa.append(env.st_out[:, :, 1:1 + env.m.nq].copy()); RT['t'].append(k / 50 + 0.02); RT['tgt'].append(env.p_tgt.copy()); RT['icp'].append(env.icp()); RT['com3'].append(env.c.copy()); RT['fz'].append(getattr(env, 'fz', np.zeros(N)).copy())
    if os.environ.get('WODBG'):
        DB.setdefault('alpha', []).append(env.alpha.copy()); DB.setdefault('fz', []).append(getattr(env, 'fz', np.zeros(N)).copy())
        DB.setdefault('gstop', []).append(getattr(env, 'g_stop', np.zeros(N)).copy()); DB.setdefault('marg', []).append(getattr(env, 'g_marg', np.zeros(N)).copy())
        DB.setdefault('on', []).append(env.on.copy()); DB.setdefault('cat', []).append(np.asarray(getattr(env, 'cat_on', np.zeros(N)), float).copy())
        DB.setdefault('pf', []).append(getattr(env, 'p_fall', np.zeros(N)).copy()); DB.setdefault('crouch', []).append(getattr(env, 'crouch', np.zeros(N)).copy())
        DB.setdefault('knee', []).append(knee[k].copy()); DB.setdefault('P', []).append(P[k].copy()); DB.setdefault('gdist', []).append(getattr(env, 'g_dist', np.zeros(N)).copy())
        DB.setdefault('mode', []).append(env.mode.copy()); DB.setdefault('cap', []).append(getattr(env, 'g_cap', np.zeros(N)).copy())
al = alive
td = env.td_log
def nsteps(t0, t1): return np.array([sum(1 for x in td if x[0] == i and t0 <= x[1] < t1) for i in range(N)])
tp = KP / 50.0
s_after = np.array([sum(1 for x in td if x[0] == i and tp[i] <= x[1] < a.T1) for i in range(N)])
s_pre = nsteps(a.T1 - 3, a.T1)
s_end = nsteps(a.T1 + a.TW + 1.5, 99)
hv1 = np.stack([np.cos(hd1), np.sin(hd1)], 1); lv1 = np.stack([-hv1[:, 1], hv1[:, 0]], 1)
k5 = K1 + 50; dvv = (com[K2 - 1] - com[k5]) / ((K2 - 1 - k5) / 50)
vm = np.stack([(dvv * hv1).sum(1), (dvv * lv1).sum(1)], 1)
r = dict(dv=a.dv, n=N, survived=int(al.sum()), alive_at_cmd=int(alive_T1.sum()), alive_after_walk=int(alive_T2.sum()), fell_walkoff_by_cmd=[int((alive_T1 & ~alive_T2 & (ci == c)).sum()) for c in range(4)], by_dir={d: int(al[j * nper:(j + 1) * nper].sum()) for j, d in enumerate(['front', 'back', 'left', 'right'])})
m = al
r['steps_after_push_to_T1'] = float(s_after[m].mean()) if m.any() else None
r['robots_stepping_last3s_before_cmd'] = float((s_pre[m] > 0).mean()) if m.any() else None
r['stepping_frac_last1s_before_cmd'] = float(walk[K1 - 50:K1, m].mean()) if m.any() else None
r['quiet_P_W_last1s_before_cmd'] = float(P[K1 - 50:K1, m].mean()) if m.any() else None
r['knee_deg_at_cmd_mean'] = float(knee[K1 - 1, m].mean()) if m.any() else None
r['stance_at_cmd'] = dict(abs_dx_mm=float(np.abs(st_off[0][m]).mean() * 1e3), max_abs_dx_mm=float(np.abs(st_off[0][m]).max() * 1e3),
                          dsep_mm=float(np.abs(st_off[1][m]).mean() * 1e3), max_dsep_mm=float(np.abs(st_off[1][m]).max() * 1e3),
                          abs_dyaw_deg=float(np.abs(st_off[2][m]).mean()), irregular_frac=float(((np.abs(st_off[0]) > 0.04) | (np.abs(st_off[1]) > 0.03) | (np.abs(st_off[2]) > 5))[m].mean()))
r['walkoff'] = {}
for c, (vf, vl) in enumerate(CMDS):
    s = m & (ci == c)
    r['walkoff'][f'{vf},{vl}'] = dict(n=int(s.sum()), v_meas=[float(vm[s, 0].mean()), float(vm[s, 1].mean())] if s.any() else None)
r['stepping_frac_last1s_end'] = float(walk[-50:, m].mean()) if m.any() else None
r['steps_last1.5s_end'] = float(s_end[m].mean()) if m.any() else None
fz_n = getattr(env, 'fz_n', None); r['freeze_events'] = float(fz_n[m].mean()) if fz_n is not None and m.any() else None
print(json.dumps(r), flush=True); json.dump(r, open(os.path.join(a.out, 'walkoff.json'), 'w'), indent=1)
if DB: np.savez_compressed(os.path.join(a.out, 'dbg.npz'), alive=al, tp=tp, st_dx=st_off[0], st_ds=st_off[1], st_dyaw=st_off[2], **{k: np.array(v) for k, v in DB.items()})
if a.rec: np.savez_compressed(os.path.join(a.out, 'rec.npz'), qpos=np.array(qa), dv=D, tpush=tp, alive=al, com=np.array(RT['com3']), t=np.array(RT['t']), tgt=np.array(RT['tgt']), icp=np.array(RT['icp']), fz=np.array(RT['fz']), cmds=VC, st_dx=st_off[0], st_ds=st_off[1], st_dyaw=st_off[2])
