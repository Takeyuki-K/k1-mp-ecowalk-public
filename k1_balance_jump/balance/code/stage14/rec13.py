"""rec4.py OUT --dv ... [--n 128] : p128 push protocol (same draws as eval_f1omni push_set) with per-step logging for
formula verification: CoM, vCoM, DCM (LIPM), CMP/CoP (grfcap), feet (ankle), foot loads (touch), alive, catch flags."""
import os, sys, json, argparse, numpy as np, torch
sys.path.insert(0, "/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/stage4"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ikcatch; ikcatch.install()
import tcatch; tcatch.install()
if os.environ.get('IKC_RL'): import ikrl; ikrl.install_eval(os.environ['IKC_RL']); print('ikrl', os.environ['IKC_RL'], flush=True)
from f1omni_env import F1OmniBatch, stand_all
import f1omni_env as FO
from omni_stack import load_stack, M1
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--n', type=int, default=128)
ap.add_argument('--dv', type=float, nargs='+', default=[1.0]); ap.add_argument('--T', type=float, default=6.5); ap.add_argument('--vid', type=int, nargs='*', default=[])
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(1)
N = a.n; nper = N // 4
env = F1OmniBatch(N, stage=2, randomize=False, seed=7, ep_len=10 ** 9, w_energy=0.004, nthread=4, pushes=False); env.kv_walk = 40
net = load_stack(M1, os.environ['SKILL'], env); net.load_state_dict(torch.load(os.environ.get('STACK') or os.environ['FIN_STACK'], map_location='cpu')['model']); net.eval()
def push_set(dv, seed=int(os.environ.get('PSEED', '3'))):
    rg = np.random.default_rng(seed); base = np.repeat([0.0, np.pi, np.pi / 2, -np.pi / 2], nper)
    ang = base + rg.uniform(-0.35, 0.35, N); kp = 100 + rg.integers(0, 26, N)
    return np.stack([np.cos(ang), np.sin(ang)], 1) * dv, kp
TN = [f'{s}_{p}_touch' for s in ('left', 'right') for p in ('heel', 'meta', 'toe')]
res = {}
for dv in a.dv:
    D, KP = push_set(dv); stand_all(env); env.cmd_fixed = None; oa, _ = env.obs(); alive = np.ones(N, bool)
    L = {k: [] for k in ('com', 'vc', 'icp', 'cmp', 'cop', 'feet', 'load', 'alive', 'cat', 'ik', 'yaw', 'Lam', 'tau', 'qd', 'walk', 'ikph', 'iktgt', 'ikerr', 'pel', 'catD', 'catleg', 'catside', 'arm', 'marg', 'out', 'pf', 'tgt5', 'route', 'l14')}
    QV = []
    for k in range(int(a.T * 50)):
        hit = np.where(KP == k)[0]
        if len(hit): env.apply_push(hit, D[hit])
        with torch.no_grad(): act = net.dist(torch.from_numpy(oa)).mean.numpy().astype(np.float64)
        L['l14'].append(getattr(env, 'l14_sel', np.zeros(N, bool)).copy()); L['route'].append(getattr(env, 't13_route', np.zeros(N, np.int8)).copy())
        if hasattr(env, 't13_route'): env.t13_route[:] = 0
        _, term, _, info = env.step(act); alive &= ~term; oa, _ = env.obs()
        sd = env.sd_out_all; ld = np.stack([sum(sd[:, :, env.sens[f'{s}_{p}_touch'][0]].mean(1) for p in ('heel', 'meta', 'toe')) for s in ('left', 'right')], 1)
        L['com'].append(env.c.copy()); L['vc'].append(env.vc.copy()); L['icp'].append(env.icp()); L['cmp'].append(getattr(env, 'g_cmp', np.full((N, 2), np.nan)).copy())
        L['cop'].append(getattr(env, 'g_cop', np.full((N, 2), np.nan)).copy()); L['feet'].append(env.feet().copy()); L['load'].append(ld)
        L['alive'].append(alive.copy()); L['cat'].append(getattr(env, 'cat_on', np.zeros(N, bool)).copy()); L['ik'].append(getattr(env, 'ik_on', np.zeros(N, bool)).copy())
        L['yaw'].append(env.yaw()); L['Lam'].append(getattr(env, 'g_L', np.zeros((N, 3))).copy()); L['walk'].append(env.alpha > 0.05)
        L['ikph'].append(np.where(getattr(env, 'ik_on', np.zeros(N, bool)), getattr(env, 'ik_ph', np.zeros(N)), -1)); L['iktgt'].append(getattr(env, 'ik_tgt', np.zeros((N, 2))).copy()); L['ikerr'].append(getattr(env, 'ik_err', np.zeros(N)).copy()); L['pel'].append(env.qpos()[:, :7].copy())
        if a.vid: QV.append(env.st_out[a.vid][:, :, 1:1 + env.m.nq].transpose(1, 0, 2).copy())
        L['catD'].append(getattr(env, 'cat_D', np.zeros((N, 2))).copy()); L['catleg'].append(getattr(env, 'cat_leg', np.zeros(N)).copy()); L['catside'].append(getattr(env, 'cat_side', np.zeros(N, bool)).copy()); L['arm'].append(getattr(env, 'g_dline', np.zeros(N)).copy()); L['marg'].append(getattr(env, 'g_marg', np.zeros(N)).copy()); L['out'].append(env._support()[1].copy()); L['pf'].append(getattr(env, 'p_fall', np.zeros(N)).copy()); L['tgt5'].append(getattr(env, 't5_tgt', np.full((N, 2), np.nan)).copy())
        L['tau'].append(np.abs(env.tau_sub).max(1)); L['qd'].append(np.abs(env.st_out[:, :, 1 + env.m.nq:1 + env.m.nq + env.m.nv][:, :, env.dadr[:12]]).max(1))
    np.savez_compressed(os.path.join(a.out, f'rec_{dv}.npz'), D=D, KP=KP, **{k: np.array(v) for k, v in L.items()})
    if a.vid:
        V = a.vid; com = np.array(L['com'])[:, V]; icp = np.array(L['icp'])[:, V]; tg = np.array(L['iktgt'])[:, V]; ik = np.array(L['ik'])[:, V]
        tg = np.where(ik[..., None], tg, np.nan)
        np.savez_compressed(os.path.join(a.out, f'vid_{dv}.npz'), qpos=np.concatenate(QV, 0), com=com, icp=icp, tgt=tg, t=np.arange(len(L['com'])) / 50.0,
                            dv=D[V], tpush=KP[V] / 50.0, ids=np.array(V))
    r = dict(dv=dv, survived=int(alive.sum()), by_dir={d: int(alive[j * nper:(j + 1) * nper].sum()) for j, d in enumerate(('front', 'back', 'left', 'right'))},
             stepping_last1s=float(np.array(L['walk'])[-50:, alive].mean()) if alive.any() else None)
    r['l14_cnt'] = int(getattr(env, 'l14_cnt', 0))
    res[str(dv)] = r; print('push', json.dumps(r), flush=True)
json.dump(res, open(os.path.join(a.out, 'res.json'), 'w'), indent=1)
