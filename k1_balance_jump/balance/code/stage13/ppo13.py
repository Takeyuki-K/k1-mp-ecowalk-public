"""ppo6.py (stage 6) = ppo_tc + (1) --w_sym: L/R mirror-symmetry loss on the catch-skill mean (maps: k1 mirror.build, as ppo_cat /
tcmirror) so ONE network catches both sides (replaces runtime mirroring); --pleft share of left side pushes.
--mir_roll 1: canonical-frame training (left catches mirrored in/out during rollout; evaluate with T5_MIR=1).
(3) stop-and-stand: --w_q per-step penalty while the gait is still stepping in the post-catch window after the first touchdown,
--w_v |v_CoM| penalty there, --w_stop terminal penalty x stepping fraction of the last --stop_win s; --T longer episode.
(orig) ppo_tc.py (stage 5): ppo_grf_side + landing-accuracy reward to the COMPUTED target (tcatch t5_tgt):
  at catch touchdown + w_tgt exp(-(|landed ankle - target| / 0.06)^2); catch triggers re-allowed quickly (T5_COOL) so hops / re-steps are possible.
(orig) ppo_grf_side.py : ppo_grf + crab separation penalty (--w_sep, --smin, lateral ankle separation in heading frame) for the sideways catch.
(base) ppo_grf.py --out DIR : GRF/CMP-reward version of ppo_catch (stage 3). Needs grfcap (GLOG or GCAP) installed.
Reward (catch steps): 0.1 - tilt + 0.3 DCM-in-soles - w_c |DCM - CMP| (in contact) - w_L |L_xy|/5 + touchdown bonus w_td exp(-(|DCM - CMP|/0.08)^2);
terminal +3/-5, +1 gait closed, -1 x stepping last 1 s, +w_cap captured (grfcap g_cap) at the end.
(orig) ppo_catch.py --out DIR : PPO of the dedicated catch skill (catchskill.CatchNet) on top of the frozen FIN stack.
Synchronous episodes: all robots stand (stand_all), one back push (angle pi +- ANG, dv U(lo, hi), curriculum on hi)
at 0.8-1.2 s, 4.5 s episode. Learned actions only while the catch / post-catch window is active.
Reward (catch steps): 0.1 alive - 1.0 tilt + 0.3 ICP-inside-support + touchdown bonus 2 exp(-(|ICP - catch foot| / 0.08)^2)
terminal (last catch step of the robot): +3 survived / -5 fell, +1 gait closed at the end, -1 x stepping fraction last 1 s."""
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import tcatch; tcatch.install()
import footrew as FR
from f1omni_env import F1OmniBatch, stand_all
from omni_stack import load_stack, M1
from catchskill import CatchNet, cfeat, active
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=64)
ap.add_argument('--eps', type=int, default=300); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--lo', type=float, default=0.5); ap.add_argument('--hi0', type=float, default=0.8); ap.add_argument('--hi1', type=float, default=1.2)
ap.add_argument('--ang', type=float, default=0.5); ap.add_argument('--angc', type=float, default=0.0); ap.add_argument('--train_base', type=int, default=1); ap.add_argument('--w_td', type=float, default=2.0)
ap.add_argument('--pside', type=float, default=0.0); ap.add_argument('--pfront', type=float, default=0.0); ap.add_argument('--w_pitch', type=float, default=0.0); ap.add_argument('--pitch0', type=float, default=0.08); ap.add_argument('--w_flat', type=float, default=0.0); ap.add_argument('--w_h', type=float, default=0.0); ap.add_argument('--w_prate', type=float, default=0.0); ap.add_argument('--w_pabs', type=float, default=0.0); ap.add_argument('--w_cm', type=float, default=0.0); ap.add_argument('--w_arm', type=float, default=0.0); ap.add_argument('--h1', type=float, default=0.75); ap.add_argument('--w_roll', type=float, default=0.0); ap.add_argument('--w_back', type=float, default=0.0); ap.add_argument('--h0', type=float, default=0.74); ap.add_argument('--pleft', type=float, default=0.5); ap.add_argument('--w_sym', type=float, default=0.0); ap.add_argument('--mir_roll', type=int, default=0); ap.add_argument('--w_q', type=float, default=0.0); ap.add_argument('--w_v', type=float, default=0.0); ap.add_argument('--w_stop', type=float, default=1.0); ap.add_argument('--stop_win', type=float, default=1.0); ap.add_argument('--w_tgt', type=float, default=2.0); ap.add_argument('--std0', type=float, default=0.15); ap.add_argument('--init', default=''); ap.add_argument('--w_c', type=float, default=1.0); ap.add_argument('--w_L', type=float, default=0.5); ap.add_argument('--w_cap', type=float, default=1.0); ap.add_argument('--T', type=int, default=225); ap.add_argument('--kp0', type=int, default=40); ap.add_argument('--kp1', type=int, default=61); ap.add_argument('--w_sep', type=float, default=1.0); ap.add_argument('--smin', type=float, default=0.10); ap.add_argument('--w_col', type=float, default=0.0); ap.add_argument('--w_xd', type=float, default=0.0); ap.add_argument('--xdmax', type=float, default=0.10)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); torch.set_num_threads(2); rg = np.random.default_rng(a.seed)
N = a.n; env = F1OmniBatch(N, stage=2, randomize=False, seed=a.seed, ep_len=10 ** 9, w_energy=0.004, nthread=4, pushes=False); env.kv_walk = 40
stack = load_stack(M1, os.environ['SKILL'], env); stack.load_state_dict(torch.load(os.environ['FIN_STACK'], map_location='cpu')['model']); stack.eval()
cn = CatchNet(stack.om)
with torch.no_grad(): cn.log_std.fill_(float(np.log(a.std0)))
rp = os.path.join(a.out, 'model.pt'); ep0 = 0; hi = a.hi0
if a.init and not os.path.exists(rp): cn.load_state_dict(torch.load(a.init, map_location='cpu')['cnet']); print('init from', a.init)
if os.path.exists(rp):
    ck = torch.load(rp, map_location='cpu'); cn.load_state_dict(ck['cnet']); ep0 = ck['ep'] + 1; hi = ck['hi']; print('resumed', ep0)
params = [p for k, p in cn.named_parameters() if not k.startswith('base.na_norm') and (a.train_base or not k.startswith('base.'))]
opt = torch.optim.Adam(params, lr=a.lr)
import mirror
(om_, osg_), (am_, asg_) = mirror.build(env.m, nact=41, use_brake=getattr(env, 'use_brake', True)); assert len(om_) == 81
MOP = torch.from_numpy(np.r_[om_, 81 + np.arange(4)]); MOS = torch.from_numpy(np.r_[osg_, [1, -1, 1, -1]]).float()
MAP = torch.from_numpy(am_[:41]); MAS = torch.from_numpy(asg_[:41]).float(); MCS = torch.tensor([1, -1, 1, -1, 1, 1, 1, -1], dtype=torch.float32)
log = open(os.path.join(a.out, 'log.txt'), 'a'); t0 = time.time(); T = a.T; hist = []
BUF = []
for ep in range(ep0, a.eps):
    stand_all(env); env.cmd_fixed = None; env._t6_td = np.zeros(N, bool); env._p9_prev = np.zeros(N); oa, _ = env.obs(); alive = np.ones(N, bool)
    kp = rg.integers(a.kp0, a.kp1, N); side = rg.random(N) < a.pside
    ang = np.where(side, np.where(rg.random(N) < a.pleft, np.pi / 2 - a.angc, -np.pi / 2 + a.angc), np.where(rg.random(N) < a.pfront, 0.0, np.pi)) + rg.uniform(-a.ang, a.ang, N); dv = rg.uniform(a.lo, hi, N)
    Dp = np.stack([np.cos(ang), np.sin(ang)], 1) * dv[:, None]
    tr = [[] for _ in range(N)]; W = []; prev_u = np.zeros(N)
    for k in range(T):
        hit = np.where(kp == k)[0]
        if len(hit): env.apply_push(hit, Dp[hit])
        c = active(env) & alive
        oat = torch.from_numpy(oa)
        with torch.no_grad():
            act = stack.means(oat).numpy().astype(np.float64)
            if c.any():
                ci = np.where(c)[0]; x = stack.om_in(oat[ci]); cf = torch.from_numpy(cfeat(env)[ci])
                if a.mir_roll:      # canonical frame: LEFT catches are mirrored in, the action mirrored out (= tcmirror at eval)
                    mL = cf[:, 3] > 0
                    x = torch.where(mL[:, None], x[:, MOP] * MOS, x); cf = torch.where(mL[:, None], cf * MCS, cf)
                d = cn.dist(x, cf); ac = d.sample(); lp = d.log_prob(ac).sum(-1); v = cn.value(x, cf)
                ae = torch.where(mL[:, None], ac[:, MAP] * MAS, ac) if a.mir_roll else ac
                act[ci, :41] = ae.numpy()
        u_before = env.cat_u.copy(); leg = env.cat_leg.copy(); sw = env._sw[leg]
        _, term, _, _ = env.step(act); oa, _ = env.obs()
        if c.any():
            _, g = env.base_frame(); tilt = np.linalg.norm(g[:, :2], axis=1); _, out = env._support()
            td = (u_before < sw) & ((env.cat_u >= sw) | ~env.cat_on | (env.cat_leg != leg))
            qp = env.qpos(); qw, qx, qy, qz = qp[:, 3], qp[:, 4], qp[:, 5], qp[:, 6]
            tpitch = np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1))
            prp = getattr(env, '_p9_prev', tpitch); prate = (tpitch - prp) * 50.0; env._p9_prev = tpitch.copy()
            extra0 = - a.w_prate * np.clip(prate, 0, 3.0) + a.w_back * np.exp(-((tpitch + 0.02) / 0.05) ** 2)
            troll = np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
            extra0 = extra0 - a.w_pabs * np.clip(np.abs(tpitch) - 0.05, 0, 0.6) / 0.1 - a.w_roll * np.clip(np.abs(troll) - 0.08, 0, 0.6) / 0.1
            extra = extra0 - a.w_pitch * np.clip(tpitch - a.pitch0, 0, 0.6) / 0.1 - a.w_h * np.clip(a.h0 - qp[:, 2], 0, 0.2) / 0.1
            if a.w_flat > 0 and td.any():
                sp = FR.sole_pitch(env)[np.arange(N), leg]; extra = extra + a.w_flat * td * np.exp(-(sp / 0.12) ** 2)
            if a.w_cm > 0 or a.w_arm > 0:     # stage 11: GRF line of action. disturbance -> counter-moment opposing L_h ; recovery -> GRF through CoM + pelvis >= h1
                Ft = env.g_F.sum(1); cop3 = np.c_[np.nan_to_num(env.g_cop), np.zeros(N)]; cc = env.c
                tq = np.cross(cop3 - cc, Ft)[:, :2]; Lh2 = env.g_L[:, :2]; Ln = np.linalg.norm(Lh2, axis=1)
                cnt = -np.sum(tq * Lh2, 1) / np.maximum(Ln, 1e-6); dist_ = Ln > 1.5; okf = np.isfinite(env.g_cop[:, 0]) & (Ft[:, 2] > 50)
                tdd = getattr(env, '_t6_td', np.zeros(N, bool)) | td; env._t6_td = tdd
                rec_ = tdd & ~dist_ & okf
                extra = extra + a.w_cm * (dist_ & okf) * np.clip(cnt / 30.0, -1, 1) - a.w_arm * rec_ * (np.clip(env.g_dline / 0.05, 0, 4) / 4 + np.clip(a.h1 - qp[:, 2], 0, 0.1) / 0.1)
            xi = env.icp(); cm = env.g_cmp; ok = np.isfinite(cm[:, 0])
            edc = np.where(ok, np.linalg.norm(xi - np.nan_to_num(cm), axis=1), 0.3); edc = np.minimum(edc, 0.3)
            inside = env.g_marg > 0; Lh = np.minimum(np.linalg.norm(env.g_L[:, :2], axis=1), 5.0)
            ff = env.feet()[:, :, :2]; sep = env._rot(ff[:, 0] - ff[:, 1], env.yaw())[:, 1]
            xdp = np.clip(getattr(env, 'xt_xd', np.zeros(N)) - a.xdmax, 0, 0.2) / 0.05 * (getattr(env, 'xt_st', np.zeros(N)) >= 1)
            r = - a.w_xd * xdp - a.w_col * getattr(env, 'lc_now', np.zeros(N)) - a.w_sep * np.clip(a.smin - sep, 0, 0.1) / 0.05 + 0.1 - 1.0 * tilt + 0.3 * inside - a.w_c * edc * ok - a.w_L * Lh / 5 + a.w_td * td * np.exp(-(edc / 0.08) ** 2) + a.w_tgt * td * np.exp(-(np.nan_to_num(np.linalg.norm(env.feet()[np.arange(N), leg, :2] - getattr(env, 't12_tgt', env.t5_tgt), axis=1), nan=1.0) / 0.06) ** 2)
            r = r + extra
            if a.w_q > 0 or a.w_v > 0:
                tdn = getattr(env, '_t6_td', np.zeros(N, bool)) | td; env._t6_td = tdn
                post = tdn & ~env.cat_on
                r = r - post * (a.w_q * (env.alpha > 0.05) + a.w_v * np.linalg.norm(env.vc[:, :2], axis=1))
            for j, i in enumerate(ci):
                tr[i].append([x[j], cf[j], ac[j], lp[j], v[j], float(r[i])])
        alive &= ~term; W.append(env.alpha > 0.05)
    W = np.array(W)
    for i in range(N):
        if not tr[i]: continue
        tr[i][-1][5] += (3.0 if alive[i] else -5.0) + (1.0 * (env.alpha[i] <= 0) - a.w_stop * W[-int(a.stop_win * 50):, i].mean() + a.w_cap * float(env.g_cap[i]) if alive[i] else 0.0)
        R = np.array([t_[5] for t_ in tr[i]], np.float32); V = np.array([float(t_[4]) for t_ in tr[i]], np.float32)
        adv = np.zeros_like(R); last = 0.0
        for h in reversed(range(len(R))):
            nv = V[h + 1] if h + 1 < len(R) else 0.0
            dl = R[h] + 0.99 * nv - V[h]; last = dl + 0.99 * 0.95 * last; adv[h] = last
        for h, t_ in enumerate(tr[i]):
            BUF.append((t_[0], t_[1], t_[2], t_[3], float(adv[h]), float(adv[h] + V[h])))
    pushed = np.ones(N, bool)
    hist.append((dv, alive, np.array([len(t_) > 0 for t_ in tr]), float(W[-50:][:, alive].mean()) if alive.any() else 0.0))
    if ep % 2 == 1 and len(BUF) > 256:
        X = torch.stack([b[0] for b in BUF]); CF = torch.stack([b[1] for b in BUF]); A = torch.stack([b[2] for b in BUF])
        LP = torch.stack([b[3] for b in BUF]); ADV = torch.tensor([b[4] for b in BUF]); RET = torch.tensor([b[5] for b in BUF])
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8); M = len(BUF); kls = []; syms = []
        for it in range(6):
            perm = torch.randperm(M)
            for b0 in range(0, M, 512):
                idx = perm[b0:b0 + 512]; d = cn.dist(X[idx], CF[idx]); lp = d.log_prob(A[idx]).sum(-1); ratio = torch.exp(lp - LP[idx])
                pl = -torch.min(ratio * ADV[idx], torch.clamp(ratio, 0.8, 1.2) * ADV[idx]).mean()
                vl = ((cn.value(X[idx], CF[idx]) - RET[idx]) ** 2).mean()
                loss = pl + 0.5 * vl - 0.001 * d.entropy().sum(-1).mean()
                if a.w_sym > 0:
                    mu = d.mean; mm = cn.mean(X[idx][:, MOP] * MOS, CF[idx] * MCS)[:, MAP] * MAS
                    l_sym = ((mu - mm) ** 2).mean(); loss = loss + a.w_sym * l_sym; syms.append(l_sym.item())
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step(); kls.append((LP[idx] - lp).mean().item())
            if np.mean(kls[-max(1, M // 512):]) > 0.03: break
        BUF = []
        # curriculum on the push upper bound
        dvs = np.concatenate([h_[0] for h_ in hist[-6:]]); al = np.concatenate([h_[1] for h_ in hist[-6:]])
        top = dvs > hi - 0.15
        if top.any() and al[top].mean() > 0.5 and hi < a.hi1: hi = round(hi + 0.05, 2)
        dvs_all = np.concatenate([h_[0] for h_ in hist[-10:]]); al_all = np.concatenate([h_[1] for h_ in hist[-10:]])
        bins = {f'{lo_:.1f}': round(float(al_all[(dvs_all >= lo_) & (dvs_all < lo_ + 0.2)].mean()), 2) for lo_ in (0.5, 0.7, 0.9, 1.1, 1.3) if ((dvs_all >= lo_) & (dvs_all < lo_ + 0.2)).any()}
        msg = dict(ep=ep, min=round((time.time() - t0) / 60, 1), hi=hi, n=M, kl=round(float(np.mean(kls)), 4), vl=round(vl.item(), 3),
                   std=round(float(cn.log_std.exp().mean().item()), 3), surv=bins, sym=round(float(np.mean(syms)), 4) if syms else 0.0, step_end=round(float(np.mean([h_[3] for h_ in hist[-10:]])), 3), catch_frac=round(float(np.mean([h_[2].mean() for h_ in hist[-10:]])), 2))
        print(json.dumps(msg), flush=True); log.write(json.dumps(msg) + '\n'); log.flush()
    if ep % 20 == 19 or ep == a.eps - 1:
        ck = dict(cnet=cn.state_dict(), ep=ep, hi=hi); torch.save(ck, rp); torch.save(ck, os.path.join(a.out, f'model_{ep + 1}.pt'))
print('done', time.time() - t0, flush=True)
