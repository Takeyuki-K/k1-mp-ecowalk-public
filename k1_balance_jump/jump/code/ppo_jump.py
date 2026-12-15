"""PPO for the K1 standing broad jump (local). python3 ppo_jump.py --out runs/j1 [--iters 1500] [--init model.pt]"""
import argparse, os, sys, json, time
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jump_env import JumpBatch, V6
from jmirror import mobs, mact, OBS_PERM, OBS_SIGN, ACT_PERM
torch.set_num_threads(2)


class RunNorm:
    def __init__(s, n, clip=5.0): s.m = np.zeros(n); s.v = np.ones(n); s.c = 1e-4; s.clip = clip
    def update(s, x):
        bm, bv, bc = x.mean(0), x.var(0), len(x); d = bm - s.m; tot = s.c + bc
        s.m = s.m + d * bc / tot; s.v = (s.v * s.c + bv * bc + d ** 2 * s.c * bc / tot) / tot; s.c = tot
    def __call__(s, x): return np.clip((x - s.m) / np.sqrt(s.v + 1e-8), -s.clip, s.clip).astype(np.float32)
    def state(s): return dict(m=s.m, v=s.v, c=s.c)


def mlp(i, hs, o):
    L = []
    for k in hs: L += [nn.Linear(i, k), nn.ELU()]; i = k
    L.append(nn.Linear(i, o)); return nn.Sequential(*L)


class AC(nn.Module):
    def __init__(s, no, na):
        super().__init__(); s.actor = mlp(no, [256, 256, 128], na); s.critic = mlp(no, [256, 256, 128], 1)
        s.log_std = nn.Parameter(torch.full((na,), -1.0))
        with torch.no_grad(): s.actor[-1].weight.mul_(0.01); s.actor[-1].bias.zero_()
    def dist(s, o): return torch.distributions.Normal(s.actor(o), s.log_std.exp().expand(o.shape[0], -1))
    def value(s, o): return s.critic(o).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--iters', type=int, default=1500); ap.add_argument('--n', type=int, default=512)
    ap.add_argument('--horizon', type=int, default=48); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--init', default='')
    ap.add_argument('--d0', type=float, default=0.4); ap.add_argument('--dmax', type=float, default=1.1); ap.add_argument('--nthread', type=int, default=2); ap.add_argument('--dhi', type=float, default=-1)
    ap.add_argument('--sym', type=float, default=0.0); ap.add_argument('--aug', type=int, default=0); ap.add_argument('--stag0', type=float, default=0.10)
    ap.add_argument('--kv0', type=float, default=1.0); ap.add_argument('--kvstep', type=float, default=0.0)
    ap.add_argument('--imp0', type=float, default=1.0); ap.add_argument('--impstep', type=float, default=0.0)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    env = JumpBatch(a.n, nthread=a.nthread, seed=a.seed, d_range=(0.3, a.d0))
    no, na = env.obs().shape[1], env.nact
    net = AC(no, na); norm = RunNorm(no)
    if a.init:
        ck = torch.load(a.init, map_location='cpu', weights_only=False); sd = ck['model']; nm_, nv_ = ck['norm']['m'], ck['norm']['v']
        n0 = len(nm_)
        if n0 < no:   # round-1 policy (99 obs) -> v6 (103 obs): new inputs start with zero weights
            for k in ('actor.0.weight', 'critic.0.weight'): sd[k] = torch.cat([sd[k], torch.zeros(sd[k].shape[0], no - n0)], 1)
            nm_ = np.r_[nm_, np.zeros(no - n0)]; nv_ = np.r_[nv_, np.ones(no - n0)]
        na0 = sd['log_std'].shape[0]
        if na0 < na:  # 36 -> 38 actions (arm swing): new outputs start at zero (= follow the arm reference)
            k_ = [k for k in sd if k.startswith('actor.') and k.endswith('.weight')][-1]; kb = k_[:-6] + 'bias'
            sd[k_] = torch.cat([sd[k_], torch.zeros(na - na0, sd[k_].shape[1])]); sd[kb] = torch.cat([sd[kb], torch.zeros(na - na0)])
            sd['log_std'] = torch.cat([sd['log_std'], torch.full((na - na0,), -1.2)])
        net.load_state_dict(sd); norm.m, norm.v, norm.c = nm_, nv_, ck['norm']['c']
        if 'dhi' in ck: env.d_range[1] = ck['dhi']
        if a.dhi > 0: env.d_range[1] = a.dhi; env.d_range[0] = max(0.3, a.dhi - 0.5)
    SYM = a.sym > 0 or a.aug
    env.stag_lim = a.stag0
    env.kv_scale = a.kv0
    env.imp_scale = a.imp0
    if SYM:   # mirror-symmetric normaliser: then norm(M o) == M norm(o) exactly
        norm.m = 0.5 * (norm.m + OBS_SIGN * norm.m[OBS_PERM]); norm.v = 0.5 * (norm.v + norm.v[OBS_PERM])
        with torch.no_grad(): net.log_std.copy_(0.5 * (net.log_std + net.log_std[torch.from_numpy(ACT_PERM)]))
    def nupd(x): norm.update(np.concatenate([x, mobs(x)]) if SYM else x)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4); lr = 3e-4
    gamma, lam, clip = 0.99, 0.95, 0.2
    log = open(os.path.join(a.out, 'log.jsonl'), 'a'); t0 = time.time()
    ep_ret = np.zeros(a.n); ep_done = []
    EV = dict(success=[], fell=[], dist=[], derr=[], D=[], to_vx=[], to_vz=[], e_td=[], Fpk_land=[], land_err=[])
    Fpk_ep = np.zeros(a.n); took = np.zeros(a.n, bool)
    o = env.obs(); nupd(o)
    EV['stag'] = []; EV['symerr'] = []; EV['kv'] = []
    start_it = 0
    if a.resume:
        rp = os.path.join(a.out, 'model.pt')
        if os.path.isfile(rp):
            ck = torch.load(rp, map_location='cpu', weights_only=False)
            net.load_state_dict(ck['model']); norm.m, norm.v, norm.c = ck['norm']['m'], ck['norm']['v'], ck['norm']['c']
            start_it = int(ck.get('it', -1)) + 1
            if 'dhi' in ck: env.d_range[1] = ck['dhi']; env.d_range[0] = max(0.3, ck['dhi'] - 0.5)
            if ck.get('stag_lim') is not None: env.stag_lim = ck['stag_lim']
            if ck.get('kv_scale') is not None: env.kv_scale = ck['kv_scale']
            if ck.get('imp_scale') is not None: env.imp_scale = ck['imp_scale']
            print('resume', rp, 'from it', start_it, 'd', env.d_range, 'imp', env.imp_scale, flush=True)
    for it in range(start_it, a.iters):
        OB, AC_, LP, R, DN, V, TO = [], [], [], [], [], [], []
        comp = {}
        for k in range(a.horizon):
            on = norm(o); ot = torch.from_numpy(on)
            with torch.no_grad():
                dd = net.dist(ot); act = dd.sample(); lp = dd.log_prob(act).sum(-1); v = net.value(ot)
            rew, term, trunc, info = env.step(act.numpy())
            for kk in info:
                if kk in ('phase', 'fell', 'success', 'td', 'dist', 'stag', 'e_td', 'off_act', 'to', 'loaded', 'land_err', 'arm', 'Fpk'): continue
                comp[kk] = comp.get(kk, 0) + float(np.mean(info[kk]))
            # episode statistics
            Fpk_ep = np.where(env.phase == 2, np.maximum(Fpk_ep, info['Fpk']), Fpk_ep)
            td = info['td']
            for i in np.where(td)[0]:
                EV['dist'].append(info['dist'][i]); EV['derr'].append(info['dist'][i] - env.D[i]); EV['D'].append(env.D[i])
                EV['e_td'].append(info['e_td'][i]); EV['land_err'].append(info['land_err'][i]); EV['stag'].append(abs(info['stag'][i]))
            if hasattr(env, 'last_valgus'):
                pm = (env.phase == 0) & (env.t > 0.5)
                if pm.any(): EV['kv'].append(float(env.last_valgus[pm].max(1).mean()))
            for i in np.where(info['to'])[0]:
                EV['to_vx'].append(env.log_to_v[i, 0] - env.vt[i, 0]); EV['to_vz'].append(env.log_to_v[i, 2] - env.vt[i, 2])
            done = term | trunc
            ep_ret += rew
            nv = None
            if trunc.any():   # bootstrap truncated episodes
                with torch.no_grad(): nv = net.value(torch.from_numpy(norm(env.obs()))).numpy()
                rew = rew + gamma * np.where(trunc, nv, 0) * 0     # (value of terminal-after-trunc obs not available; ignore)
            for i in np.where(done)[0]:
                ep_done.append(ep_ret[i]); EV['success'].append(bool(info['success'][i])); EV['fell'].append(bool(info['fell'][i]))
                if env.phase[i] == 2: EV['Fpk_land'].append(Fpk_ep[i])
            ep_ret[done] = 0; Fpk_ep[done] = 0
            OB.append(on); AC_.append(act.numpy()); LP.append(lp.numpy()); R.append(rew); DN.append(term.astype(np.float32)); TO.append(trunc.astype(np.float32)); V.append(v.numpy())
            env.reset(np.where(done)[0])
            o = env.obs(); nupd(o)
        with torch.no_grad(): vlast = net.value(torch.from_numpy(norm(o))).numpy()
        R = np.array(R); DN = np.array(DN); TO = np.array(TO); V = np.array(V)
        adv = np.zeros_like(R); last = 0
        for k in reversed(range(a.horizon)):
            vn = vlast if k == a.horizon - 1 else V[k + 1]
            nonterm = 1 - DN[k]; cut = 1 - np.maximum(DN[k], TO[k])
            delta = R[k] + gamma * vn * nonterm * (1 - TO[k]) + gamma * V[k] * TO[k] - V[k]   # truncation: bootstrap with own value
            last = delta + gamma * lam * cut * last; adv[k] = last
        ret = adv + V
        fo = torch.from_numpy(np.concatenate(OB)); fa = torch.from_numpy(np.concatenate(AC_)); flp = torch.from_numpy(np.concatenate(LP))
        fadv = torch.from_numpy(adv.reshape(-1).astype(np.float32)); fret = torch.from_numpy(ret.reshape(-1).astype(np.float32)); fv = torch.from_numpy(V.reshape(-1).astype(np.float32))
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)
        if a.aug:   # mirror data augmentation: mirrored (obs, action) pairs with the same advantage / return
            fom = torch.from_numpy(mobs(fo.numpy())); fam = torch.from_numpy(mact(fa.numpy()))
            with torch.no_grad(): flpm = net.dist(fom).log_prob(fam).sum(-1); fvm = net.value(fom)
            fo = torch.cat([fo, fom]); fa = torch.cat([fa, fam]); flp = torch.cat([flp, flpm]); fadv = torch.cat([fadv, fadv])
            fret = torch.cat([fret, fret]); fv = torch.cat([fv, fvm])
        PO = torch.from_numpy(OBS_PERM); PS = torch.from_numpy(OBS_SIGN.astype(np.float32)); PA = torch.from_numpy(ACT_PERM)
        from jmirror import ACT_SIGN; AS = torch.from_numpy(ACT_SIGN.astype(np.float32)); syml = []
        N = len(fo); nb = 4; kls = []; exploded = False
        backup = {k: v.detach().clone() for k, v in net.state_dict().items()}
        for ep in range(5):
            perm = torch.randperm(N)
            for b in range(nb):
                idx = perm[b * N // nb:(b + 1) * N // nb]
                dd = net.dist(fo[idx]); lp = dd.log_prob(fa[idx]).sum(-1)
                ratio = torch.exp((lp - flp[idx]).clamp(-20, 20))
                pl = -torch.min(ratio * fadv[idx], torch.clamp(ratio, 1 - clip, 1 + clip) * fadv[idx]).mean()
                v = net.value(fo[idx]); vcl = fv[idx] + torch.clamp(v - fv[idx], -clip, clip)
                vl = torch.max((v - fret[idx]) ** 2, (vcl - fret[idx]) ** 2).mean()
                loss = pl + 0.5 * vl - 0.003 * dd.entropy().sum(-1).mean()
                if a.sym > 0:   # symmetry loss: pi(M s) = M pi(s), V(M s) = V(s)
                    ob = fo[idx]; obm = ob[:, PO] * PS; mu = net.actor(ob); mum = net.actor(obm)
                    ls = ((mum - mu[:, PA] * AS) ** 2).sum(-1).mean(); lv = ((net.value(obm) - v) ** 2).mean()
                    loss = loss + a.sym * (ls + 0.1 * lv)
                    syml.append(float(ls.detach().clamp(0, 1e6).mean()) if torch.isfinite(ls) else 0.0)
                if not torch.isfinite(loss):
                    exploded = True; break
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                if any(not torch.isfinite(p).all() for p in net.parameters()):
                    exploded = True; break
                with torch.no_grad(): kls.append((flp[idx] - lp).mean().item())
            if exploded: break
            if kls and np.mean(kls[-nb:]) > 0.03: break
        if exploded or (kls and np.nanmean(kls) > 0.15) or (not kls):
            net.load_state_dict(backup)
            print('revert update it', it, 'exploded', exploded, 'kls', (None if not kls else round(float(np.nanmean(kls)), 4)), flush=True)
            kl = 0.2
        else:
            kl = np.mean(kls)
        lr = max(1e-5, lr / 1.5) if kl > 0.02 else (min(1e-3, lr * 1.5) if kl < 0.005 else lr)
        for gq in opt.param_groups: gq['lr'] = lr
        with torch.no_grad():
            net.log_std.clamp_(np.log(0.05), np.log(1.0))
            if SYM: net.log_std.copy_(0.5 * (net.log_std + net.log_std[torch.from_numpy(ACT_PERM)]))
        # stagger curriculum: tighten the split-leg foul limit toward 0.10 m as landings succeed
        if it % 10 == 0 and len(EV['success']) > 200 and np.mean(EV['success'][-400:]) > 0.5 and env.stag_lim > 0.10:
            env.stag_lim = round(max(0.10, env.stag_lim - 0.02), 3)
        # curriculum: raise the upper target distance when recent jumps succeed and hit the distance
        if it % 10 == 0 and len(EV['success']) > 200:
            sr = np.mean(EV['success'][-400:]); de = np.mean(np.abs(EV['derr'][-400:])) if EV['derr'] else 9
            if sr > 0.6 and de < 0.12 and env.d_range[1] < a.dmax:
                env.d_range[1] = round(min(a.dmax, env.d_range[1] + 0.05), 3); env.d_range[0] = max(0.3, env.d_range[1] - 0.5)
        # knee-valgus weight curriculum: raise kv_scale only while the jump keeps succeeding and hitting the distance
        if a.kvstep > 0 and it % 10 == 0 and len(EV['success']) > 200 and env.kv_scale < 1.0:
            sr = np.mean(EV['success'][-400:]); de = np.mean(np.abs(EV['derr'][-400:])) if EV['derr'] else 9
            if sr > 0.85 and de < 0.09 and env.d_range[1] >= a.dmax - 1e-6: env.kv_scale = round(min(1.0, env.kv_scale + a.kvstep), 3)
        if a.impstep > 0 and it % 10 == 0 and len(EV['success']) > 200 and env.imp_scale < 1.0:
            sr = np.mean(EV['success'][-400:]); de = np.mean(np.abs(EV['derr'][-400:])) if EV['derr'] else 9
            if sr > 0.70 and de < 0.12 and env.d_range[1] >= a.dmax - 1e-6:
                env.imp_scale = round(min(1.0, env.imp_scale + a.impstep), 3)
        if it % 10 == 0:
            L = lambda k, n=400: (round(float(np.mean(EV[k][-n:])), 3) if EV[k] else None)
            msg = dict(it=it, steps=(it + 1) * a.n * a.horizon, min=round((time.time() - t0) / 60, 1), ret=round(float(np.mean(ep_done[-200:])), 2) if ep_done else None,
                       kl=round(kl, 4), lr=round(lr, 6), std=round(net.log_std.exp().mean().item(), 3), d_range=list(env.d_range),
                       success=L('success'), fell=L('fell'), dist=L('dist'), D=L('D'), derr=L('derr'), abs_derr=round(float(np.mean(np.abs(EV['derr'][-400:]))), 3) if EV['derr'] else None,
                       stag=L('stag'), stag_lim=env.stag_lim, kv_scale=getattr(env, 'kv_scale', None), imp_scale=getattr(env, 'imp_scale', None), valgus_push=L('kv', 2000), symloss=round(float(np.mean(syml)), 5) if syml else None,
                       to_dvx=L('to_vx'), to_dvz=L('to_vz'), e_td=L('e_td'), Fpk_land=L('Fpk_land'), land_err=L('land_err'),
                       **{k: round(v / a.horizon, 4) for k, v in comp.items()})
            print(json.dumps(msg), flush=True); log.write(json.dumps(msg) + '\n'); log.flush()
        if it % 50 == 0 or it == a.iters - 1:
            ck = dict(model=net.state_dict(), norm=norm.state(), it=it, dhi=env.d_range[1], stag_lim=env.stag_lim, kv_scale=getattr(env, 'kv_scale', None), imp_scale=getattr(env, 'imp_scale', None))
            torch.save(ck, os.path.join(a.out, 'model.pt'))
            if it % 250 == 0: torch.save(ck, os.path.join(a.out, f'model_{it}.pt'))
    print('done', time.time() - t0)


if __name__ == '__main__':
    main()
