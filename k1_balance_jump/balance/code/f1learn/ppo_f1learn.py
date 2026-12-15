"""[stage 1c copy: policy-decided step gate, action 42] PPO fine-tuning of F1 on the stage-1b CoM-command balance env (f1bal_env.F1BalBatch).
Adapted from the public ppo_walk4.py (read-only, imported): same network (ACEco 512-256-128), same PPO settings
(gamma .99, lam .95, clip .2, 5 epochs x 4 minibatches, KL-adaptive lr), mirror-symmetry loss extended to the new inputs.
New: zero-weight insertion of the 17 balance inputs, push / speed curriculum, resume, checkpoints every 25 its."""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/f1base')
import numpy as np, torch, torch.nn as nn
from f1learn_env import F1LearnBatch as F1BalBatch, NADD, ADD_SIGN
from ppo_run4 import ACEco, mlp
import torch.nn as nn


class GateAC(ACEco):
    """F1 actor (41 actions, unchanged structure) + a separate small gate network (64-64) on the same normalised obs,
    whose output is action 41 (step gate). Row 41 of the F1 last layer is unused."""
    def __init__(self, na, nc, nact):
        super().__init__(na, nc, nact); self.gate = mlp(na, 1, (64, 64))

    def dist(self, oa):
        x = self.na_norm(oa); mu = self.actor(x)
        mu = torch.cat([mu[:, :41], self.gate(x)], 1)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))
from ppo_walk4 import transfer_insert_obs
import mirror

F1 = '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/f1learn/init_bc.pt'


def load_net(path, env):
    oa, oc = env.obs()
    net = GateAC(oa.shape[1], oc.shape[1], env.nact_pol)
    ck = torch.load(path, map_location='cpu'); sd = ck['model']
    if sd['actor.0.weight'].shape[1] == oa.shape[1] - NADD:
        transfer_insert_obs(sd, net, at=oa.shape[1] - NADD, add=NADD)
        with torch.no_grad():                      # new inputs are pre-scaled to O(1): unit variance, not 0.1
            na = oa.shape[1] - NADD
            net.na_norm.var[na:] = 1.0; net.nc_norm.var[na:na + NADD] = 1.0
    elif sd['actor.6.weight'].shape[0] == env.nact:      # 41-action checkpoint: add the gate output (stand by default)
        with torch.no_grad():
            sd = dict(sd)
            sd['actor.6.weight'] = torch.cat([sd['actor.6.weight'], torch.zeros(1, sd['actor.6.weight'].shape[1])])
            sd['actor.6.bias'] = torch.cat([sd['actor.6.bias'], torch.tensor([-1.0])])
            sd['log_std'] = torch.cat([sd['log_std'], torch.tensor([np.log(0.3)], dtype=sd['log_std'].dtype)])
        net.load_state_dict(sd, strict=False)
    else:
        net.load_state_dict(sd, strict=False)
    net.eval()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=1000); ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--horizon', type=int, default=32); ap.add_argument('--init', default=F1)
    ap.add_argument('--out', required=True); ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--lr_min', type=float, default=2e-5); ap.add_argument('--w_energy', type=float, default=0.004)
    ap.add_argument('--seed', type=int, default=11); ap.add_argument('--sym', type=float, default=1.0)
    ap.add_argument('--p0', type=float, default=0.4); ap.add_argument('--pmax', type=float, default=1.4)
    ap.add_argument('--v0', type=float, default=0.5); ap.add_argument('--fgate', type=float, default=0.15)
    ap.add_argument('--kl_init', type=float, default=0.0, help='penalty (mu_gate - mu_gate_init)^2 / (2 sigma^2) toward the initial (rule-imitating) gate')
    ap.add_argument('--kl_ref', default='', help='checkpoint of the reference gate (default: --init)')
    ap.add_argument('--gate_only', type=int, default=0, help='train only the gate net (+critic); the C2 locomotion actor and its obs norm stay frozen')
    ap.add_argument('--freeze_actor_its', type=int, default=0, help='critic warm-up iterations (actor frozen)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(args.seed); torch.set_num_threads(1)
    env = F1BalBatch(args.n, stage=2, randomize=True, seed=args.seed, ep_len=int(os.environ.get('EP_LEN', '1000')),
                     w_energy=args.w_energy, nthread=int(os.environ.get('THREADS', '2')), vmax=args.v0, push_max=args.p0)
    env.kv_walk = 40.0
    rp = os.path.join(args.out, 'model.pt'); it0 = 0
    if os.path.exists(rp):
        net = load_net(rp, env); ck = torch.load(rp, map_location='cpu'); it0 = ck['it'] + 1
        env.push_max = ck.get('push_max', args.p0); env.vmax = ck.get('vmax', args.v0); print('resumed', it0)
    else:
        net = load_net(args.init, env); print('init', args.init)
    oa, oc = env.obs()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    gate0 = None
    if args.kl_init > 0:
        import copy
        ref = load_net(args.kl_ref or args.init, env); gate0 = copy.deepcopy(ref.gate); nn0 = copy.deepcopy(ref.na_norm)
        for p_ in gate0.parameters(): p_.requires_grad_(False)
        print('KL-to-init gate regulariser', args.kl_init, flush=True)
    (om, osg), (am, asg) = mirror.build(env.m, nact=env.nact, use_brake=env.use_brake)
    na0 = len(om); om = np.r_[om, na0 + np.arange(NADD)]; osg = np.r_[osg, ADD_SIGN]
    om_t, osg_t = torch.from_numpy(om), torch.from_numpy(osg).float()
    am = np.r_[am, len(am)]; asg = np.r_[asg, 1.0]          # gate action mirrors to itself
    am_t, asg_t = torch.from_numpy(am), torch.from_numpy(asg).float()
    lr = args.lr; gamma, lam, clip = 0.99, 0.95, 0.2
    N, H = args.n, args.horizon
    ep_ret = np.zeros(N); ep_len = np.zeros(N); done_len = []; falls = []; pushes_win = []
    log = open(os.path.join(args.out, 'log.txt'), 'a'); t0 = time.time(); steps = 0
    for it in range(it0, args.iters):
        OA, OC, A, LP, R, D, V = [], [], [], [], [], [], []; infos = {}
        net.eval(); nfall = 0; npush0 = env.n_push.sum()
        for h in range(H):
            ta, tc = torch.from_numpy(oa), torch.from_numpy(oc)
            with torch.no_grad():
                dist = net.dist(ta); a = dist.sample(); lp = dist.log_prob(a).sum(-1); v = net.value(tc)
            rew, term, trunc, info = env.step(a.numpy().astype(np.float64))
            for k in ('r_vel', 'vx', 'v_cmd', 'P_elec', 'r_upright', 'tilt_deg', 'roll_deg', 'r_cp', 'r_cv', 'r_st', 'arm', 'en', 'need', 'icp_out', 'sat', 'quiet', 'ustep', 'gate_on', 'idle_on'):
                if k in info:
                    infos.setdefault(k, []).append(float(np.mean(info[k])))
            rew = rew.copy()
            if trunc.any():
                _, oc_end = env.obs()
                with torch.no_grad():
                    vend = net.value(torch.from_numpy(oc_end)).numpy()
                rew = np.where(trunc & ~term, rew + gamma * vend, rew)
            ep_len += 1; done = term | trunc; nfall += int(term.sum())
            for i in np.where(done)[0]:
                done_len.append(ep_len[i])
            npush0 -= env.n_push[done].sum()
            ep_len[done] = 0
            env.reset(np.where(done)[0])
            OA.append(ta); OC.append(tc); A.append(a); LP.append(lp); V.append(v)
            R.append(torch.from_numpy(rew)); D.append(torch.from_numpy(done.astype(np.float32)))
            oa, oc = env.obs()
        npush = env.n_push.sum() - npush0
        falls.append(nfall); pushes_win.append(max(npush, 1))
        steps += N * H
        with torch.no_grad():
            v_last = net.value(torch.from_numpy(oc))
        OA = torch.stack(OA); OC = torch.stack(OC); A = torch.stack(A); LP = torch.stack(LP)
        V = torch.stack(V); R = torch.stack(R).float(); D = torch.stack(D)
        adv = torch.zeros_like(R); last = torch.zeros(N)
        for h in reversed(range(H)):
            nv = v_last if h == H - 1 else V[h + 1]
            delta = R[h] + gamma * nv * (1 - D[h]) - V[h]
            last = delta + gamma * lam * (1 - D[h]) * last; adv[h] = last
        ret = adv + V
        (None if args.gate_only else net.na_norm.update(OA.reshape(-1, OA.shape[-1]))); net.nc_norm.update(OC.reshape(-1, OC.shape[-1]))
        fa, fc, fA, fLP, fadv, fret, fV = (x.reshape(N * H, -1).squeeze(-1) if x.dim() == 2 else x.reshape(N * H, -1)
                                            for x in (OA, OC, A, LP, adv, ret, V))
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)
        net.train(); nb = 4; bs = N * H // nb; kls = []; syms = []
        frz = it < args.freeze_actor_its
        sd_bak = {k: v.clone() for k, v in net.state_dict().items()}
        for ep in range(5):
            perm = torch.randperm(N * H)
            for b in range(nb):
                idx = perm[b * bs:(b + 1) * bs]
                dist = net.dist(fa[idx]); lp = dist.log_prob(fA[idx]).sum(-1)
                ratio = torch.exp(lp - fLP[idx])
                s1 = ratio * fadv[idx]; s2 = torch.clamp(ratio, 1 - clip, 1 + clip) * fadv[idx]
                v = net.value(fc[idx]); vcl = fV[idx] + torch.clamp(v - fV[idx], -clip, clip)
                vloss = torch.max((v - fret[idx]) ** 2, (vcl - fret[idx]) ** 2).mean()
                if frz:
                    loss = vloss
                else:
                    loss = -torch.min(s1, s2).mean() + 1.0 * vloss - 0.002 * dist.entropy().sum(-1).mean()
                    if args.sym > 0:
                        mu_m = net.dist(fa[idx][:, om_t] * osg_t).mean
                        l_sym = ((dist.mean[:, am_t] * asg_t - mu_m) ** 2).mean()
                        loss = loss + args.sym * l_sym; syms.append(l_sym.item())
                if gate0 is not None and not frz:
                    with torch.no_grad():
                        g0 = gate0(nn0(fa[idx])).squeeze(-1)
                    g = dist.mean[:, 41]; s2 = net.log_std[41].exp().detach() ** 2
                    loss = loss + args.kl_init * ((g - g0) ** 2).mean() / (2 * s2)
                opt.zero_grad(); loss.backward()
                if frz:
                    for nm_, p_ in net.named_parameters():
                        if not nm_.startswith('critic'):
                            p_.grad = None
                elif args.gate_only:
                    for nm_, p_ in net.named_parameters():
                        if nm_.startswith('actor'):
                            p_.grad = None
                    if net.log_std.grad is not None:
                        net.log_std.grad[:41] = 0
                nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                if args.sym > 0 and not frz:
                    with torch.no_grad():
                        net.log_std.copy_(0.5 * (net.log_std + net.log_std[am_t]))
                with torch.no_grad():
                    kl = (fLP[idx] - lp).mean().item(); kls.append(kl)
            if np.mean(kls[-nb:]) > 0.03:
                break
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            net.load_state_dict(sd_bak); print('NaN -> reverted', flush=True)
        kl = np.mean(kls)
        lr = max(args.lr_min, lr / 1.5) if kl > 0.02 else (min(1e-4, lr * 1.5) if kl < 0.005 else lr)
        for g in opt.param_groups:
            g['lr'] = lr
        with torch.no_grad():
            net.log_std.clamp_(np.log(0.05), np.log(1.0))
        # curriculum on the falls per push over the last 10 iterations
        if it % 10 == 9:
            fpp = sum(falls[-10:]) / sum(pushes_win[-10:])
            if fpp < args.fgate and env.push_max < args.pmax:
                env.push_max = round(env.push_max + 0.1, 2)
        if it % 5 == 0:
            el = np.mean(done_len[-200:]) / 50 if done_len else 0
            fpp = sum(falls[-10:]) / sum(pushes_win[-10:])
            msg = dict(it=it, min=round((time.time() - t0) / 60, 1), fps=int(steps / (time.time() - t0)), eplen_s=round(el, 2),
                       falls_per_push=round(fpp, 3), pmax=env.push_max, rew=round(R.mean().item(), 3), kl=round(kl, 4), lr=round(lr, 6),
                       sym=round(float(np.mean(syms)), 4) if syms else 0.0, std=round(net.log_std.exp().mean().item(), 3),
                       **{k: round(float(np.mean(v)), 3) for k, v in infos.items()})
            print(json.dumps(msg), flush=True); log.write(json.dumps(msg) + '\n'); log.flush()
        if it % 25 == 0 or it == args.iters - 1:
            ck = {'model': net.state_dict(), 'it': it, 'push_max': env.push_max, 'vmax': env.vmax}
            torch.save(ck, rp + '.tmp'); os.replace(rp + '.tmp', rp)
            if it % 50 == 0:
                torch.save(ck, os.path.join(args.out, f'model_{it}.pt'))
    print('done', time.time() - t0)


if __name__ == '__main__':
    main()
