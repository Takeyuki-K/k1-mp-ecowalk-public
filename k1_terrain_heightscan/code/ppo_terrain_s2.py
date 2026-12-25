"""Stage 2 Curriculum PPO Trainer for K1 Height + Safe-Landing-Area Terrain Locomotion.

Transfers pretrained flat-walking policy F1 (81->319 actor obs, 99->337 critic obs) by zero-initializing
the 238-dim (119 height + 119 unsafe_edge) terrain inputs, preserving F1 flat-walk & 0-step stand at iter 0.
Includes exact left-right mirror symmetry loss over base obs + both 17x7 terrain channels.
"""
import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.environ.get('K1_GAIT_SRC', os.path.join(REPO, 'k1_mp_gait56_ankle_spring'))
for p in (HERE, SRC, os.environ.get('K1_MAKER_SRC', os.path.join(REPO, 'k1_balance_jump', 'jump', 'code'))):
    if p not in sys.path:
        sys.path.insert(0, p)

from k1env_terrain_s2 import K1TerrainS2Batch, N_HS2, HS2_MIRROR_PERM, HS2_MIRROR_SIGN
from terrain_gen_s2 import TERRAIN_NAMES, N_TYPES
from ppo_walk4 import AC
import mirror

F1_DEFAULT = os.path.join(REPO, 'k1_mp_gait56_ankle_spring', 'runs', 'final_spring', 'walk_Qup075.pt')  # = F1 (walk_cand_Qup075_it100.pt)


def transfer_f1_to_terrain_s2(src_sd, net, na_old=81, nc_old=99, n_add=N_HS2):
    dst = net.state_dict()
    with torch.no_grad():
        for k in dst:
            if k not in src_sd:
                continue
            if k == 'na_norm.count' or k == 'nc_norm.count':
                dst[k] = src_sd[k].clone()
            elif k.startswith('na_norm.'):
                nw = torch.zeros_like(dst[k]) if k.endswith('mean') else torch.full_like(dst[k], 0.04)
                nw[:na_old] = src_sd[k]
                dst[k] = nw
            elif k.startswith('nc_norm.'):
                nw = torch.zeros_like(dst[k]) if k.endswith('mean') else torch.full_like(dst[k], 0.04)
                nw[:na_old] = src_sd[k][:na_old]
                nw[na_old + n_add:] = src_sd[k][na_old:]
                dst[k] = nw
            elif k == 'actor.0.weight':
                nw = torch.zeros_like(dst[k])
                nw[:, :na_old] = src_sd[k]
                dst[k] = nw
            elif k == 'critic.0.weight':
                nw = torch.zeros_like(dst[k])
                nw[:, :na_old] = src_sd[k][:, :na_old]
                nw[:, na_old + n_add:] = src_sd[k][:, na_old:]
                dst[k] = nw
            else:
                dst[k] = src_sd[k].clone()
    net.load_state_dict(dst)


def load_net_s2(path, env):
    oa, oc = env.obs()
    net = AC(oa.shape[1], oc.shape[1], env.nact)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    in_dim = sd['actor.0.weight'].shape[1]
    if in_dim == oa.shape[1] - N_HS2:
        transfer_f1_to_terrain_s2(sd, net, na_old=in_dim, nc_old=sd['critic.0.weight'].shape[1], n_add=N_HS2)
        print(f"[transfer-s2] Zero-initialized {N_HS2} height+area inputs onto {in_dim}-dim F1 ckpt: {path}")
    elif in_dim == oa.shape[1]:
        net.load_state_dict(sd)
        print(f"[resume/load-s2] Loaded {in_dim}-dim Stage 2 checkpoint: {path}")
    else:
        raise ValueError(f"Unexpected actor input dim {in_dim} vs env {oa.shape[1]}")
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=1200)
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--horizon', type=int, default=32)
    ap.add_argument('--init', default=F1_DEFAULT)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lr', type=float, default=1.5e-4)
    ap.add_argument('--lr_min', type=float, default=3e-5)
    ap.add_argument('--lr_max', type=float, default=3.5e-4)
    ap.add_argument('--w_energy', type=float, default=0.002)
    ap.add_argument('--seed', type=int, default=31)
    ap.add_argument('--sym', type=float, default=1.0)
    ap.add_argument('--nthread', type=int, default=4)
    ap.add_argument('--ep_len', type=int, default=600)
    ap.add_argument('--freeze_actor_its', type=int, default=10)
    ap.add_argument('--save_every', type=int, default=50)
    ap.add_argument('--ent', type=float, default=0.002)
    ap.add_argument('--reset_std', type=float, default=-1.0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(2, args.nthread))

    env = K1TerrainS2Batch(
        args.n, stage=2, nthread=args.nthread, seed=args.seed,
        randomize=True, ep_len=args.ep_len, w_energy=args.w_energy,
        curriculum=True, hs_noise=0.005,
    )

    rp = os.path.join(args.out, 'model.pt')
    it0 = 0
    if os.path.exists(rp):
        net = load_net_s2(rp, env)
        ck = torch.load(rp, map_location='cpu', weights_only=False)
        it0 = int(ck.get('it', 0)) + 1
        if 'levels' in ck and len(ck['levels']) == args.n:
            env.level[:] = np.asarray(ck['levels'], dtype=np.int64)
            env.reset(np.arange(args.n))
        print(f"[resume-s2] Resuming from it={it0}")
    else:
        net = load_net_s2(args.init, env)
        if args.reset_std > -5.0:
            with torch.no_grad():
                net.log_std.data.clamp_(min=args.reset_std)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    # Exact left-right mirror maps including 238-dim (height + unsafe_edge) scan
    (om0, osg0), (am, asg) = mirror.build(env.m, nact=env.nact, use_brake=env.use_brake)
    na0 = len(om0)
    om = np.r_[om0, na0 + HS2_MIRROR_PERM]
    osg = np.r_[osg0, HS2_MIRROR_SIGN]
    assert np.all(om[om] == np.arange(len(om))) and np.all(osg * osg[om] == 1.0)
    om_t = torch.from_numpy(om)
    osg_t = torch.from_numpy(osg).float()
    am_t = torch.from_numpy(am)
    asg_t = torch.from_numpy(asg).float()

    lr = args.lr
    gamma, lam, clip = 0.99, 0.95, 0.2
    N, H = args.n, args.horizon
    ep_len_cur = np.zeros(N)
    done_lens = []

    oa, oc = env.obs()
    t0 = time.time()
    steps = 0
    log_f = open(os.path.join(args.out, 'log.txt'), 'a', buffering=1)

    for it in range(it0, args.iters):
        OA, OC, A, LP, V, R, D = [], [], [], [], [], [], []
        infos = {}
        n_fall = 0
        n_done = 0
        n_over = 0

        for _ in range(H):
            ta = torch.from_numpy(oa)
            tc = torch.from_numpy(oc)
            with torch.no_grad():
                dist = net.dist(ta)
                a = dist.sample()
                lp = dist.log_prob(a).sum(-1)
                v = net.value(tc)
            rew, term, trunc, info = env.step(a.numpy())
            n_over += int(env.last_tau_over.sum())
            for k in ('r_vel', 'r_level', 'r_foothold', 'in_tread', 'roll_deg', 'P_elec', 'tau_frac_max'):
                if k in info:
                    infos.setdefault(k, []).append(float(np.mean(info[k])))
            rew = rew.copy()
            if trunc.any():
                _, oc_end = env.obs()
                with torch.no_grad():
                    vend = net.value(torch.from_numpy(oc_end)).numpy()
                rew = np.where(trunc & ~term, rew + gamma * vend, rew)
            ep_len_cur += 1
            done = term | trunc
            n_fall += int(term.sum())
            n_done += int(done.sum())
            done_ids = np.where(done)[0]
            if len(done_ids) > 0:
                for idx_d in done_ids:
                    done_lens.append(ep_len_cur[idx_d])
                ep_len_cur[done_ids] = 0
                env.update_curriculum(done_ids, term)
                env.reset(done_ids)
            OA.append(ta); OC.append(tc); A.append(a); LP.append(lp); V.append(v)
            R.append(torch.from_numpy(rew))
            D.append(torch.from_numpy(done.astype(np.float32)))
            oa, oc = env.obs()

        steps += N * H
        with torch.no_grad():
            v_last = net.value(torch.from_numpy(oc))

        OA = torch.stack(OA); OC = torch.stack(OC); A = torch.stack(A); LP = torch.stack(LP)
        V = torch.stack(V); R = torch.stack(R).float(); D = torch.stack(D)
        adv = torch.zeros_like(R)
        gae = torch.zeros(N)
        for t in reversed(range(H)):
            vn = v_last if t == H - 1 else V[t + 1]
            delta = R[t] + gamma * (1.0 - D[t]) * vn - V[t]
            gae = delta + gamma * lam * (1.0 - D[t]) * gae
            adv[t] = gae
        ret = adv + V
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        B = N * H
        fOA = OA.reshape(B, -1); fOC = OC.reshape(B, -1)
        fA = A.reshape(B, -1); fLP = LP.reshape(B)
        fADV = adv.reshape(B); fRET = ret.reshape(B)

        net.na_norm.update(fOA)
        net.nc_norm.update(fOC)

        freeze_a = (it < args.freeze_actor_its)
        kls = []
        idx = np.arange(B)
        mb = B // 4
        for _ in range(4):
            np.random.shuffle(idx)
            for s in range(0, B, mb):
                j = idx[s:s + mb]
                bo_a, bo_c, ba, blp, badv, bret = fOA[j], fOC[j], fA[j], fLP[j], fADV[j], fRET[j]
                v_pred = net.value(bo_c)
                v_loss = 0.5 * ((v_pred - bret) ** 2).mean()
                if freeze_a:
                    loss = v_loss
                else:
                    dist = net.dist(bo_a)
                    lp_n = dist.log_prob(ba).sum(-1)
                    ratio = (lp_n - blp).exp()
                    s1 = ratio * badv
                    s2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * badv
                    p_loss = -torch.min(s1, s2).mean()
                    ent = dist.entropy().sum(-1).mean()
                    with torch.no_grad():
                        kls.append((blp - lp_n).mean().item())
                    sym_loss = torch.tensor(0.0)
                    if args.sym > 0:
                        mu1 = net.actor(net.na_norm(bo_a))
                        bo_m = bo_a[:, om_t] * osg_t
                        mu2 = net.actor(net.na_norm(bo_m))
                        mu2_flip = mu2[:, am_t] * asg_t
                        sym_loss = ((mu1 - mu2_flip) ** 2).mean()
                    loss = p_loss + 0.5 * v_loss - args.ent * ent + args.sym * sym_loss

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

        with torch.no_grad():
            net.log_std.data.clamp_(-2.5, -0.3)

        mkl = float(np.mean(kls)) if kls else 0.0
        if not freeze_a and mkl > 0:
            if mkl > 0.02:
                lr = max(args.lr_min, lr / 1.4)
            elif mkl < 0.008:
                lr = min(args.lr_max, lr * 1.2)
            for pg in opt.param_groups:
                pg['lr'] = lr

        if it % 5 == 0 or it == args.iters - 1:
            sps = steps / max(time.time() - t0, 1e-6)
            lv_str = ' '.join(
                f"{TERRAIN_NAMES[t][:3]}:{env.level[env.t_type == t].mean():.1f}"
                for t in range(1, N_TYPES) if (env.t_type == t).any()
            )
            mlen = np.mean(done_lens[-50:]) if done_lens else 0.0
            msg = (
                f"it {it:4d} | sps {sps:5.0f} | r {R.mean().item():+6.3f} | "
                f"rv {np.mean(infos.get('r_vel',[0])):.3f} lvl {np.mean(infos.get('r_level',[0])):.3f} "
                f"trd {np.mean(infos.get('in_tread',[0]))*100:4.1f}% rol {np.mean(infos.get('roll_deg',[0])):4.1f}° "
                f"P {np.mean(infos.get('P_elec',[0])):5.1f}W tau {np.mean(infos.get('tau_frac_max',[0])):.2f} "
                f"over {n_over} | fall {n_fall:2d}/{max(n_done,1):2d} len {mlen:4.0f} | "
                f"kl {mkl:.4f} lr {lr:.1e} | lv [{lv_str}]"
            )
            print(msg, flush=True)
            log_f.write(msg + '\n')

        if (it + 1) % args.save_every == 0 or it == args.iters - 1:
            ck = {
                'model': net.state_dict(),
                'it': it,
                'levels': env.level.tolist(),
                'args': vars(args),
            }
            torch.save(ck, rp)
            if (it + 1) % (args.save_every * 2) == 0 or it == args.iters - 1:
                torch.save(ck, os.path.join(args.out, f'it{it+1:04d}.pt'))

    log_f.close()
    print(f"Finished {args.iters} iters in {(time.time()-t0)/60:.1f} min -> {rp}")


if __name__ == '__main__':
    main()

