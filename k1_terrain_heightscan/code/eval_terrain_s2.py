"""Unified comprehensive Stage 1 / Stage 2 evaluation script.

Evaluates:
  1. Quiet stand (8 s): steps (0), knee angle, drift, power, torque.
  2. Flat walk (0.4, 0.7, 1.0 m/s, 8 s): survival, vx, verr, power, torque, PLUS naturalness
     (roll_std, pitch_std, pitch_mean, swing_clr mean/p95, knee_max, action rate da).
  3. 540-trial robust terrain grid (6 terrains x 10 levels x 9 perturbations):
     completion, survival, dist, vx, torque, PLUS tread-containment rate (in_tread_pct),
     roll_std_deg, swing_clr_cm, da.
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.environ.get('K1_GAIT_SRC', os.path.join(REPO, 'k1_mp_gait56_ankle_spring'))
for p in (HERE, SRC, os.environ.get('K1_MAKER_SRC', os.path.join(REPO, 'k1_balance_jump', 'jump', 'code'))):
    if p not in sys.path:
        sys.path.insert(0, p)

from k1env import DEFAULT_POSE
from terrain_gen_s2 import (
    TERRAIN_NAMES, N_TYPES, N_LEVELS, ROUGH_AMP, SLOPE_DEG, STAIR_RISER, DISCRETE_AMP,
    FOOT_PTS_XY, footprint_overhang_metric,
)

PERT = [(dy, 0.0) for dy in (-0.25, -0.15, -0.08, 0.0, 0.08, 0.15, 0.25)] + [(0.0, -4.0), (0.0, 4.0)]
ANK_TO_SOLE = 0.0655


def make_env_and_net(mode, ckpt, n, nthread=2, ep_len=600):
    if mode == 's2':
        from k1env_terrain_s2 import K1TerrainS2Batch
        from ppo_terrain_s2 import load_net_s2
        env = K1TerrainS2Batch(n, stage=2, nthread=nthread, seed=777, randomize=False,
                               ep_len=ep_len, curriculum=False, hs_noise=0.0, eval_mode=True)
        net = load_net_s2(ckpt, env)
    else:
        from k1env_terrain import K1TerrainBatch
        from ppo_terrain import load_net
        env = K1TerrainBatch(n, stage=2, nthread=nthread, seed=777, randomize=False,
                             ep_len=ep_len, curriculum=False, hs_noise=0.0, eval_mode=True)
        net = load_net(ckpt, env)
    net.eval()
    return env, net


def eval_flat(mode, ckpt, nthread=2):
    env, net = make_env_and_net(mode, ckpt, 4, nthread=nthread, ep_len=400)
    env.set_eval_config([0, 0, 0, 0], [0, 0, 0, 0], [0.0, 0.4, 0.7, 1.0], cmds=[0.0, 1.0, 1.0, 1.0])
    oa, _ = env.obs()
    vx_h = [[] for _ in range(4)]
    p_h = [[] for _ in range(4)]
    roll_h = [[] for _ in range(4)]
    pitch_h = [[] for _ in range(4)]
    clr_h = [[] for _ in range(4)]
    knee_h = [[] for _ in range(4)]
    da_h = [[] for _ in range(4)]
    knee_stand = []
    tau80 = np.zeros(4); tau60 = np.zeros(4); over = np.zeros(4, dtype=int)
    alive = np.ones(4, dtype=bool)
    prev_c = np.array([True, True])
    stand_steps = 0
    x0_s, y0_s = env.qpos()[0, 0], env.qpos()[0, 1]
    last_a = None
    idx80 = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]; idx60 = [5, 11]

    for step in range(400):
        with torch.no_grad():
            a = net.dist(torch.from_numpy(oa)).mean.numpy().astype(np.float64)
        _, term, trunc, info = env.step(a)
        ta = np.abs(env.tau_sub)
        tau80 = np.maximum(tau80, ta[:, :, idx80].max(axis=(1, 2)))
        tau60 = np.maximum(tau60, ta[:, :, idx60].max(axis=(1, 2)))
        over += env.last_tau_over.astype(int)
        q_all = env.qpos()
        fpos_l = env.s('left_foot_pos'); fpos_r = env.s('right_foot_pos')
        for i in range(4):
            if not alive[i]:
                continue
            q = q_all[i]
            if i == 0 and step >= 25:
                ql = q[env.qadr[:12]]
                knee_stand.append(float(0.5 * (ql[3] + ql[9])))
                sd = env.sd_out_all[0]
                lc = sum(sd[:, env.sens[f'left_{p}_touch'][0]].max() for p in ('heel', 'meta', 'toe')) > 5.0
                rc = sum(sd[:, env.sens[f'right_{p}_touch'][0]].max() for p in ('heel', 'meta', 'toe')) > 5.0
                cur_c = np.array([lc, rc])
                stand_steps += int((prev_c & ~cur_c).sum())
                prev_c = cur_c
            if step >= 100:
                vx_h[i].append(float(info['vx'][i]))
                p_h[i].append(float(info['P_elec'][i]))
                if last_a is not None:
                    da_h[i].append(float(np.linalg.norm(a[i] - last_a[i])))
                w, x, y, z = q[3], q[4], q[5], q[6]
                gx = 2*(x*z - w*y); gy = 2*(y*z + w*x); gz = 1 - 2*(x*x + y*y)
                roll_h[i].append(float(np.degrees(np.arctan2(gy, gz))))
                pitch_h[i].append(float(np.degrees(np.arctan2(-gx, gz))))
                ql = q[env.qadr[:12]]
                knee_h[i].extend([float(ql[3]), float(ql[9])])
                sd = env.sd_out_all[i]
                for leg, (lname, fp) in enumerate((('left', fpos_l[i]), ('right', fpos_r[i]))):
                    c_f = sum(sd[:, env.sens[f'{lname}_{p}_touch'][0]].max() for p in ('heel', 'meta', 'toe')) > 5.0
                    if not c_f:
                        clr_h[i].append(float(fp[2] - ANK_TO_SOLE))
        last_a = a.copy()
        alive &= ~term
        oa, _ = env.obs()

    drift_s = float(np.hypot(env.qpos()[0, 0] - x0_s, env.qpos()[0, 1] - y0_s))
    res = {
        'quiet_stand': {
            'survived': bool(alive[0]), 'steps': int(stand_steps),
            'mean_knee_rad': float(np.mean(knee_stand)) if knee_stand else 0.0,
            'default_knee_rad': float(DEFAULT_POSE[3]),
            'drift_m': drift_s,
            'power_W': float(np.mean(p_h[0])) if p_h[0] else 0.0,
            'tau_peak_qc080_Nm': float(tau80[0]), 'tau_peak_qc060_Nm': float(tau60[0]),
            'tau_violations': int(over[0]),
        },
        'flat_walk': [],
    }
    for i, vc in enumerate([0.4, 0.7, 1.0], start=1):
        mvx = float(np.mean(vx_h[i])) if vx_h[i] else 0.0
        res['flat_walk'].append({
            'v_cmd': vc, 'survived': bool(alive[i]),
            'mean_vx': mvx, 'verr': abs(mvx - vc),
            'power_W': float(np.mean(p_h[i])) if p_h[i] else 0.0,
            'roll_std_deg': float(np.std(roll_h[i])) if roll_h[i] else 0.0,
            'pitch_std_deg': float(np.std(pitch_h[i])) if pitch_h[i] else 0.0,
            'pitch_mean_deg': float(np.mean(pitch_h[i])) if pitch_h[i] else 0.0,
            'swing_clr_cm': float(np.mean(clr_h[i]) * 100) if clr_h[i] else 0.0,
            'swing_clr_p95_cm': float(np.percentile(clr_h[i], 95) * 100) if clr_h[i] else 0.0,
            'knee_max_rad': float(max(knee_h[i])) if knee_h[i] else 0.0,
            'da_mean': float(np.mean(da_h[i])) if da_h[i] else 0.0,
            'tau_peak_qc080_Nm': float(tau80[i]), 'tau_violations': int(over[i]),
        })
    return res


def eval_grid(mode, ckpt, nthread=2, ep_len=600, n_pert=9):
    t_types = [t for t in range(1, N_TYPES) for _ in range(N_LEVELS)]
    levels = [lv for _ in range(1, N_TYPES) for lv in range(N_LEVELS)]
    v_cmds = [0.55 if t in (4, 5) else 0.65 for t in t_types]
    n = len(t_types)
    env, net = make_env_and_net(mode, ckpt, n, nthread=nthread, ep_len=ep_len)
    res = {(t, lv): [] for t in range(1, N_TYPES) for lv in range(N_LEVELS)}
    idx80 = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]; idx60 = [5, 11]
    perts = PERT[:n_pert] if n_pert < len(PERT) else PERT

    for dy, yaw in perts:
        env.set_eval_config(t_types, levels, v_cmds)
        d0 = env.datas[0]
        for i in range(n):
            env.state[i, 2] += dy
            sx, sy = env.state[i, 1], env.state[i, 2]
            sz = float(env.tw.height(np.array([sx]), np.array([sy]))[0])
            env.state[i, 3] = sz + env.z_nom
            h = np.radians(yaw) / 2.0
            env.state[i, 4:8] = [np.cos(h), 0, 0, np.sin(h)]
            mujoco.mj_setState(env.m, d0, env.state[i], mujoco.mjtState.mjSTATE_FULLPHYSICS)
            mujoco.mj_forward(env.m, d0)
            env.sdata[i] = d0.sensordata
        env.spawn_y += dy
        oa, _ = env.obs()

        active = np.ones(n, bool); fell = np.zeros(n, bool); comp = np.zeros(n, bool)
        dist = np.zeros(n); vx_s = np.zeros(n); vx_c = np.zeros(n)
        t80 = np.zeros(n); t60 = np.zeros(n); over = np.zeros(n, int)
        roll_sq = np.zeros(n); roll_m = np.zeros(n); roll_c = np.zeros(n)
        trd_in = np.zeros(n, int); trd_tot = np.zeros(n, int)
        clr_s = np.zeros(n); clr_c = np.zeros(n)
        da_s = np.zeros(n); da_c = np.zeros(n)
        last_a = None

        for step in range(ep_len):
            if not active.any():
                break
            with torch.no_grad():
                a = net.dist(torch.from_numpy(oa)).mean.numpy().astype(np.float64)
            _, term, trunc, info = env.step(a)
            ta = np.abs(env.tau_sub)
            q_all = env.qpos()
            fpos = np.stack([env.s('left_foot_pos'), env.s('right_foot_pos')], 1)
            fx_ax = np.stack([env.s('left_foot_x'), env.s('right_foot_x')], 1)

            act_idx = np.where(active)[0]
            if step >= 75 and len(act_idx) > 0:
                # Vectorized footprint overhang on active step-like envs
                st_idx = [i for i in act_idx if t_types[i] in (4, 5, 6)]
                if st_idx:
                    si = np.array(st_idx)
                    fp_s = fpos[si]  # (k, 2, 3)
                    fx_s = fx_ax[si]
                    fyaw = np.arctan2(fx_s[:, :, 1], fx_s[:, :, 0])
                    cf, sf = np.cos(fyaw)[:, :, None], np.sin(fyaw)[:, :, None]
                    wx = fp_s[:, :, 0:1] + cf * FOOT_PTS_XY[None, None, :, 0] - sf * FOOT_PTS_XY[None, None, :, 1]
                    wy = fp_s[:, :, 1:2] + sf * FOOT_PTS_XY[None, None, :, 0] + cf * FOOT_PTS_XY[None, None, :, 1]
                    zh = env.tw.height(wx, wy)
                    _, _, ov_e = footprint_overhang_metric(zh)  # (k, 2)
                    in_t = ov_e <= 0.010
                    for idx_k, i in enumerate(st_idx):
                        sd = env.sd_out_all[i]
                        for leg, lname in enumerate(('left', 'right')):
                            c_f = sum(sd[:, env.sens[f'{lname}_{p}_touch'][0]].max() for p in ('heel', 'meta', 'toe')) > 5.0
                            if c_f:
                                trd_tot[i] += 1
                                if in_t[idx_k, leg]:
                                    trd_in[i] += 1

            for i in act_idx:
                t80[i] = max(t80[i], float(ta[i, :, idx80].max()))
                t60[i] = max(t60[i], float(ta[i, :, idx60].max()))
                over[i] += int(env.last_tau_over[i])
                dist[i] = max(dist[i], float(info['dist_x'][i]))
                if step >= 75:
                    vx_s[i] += float(info['vx'][i]); vx_c[i] += 1
                    q = q_all[i]
                    w, x, y, z = q[3], q[4], q[5], q[6]
                    gy = 2*(y*z + w*x); gz = 1 - 2*(x*x + y*y)
                    rl = float(np.degrees(np.arctan2(gy, gz)))
                    roll_m[i] += rl; roll_sq[i] += rl * rl; roll_c[i] += 1
                    if last_a is not None:
                        da_s[i] += float(np.linalg.norm(a[i] - last_a[i])); da_c[i] += 1
                if term[i]:
                    fell[i] = True; active[i] = False
                elif trunc[i]:
                    comp[i] = dist[i] >= 5.5; active[i] = False
            last_a = a.copy()
            oa, _ = env.obs()

        for i in range(n):
            rc = max(roll_c[i], 1)
            rm = roll_m[i] / rc
            rstd = float(np.sqrt(max(roll_sq[i] / rc - rm * rm, 0.0)))
            res[(t_types[i], levels[i])].append(dict(
                survived=bool(not fell[i]), completed=bool(comp[i]),
                dist_m=float(dist[i]), mean_vx=float(vx_s[i] / max(vx_c[i], 1)),
                tau80=float(t80[i]), tau60=float(t60[i]), over=int(over[i]),
                roll_std=rstd, trd_in=int(trd_in[i]), trd_tot=int(trd_tot[i]),
                da=float(da_s[i] / max(da_c[i], 1)),
            ))

    out = {}
    for t in range(1, N_TYPES):
        rows = []
        for lv in range(N_LEVELS):
            rr = res[(t, lv)]
            spec = (f"±{ROUGH_AMP[lv]*100:.1f}cm" if t == 1 else f"{SLOPE_DEG[lv]:.1f}°" if t in (2, 3)
                    else f"{STAIR_RISER[lv]*100:.1f}cm" if t in (4, 5) else f"±{DISCRETE_AMP[lv]*100:.1f}cm")
            ti = sum(r['trd_in'] for r in rr); tt = sum(r['trd_tot'] for r in rr)
            rows.append(dict(
                level=lv, spec=spec,
                surv_rate=float(np.mean([r['survived'] for r in rr])),
                comp_rate=float(np.mean([r['completed'] for r in rr])),
                comp_count=int(sum(r['completed'] for r in rr)), n=len(rr),
                dist_m=float(np.mean([r['dist_m'] for r in rr])),
                mean_vx=float(np.mean([r['mean_vx'] for r in rr])),
                v_cmd=0.55 if t in (4, 5) else 0.65,
                roll_std_deg=float(np.mean([r['roll_std'] for r in rr])),
                in_tread_pct=float(100.0 * ti / tt) if tt > 0 else None,
                trd_in=ti, trd_tot=tt,
                da_mean=float(np.mean([r['da'] for r in rr])),
                tau80_Nm=float(max(r['tau80'] for r in rr)),
                tau60_Nm=float(max(r['tau60'] for r in rr)),
                tau_violations=int(sum(r['over'] for r in rr)),
            ))
        out[TERRAIN_NAMES[t]] = rows
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['s1', 's2'], required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n_pert', type=int, default=9)
    ap.add_argument('--nthread', type=int, default=2)
    a = ap.parse_args()
    flat = eval_flat(a.mode, a.ckpt, nthread=a.nthread)
    g = eval_grid(a.mode, a.ckpt, nthread=a.nthread, n_pert=a.n_pert)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(mode=a.mode, ckpt=a.ckpt, n_pert=a.n_pert, flat=flat, terrains=g),
              open(a.out, 'w'), indent=1, ensure_ascii=False)
    q = flat['quiet_stand']
    f07 = flat['flat_walk'][1]
    print(f"STAND: steps={q['steps']} knee={q['mean_knee_rad']:.3f} drift={q['drift_m']*100:.1f}cm P={q['power_W']:.1f}W over={q['tau_violations']}")
    print(f"FLAT 0.7: surv={f07['survived']} vx={f07['mean_vx']:.3f} roll={f07['roll_std_deg']:.2f}° pitch={f07['pitch_std_deg']:.2f}°(m={f07['pitch_mean_deg']:+.1f}°) clr={f07['swing_clr_cm']:.1f}cm(p95={f07['swing_clr_p95_cm']:.1f}) da={f07['da_mean']:.2f}")
    tot_c = 0; tot_n = 0; tot_ov = q['tau_violations'] + sum(r['tau_violations'] for r in flat['flat_walk'])
    for t, rows in g.items():
        c = sum(r['comp_count'] for r in rows); nn = sum(r['n'] for r in rows)
        tot_c += c; tot_n += nn; tot_ov += sum(r['tau_violations'] for r in rows)
        rstd = np.mean([r['roll_std_deg'] for r in rows])
        ti = sum(r['trd_in'] for r in rows); tt = sum(r['trd_tot'] for r in rows)
        trd_s = f"in_tread={100*ti/tt:5.1f}%" if tt > 0 else "in_tread=  n/a "
        print(f"  {t:12s}: {c:2d}/{nn:2d}  " + ' '.join(f"{r['comp_count']}" for r in rows) + f" | roll={rstd:4.2f}° {trd_s}")
    print(f"TOTAL: {tot_c}/{tot_n} ({100*tot_c/tot_n:.1f}%)  TORQUE_OVER={tot_ov}")

