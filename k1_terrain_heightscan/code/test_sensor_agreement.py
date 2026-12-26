"""Quantitative Ground-Truth vs Onboard Sensor Agreement Test across all terrains."""
import os
import sys
import time
import json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.environ.get('K1_GAIT_SRC', os.path.join(REPO, 'k1_mp_gait56_ankle_spring'))
for p in (HERE, SRC, os.environ.get('K1_MAKER_SRC', os.path.join(REPO, 'k1_balance_jump', 'jump', 'code'))):
    if p not in sys.path:
        sys.path.insert(0, p)

from k1env_terrain_s2 import K1TerrainS2Batch
from ppo_terrain_s2 import load_net_s2
from terrain_gen_s2 import TERRAIN_NAMES
from onboard_sensor import OnboardTerrainSensor

CKPT = os.environ.get('CKPT', os.path.join(HERE, '..', 'policies', 'best_it0900.pt'))  # Stage 2 採用方策


def collect_trajectories(n_steps=260):
    # 7 terrains: flat(L0), rough(L6), slope_up(L6), slope_down(L6), stairs_up(L6), stairs_down(L6), discrete(L6)
    # Plus hard stairs_up(L8) and stairs_down(L8) -> 9 trajectories
    t_types = [0, 1, 2, 3, 4, 5, 6, 4, 5]
    levels  = [0, 6, 6, 6, 6, 6, 6, 8, 8]
    v_cmds  = [0.70, 0.70, 0.70, 0.70, 0.55, 0.55, 0.65, 0.55, 0.55]
    labels  = ['flat_L0', 'rough_L6', 'slope_up_L6', 'slope_dn_L6',
               'stairs_up_L6', 'stairs_dn_L6', 'discrete_L6', 'stairs_up_L8', 'stairs_dn_L8']

    env = K1TerrainS2Batch(len(t_types), stage=2, nthread=4, seed=777, randomize=False,
                           ep_len=n_steps + 20, curriculum=False, hs_noise=0.0, eval_mode=True)
    net = load_net_s2(CKPT, env)
    net.eval()
    env.set_eval_config(t_types, levels, v_cmds)

    oa, _ = env.obs()
    traj_states = []
    traj_yaws = []
    traj_h_gt = []
    traj_e_gt = []

    for step in range(n_steps):
        traj_states.append(env.state.copy())
        traj_yaws.append(env.yaw().copy())
        traj_h_gt.append(env._hs_h_clean.copy())
        traj_e_gt.append(env._hs_e_clean.copy())
        with torch.no_grad():
            a = net.dist(torch.from_numpy(oa)).mean.numpy().astype(np.float64)
        _, term, trunc, _ = env.step(a)
        oa, _ = env.obs()

    return env.m, env.z_nom, labels, traj_states, traj_yaws, traj_h_gt, traj_e_gt


def eval_sensor_cfg(m, z_nom, labels, traj_states, traj_yaws, traj_h_gt, traj_e_gt,
                    name, preset, noisy, temporal_fusion, shadow_min_fill=True, overrides=None):
    n = len(labels)
    sensor = OnboardTerrainSensor(
        m, n, preset=preset, noisy=noisy,
        temporal_fusion=temporal_fusion, shadow_min_fill=shadow_min_fill,
        seed=123, overrides=overrides,
    )
    sensor.reset(range(n), traj_states[0], z_nom)

    t0 = time.perf_counter()
    h_errs = [[] for _ in range(n)]
    e_errs = [[] for _ in range(n)]
    e_match = [[] for _ in range(n)]
    obs_fracs = [[] for _ in range(n)]
    occ_fracs = [[] for _ in range(n)]

    for step in range(len(traj_states)):
        h_est, e_est = sensor.step_and_query(traj_states[step], traj_yaws[step], z_nom)
        if step >= 25:  # after initial 0.5 s ramp-up
            for i in range(n):
                dh = np.abs(h_est[i] - traj_h_gt[step][i])
                de = np.abs(e_est[i] - traj_e_gt[step][i])
                h_errs[i].append(dh)
                e_errs[i].append(de)
                b_est = e_est[i] >= 0.30
                b_gt  = traj_e_gt[step][i] >= 0.30
                e_match[i].append(float((b_est == b_gt).mean()))
                obs_fracs[i].append(float(sensor.last_obs_frac[i]))
                occ_fracs[i].append(float(sensor.last_self_occ_frac[i]))

    elapsed = time.perf_counter() - t0
    ms_per_step = elapsed / (len(traj_states) * n) * 1000.0

    all_dh = np.concatenate([np.concatenate(x) for x in h_errs])
    all_de = np.concatenate([np.concatenate(x) for x in e_errs])
    rmse_cm = float(np.sqrt(np.mean(all_dh ** 2)) * 100.0)
    p95_cm  = float(np.percentile(all_dh, 95) * 100.0)
    e_mae   = float(np.mean(all_de))
    e_acc   = float(np.mean([np.mean(x) for x in e_match]) * 100.0)
    obs_pct = float(np.mean([np.mean(x) for x in obs_fracs]) * 100.0)
    occ_pct = float(np.mean([np.mean(x) for x in occ_fracs]) * 100.0)

    per_t = {}
    for i, lb in enumerate(labels):
        dh_i = np.concatenate(h_errs[i])
        de_i = np.concatenate(e_errs[i])
        per_t[lb] = dict(
            rmse_cm=round(float(np.sqrt(np.mean(dh_i ** 2)) * 100.0), 2),
            p95_cm=round(float(np.percentile(dh_i, 95) * 100.0), 2),
            e_mae=round(float(np.mean(de_i)), 3),
            e_acc=round(float(np.mean(e_match[i]) * 100.0), 1),
            obs_pct=round(float(np.mean(obs_fracs[i]) * 100.0), 1),
            occ_pct=round(float(np.mean(occ_fracs[i]) * 100.0), 1),
        )

    print(f"[{name:30s}] RMSE={rmse_cm:5.2f}cm p95={p95_cm:5.2f}cm | "
          f"eMAE={e_mae:.3f} eAcc={e_acc:5.1f}% | obs={obs_pct:5.1f}% selfOcc={occ_pct:4.1f}% | {ms_per_step:.2f}ms/env")
    for lb in ('flat_L0', 'stairs_up_L6', 'stairs_dn_L6', 'stairs_up_L8', 'stairs_dn_L8', 'discrete_L6'):
        d = per_t[lb]
        print(f"    {lb:14s}: RMSE={d['rmse_cm']:5.2f}cm p95={d['p95_cm']:5.2f}cm eMAE={d['e_mae']:.3f} eAcc={d['e_acc']:5.1f}% obs={d['obs_pct']:5.1f}% occ={d['occ_pct']:4.1f}%")
    return dict(name=name, rmse_cm=rmse_cm, p95_cm=p95_cm, e_mae=e_mae, e_acc=e_acc,
                obs_pct=obs_pct, occ_pct=occ_pct, ms_per_step=ms_per_step, per_t=per_t)


if __name__ == '__main__':
    print("Collecting Stage 2 reference trajectories...")
    m, z_nom, labels, ts, ty, th, te = collect_trajectories(260)
    print(f"Collected {len(ts)} steps x {len(labels)} terrains.")

    configs = [
        ('head_depth  single  clean',   'head_depth',  False, False, True),
        ('head_depth  rolling clean',   'head_depth',  False, True,  True),
        ('head_depth  rolling noisy',   'head_depth',  True,  True,  True),
        ('chest_depth single  clean',   'chest_depth', False, False, True),
        ('chest_depth rolling clean',   'chest_depth', False, True,  True),
        ('chest_depth rolling noisy',   'chest_depth', True,  True,  True),
        ('chest_lidar single  clean',   'chest_lidar', False, False, True),
        ('chest_lidar rolling clean',   'chest_lidar', False, True,  True),
        ('chest_lidar rolling avgfill', 'chest_lidar', False, True,  False),
        ('chest_lidar rolling noisy',   'chest_lidar', True,  True,  True),
    ]
    results = []
    for name, preset, noisy, tf, smf in configs:
        results.append(eval_sensor_cfg(m, z_nom, labels, ts, ty, th, te, name, preset, noisy, tf, smf))

    out = os.environ.get('OUT', os.path.join(HERE, '..', 'results', 'repro', 'sensor_agreement.json'))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print("Saved", out)
