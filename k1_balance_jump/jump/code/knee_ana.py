"""Knee-valgus analysis from eval_data.npz (full physics states every 5 ms).
valgus (mm, + = knee inside the hip-ankle line, toward the midline), measured in the body-heading frame:
  hip = hip_roll_link origin, knee = knee_link origin, ankle = ankle_roll_link origin; p = projection of the knee on the
  hip->ankle line; offset = (knee - p) . lateral(left); valgus_L = -offset_L, valgus_R = +offset_R.
Also hip yaw / roll angles and foot yaw (rel. body heading).  Windows: push = t in [0.5 s, takeoff), crouch = [0.3, 0.5).
python knee_ana.py EVALDIR [EVALDIR...] -> EVALDIR/knee.json, knee_ts.npz"""
import sys, json, numpy as np, mujoco, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jump_env import build_model
m = build_model(); d = mujoco.MjData(m)
B = {s: [m.body(f'{s}_{b}').id for b in ('hip_roll_link', 'knee_link', 'ankle_roll_link')] for s in ('left', 'right')}
JQ = {s: [m.jnt_qposadr[m.joint(f'{s}_{j}').id] for j in ('hip_roll_joint', 'hip_yaw_joint')] for s in ('left', 'right')}
def frame(d):
    q = d.qpos[3:7]; by = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    return by, np.array([-np.sin(by), np.cos(by), 0.0])
def valgus(d):
    by, ly = frame(d); out = []
    for s, sg in (('left', -1), ('right', 1)):
        h, k, a = (d.xpos[i].copy() for i in B[s]); u = a - h; u /= np.linalg.norm(u)
        p = h + np.dot(k - h, u) * u; out.append(sg * np.dot(k - p, ly) * 1e3)
    fy = []
    for s, sg in (('left', 1), ('right', -1)):
        R = d.xmat[B[s][2]].reshape(3, 3); fx = R[:, 0]; yaw = np.arctan2(fx[1], fx[0]) - by
        fy.append(sg * np.degrees((yaw + np.pi) % (2 * np.pi) - np.pi))   # + = toe-out for both feet, - = toe-in
    hip = [d.qpos[JQ['left'][0]], -d.qpos[JQ['right'][0]], d.qpos[JQ['left'][1]], -d.qpos[JQ['right'][1]]]
    return out, fy, hip
def run(ed, step=2):
    E = np.load(ed + '/eval_data.npz'); PRE = E['PRE']; t = E['t']; N = PRE.shape[1]
    Fz = E['Fl'][..., 2] + E['Fr'][..., 2]
    idx = np.arange(0, len(t), step); V = np.zeros((N, len(idx), 2)); FY = np.zeros_like(V); H = np.zeros((N, len(idx), 4))
    for j, k in enumerate(idx):
        for i in range(N):
            mujoco.mj_setState(m, d, PRE[k, i].astype(float), mujoco.mjtState.mjSTATE_FULLPHYSICS); mujoco.mj_kinematics(m, d)
            v, fy, h = valgus(d); V[i, j] = v; FY[i, j] = fy; H[i, j] = h
    tt = t[idx]; S = dict(push_max=[], push_mean=[], crouch_max=[], to=[], fy_push_min=[], hipyaw_push_min=[], hiproll_push_max=[], t_to=[])
    for i in range(N):
        air = np.where((tt > 0.45) & (Fz[i, idx] < 5.0))[0]
        if not len(air): continue
        kto = air[0]; S['t_to'].append(tt[kto])
        pw = (tt >= 0.5) & (np.arange(len(tt)) < kto); cw = (tt >= 0.3) & (tt < 0.5)
        S['push_max'].append(V[i, pw].max()); S['push_mean'].append(V[i, pw].mean()); S['crouch_max'].append(V[i, cw].max()); S['to'].append(V[i, kto - 1].mean())
        S['fy_push_min'].append(FY[i, pw].min()); S['hipyaw_push_min'].append(H[i, pw][:, 2:].min()); S['hiproll_push_max'].append(np.abs(H[i, pw][:, :2]).max())
    out = {k: [float(np.mean(v)), float(np.std(v))] for k, v in S.items()}
    out['LR_push_max'] = [float(np.mean([V[i, (tt >= 0.5) & (tt < S['t_to'][0])][:, s].max() for i in range(N)])) for s in (0, 1)]
    json.dump(out, open(ed + '/knee.json', 'w'), indent=1)
    np.savez(ed + '/knee_ts.npz', t=tt, valgus=V, footyaw=FY, hip=H, t_to=np.array(S['t_to']))
    return out
if __name__ == '__main__':
    for ed in sys.argv[1:]:
        o = run(ed); print(ed, {k: [round(x, 2) for x in v] for k, v in o.items()})
