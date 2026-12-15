"""Evaluate a step-jump policy: 32 robots, fixed (mode, H, D), deterministic actions.
Also records peak joint torque / speed vs the motor.py curve (important for jump-down landings).
python3 eval_step.py runs/u1/model.pt eval/u1_H10_D50 --mode up --H 0.10 --D 0.50
"""
import sys, os, json, argparse, numpy as np, torch, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/jump/code')
sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_mp_gait56_ankle_spring')
from step_env import StepBatch, G, H1, T_ABS, HALF_X, HALF_Y, HALF_Z
from ppo_jump import AC, RunNorm
from plan_step import plan_step
from k1env_eco import TLIM
from k1env import ACT_JOINTS
from motor import motor_limit, QD_LIM

# Training still uses the sim/URDF curve (QC080 96.9 Nm, QC060 47.3 Nm).
# ROBOTIS provisional datasheet maxima (2026-11-30 motor check): 72.6 / 30 Nm; speeds match the sim.
MAKER_TLIM = np.array([30.0 if j.endswith('ankle_roll_joint') else 72.6 for j in ACT_JOINTS[:12]])
CONT_TLIM = np.array([10.6 if j.endswith('ankle_roll_joint') else 24.2 for j in ACT_JOINTS[:12]])
MAKER_SHOULDER = 30.0; CONT_SHOULDER = 10.6; SIM_SHOULDER = 47.277; QD_SHOULDER = 20.9

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('out')
ap.add_argument('--mode', default='up', choices=['up', 'down'])
ap.add_argument('--H', type=float, default=0.10); ap.add_argument('--D', type=float, default=0.50)
ap.add_argument('--n', type=int, default=32); ap.add_argument('--seed', type=int, default=123)
ap.add_argument('--T', type=float, default=4.5)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

env = StepBatch(a.n, nthread=2, seed=a.seed, d_range=(a.D, a.D), h_range=(a.H, a.H), mode=a.mode)
ck = torch.load(a.model, map_location='cpu', weights_only=False)
o = env.obs(); no, na = o.shape[1], ck['model']['log_std'].shape[0]
net = AC(no, na); sd = ck['model']; nm, nv = ck['norm']['m'], ck['norm']['v']
n0 = len(nm)
if n0 < no:
    for k in ('actor.0.weight', 'critic.0.weight'):
        sd[k] = torch.cat([sd[k], torch.zeros(sd[k].shape[0], no - n0)], 1)
    nm = np.r_[nm, np.zeros(no - n0)]; nv = np.r_[nv, np.ones(no - n0)]
net.load_state_dict(sd); norm = RunNorm(no); norm.m, norm.v = nm, nv
env.reset(np.arange(a.n))
# reset already sampled H,D in range; force exact values and re-place? range is fixed so already exact.
env.recording = True; env.rec_pre, env.rec_ctrl = [], []
alive = np.ones(a.n, bool); done_t = np.full(a.n, np.nan)
success = np.zeros(a.n, bool); fell = np.zeros(a.n, bool); foul = np.zeros(a.n, bool)
fk = np.zeros(a.n, int); phase_hist = []
kv_push = [[] for _ in range(a.n)]
for k in range(int(a.T * 50)):
    o = env.obs()
    with torch.no_grad(): act = net.actor(torch.from_numpy(norm(o))).numpy()
    rew, term, trunc, info = env.step(act)
    phase_hist.append(env.phase.copy())
    if hasattr(env, 'last_valgus'):
        pm = (env.phase == 0) & (env.t > 0.5)
        for i in np.where(pm)[0]:
            kv_push[i].append(env.last_valgus[i].max())
    newly = (term | trunc) & alive
    success |= info['success'] & alive; fell |= info['fell'] & alive
    foul |= env.last_foul & alive
    fk = np.where(env.last_foul & alive & (fk == 0), env.foul_kind, fk)
    done_t[newly] = env.t[newly]; alive &= ~newly
    if not alive.any(): break

PRE = np.array(env.rec_pre); CT = np.array(env.rec_ctrl)
K = len(PRE); m = env.m; d = mujoco.MjData(m); dt = env.dt; M = env.M; mg = env.mg
fb = {s: m.body(f'{s}_ankle_roll_link').id for s in ('left', 'right')}
step_gid = m.geom('step_box').id

def side_of(gid):
    if gid == step_gid: return 'step'
    b = m.geom_bodyid[gid]
    while b > 0:
        for s in fb:
            if b == fb[s]: return s
        b = m.body_parentid[b]
    return None

fr6 = np.zeros(6)
A = {k_: np.zeros((a.n, K, 3)) for k_ in ('com', 'v', 'L', 'Fl', 'Fr', 'Ml', 'Mr', 'copl', 'copr', 'footl', 'footr')}
A['copl'][:] = np.nan; A['copr'][:] = np.nan; A['other'] = np.zeros((a.n, K)); A['Fstep'] = np.zeros((a.n, K, 3))
# torque / speed vs limits
nj = 12
A['tau'] = np.zeros((a.n, K, nj)); A['qd'] = np.zeros((a.n, K, nj)); A['tlim'] = np.zeros((a.n, K, nj)); A['sat'] = np.zeros((a.n, K, nj))
A['tau_arm'] = np.zeros((a.n, K, 2)); A['qd_arm'] = np.zeros((a.n, K, 2))
qadr, dadr = env.qadr, env.dadr
for i in range(a.n):
    for k in range(K):
        mujoco.mj_setState(m, d, PRE[k, i], env.spec_state); d.ctrl[:] = CT[k, i]; mujoco.mj_forward(m, d); mujoco.mj_subtreeVel(m, d)
        c = d.subtree_com[1].copy(); A['com'][i, k] = c; A['v'][i, k] = d.subtree_linvel[1]; A['L'][i, k] = d.subtree_angmom[1]
        A['footl'][i, k] = d.xpos[fb['left']]; A['footr'][i, k] = d.xpos[fb['right']]
        acc = {s: [np.zeros(3), np.zeros(3), np.zeros(3), 0.0] for s in list(fb) + ['step']}
        other = 0.0
        for ci in range(d.ncon):
            con = d.contact[ci]; s1, s2 = side_of(con.geom1), side_of(con.geom2)
            mujoco.mj_contactForce(m, d, ci, fr6); fw = con.frame.reshape(3, 3).T @ fr6[:3]
            feet = ('left', 'right')
            # force ON the robot (original eval_jump convention: flip when the foot is geom1)
            if s1 == 'step' or s2 == 'step':
                side = s1 if s1 in feet else s2
                if s1 in feet: fw = -fw
                if side in feet:
                    acc[side][0] += fw; acc[side][1] += np.cross(con.pos - c, fw)
                    acc[side][2] += fr6[0] * con.pos; acc[side][3] += fr6[0]
                    acc['step'][0] += fw
                else:
                    other += abs(fw[2])
                continue
            s = s1 if s1 in feet else s2
            if s not in feet:
                other += abs(fw[2]); continue
            if s1 == s: fw = -fw
            acc[s][0] += fw; acc[s][1] += np.cross(con.pos - c, fw); acc[s][2] += fr6[0] * con.pos; acc[s][3] += fr6[0]
        A['other'][i, k] = other; A['Fstep'][i, k] = acc['step'][0]
        for s, t in (('left', 'l'), ('right', 'r')):
            A['F' + t][i, k] = acc[s][0]; A['M' + t][i, k] = acc[s][1]
            if acc[s][3] > 1e-6: A['cop' + t][i, k] = acc[s][2] / acc[s][3]
        # motor torque from the recorded (already limited) ctrl
        q = d.qpos[qadr[:12]]; qd = d.qvel[dadr[:12]]
        kp = CT[k, i, m.nu - 24:m.nu - 12]; kd = CT[k, i, m.nu - 12:]
        tau = np.where(np.abs(kp) < 1e-8, CT[k, i, :12], CT[k, i, :12] - kp * q - kd * qd)
        f, tdir, direct = motor_limit(tau, qd)  # recompute the limit at this (tau, qd); tau is already limited
        # available limit along the motion
        w = np.abs(qd); s = np.sign(qd)
        lim = TLIM * np.clip((QD_LIM - w) / (0.4 * QD_LIM), -1.0, 1.0)
        A['tau'][i, k] = tau; A['qd'][i, k] = qd; A['tlim'][i, k] = lim
        A['sat'][i, k] = ((tau * s > lim + 0.5) | (w > QD_LIM - 1e-3)).astype(float)
        # shoulder pitch (QC060): reconstruct limited servo torque
        qa = d.qpos[env.arm_q]; qda = d.qvel[env.arm_d]
        A['tau_arm'][i, k] = 40.0 * (CT[k, i, env.arm_i] - qa) - 1.0 * qda
        A['qd_arm'][i, k] = qda

t = np.arange(K) * dt
z_land0 = a.H if a.mode == 'up' else 0.0
z_start0 = 0.0 if a.mode == 'up' else a.H
P0 = plan_step(a.D, h0=0.72 + z_start0, h1=H1 + z_land0)
h_pred = H1 + z_land0
res = []
JNAMES = list(ACT_JOINTS[:12])
for i in range(a.n):
    F = A['Fl'][i] + A['Fr'][i]; Mo = A['Ml'][i] + A['Mr'][i]; com, v, L = A['com'][i], A['v'][i], A['L'][i]
    cont = F[:, 2] > 1.0; kend = int(done_t[i] / dt) if not np.isnan(done_t[i]) else K
    r = dict(robot=i, success=bool(success[i]), fell=bool(fell[i]), foul=bool(foul[i]), foul_kind=int(fk[i]))
    r['kv_push_max_mm'] = float(np.max(kv_push[i]) * 1e3) if kv_push[i] else np.nan
    air = ~cont[:kend]; runs_ = []; k = 0
    while k < kend:
        if air[k]:
            k2 = k
            while k2 < kend and air[k2]: k2 += 1
            if k2 - k >= 4: runs_.append((k, k2))
            k = k2
        else: k += 1
    r['air_intervals'] = [(a_ * dt, b_ * dt) for a_, b_ in runs_]
    fm0 = 0.5 * (A['footl'][i, 0] + A['footr'][i, 0])
    lo = None
    for k in range(int(0.45 / dt), kend - 4):
        if cont[k - 1] and not cont[k:k + 4].any() and v[k, 2] > 0.1: lo = k; break
    if lo is None: res.append(r); continue
    td = next((k for k in range(lo, kend) if cont[k]), None)
    if td is None: res.append(r); continue
    c0, v0 = com[lo], v[lo]; n_ = np.arange(0, td - lo + 80)
    arc = c0[None] + v0[None] * (n_ * dt)[:, None]; arc[:, 2] -= G * dt * dt * n_ * (n_ + 1) / 2
    def cross(h):
        # downward crossing of height h (after the apex).  Needed for jump-up, where
        # takeoff CoM can already be below the landing-surface CoM height.
        z = arc[:, 2]
        for j in range(1, len(z)):
            if z[j] <= h and z[j] <= z[j - 1]:
                f_ = (z[j - 1] - h) / (z[j - 1] - z[j] + 1e-12)
                return (j - 1 + f_) * dt, arc[j - 1] + f_ * (arc[j] - arc[j - 1])
        return np.nan, arc[-1]
    tA, pA = cross(com[td, 2]); tB, pB = cross(h_pred)
    fl, fr = A['footl'][i], A['footr'][i]
    rear = min(fl[td, 0] - fl[0, 0], fr[td, 0] - fr[0, 0])
    fm_td = 0.5 * (fl[td] + fr[td]); fm_end = 0.5 * (fl[min(kend - 1, K - 1)] + fr[min(kend - 1, K - 1)])
    def offs(k0, k1):
        kk = np.arange(max(k0, 0), min(k1, kend)); kk = kk[F[kk, 2] > 0.3 * mg]
        if not len(kk): return dict(sag_signed_med_mm=np.nan, sag_abs_med_mm=np.nan, d3_med_mm=np.nan)
        Fx, Fz, My = F[kk, 0], F[kk, 2], Mo[kk, 1]; sag = -My / np.hypot(Fx, Fz)
        Fn = np.linalg.norm(F[kk], axis=1); Mp = Mo[kk] - (np.sum(Mo[kk] * F[kk], 1) / np.maximum(Fn, 1e-6) ** 2)[:, None] * F[kk]
        d3 = np.linalg.norm(Mp, axis=1) / np.maximum(Fn, 1e-6)
        return dict(sag_signed_med_mm=float(np.median(sag) * 1e3), sag_abs_med_mm=float(np.median(np.abs(sag)) * 1e3), d3_med_mm=float(np.median(d3) * 1e3))
    # landing foot error vs commanded target (start + D) and on-surface check
    tgt_x = fl[0, 0] * 0 + fr[0, 0] * 0 + (0.5 * (fl[0, 0] + fr[0, 0]) + a.D)
    # actually rear-foot target is each foot start + D; use mean foot start + D
    f0x = 0.5 * (fl[0, 0] + fr[0, 0])
    r.update(t_liftoff=lo * dt, t_touchdown=td * dt, flight_ms=(td - lo) * dt * 1e3,
             dist_td=float(rear), dist_final=float(min(fl[kend - 1, 0] - fl[0, 0], fr[kend - 1, 0] - fr[0, 0])) if success[i] else np.nan,
             land_x_err_mm=float((0.5 * (fl[td, 0] + fr[td, 0]) - (f0x + a.D)) * 1e3),
             rear_err_mm=float((rear - a.D) * 1e3),
             v_to=v0.tolist(), v_plan=[P0['vx'], 0, P0['vz']],
             to_angle=float(np.degrees(np.arctan2(v0[2], max(v0[0], 1e-6)))),
             L_to_norm=float(np.linalg.norm(L[lo])),
             predA_t_err_ms=float((tA - (td - lo) * dt) * 1e3) if tA == tA else np.nan,
             predA_xy_err_mm=float(np.linalg.norm((pA - com[td])[:2]) * 1e3) if pA is not None else np.nan,
             predB_t_err_ms=float((tB - (td - lo) * dt) * 1e3) if tB == tB else np.nan,
             predB_xy_err_mm=float(np.linalg.norm((pB - com[td])[:2]) * 1e3) if pB is not None else np.nan,
             Fz_peak_land_bw=float(F[td:min(td + 100, kend), 2].max() / mg),
             FzL_peak_land_bw=float(A['Fl'][i, td:min(td + 100, kend), 2].max() / mg),
             FzR_peak_land_bw=float(A['Fr'][i, td:min(td + 100, kend), 2].max() / mg),
             Fz_peak_push_bw=float(F[int(0.3 / dt):lo, 2].max() / mg) if lo > int(0.3 / dt) else np.nan,
             off_push=offs(lo - 30, lo), off_land=offs(td, td + 60),
             hops_before=int(sum(1 for a_, b_ in runs_ if b_ <= lo)), hops_after=int(sum(1 for a_, b_ in runs_ if a_ >= td)))
    win = F[td:min(td + 200, kend), 2] / mg
    if len(win) >= 4:
        kpk = int(np.argmax(win)); peak = float(win.max()); half = peak / 2
        hi = np.where(win >= half)[0]
        o5 = np.where(win >= 5.0)[0]; o3 = np.where(win >= 3.0)[0]
        r['land_t_peak_ms'] = kpk * dt * 1e3
        r['land_fwhm_ms'] = float((hi[-1] - hi[0] + 1) * dt * 1e3) if len(hi) else 0
        r['land_over5_ms'] = float((o5[-1] - o5[0] + 1) * dt * 1e3) if len(o5) else 0
        r['land_over3_ms'] = float((o3[-1] - o3[0] + 1) * dt * 1e3) if len(o3) else 0
        r['land_time_over5_ms'] = float((win >= 5).sum() * dt * 1e3)
        n10 = max(1, int(0.010 / dt)); n90 = int(0.090 / dt)
        r['land_mean_10ms_bw'] = float(win[:n10].mean())
        r['land_mean_10_90ms_bw'] = float(win[n10:n90].mean()) if n90 > n10 else np.nan
    # motor peaks: whole episode, push window, landing window
    def mot(k0, k1):
        kk = np.arange(max(k0, 0), min(k1, kend))
        if not len(kk): return {}
        tau, qd, lim = A['tau'][i, kk], A['qd'][i, kk], A['tlim'][i, kk]
        out = {}
        for j, nm_ in enumerate(JNAMES):
            jtau = np.abs(tau[:, j]); jqd = np.abs(qd[:, j])
            pwr = np.abs(tau[:, j] * qd[:, j])
            out[nm_] = dict(tau_peak=float(jtau.max()), tlim_sim=float(TLIM[j]), tlim_maker=float(MAKER_TLIM[j]),
                            tlim_cont=float(CONT_TLIM[j]),
                            tau_frac_sim=float(jtau.max() / TLIM[j]),
                            tau_frac_maker=float(jtau.max() / MAKER_TLIM[j]),
                            tau_frac_cont=float(jtau.max() / CONT_TLIM[j]),
                            qd_peak=float(jqd.max()), qdlim=float(QD_LIM[j]),
                            qd_frac=float(jqd.max() / QD_LIM[j]) if QD_LIM[j] < 1e5 else 0.0,
                            sat_sim_ms=float(A['sat'][i, kk, j].sum() * dt * 1e3),
                            over_maker_ms=float((jtau > MAKER_TLIM[j]).sum() * dt * 1e3),
                            over_cont_ms=float((jtau > CONT_TLIM[j]).sum() * dt * 1e3),
                            power_peak=float(pwr.max()))
        # shoulders
        for j, nm_ in enumerate(('left_shoulder_pitch_joint', 'right_shoulder_pitch_joint')):
            jtau = np.abs(A['tau_arm'][i, kk, j]); jqd = np.abs(A['qd_arm'][i, kk, j])
            pwr = np.abs(A['tau_arm'][i, kk, j] * A['qd_arm'][i, kk, j]) if len(jtau) else np.array([0.0])
            out[nm_] = dict(tau_peak=float(jtau.max()) if len(jtau) else 0,
                            tlim_sim=SIM_SHOULDER, tlim_maker=MAKER_SHOULDER, tlim_cont=CONT_SHOULDER,
                            tau_frac_sim=float(jtau.max() / SIM_SHOULDER) if len(jtau) else 0,
                            tau_frac_maker=float(jtau.max() / MAKER_SHOULDER) if len(jtau) else 0,
                            tau_frac_cont=float(jtau.max() / CONT_SHOULDER) if len(jtau) else 0,
                            qd_peak=float(jqd.max()) if len(jqd) else 0, qdlim=QD_SHOULDER,
                            qd_frac=float(jqd.max() / QD_SHOULDER) if len(jqd) else 0,
                            sat_sim_ms=float((jtau > SIM_SHOULDER + 0.5).sum() * dt * 1e3) if len(jtau) else 0,
                            over_maker_ms=float((jtau > MAKER_SHOULDER).sum() * dt * 1e3) if len(jtau) else 0,
                            over_cont_ms=float((jtau > CONT_SHOULDER).sum() * dt * 1e3) if len(jtau) else 0,
                            power_peak=float(pwr.max()) if len(pwr) else 0)
        ALLJ = JNAMES + ['left_shoulder_pitch_joint', 'right_shoulder_pitch_joint']
        # ignore passive ankle-roll spring for "over torque" (no motor)
        active = [nm_ for nm_ in ALLJ if not nm_.endswith('ankle_roll_joint')]
        fracs = [out[nm_]['tau_frac_sim'] for nm_ in active]
        fracs_m = [out[nm_]['tau_frac_maker'] for nm_ in active]
        qf = [out[nm_]['qd_frac'] for nm_ in active]
        out['worst_tau_frac'] = float(max(fracs)); out['worst_tau_frac_maker'] = float(max(fracs_m))
        out['worst_qd_frac'] = float(max(qf))
        out['any_over_torque'] = bool(max(fracs) > 1.01); out['any_over_maker'] = bool(max(fracs_m) > 1.01)
        out['any_over_cont'] = bool(max(out[nm_]['tau_frac_cont'] for nm_ in active) > 1.01)
        out['any_over_speed'] = bool(max(qf) > 1.01)
        out['worst_power_peak'] = float(max(out[nm_]['power_peak'] for nm_ in active))
        out['knee_power_peak'] = float(max(out[nm_]['power_peak'] for nm_ in active if 'knee' in nm_))
        out['hip_pitch_power_peak'] = float(max(out[nm_]['power_peak'] for nm_ in active if 'hip_pitch' in nm_))
        return out
    r['motor_all'] = mot(0, kend); r['motor_push'] = mot(int(0.3 / dt), lo); r['motor_land'] = mot(td, min(td + 150, kend))
    res.append(r)

def agg(key, sub=None, only_success=False):
    xs = []
    for x in res:
        if only_success and not x['success']: continue
        if key not in x: continue
        v = x[key][sub] if sub else x[key]
        if v is None or (isinstance(v, float) and np.isnan(v)): continue
        xs.append(v)
    xs = np.array(xs, float)
    return dict(mean=float(xs.mean()), std=float(xs.std()), min=float(xs.min()), max=float(xs.max()), n=len(xs)) if len(xs) else None

S = dict(model=a.model, mode=a.mode, H=a.H, D=a.D, n=a.n, plan=P0,
         success_rate=float(success.mean()), fell_rate=float(fell.mean()), foul_rate=float(foul.mean()),
         n_success=int(success.sum()), n_foul=int(foul.sum()), n_fell=int(fell.sum()),
         foul_kinds={str(k): int((fk == k).sum()) for k in range(1, 7)},
         jumped=int(sum('t_liftoff' in x for x in res)))
for kk in ('dist_td', 'dist_final', 'flight_ms', 'to_angle', 'L_to_norm', 'predA_t_err_ms', 'predA_xy_err_mm',
           'predB_t_err_ms', 'predB_xy_err_mm', 'land_x_err_mm', 'rear_err_mm',
           'Fz_peak_land_bw', 'FzL_peak_land_bw', 'FzR_peak_land_bw', 'Fz_peak_push_bw',
           'land_t_peak_ms', 'land_fwhm_ms', 'land_over5_ms', 'land_over3_ms', 'land_time_over5_ms',
           'land_mean_10ms_bw', 'land_mean_10_90ms_bw',
           'kv_push_max_mm', 'hops_before', 'hops_after'):
    S[kk] = agg(kk)
for kk in ('off_push', 'off_land'):
    S[kk] = {s: agg(kk, s) for s in ('sag_signed_med_mm', 'sag_abs_med_mm', 'd3_med_mm')}
# motor summary (landing window, all robots that jumped)
def magg(window, field):
    xs = [x[window][field] for x in res if window in x and field in x[window]]
    return dict(mean=float(np.mean(xs)), max=float(np.max(xs)), n=len(xs)) if xs else None
S['motor_land'] = dict(worst_tau_frac_sim=magg('motor_land', 'worst_tau_frac'),
                       worst_tau_frac_maker=magg('motor_land', 'worst_tau_frac_maker'),
                       worst_qd_frac=magg('motor_land', 'worst_qd_frac'),
                       worst_power_peak=magg('motor_land', 'worst_power_peak'),
                       knee_power_peak=magg('motor_land', 'knee_power_peak'),
                       hip_pitch_power_peak=magg('motor_land', 'hip_pitch_power_peak'),
                       n_over_sim=int(sum(x.get('motor_land', {}).get('any_over_torque', False) for x in res)),
                       n_over_maker=int(sum(x.get('motor_land', {}).get('any_over_maker', False) for x in res)),
                       n_over_cont=int(sum(x.get('motor_land', {}).get('any_over_cont', False) for x in res)),
                       n_over_speed=int(sum(x.get('motor_land', {}).get('any_over_speed', False) for x in res)))
S['motor_push'] = dict(worst_tau_frac_sim=magg('motor_push', 'worst_tau_frac'),
                       worst_tau_frac_maker=magg('motor_push', 'worst_tau_frac_maker'),
                       worst_qd_frac=magg('motor_push', 'worst_qd_frac'),
                       worst_power_peak=magg('motor_push', 'worst_power_peak'),
                       knee_power_peak=magg('motor_push', 'knee_power_peak'),
                       hip_pitch_power_peak=magg('motor_push', 'hip_pitch_power_peak'),
                       n_over_sim=int(sum(x.get('motor_push', {}).get('any_over_torque', False) for x in res)),
                       n_over_maker=int(sum(x.get('motor_push', {}).get('any_over_maker', False) for x in res)),
                       n_over_cont=int(sum(x.get('motor_push', {}).get('any_over_cont', False) for x in res)))
S['limits'] = dict(sim_QC080=96.864, sim_QC060=47.277, maker_QC080=72.6, maker_QC060=30.0,
                   cont_QC080=24.2, cont_QC060=10.6,
                   maker_lim_env=os.environ.get('MAKER_LIM', '0'),
                   note='MAKER_LIM=1: physics capped at maker max; continuous ratings are reporting only')
# per-joint landing peaks vs both limits
ALLJ = JNAMES + ['left_shoulder_pitch_joint', 'right_shoulder_pitch_joint']
perj = {}
for nm_ in ALLJ:
    xs = [x['motor_land'][nm_] for x in res if 'motor_land' in x and nm_ in x['motor_land']]
    if not xs: continue
    perj[nm_] = dict(tau_peak_mean=float(np.mean([z['tau_peak'] for z in xs])),
                     tau_peak_max=float(np.max([z['tau_peak'] for z in xs])),
                     tlim_sim=xs[0]['tlim_sim'], tlim_maker=xs[0]['tlim_maker'],
                     tau_frac_sim_mean=float(np.mean([z['tau_frac_sim'] for z in xs])),
                     tau_frac_sim_max=float(np.max([z['tau_frac_sim'] for z in xs])),
                     tau_frac_maker_mean=float(np.mean([z['tau_frac_maker'] for z in xs])),
                     tau_frac_maker_max=float(np.max([z['tau_frac_maker'] for z in xs])),
                     over_maker_ms_mean=float(np.mean([z['over_maker_ms'] for z in xs])),
                     over_maker_ms_max=float(np.max([z['over_maker_ms'] for z in xs])),
                     over_cont_ms_mean=float(np.mean([z.get('over_cont_ms', 0) for z in xs])),
                     over_cont_ms_max=float(np.max([z.get('over_cont_ms', 0) for z in xs])),
                     power_peak_mean=float(np.mean([z.get('power_peak', 0) for z in xs])),
                     power_peak_max=float(np.max([z.get('power_peak', 0) for z in xs])),
                     qd_frac_mean=float(np.mean([z['qd_frac'] for z in xs])),
                     qd_frac_max=float(np.max([z['qd_frac'] for z in xs])))
S['motor_land_joints'] = perj
# also push-window joints (often the worst for a jump-up)
perp = {}
for nm_ in ALLJ:
    xs = [x['motor_push'][nm_] for x in res if 'motor_push' in x and nm_ in x['motor_push']]
    if not xs: continue
    perp[nm_] = dict(tau_peak_max=float(np.max([z['tau_peak'] for z in xs])),
                     tau_frac_sim_max=float(np.max([z['tau_frac_sim'] for z in xs])),
                     tau_frac_maker_max=float(np.max([z['tau_frac_maker'] for z in xs])),
                     over_maker_ms_max=float(np.max([z['over_maker_ms'] for z in xs])),
                     over_cont_ms_max=float(np.max([z.get('over_cont_ms', 0) for z in xs])),
                     power_peak_max=float(np.max([z.get('power_peak', 0) for z in xs])))
S['motor_push_joints'] = perp
json.dump(dict(summary=S, robots=res), open(os.path.join(a.out, 'eval.json'), 'w'), indent=1, default=float)
# extra env placement for the video (constant per eval)
np.savez(os.path.join(a.out, 'eval_data.npz'), t=t, PRE=PRE.astype(np.float32),
         CT=(CT if os.environ.get('CT_ALL') else CT[:, :4]).astype(np.float32),
         foul=foul, done_t=done_t, success=success, H=a.H, D=a.D, mode=np.array(a.mode),
         box_x=env.box_x[:4], box_z=env.box_z[:4], x_near=env.x_near[:4], x_far=env.x_far[:4],
         z_land=env.z_land[:4], **{k_: A[k_] for k_ in A})
print(json.dumps(S, indent=1, default=float))
