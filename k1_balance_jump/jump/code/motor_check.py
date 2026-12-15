"""Per-joint motor load check from eval_data.npz recorded with CT_ALL=1 (full state + ctrl every 5 ms for all robots).
python motor_check.py DIR [DIR...] -> DIR/motor.json"""
import sys, os, json, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jump_env import build_model
m = build_model(); d = mujoco.MjData(m); mg = m.body_subtreemass[1] * 9.81
LEG = ['hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll']
J = LEG + ['mp', 'shoulder_pitch']
# limits: sim (URDF effort / MJCF actuatorfrcrange), vendor ROBOTIS DYNAMIXEL-Q preliminary sheet (max, continuous, no-load, cont. speed, power)
QC080 = dict(motor='QC080-240-R020-RE', sim=96.864, vmax=72.6, vcont=24.2, w0=110 * 2 * np.pi / 60, wc=95 * 2 * np.pi / 60, P=240)
QC060 = dict(motor='QC060-200-R020-RE', sim=47.277, vmax=30.0, vcont=10.6, w0=200 * 2 * np.pi / 60, wc=150 * 2 * np.pi / 60, P=200)
SPEC = {j: QC080 for j in LEG[:5]}; SPEC['ankle_roll'] = QC060; SPEC['shoulder_pitch'] = QC060; SPEC['mp'] = dict(motor='passive (K 2.63, range -1.0..0.05)', sim=0, vmax=np.nan, vcont=np.nan, w0=np.nan, wc=np.nan, P=np.nan)
dof = {(j, s): m.jnt_dofadr[m.joint(f'{s}_{j}_joint').id] for j in J for s in ('left', 'right')}
AM = np.zeros((len(J) * 2, m.nu))   # actuator -> joint map (requested torque before the joint-level actuatorfrcrange clip)
for c, (j, s_) in enumerate([(j, s) for j in J for s in ('left', 'right')]):
    jid = m.joint(f'{s_}_{j}_joint').id
    for a_ in range(m.nu):
        if m.actuator_trntype[a_] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a_, 0] == jid: AM[c, a_] = m.actuator_gear[a_, 0]
lim_rows_type = mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
def run(D):
    E = np.load(D + '/eval_data.npz'); PRE, CT, t = E['PRE'], E['CT'], E['t']; K, N = PRE.shape[:2]
    assert CT.shape[1] == N, 'need CT_ALL=1'
    Fz = E['Fl'][..., 2] + E['Fr'][..., 2]
    out = {}; nd = len(J) * 2
    TA = np.zeros((N, K, nd)); TR = np.zeros((N, K, nd)); TP = np.zeros_like(TA); TL = np.zeros_like(TA); QD = np.zeros_like(TA)
    keys = [(j, s) for j in J for s in ('left', 'right')]; idx = [dof[k] for k in keys]
    for k in range(K):
        for i in range(N):
            mujoco.mj_setState(m, d, PRE[k, i].astype(float), mujoco.mjtState.mjSTATE_FULLPHYSICS); d.ctrl[:] = CT[k, i]; mujoco.mj_forward(m, d)
            TA[i, k] = d.qfrc_actuator[idx]; TR[i, k] = (d.actuator_force[None, :] * AM).sum(1); TP[i, k] = d.qfrc_passive[idx]; QD[i, k] = d.qvel[idx]
            if d.nefc:
                f = np.where(d.efc_type == lim_rows_type, d.efc_force, 0.0)
                if f.any():
                    r = np.zeros(m.nv); mujoco.mj_mulJacTVec(m, d, r, f); TL[i, k] = r[idx]
    # phase windows per robot
    W = {'push': np.zeros((N, K), bool), 'land': np.zeros((N, K), bool), 'jump': np.zeros((N, K), bool)}
    to_, td_ = [], []
    for i in range(N):
        low = Fz[i] < 5.0; sus = np.array([low[k:k + 4].all() for k in range(K)])
        air = np.where((t > 0.45) & sus)[0]
        if not len(air): continue
        kto = air[0]; kg = np.where((np.arange(K) > kto + 20) & (Fz[i] > 0.3 * mg))[0]; ktd = kg[0] if len(kg) else K - 1
        to_.append(kto); td_.append(ktd)
        W['push'][i] = (t >= 0.5) & (np.arange(K) < kto); W['land'][i] = (np.arange(K) >= ktd) & (t < t[ktd] + 0.3); W['jump'][i] = t < t[ktd] + 1.0
    dt = t[1] - t[0]
    for jj, j in enumerate(J):
        S = SPEC[j]; cols = [2 * jj, 2 * jj + 1]
        ta = TA[:, :, cols]; tr = TR[:, :, cols]; tp = TP[:, :, cols]; tl = TL[:, :, cols]; qd = QD[:, :, cols]; P = ta * qd
        R = dict(motor=S['motor'])
        for w in ('push', 'land'):
            mk = W[w][:, :, None].repeat(2, 2)
            pk = np.array([np.abs(ta[i][mk[i]]).max() if mk[i].any() else 0 for i in range(N)])
            rq = np.array([np.abs(tr[i][mk[i]]).max() if mk[i].any() else 0 for i in range(N)])
            R[w] = dict(tau_peak_mean=float(pk.mean()), tau_peak_max=float(pk.max()), req_peak_mean=float(rq.mean()), req_peak_max=float(rq.max()),
                        stop_peak=float(np.abs(tl[mk]).max()) if mk.any() else 0, passive_peak=float(np.abs(tp[mk]).max()) if mk.any() else 0,
                        qd_peak=float(np.abs(qd[mk]).max()), power_peak=float(P[mk].max()),
                        ms_over_vendor_max=float(((np.abs(ta) > S['vmax']) & mk).sum(1).max(1).mean() * dt * 1e3) if S['vmax'] == S['vmax'] else 0.0,
                        ms_at_sim_limit=float(((np.abs(ta) > 0.99 * S['sim']) & mk).sum(1).max(1).mean() * dt * 1e3) if S['sim'] else 0.0)
        mj = W['jump'][:, :, None].repeat(2, 2)
        R['rms_jump'] = float(np.sqrt(np.mean([np.mean(ta[i][mj[i]] ** 2) for i in range(N)])))   # over 0 .. touchdown+1 s
        # torque-speed curve saturation (motor.py: full torque to 60% of w0, linear to 0 at w0)
        if S['sim']:
            lim = S['sim'] * np.clip((S['w0'] - np.abs(qd)) / (0.4 * S['w0']), -1, 1)
            R['ms_on_speed_curve_push'] = float((((ta * np.sign(qd)) > 0.97 * lim) & (lim < 0.97 * S['sim']) & W['push'][:, :, None]).sum(1).max(1).mean() * dt * 1e3)
        out[j] = R
    # GRF per leg
    fl, fr = E['Fl'][..., 2] / mg, E['Fr'][..., 2] / mg
    land_pk = []; push_pk = []; dur2 = []; land_imp_ms = []
    for i in range(N):
        if i >= len(td_): break
        a, b = td_[i], min(td_[i] + int(0.3 / dt), K)
        land_pk.append([fl[i, a:b].max(), fr[i, a:b].max()]); push_pk.append([fl[i, 100:to_[i]].max(), fr[i, 100:to_[i]].max()]); push_tot = None
        dur2.append(((fl[i, a:b] > 2) | (fr[i, a:b] > 2)).sum() * dt * 1e3)
        tot = fl[i, a:b] + fr[i, a:b]; land_imp_ms.append((tot > 0.5 * tot.max()).sum() * dt * 1e3)
    out['grf'] = dict(land_per_leg_peak_bw=float(np.mean(land_pk)), land_per_leg_peak_bw_max=float(np.max(land_pk)), land_total_peak_bw=float(np.mean([(fl[i, td_[i]:td_[i] + 60] + fr[i, td_[i]:td_[i] + 60]).max() for i in range(len(td_))])), land_total_peak_bw_max=float(np.max([(fl[i, td_[i]:td_[i] + 60] + fr[i, td_[i]:td_[i] + 60]).max() for i in range(len(td_))])),
                      push_per_leg_peak_bw=float(np.mean(push_pk)), land_ms_any_leg_over_2bw=float(np.mean(dur2)), land_fwhm_ms=float(np.mean(land_imp_ms)), sample_ms=float(dt * 1e3))
    json.dump(out, open(D + '/motor.json', 'w'), indent=1)
    np.savez(D + '/motor_ts.npz', t=t, TA=TA.astype(np.float32), TR=TR.astype(np.float32), TL=TL.astype(np.float32), TP=TP.astype(np.float32), QD=QD.astype(np.float32), to=np.array(to_), td=np.array(td_))
    return out
if __name__ == '__main__':
    for D in sys.argv[1:]:
        o = run(D); print('==', D)
        for j in J:
            r = o[j]; print(f"{j:15s} push tau {r['push']['tau_peak_mean']:6.1f}/{r['push']['tau_peak_max']:6.1f} qd {r['push']['qd_peak']:5.1f} P {r['push']['power_peak']:5.0f} >vmax {r['push']['ms_over_vendor_max']:5.1f}ms simlim {r['push']['ms_at_sim_limit']:5.1f}ms stop {r['push']['stop_peak']:6.1f} pas {r['push']['passive_peak']:5.1f} req {r['push']['req_peak_max']:6.1f} | land tau {r['land']['tau_peak_mean']:6.1f}/{r['land']['tau_peak_max']:6.1f} qd {r['land']['qd_peak']:5.1f} >vmax {r['land']['ms_over_vendor_max']:5.1f}ms simlim {r['land']['ms_at_sim_limit']:5.1f} req {r['land']['req_peak_max']:6.1f} stop {r['land']['stop_peak']:6.1f} pas {r['land']['passive_peak']:5.1f} | rms {r['rms_jump']:5.1f} curve {r.get('ms_on_speed_curve_push', 0):4.1f}ms")
        print(o['grf'])
