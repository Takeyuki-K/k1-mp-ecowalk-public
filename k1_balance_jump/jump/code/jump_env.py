"""K1 standing broad-jump environment (local experiment; walk/run code untouched).

Model     : the repo's eco actuation (per leg joint: tau = Kp(q_t - q) - Kd qd, motor torque-speed limit applied at every
            5 ms physics substep exactly like the running env), passive ankle-roll spring (ANKLE_SPRING=1 ANK_K ANK_D env).
Control   : 50 Hz, action 36 = [12 leg position residuals | 12 Kp scales | 12 Kd scales]; arms/waist hold the default pose.
Phases    : 0 ground (stand -> crouch -> push), 1 flight (no foot contact), 2 landed.
Theory    : - ballistic plan (plan.py): takeoff velocity vector for the target distance D.
            - takeoff: GRF line of action through the CoM  (moment arm |dL/dt| / |F| penalised, |L| at liftoff penalised,
              takeoff velocity vector rewarded).
            - flight: landing time / CoM landing point predicted from the current CoM state (parabola); feet rewarded for
              arriving at  CoM_land + off,  off = vx * T_ABS / 2 (stop the CoM above the feet in T_ABS).
            - landing: moment arm penalised, impact peak (BW) penalised, horizontal momentum absorbed, stand upright.
Net GRF and its moment about the CoM come from the whole-body momenta (subtree sensors): F = dP/dt + m g, M = dL/dt
(verified against the contact forces in grf_proof/: R^2 > 0.998).
"""
import os, sys
import numpy as np, mujoco
from mujoco import rollout
SRC = '/workspace/k1-mp-ecowalk-public/k1_mp_gait56_ankle_spring'
sys.path.insert(0, SRC)
from k1env_eco import build_eco_spec, KP_RANGE, KD_RANGE, TLIM
from k1env import ACT_JOINTS, KP, KD, DEFAULT_POSE, quat_rot_inv
from motor import motor_limit as motor_limit_sim
from plan import plan, T_ABS, H1
from maker_lim import motor_limit_maker, arm_limit, impact_rewards, MAKER_TLIM, MAKER_QC060, ROLL_MASK, KNEE_I

G = 9.81
V6 = os.environ.get('JUMP_V6', '0') == '1'   # round 2: symmetric jump (rear-foot distance, stagger foul, target-foot obs)
RULES = int(os.environ.get('JUMP_RULES', '3' if V6 else '1'))   # v4: standing-jump rules (no pre-hops / foot shuffling before takeoff)
W_TW = float(os.environ.get('JW_TW', '0'))   # round 3: anti-twist / anti-lateral-swing penalties (0 = off)
W_KV = float(os.environ.get('JW_KV', '0'))   # round 4: anti knee-valgus (knee inside the hip-ankle line) at crouch / push-off (0 = off)
ARM = os.environ.get('JUMP_ARM', '0') == '1'; ARM_LIM = os.environ.get('JARM_LIM', '1') == '1'   # round 4c: shoulder-pitch arm swing as 2 extra actions (+6 obs)
MAKER = os.environ.get('MAKER_LIM', '0') == '1'   # cap peak torque at ROBOTIS maker max (72.6 / 30 Nm)
W_IMP = float(os.environ.get('JW_IMP', '0'))      # extra landing-impact terms (0 = off; old 'impact' remains)
def motor_limit(tau, qd):
    return motor_limit_maker(tau, qd) if MAKER else motor_limit_sim(tau, qd)
LEG_TLIM = MAKER_TLIM if MAKER else TLIM
ARM_PEAK = MAKER_QC060 if MAKER else 47.277
KV_YAW = float(os.environ.get('JKV_YAW', '1.0')); KV_POS = float(os.environ.get('JKV_POS', '1.0'))
W_ARM = float(os.environ.get('JW_ARM', '0.3')); W_L = float(os.environ.get('JW_L', '1.0')); W_FEET = float(os.environ.get('JW_FEET', '1.0'))
LEGD = DEFAULT_POSE[:12].copy()
def leg(hp, kn, ap):
    v = LEGD.copy()
    for o in (0, 6):
        v[o + 0] = hp; v[o + 3] = kn; v[o + 4] = ap; v[o + 1] = 0; v[o + 2] = 0; v[o + 5] = 0
    return v
STAND = LEGD.copy()
CROUCH = leg(-1.10, 1.70, -0.70)
EXT = leg(-0.35, 0.05, 0.45)
FLY = leg(-1.25, 1.20, -0.20)
LAND = leg(-0.90, 1.40, -0.55)
MSIGN6 = np.array([1, -1, -1, 1, 1, -1.0])   # mirror sign per leg joint: pitch +, roll -, yaw -, knee +, ankle pitch +, ankle roll -
def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def build_model(dt=0.005):
    spec = build_eco_spec(dt)
    S = mujoco.mjtSensor
    for nm, ty in (('com', S.mjSENS_SUBTREECOM), ('comvel', S.mjSENS_SUBTREELINVEL), ('angmom', S.mjSENS_SUBTREEANGMOM)):
        spec.add_sensor(name=nm, type=ty, objtype=mujoco.mjtObj.mjOBJ_BODY, objname='pelvis')
    for s_ in ('left', 'right'):   # round 4: hip / knee / ankle positions for the knee-valgus measure
        for b in ('hip_roll_link', 'knee_link', 'ankle_roll_link'):
            spec.add_sensor(name=f'{s_}_{b}_p', type=S.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_XBODY, objname=f'{s_}_{b}')
    m = spec.compile()
    # optional MP (toe) joint spring / range overrides for eval-only sensitivity tests
    for s_ in ('left', 'right'):
        j = m.joint(f'{s_}_mp_joint').id
        if 'MP_K' in os.environ: m.jnt_stiffness[j] = float(os.environ['MP_K'])
        if 'MP_D' in os.environ: m.dof_damping[m.jnt_dofadr[j]] = float(os.environ['MP_D'])
        if 'MP_LO' in os.environ: m.jnt_range[j, 0] = float(os.environ['MP_LO'])
    return m


ARM_DEF = 0.218
def arm_ref(t, ph, tp):
    # standing-broad-jump arm swing (shoulder pitch, + = backward, - = forward/up): back in the crouch, forward-up in the push
    a = smooth((t - 0.3) / 0.4); b = smooth((t - 0.7) / 0.2)
    r0 = ARM_DEF + a * (0.9 - ARM_DEF); r0 = (1 - b) * r0 + b * (-1.8)
    r1 = -1.8 + smooth(tp / 0.3) * 0.3
    r2 = -1.5 + smooth(tp / 0.6) * (ARM_DEF + 1.5)
    return np.where(ph == 0, r0, np.where(ph == 1, r1, r2))


class JumpBatch:
    CTRL_HZ = 50
    nact = 38 if ARM else 36

    def __init__(self, n, nthread=2, seed=0, dt=0.005, d_range=(0.3, 0.4), ep_max=4.5):
        self.n, self.dt = n, dt
        self.rng = np.random.default_rng(seed)
        self.m = m = build_model(dt); self.models = [m] * n
        self.datas = [mujoco.MjData(m) for _ in range(nthread)]
        self.nsub = int(round(1.0 / self.CTRL_HZ / dt)); self.dtc = 1.0 / self.CTRL_HZ
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ACT_JOINTS])
        self.arm_q = np.array([m.jnt_qposadr[m.joint(f'{s_}_shoulder_pitch_joint').id] for s_ in ('left', 'right')])
        self.arm_d = np.array([m.jnt_dofadr[m.joint(f'{s_}_shoulder_pitch_joint').id] for s_ in ('left', 'right')])
        self.arm_i = np.array([list(ACT_JOINTS).index(f'{s_}_shoulder_pitch_joint') for s_ in ('left', 'right')])
        self.dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ACT_JOINTS])
        self.spec_state = mujoco.mjtState.mjSTATE_FULLPHYSICS; self.nstate = mujoco.mj_stateSize(m, self.spec_state)
        self.sens = {m.sensor(i).name: (m.sensor_adr[i], m.sensor_dim[i]) for i in range(m.nsensor)}
        self.M = m.body_subtreemass[1]; self.mg = self.M * G
        self.roll = rollout.Rollout(nthread=nthread)
        self.st1 = np.zeros((n, 1, self.nstate)); self.sd1 = np.zeros((n, 1, m.nsensordata))
        self.d_range = list(d_range); self.ep_max = ep_max
        self._settle()
        self.state = np.repeat(self.st0[None], n, 0); self.sdata = np.repeat(self.sd0[None], n, 0)
        z = np.zeros(n)
        self.t, self.tph, self.phase = z.copy(), z.copy(), np.zeros(n, int)
        self.last_a = np.zeros((n, self.nact)); self.D = z.copy(); self.vt = np.zeros((n, 3)); self.off_t = z.copy()
        self.feet0 = np.zeros((n, 2)); self.feet0_lr = np.zeros((n, 2, 2)); self.air_run = np.zeros(n, int); self.air2 = np.zeros(n, int); self.prev_v = np.zeros((n, 3)); self.prev_L = np.zeros((n, 3))
        self.q_td = np.zeros((n, 12)); self.q_to = np.zeros((n, 12)); self.qland = np.zeros(n)
        self.pred_land = np.zeros((n, 3)); self.pred_t = z.copy()
        self.log = {}
        self.stag_lim = float(os.environ.get('STAG_LIM', '0.10')); self.land_lr = np.zeros((n, 2, 2))
        self.imp_scale = 1.0; self.last_tau_frac = np.zeros(n); self.last_tau = np.zeros((n, 12))
        self.reset(np.arange(n))

    # -------------------------------------------------------------- helpers
    def s(self, name, sd=None):
        a, k = self.sens[name]; sd = self.sdata if sd is None else sd
        return sd[..., a:a + k]
    def qpos(self): return self.state[:, 1:1 + self.m.nq]
    def qvel(self): return self.state[:, 1 + self.m.nq:1 + self.m.nq + self.m.nv]
    def touch(self, sd):
        return np.stack([self.s(f'{s}_{p}_touch', sd)[..., 0] for s in ('left', 'right') for p in ('heel', 'meta', 'toe')], -1)

    def _settle(self):
        m = self.m; d = mujoco.MjData(m)
        d.qpos[:] = m.key_qpos[0]; d.qpos[self.qadr] = DEFAULT_POSE
        mujoco.mj_forward(m, d)
        low = min(d.geom_xpos[m.geom(f'{s}_{p}').id][2] - (m.geom_size[m.geom(f'{s}_{p}').id][2] if m.geom_type[m.geom(f'{s}_{p}').id] == mujoco.mjtGeom.mjGEOM_BOX else m.geom_size[m.geom(f'{s}_{p}').id][0])
                  for s in ('left', 'right') for p in ('heel', 'meta', 'toe'))
        d.qpos[2] -= low - 0.002
        tgt = DEFAULT_POSE.copy()
        for _ in range(40):            # 0.2 s settle with the nominal PD (open-loop PD alone tips forward slowly)
            q = d.qpos[self.qadr[:12]]; qd = d.qvel[self.dadr[:12]]
            ctrl = np.concatenate([tgt.copy(), KP[:12], KD[:12]]); ctrl[:12] = KP[:12] * tgt[:12]
            d.ctrl[:] = ctrl; mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        self.st0 = np.zeros(self.nstate); mujoco.mj_getState(m, d, self.st0, self.spec_state); self.sd0 = d.sensordata.copy()
        self.com_stand = d.subtree_com[1].copy()
        self.z_com_stand = self.com_stand[2]

    def plan_targets(self, D):
        P = [plan(x) for x in D]
        return np.array([[p['vx'], 0.0, p['vz']] for p in P]), np.array([p['off'] for p in P])

    def reset(self, ids):
        k = len(ids)
        if k == 0: return
        m = self.m; d = self.datas[0]
        for i in ids:
            mujoco.mj_setState(m, d, self.st0, self.spec_state)
            d.qpos[self.qadr[:12]] += self.rng.normal(0, 0.01, 12)
            mujoco.mj_forward(m, d)
            st = np.zeros(self.nstate); mujoco.mj_getState(m, d, st, self.spec_state)
            self.state[i] = st; self.sdata[i] = d.sensordata
        self.t[ids] = 0; self.tph[ids] = 0; self.phase[ids] = 0; self.last_a[ids] = 0
        self.D[ids] = self.rng.uniform(*self.d_range, k)
        vt, off = self.plan_targets(self.D[ids]); self.vt[ids] = vt; self.off_t[ids] = off
        fp = np.stack([self.s('left_foot_pos')[ids, :2], self.s('right_foot_pos')[ids, :2]], 1).mean(1)
        self.feet0[ids] = fp
        self.air_run[ids] = 0; self.air2[ids] = 0
        self.feet0_lr[ids] = np.stack([self.s('left_foot_pos')[ids, :2], self.s('right_foot_pos')[ids, :2]], 1)
        self.prev_v[ids] = self.s('comvel')[ids]; self.prev_L[ids] = self.s('angmom')[ids]
        self.pred_land[ids] = 0; self.pred_t[ids] = 0; self.qland[ids] = 0

    # -------------------------------------------------------------- reference
    def ref(self):
        t, ph, tp = self.t, self.phase, self.tph
        a = smooth((t - 0.3) / 0.4)[:, None]; b = smooth((t - 0.7) / 0.2)[:, None]
        r0 = (1 - a) * STAND + a * CROUCH; r0 = (1 - b) * r0 + b * EXT
        c = smooth(tp / 0.12)[:, None]; r1 = (1 - c) * EXT + c * FLY
        e = smooth(tp / 0.1)[:, None]; f = smooth((tp - 0.3) / 0.7)[:, None]
        r2 = (1 - e) * FLY + e * LAND; r2 = (1 - f) * r2 + f * STAND
        return np.where(ph[:, None] == 0, r0, np.where(ph[:, None] == 1, r1, r2))

    # -------------------------------------------------------------- ballistic prediction
    def predict(self, com, v, h=H1):
        disc = np.maximum(v[:, 2] ** 2 + 2 * G * (com[:, 2] - h), 0)
        tl = (v[:, 2] + np.sqrt(disc)) / G
        return tl, com + v * tl[:, None] + np.stack([0 * tl, 0 * tl, -0.5 * G * tl ** 2], 1)

    # -------------------------------------------------------------- observation
    def obs(self):
        q = self.qpos(); qv = self.qvel()
        g = quat_rot_inv(q[:, 3:7], np.tile([0, 0, -1.0], (self.n, 1)))
        com, v, L = self.s('com'), self.s('comvel'), self.s('angmom')
        feet = np.concatenate([self.s('left_foot_pos') - com, self.s('right_foot_pos') - com], 1)
        tl, pl = self.predict(com, v)
        fl = (self.phase == 1)[:, None]
        tch = np.minimum(self.touch(self.sdata) / 200.0, 2.0)
        oh = np.eye(3)[self.phase]
        o = np.concatenate([qv[:, 3:6] * 0.25, g, q[:, self.qadr[:12]] - self.ref(), qv[:, self.dadr[:12]] * 0.05, self.last_a[:, :36],
                            oh, np.minimum(self.tph, 2)[:, None], (self.t / 2)[:, None], self.D[:, None], self.vt[:, [0, 2]],
                            v * 0.5, (com[:, 2:3] - 0.6) * 5, tch, np.where(fl, tl[:, None], 0), np.where(fl, (pl - com)[:, :2], 0),
                            feet * 2, self.off_t[:, None], L * 0.5, (com[:, :2] - self.feet0)], 1)
        if V6:   # target foot position (ballistic CoM landing + v*T_ABS/2 in flight; planned D before takeoff) relative to each foot
            o = np.concatenate([o, self.foot_target_err(com, v)], 1)
        if ARM:
            ar = arm_ref(self.t, self.phase, self.tph)[:, None]
            o = np.concatenate([o, q[:, self.arm_q] - ar, qv[:, self.arm_d] * 0.05, self.last_a[:, 36:38]], 1)
        return o.astype(np.float32)

    def foot_target_err(self, com, v):
        tl, pl = self.predict(com, v)
        fl = np.stack([self.s('left_foot_pos'), self.s('right_foot_pos')], 1)
        tx = np.where(self.phase == 1, pl[:, 0] + v[:, 0] * T_ABS / 2, np.where(self.phase == 0, self.feet0[:, 0] + self.D, fl[:, :, 0].mean(1)))
        ex = np.clip(tx[:, None] - fl[:, :, 0], -1.5, 1.5)
        ey = np.stack([com[:, 1] + 0.1 - fl[:, 0, 1], com[:, 1] - 0.1 - fl[:, 1, 1]], 1)
        return np.concatenate([ex * 2, ey * 5], 1)

    # -------------------------------------------------------------- step
    def step(self, a):
        n, m = self.n, self.m
        a = np.clip(a, -3, 3)
        base = self.ref()
        tgt = DEFAULT_POSE[None].repeat(n, 0); tgt[:, :12] = base + 0.3 * a[:, :12]
        if ARM:
            tgt[:, self.arm_i] = np.clip(arm_ref(self.t, self.phase, self.tph)[:, None] + 0.5 * a[:, 36:38], -2.8, 1.2)
        kp = KP[:12] * np.clip(1 + 0.5 * a[:, 12:24], *KP_RANGE); kd = KD[:12] * np.clip(1 + 0.5 * a[:, 24:36], *KD_RANGE)
        st = self.state; sd_all, v_all = [], []
        for sub in range(self.nsub):
            q = st[:, 1:1 + m.nq][:, self.qadr[:12]]; qd = st[:, 1 + m.nq:1 + m.nq + m.nv][:, self.dadr[:12]]
            tau = kp * (tgt[:, :12] - q) - kd * qd
            f, tdir, direct = motor_limit(tau, qd)
            tau_del = np.where(direct, tdir, tau * f)
            kpe = np.where(direct, 0.0, kp * f); kde = np.where(direct, 0.0, kd * f)
            ctrl = tgt.copy(); ctrl[:, :12] = np.where(direct, tdir, kpe * tgt[:, :12])
            if ARM and ARM_LIM:   # shoulder pitch = QC060; peak follows MAKER_LIM if set
                qa = st[:, 1:1 + m.nq][:, self.arm_q]; qda = st[:, 1 + m.nq:1 + m.nq + m.nv][:, self.arm_d]
                cmd, taul = arm_limit(tgt[:, self.arm_i], qa, qda, tlim=ARM_PEAK)
                ctrl[:, self.arm_i] = cmd
            ctrl = np.concatenate([ctrl, kpe, kde], 1)
            frac = np.abs(tau_del) / np.maximum(LEG_TLIM, 1e-6); frac[:, ROLL_MASK] = 0
            peak = frac.max(1)
            if sub == 0: self.last_tau = tau_del; self.last_tau_frac = peak
            else:
                self.last_tau = np.where((np.abs(tau_del) > np.abs(self.last_tau)), tau_del, self.last_tau)
                self.last_tau_frac = np.maximum(self.last_tau_frac, peak)
            if getattr(self, 'recording', False): self.rec_pre.append(st.copy()); self.rec_ctrl.append(ctrl.copy())
            self.roll.rollout(self.models, self.datas, np.ascontiguousarray(st), np.ascontiguousarray(ctrl[:, None, :]),
                              nstep=1, skip_checks=True, state=self.st1, sensordata=self.sd1)
            st = self.st1[:, 0].copy(); sd_all.append(self.sd1[:, 0].copy())
        sd = np.stack(sd_all, 1)
        bad = np.isnan(st).any(1); st[bad] = self.st0
        self.state = st; self.sdata = sd[:, -1].copy()
        self.t += self.dtc; self.tph += self.dtc
        return self._reward(a, sd, bad)

    def _reward(self, a, sd, bad):
        n = self.n; M, mg = self.M, self.mg
        com, v, L = self.s('com'), self.s('comvel'), self.s('angmom')
        vs = self.s('comvel', sd)                                      # (n, nsub, 3)
        vprev = np.concatenate([self.prev_v[:, None], vs[:, :-1]], 1)
        Fz_sub = M * (vs[:, :, 2] - vprev[:, :, 2]) / self.dt + mg; Fpk = Fz_sub.max(1) / mg
        F = M * (v - self.prev_v) / self.dtc + np.array([0, 0, mg]); Mo = (L - self.prev_L) / self.dtc
        Fn = np.linalg.norm(F, axis=1); loaded = F[:, 2] > 0.3 * mg
        arm = np.where(loaded, np.linalg.norm(Mo[:, :2], axis=1) / np.maximum(Fn, 1e-6), 0.0)
        tch = self.touch(sd)                                            # (n, nsub, 6)
        contact = tch.max(1).max(1) > 1.0
        q = self.qpos(); qv = self.qvel()
        g = quat_rot_inv(q[:, 3:7], np.tile([0, 0, -1.0], (n, 1))); tilt = np.linalg.norm(g[:, :2], axis=1)
        feet = np.stack([self.s('left_foot_pos'), self.s('right_foot_pos')], 1)
        fmid = feet.mean(1)
        ql = q[:, self.qadr[:12]]
        ph = self.phase.copy(); r = {}
        z = np.zeros(n)
        # ---------------- phase 0: stand -> crouch -> push
        p0 = ph == 0
        r['ref'] = 0.3 * np.exp(-2.0 * ((ql - self.ref()) ** 2).sum(1)) * (p0 | (ph == 1))
        push = p0 & (self.t > 0.6)
        r['push_v'] = np.where(push, 0.5 * np.exp(-((v - self.vt) ** 2).sum(1) / 0.5), 0)
        r['arm_push'] = np.where(p0 & (self.t > 0.3), -W_ARM * np.clip(arm / 0.05, 0, 4), 0)
        still0 = p0 & (self.t <= 0.3)
        r['still0'] = np.where(still0, 0.2 * np.exp(-(v ** 2).sum(1) / 0.05), 0)
        # takeoff event
        to = p0 & ~contact & (self.t > 0.45) & (v[:, 2] > 0.1)
        ev = np.zeros(n)
        r['to_vel'] = np.where(to, 4.0 * np.exp(-((v - self.vt) ** 2).sum(1) / 0.25), 0)
        Ln = np.linalg.norm(L, axis=1)
        r['to_L'] = np.where(to, -W_L * 1.5 * np.minimum(Ln, 8.0), 0)          # v3: linear, unsaturated up to 8 kg m^2/s
        tl, pl = self.predict(com, v)
        self.pred_land = np.where(to[:, None], pl, self.pred_land); self.pred_t = np.where(to, tl, self.pred_t)
        self.log_to_v = np.where(to[:, None], v, getattr(self, 'log_to_v', np.zeros((n, 3))))
        # ---------------- phase 1: flight
        p1 = ph == 1
        e_f = (fmid[:, 0] - com[:, 0]) - self.off_t
        r['fly_feet'] = np.where(p1, W_FEET * 0.6 * np.exp(-(e_f / 0.06) ** 2) * np.exp(-tl / 0.15), 0)
        wid = np.abs(feet[:, 0, 1] - feet[:, 1, 1])
        r['fly_up'] = np.where(p1, 0.2 * np.exp(-10 * tilt ** 2), 0)
        td = p1 & contact
        dist = fmid[:, 0] - self.feet0[:, 0]
        r['td_dist'] = np.where(td, 5.0 * np.exp(-((dist - self.D) / 0.15) ** 2), 0)
        off_act = v[:, 0] * T_ABS / 2
        e_td = (fmid[:, 0] - com[:, 0]) - off_act
        r['td_feet'] = np.where(td, W_FEET * 2.0 * np.exp(-(e_td / 0.06) ** 2), 0)
        r['td_width'] = np.where(td, -2.0 * np.abs(wid - 0.2), 0)
        stag = feet[:, 0, 0] - feet[:, 1, 0]                               # + = left foot ahead
        if V6:
            # rear-foot distance (each foot measured from its own start position; the rear one counts, like athletics)
            dist = np.min(feet[:, :, 0] - self.feet0_lr[:, :, 0], axis=1)
            r['td_dist'] = np.where(td, 5.0 * np.exp(-((dist - self.D) / 0.15) ** 2), 0)
            # symmetry: feet side by side, mirrored about the CoM, joint angles mirrored L<->R
            ysym = (feet[:, 0, 1] - com[:, 1]) + (feet[:, 1, 1] - com[:, 1])
            qerr = np.minimum(((ql[:, :6] - ql[:, 6:] * MSIGN6) ** 2).sum(1), 2.0)
            r['fly_sym'] = np.where(p1, -1.0 * np.abs(stag) - 0.5 * np.abs(ysym), 0)
            r['td_sym'] = np.where(td, -3.0 * (np.abs(stag) / 0.05).clip(0, 6) * 0.5 - 2.0 * np.abs(ysym) / 0.05 * 0.5, 0)
            r['q_sym'] = np.where(td | to, -1.0 * qerr, np.where(p1 | (p0 & (self.t > 0.3)), -0.1 * qerr, 0))
            # per-foot placement toward the predicted target (theory, W_FEET)
            ftx = (pl[:, 0] + v[:, 0] * T_ABS / 2)[:, None] - feet[:, :, 0]
            r['fly_feet2'] = np.where(p1, W_FEET * 0.3 * np.exp(-(ftx / 0.06) ** 2).sum(1) * np.exp(-tl / 0.15), 0)
            # takeoff direction toward the plan angle (40 deg) with the planned forward speed
            ang = np.degrees(np.arctan2(v[:, 2], np.maximum(v[:, 0], 1e-3)))
            r['to_ang'] = np.where(to, 2.0 * np.exp(-((ang - 40.0) / 6.0) ** 2) + 2.0 * np.exp(-((v[:, 0] - self.vt[:, 0]) / 0.25) ** 2), 0)
        # v2: a tiny hop must not unlock the standing rewards -> gate them by the jump quality fixed at touchdown
        qd = np.exp(-((dist - self.D) / (0.3 * self.D + 0.1)) ** 2)
        self.qland = np.where(td, qd, self.qland); gate = 0.1 + 0.9 * self.qland
        # ---------------- phase 2: landed
        p2 = ph == 2
        early = p2 & (self.tph < 0.6)
        r['impact'] = np.where(p2 | td, -0.4 * np.maximum(Fpk - 3.0, 0), 0)
        if W_IMP > 0:
            early_imp = ((p2 & (self.tph < 0.25)) | td)
            kqd = qv[:, self.dadr[KNEE_I]]
            r.update(impact_rewards(W_IMP * getattr(self, 'imp_scale', 1.0), early_imp, td,
                                    Fpk, Fz_sub, tch, self.dt, mg, self.last_tau_frac, kqd, self.tph))
        r['arm_land'] = np.where(early | td, -W_ARM * np.clip(arm / 0.05, 0, 4), 0)
        r['stop'] = np.where(p2, 0.5 * np.exp(-(v[:, :2] ** 2).sum(1) / 0.2), 0); r['stop'] *= gate
        r['up'] = np.where(p2, 0.4 * np.exp(-10 * tilt ** 2), 0); r['up'] *= gate
        r['height'] = np.where(p2 & (self.tph > 0.4), 0.3 * np.exp(-((com[:, 2] - self.z_com_stand) / 0.05) ** 2), 0); r['height'] *= gate
        r['pose'] = np.where(p2 & (self.tph > 0.6), 0.3 * np.exp(-2.0 * ((ql - STAND) ** 2).sum(1)), 0); r['pose'] *= gate
        fv = np.stack([self.s('left_foot_linvel'), self.s('right_foot_linvel')], 1)
        incont = np.stack([tch[:, -1, :3].max(1) > 1, tch[:, -1, 3:].max(1) > 1], 1)
        r['slip'] = np.where(p2, -0.3 * ((np.linalg.norm(fv[:, :, :2], axis=2) ** 2) * incont).sum(1), 0)
        r['alive2'] = np.where(p2, 0.3, 0); r['alive2'] *= gate
        r['act_rate'] = -0.005 * ((a - self.last_a) ** 2).sum(1)
        if W_TW > 0:
            # round 3 (user 2026-11-21): penalise twisting the feet / legs and extreme lateral leg swinging
            lat = [1, 2, 7, 8]                                            # hip roll / hip yaw (L, R); reference = 0
            dev = (ql[:, lat] - self.ref()[:, lat]) ** 2
            r['tw_hip'] = -W_TW * np.where(p1, 1.0, 0.5) * dev.sum(1)
            r['tw_rate'] = -W_TW * 0.05 * ((a[:, [1, 2, 7, 8]] - self.last_a[:, [1, 2, 7, 8]]) ** 2).sum(1)
            # foot twist: lateral component of each foot's forward axis in the body-heading frame (= sin(foot yaw - body yaw))
            qb = self.qpos()[:, 3:7]; byaw = np.arctan2(2 * (qb[:, 0] * qb[:, 3] + qb[:, 1] * qb[:, 2]), 1 - 2 * (qb[:, 2] ** 2 + qb[:, 3] ** 2))
            ly = np.stack([-np.sin(byaw), np.cos(byaw)], 1)
            fx = np.stack([self.s('left_foot_x'), self.s('right_foot_x')], 1)[:, :, :2]
            sw = (fx * ly[:, None, :]).sum(2)                                # (n, 2)
            r['tw_foot'] = -W_TW * 1.0 * (sw ** 2 * np.where(incont, 1.0, 0.3)).sum(1)
            # pivoting / sliding sideways while a foot is on the ground (all phases)
            r['tw_slide'] = -W_TW * 2.0 * ((fv[:, :, 1] ** 2) * incont).sum(1)
            # flight: keep the foot gap near 0.22 m (no extreme opening / closing)
            gap = feet[:, 0, 1] - feet[:, 1, 1]
            r['tw_gap'] = np.where(p1, -W_TW * 0.3 * np.clip((np.abs(gap - 0.22) - 0.03) / 0.05, 0, 4), 0)
        if W_KV > 0:
            # round 4 (user 2026-11-30): no knee valgus at crouch / push-off.  valgus = knee offset toward the midline from
            # the hip->ankle line, in the body-heading frame (m, + = inward).  Scaled by kv_scale (curriculum 0 -> 1).
            ws = W_KV * getattr(self, 'kv_scale', 1.0)
            qb = q[:, 3:7]; byaw = np.arctan2(2 * (qb[:, 0] * qb[:, 3] + qb[:, 1] * qb[:, 2]), 1 - 2 * (qb[:, 2] ** 2 + qb[:, 3] ** 2))
            lyv = np.stack([-np.sin(byaw), np.cos(byaw), 0 * byaw], 1)
            vg = []
            for s_, sg in (('left', -1.0), ('right', 1.0)):
                h, k_, an = self.s(f'{s_}_hip_roll_link_p'), self.s(f'{s_}_knee_link_p'), self.s(f'{s_}_ankle_roll_link_p')
                u = an - h; u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
                pp = h + ((k_ - h) * u).sum(1, keepdims=True) * u
                vg.append(sg * ((k_ - pp) * lyv).sum(1))
            vg = np.stack(vg, 1)                                             # (n, 2) m
            self.last_valgus = vg
            win = p0 & (self.t > 0.3)                                        # crouch + push-off (ground phase)
            win2 = p2 | td                                                   # landing stance (half weight)
            wt = np.where(win, 1.0, np.where(win2, 0.5, 0.0))
            r['kv_knee'] = -ws * wt * np.minimum((np.maximum(vg - 0.02, 0) / 0.04) ** 2, 4.0).sum(1)
            r['kv_align'] = ws * KV_POS * 0.15 * wt * np.exp(-(np.maximum(vg, 0) / 0.03) ** 2).sum(1)
            # stance-foot yaw (toe-in / heel swinging out about the toe) and hip internal rotation during push-off
            fx2 = np.stack([self.s('left_foot_x'), self.s('right_foot_x')], 1)[:, :, :2]
            lyy = lyv[:, :2]
            sw2 = (fx2 * lyy[:, None, :]).sum(2)
            r['kv_fyaw'] = -ws * KV_YAW * 3.0 * wt * (sw2 ** 2).sum(1)
            hy = np.stack([ql[:, 2], -ql[:, 8]], 1)                          # hip yaw, mirrored (- = internal rotation for both)
            r['kv_hyaw'] = -ws * KV_YAW * 1.0 * wt * (hy ** 2).sum(1)
        if V6:
            self.land_lr = np.where(td[:, None, None], feet[:, :, :2], self.land_lr)
            r['stand_sym'] = np.where(p2, -0.5 * np.abs(stag), 0)
            mv = np.linalg.norm(feet[:, :, :2] - self.land_lr, axis=2).max(1)
            r['step2'] = np.where(p2, -2.0 * np.maximum(mv - 0.05, 0), 0)
        # ---------------- transitions
        self.q_to = np.where(to[:, None], ql, self.q_to)
        land_info = dict(td=td.copy(), dist=dist.copy(), e_td=e_td.copy(), off_act=off_act.copy(), to=to.copy(), stag=stag.copy())
        land_err = np.linalg.norm((com - self.pred_land)[:, :2], axis=1)
        self.phase = np.where(to, 1, np.where(td, 2, self.phase)); self.tph = np.where(to | td, 0.0, self.tph)
        # ---------------- termination
        # v3: no tilt termination in flight (a pitching body must be allowed to land and be judged there), looser right after touchdown
        tlim = np.where(self.phase == 1, 9.0, np.where((self.phase == 2) & (self.tph < 0.5), 0.8, 0.6))
        fell = (tilt > tlim) | (com[:, 2] < 0.38) | bad
        timeout0 = (self.phase == 0) & (self.t > 1.6)
        long_fly = (self.phase == 1) & (self.tph > 1.0)
        term = fell | timeout0 | long_fly
        success_trunc = (self.phase == 2) & (self.tph >= 2.0)
        trunc = success_trunc | (self.t >= self.ep_max)
        if RULES:
            # standing broad jump: before takeoff the feet must stay where they started (no pre-hops, no shuffling),
            # a fully airborne control step that is not the takeoff is a foul; after landing, extra hops are penalised.
            cs = tch.max(2) > 1.0                                        # (n, nsub) foot contact per substep
            relanded = np.zeros(cs.shape[0], bool); run = self.air_run.copy()
            for j in range(cs.shape[1]):                                   # airborne >= 20 ms, then contact again (toe flicker at push-off ignored)
                relanded |= cs[:, j] & (run >= 4); run = np.where(cs[:, j], 0, run + 1)
            self.air_run = np.where(to | (ph != 0), 0, run)
            disp = np.linalg.norm(feet[:, :, :2] - self.feet0_lr, axis=2).max(1)
            foul = (ph == 0) & (relanded | ((disp > 0.10) & cs[:, -1]))
            r['hop2'] = np.where(p2 & ~contact, -1.0, 0)
            if RULES >= 2:
                # v5: a stable landing keeps the feet on the ground: both feet airborne >= 20 ms after touchdown = failed landing
                run2 = self.air2.copy(); hop = np.zeros(cs.shape[0], bool)
                for j in range(cs.shape[1]):
                    run2 = np.where(cs[:, j], 0, run2 + 1); hop |= run2 >= 4
                self.air2 = np.where(ph == 2, run2, 0)
                foul = foul | ((ph == 2) & hop)
            if V6:   # v6: landing with the feet split front-back is a foul (stagger at first touchdown > stag_lim)
                foul = foul | (td & (np.abs(stag) > self.stag_lim))
            fell = fell | foul; term = term | foul
            self.last_foul = foul
        rew = sum(r.values()) + np.where(fell, -5.0, 0) + np.where(timeout0, -3.0, 0)
        self.prev_v = v.copy(); self.prev_L = L.copy(); self.last_a = a.copy()
        info = {k: v_ for k, v_ in r.items()}
        info.update(Fpk=Fpk, arm=arm, loaded=loaded, land_err=land_err, phase=ph, fell=fell, success=success_trunc & ~fell, **land_info)
        return rew.astype(np.float32), term, trunc & ~term, info
