"""K1 jump onto a step / down from a step.

Same 3-step framework as the flat ~1 m jump.  MAKER_LIM=1 caps motors at the maker max; JW_IMP adds landing-impact terms:
  1. Balance via the GRF line of action vs the CoM (moment-arm and angular-momentum terms).
  2. In flight, choose the landing point and posture from a ballistic CoM prediction to the
     TARGET SURFACE height (not the takeoff height), given as observation + foot-placement reward.
  3. Correct undesirable postures (JW_TW, JW_KV: knee valgus, foot twist, lateral wobble).

The step is a slide-jointed box in the MuJoCo state so each robot can have its own height and
horizontal placement.  Landing must be fully on the target surface; hanging off an edge, hitting
the face, a too-short hop (stepping), or landing on the wrong surface is a foul.
"""
import os, sys
os.environ.setdefault('JUMP_V6', '1')
os.environ.setdefault('JUMP_ARM', '1')
os.environ.setdefault('JARM_LIM', '1')
os.environ.setdefault('JW_TW', '1')
os.environ.setdefault('JW_KV', '2')
os.environ.setdefault('ANKLE_SPRING', '1')
os.environ.setdefault('ANK_K', '20')
os.environ.setdefault('ANK_D', '0.3')

import numpy as np, mujoco
from mujoco import rollout

SRC = '/workspace/k1-mp-ecowalk-public/k1_mp_gait56_ankle_spring'
sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/jump/code')
sys.path.insert(0, SRC)
from k1env_eco import build_eco_spec, KP_RANGE, KD_RANGE, TLIM
from k1env import ACT_JOINTS, KP, KD, DEFAULT_POSE, quat_rot_inv
from motor import motor_limit as motor_limit_sim
from plan import T_ABS, H0, H1
from jump_env import (G, V6, RULES, W_TW, W_KV, ARM, ARM_LIM, KV_YAW, KV_POS, W_ARM, W_L, W_FEET,
                      STAND, CROUCH, EXT, FLY, LAND, MSIGN6, smooth, arm_ref, ARM_DEF,
                      MAKER, W_IMP, motor_limit, LEG_TLIM, ARM_PEAK)
from maker_lim import arm_limit, impact_rewards, ROLL_MASK, KNEE_I
from plan_step import plan_step

HALF_X, HALF_Y, HALF_Z = 0.80, 0.70, 0.40
MIN_FLY = 0.08
N_FOOT = 6  # L/R x heel, meta, toe


def build_model(dt=0.005):
    spec = build_eco_spec(dt)
    S = mujoco.mjtSensor
    for nm, ty in (('com', S.mjSENS_SUBTREECOM), ('comvel', S.mjSENS_SUBTREELINVEL), ('angmom', S.mjSENS_SUBTREEANGMOM)):
        spec.add_sensor(name=nm, type=ty, objtype=mujoco.mjtObj.mjOBJ_BODY, objname='pelvis')
    for s_ in ('left', 'right'):
        for b in ('hip_roll_link', 'knee_link', 'ankle_roll_link'):
            spec.add_sensor(name=f'{s_}_{b}_p', type=S.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_XBODY, objname=f'{s_}_{b}')
        for p, gname in (('heel', f'{s_}_heel'), ('meta', f'{s_}_meta'), ('toe', f'{s_}_toe')):
            spec.add_sensor(name=f'{s_}_{p}_p', type=S.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=gname)
    body = spec.worldbody.add_body(name='step', pos=[0, 0, 0])
    body.add_joint(name='step_x', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=2000)
    body.add_joint(name='step_z', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=2000)
    body.add_geom(name='step_box', type=mujoco.mjtGeom.mjGEOM_BOX, size=[HALF_X, HALF_Y, HALF_Z],
                  rgba=[0.62, 0.42, 0.22, 1], friction=[1.2, 0.005, 0.0001], mass=2000)
    spec.add_exclude(bodyname1='world', bodyname2='step')
    m = spec.compile()
    for s_ in ('left', 'right'):
        j = m.joint(f'{s_}_mp_joint').id
        if 'MP_K' in os.environ: m.jnt_stiffness[j] = float(os.environ['MP_K'])
        if 'MP_D' in os.environ: m.dof_damping[m.jnt_dofadr[j]] = float(os.environ['MP_D'])
        if 'MP_LO' in os.environ: m.jnt_range[j, 0] = float(os.environ['MP_LO'])
    return m


class StepBatch:
    CTRL_HZ = 50
    nact = 38 if ARM else 36
    nobs_base = 109 if ARM else 103
    nobs = nobs_base + 5

    def __init__(self, n, nthread=2, seed=0, dt=0.005, d_range=(0.40, 0.50), h_range=(0.10, 0.10),
                 mode='up', ep_max=4.5):
        self.n, self.dt = n, dt
        self.rng = np.random.default_rng(seed)
        self.mode_kind = mode  # 'up' | 'down' | 'both'
        self.m = m = build_model(dt); self.models = [m] * n
        self.datas = [mujoco.MjData(m) for _ in range(nthread)]
        self.nsub = int(round(1.0 / self.CTRL_HZ / dt)); self.dtc = 1.0 / self.CTRL_HZ
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ACT_JOINTS])
        self.arm_q = np.array([m.jnt_qposadr[m.joint(f'{s_}_shoulder_pitch_joint').id] for s_ in ('left', 'right')])
        self.arm_d = np.array([m.jnt_dofadr[m.joint(f'{s_}_shoulder_pitch_joint').id] for s_ in ('left', 'right')])
        self.arm_i = np.array([list(ACT_JOINTS).index(f'{s_}_shoulder_pitch_joint') for s_ in ('left', 'right')])
        self.dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ACT_JOINTS])
        self.sx = m.jnt_qposadr[m.joint('step_x').id]; self.sz = m.jnt_qposadr[m.joint('step_z').id]
        self.dvx = m.jnt_dofadr[m.joint('step_x').id]; self.dvz = m.jnt_dofadr[m.joint('step_z').id]
        self.spec_state = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.nstate = mujoco.mj_stateSize(m, self.spec_state)
        self.sens = {m.sensor(i).name: (m.sensor_adr[i], m.sensor_dim[i]) for i in range(m.nsensor)}
        self.M = m.body_subtreemass[1]; self.mg = self.M * G
        self.roll = rollout.Rollout(nthread=nthread)
        self.st1 = np.zeros((n, 1, self.nstate)); self.sd1 = np.zeros((n, 1, m.nsensordata))
        self.d_range = list(d_range); self.h_range = list(h_range); self.ep_max = ep_max
        self._settle()
        self.state = np.repeat(self.st0[None], n, 0); self.sdata = np.repeat(self.sd0[None], n, 0)
        z = np.zeros(n)
        self.t, self.tph, self.phase = z.copy(), z.copy(), np.zeros(n, int)
        self.last_a = np.zeros((n, self.nact)); self.D = z.copy(); self.vt = np.zeros((n, 3)); self.off_t = z.copy()
        self.th = z.copy() + 40.0
        self.feet0 = np.zeros((n, 2)); self.feet0_lr = np.zeros((n, 2, 2))
        self.air_run = np.zeros(n, int); self.air2 = np.zeros(n, int)
        self.prev_v = np.zeros((n, 3)); self.prev_L = np.zeros((n, 3))
        self.q_td = np.zeros((n, 12)); self.q_to = np.zeros((n, 12)); self.qland = np.zeros(n)
        self.pred_land = np.zeros((n, 3)); self.pred_t = z.copy()
        self.stag_lim = float(os.environ.get('STAG_LIM', '0.10')); self.land_lr = np.zeros((n, 2, 2))
        self.H = z.copy(); self.mode = np.ones(n)          # +1 up, -1 down
        self.z_start = z.copy(); self.z_land = z.copy(); self.h_com_land = z.copy() + H1
        self.x_near = z.copy(); self.x_far = z.copy()
        self.box_x = z.copy(); self.box_z = z.copy()
        self.kv_scale = 1.0; self.imp_scale = 1.0; self.last_tau_frac = np.zeros(n); self.last_tau = np.zeros((n, 12))
        self.last_foul = np.zeros(n, bool); self.foul_kind = np.zeros(n, int)
        self.reset(np.arange(n))

    def s(self, name, sd=None):
        a, k = self.sens[name]; sd = self.sdata if sd is None else sd
        return sd[..., a:a + k]

    def qpos(self): return self.state[:, 1:1 + self.m.nq]
    def qvel(self): return self.state[:, 1 + self.m.nq:1 + self.m.nq + self.m.nv]

    def touch(self, sd):
        return np.stack([self.s(f'{s_}_{p}_touch', sd)[..., 0] for s_ in ('left', 'right') for p in ('heel', 'meta', 'toe')], -1)

    def foot_pts(self, sd=None):
        return np.stack([self.s(f'{s_}_{p}_p', sd) for s_ in ('left', 'right') for p in ('heel', 'meta', 'toe')], 1)

    def _settle(self):
        m = self.m; d = mujoco.MjData(m)
        d.qpos[:] = 0; d.qpos[: m.key_qpos[0].size] = m.key_qpos[0] if m.nkey else d.qpos[:m.key_qpos[0].size] if False else d.qpos
        if m.nkey: d.qpos[:m.nq - 2] = np.resize(m.key_qpos[0], m.nq - 2) if m.key_qpos[0].size != m.nq else m.key_qpos[0][:-2]
        # start from the robot key, box at a harmless place
        d.qpos[:] = 0
        if m.nkey:
            kq = m.key_qpos[0]
            d.qpos[:min(len(kq), m.nq)] = kq[:min(len(kq), m.nq)]
        d.qpos[self.qadr] = DEFAULT_POSE
        d.qpos[self.sx] = 4.0; d.qpos[self.sz] = -HALF_Z   # box parked far away during floor settle
        mujoco.mj_forward(m, d)
        low = min(d.geom_xpos[m.geom(f'{s_}_{p}').id][2] - (m.geom_size[m.geom(f'{s_}_{p}').id][2] if m.geom_type[m.geom(f'{s_}_{p}').id] == mujoco.mjtGeom.mjGEOM_BOX else m.geom_size[m.geom(f'{s_}_{p}').id][0])
                  for s_ in ('left', 'right') for p in ('heel', 'meta', 'toe'))
        d.qpos[2] -= low - 0.002
        tgt = DEFAULT_POSE.copy()
        for _ in range(40):
            q = d.qpos[self.qadr[:12]]; qd = d.qvel[self.dadr[:12]]
            ctrl = np.concatenate([tgt.copy(), KP[:12], KD[:12]]); ctrl[:12] = KP[:12] * tgt[:12]
            d.ctrl[:] = ctrl; mujoco.mj_step(m, d)
            d.qpos[self.sx] = 4.0; d.qpos[self.sz] = -HALF_Z; d.qvel[self.dvx] = 0; d.qvel[self.dvz] = 0
        mujoco.mj_forward(m, d)
        self.st0 = np.zeros(self.nstate); mujoco.mj_getState(m, d, self.st0, self.spec_state); self.sd0 = d.sensordata.copy()
        self.com_stand = d.subtree_com[1].copy()
        self.z_com_stand = float(self.com_stand[2])

    def _snap(self, st):
        st = st.copy()
        st[:, 1 + self.sx] = self.box_x; st[:, 1 + self.sz] = self.box_z
        st[:, 1 + self.m.nq + self.dvx] = 0; st[:, 1 + self.m.nq + self.dvz] = 0
        return st

    def plan_targets(self, D, z_start, z_land):
        P = [plan_step(float(d), h0=H0 + float(zs), h1=H1 + float(zl)) for d, zs, zl in zip(D, z_start, z_land)]
        vt = np.array([[p['vx'], 0.0, p['vz']] for p in P])
        off = np.array([p['off'] for p in P])
        th = np.array([p['theta'] for p in P])
        return vt, off, th

    def reset(self, ids):
        k = len(ids)
        if k == 0: return
        m = self.m; d = self.datas[0]
        if self.mode_kind == 'up': modes = np.ones(k)
        elif self.mode_kind == 'down': modes = -np.ones(k)
        else: modes = self.rng.choice(np.array([1.0, -1.0]), k)
        Hs = self.rng.uniform(*self.h_range, k)
        Ds = self.rng.uniform(*self.d_range, k)
        for j, i in enumerate(ids):
            mujoco.mj_setState(m, d, self.st0, self.spec_state)
            d.qpos[self.qadr[:12]] += self.rng.normal(0, 0.01, 12)
            up = modes[j] > 0; H = float(Hs[j]); D = float(Ds[j])
            if not up:
                d.qpos[2] += H
            # park box, forward, measure feet, then place the box
            d.qpos[self.sx] = 4.0; d.qpos[self.sz] = -HALF_Z; d.qvel[:] = 0
            mujoco.mj_forward(m, d)
            fl = d.sensordata[self.sens['left_foot_pos'][0]:self.sens['left_foot_pos'][0] + 3]
            fr = d.sensordata[self.sens['right_foot_pos'][0]:self.sens['right_foot_pos'][0] + 3]
            f0x = 0.5 * (fl[0] + fr[0])
            toes, heels = [], []
            for s_ in ('left', 'right'):
                toes.append(d.sensordata[self.sens[f'{s_}_toe_p'][0]])
                heels.append(d.sensordata[self.sens[f'{s_}_heel_p'][0]])
            if up:
                x_near = max(f0x + max(D - 0.22, 0.22), max(toes) + 0.22)
                x_far = x_near + 2 * HALF_X
                box_x = x_near + HALF_X
                box_z = H - HALF_Z
                z_start, z_land = 0.0, H
            else:
                x_near = max(toes) + 0.08          # front (jump-off) edge just past the toes
                x_far = f0x + D + 0.80             # landing-zone bound (no physical far wall)
                box_x = x_near - HALF_X            # platform extends backward under the robot
                box_z = H - HALF_Z
                z_start, z_land = H, 0.0
            d.qpos[self.sx] = box_x; d.qpos[self.sz] = box_z; d.qvel[self.dvx] = 0; d.qvel[self.dvz] = 0
            mujoco.mj_forward(m, d)
            if not up:
                tgt = DEFAULT_POSE.copy()
                for _ in range(8):
                    q = d.qpos[self.qadr[:12]]; qd = d.qvel[self.dadr[:12]]
                    ctrl = np.concatenate([tgt.copy(), KP[:12], KD[:12]]); ctrl[:12] = KP[:12] * tgt[:12]
                    d.ctrl[:] = ctrl; mujoco.mj_step(m, d)
                    d.qpos[self.sx] = box_x; d.qpos[self.sz] = box_z; d.qvel[self.dvx] = 0; d.qvel[self.dvz] = 0
                mujoco.mj_forward(m, d)
            st = np.zeros(self.nstate); mujoco.mj_getState(m, d, st, self.spec_state)
            self.state[i] = st; self.sdata[i] = d.sensordata
            self.H[i] = H; self.mode[i] = 1.0 if up else -1.0
            self.z_start[i] = z_start; self.z_land[i] = z_land
            self.x_near[i] = x_near; self.x_far[i] = x_far
            self.box_x[i] = box_x; self.box_z[i] = box_z
            self.D[i] = D
        self.t[ids] = 0; self.tph[ids] = 0; self.phase[ids] = 0; self.last_a[ids] = 0
        self.h_com_land[ids] = H1 + self.z_land[ids]
        vt, off, th = self.plan_targets(self.D[ids], self.z_start[ids], self.z_land[ids])
        self.vt[ids] = vt; self.off_t[ids] = off; self.th[ids] = th
        fp = np.stack([self.s('left_foot_pos')[ids, :2], self.s('right_foot_pos')[ids, :2]], 1).mean(1)
        self.feet0[ids] = fp
        self.feet0_lr[ids] = np.stack([self.s('left_foot_pos')[ids, :2], self.s('right_foot_pos')[ids, :2]], 1)
        self.air_run[ids] = 0; self.air2[ids] = 0
        self.prev_v[ids] = self.s('comvel')[ids]; self.prev_L[ids] = self.s('angmom')[ids]
        self.pred_land[ids] = 0; self.pred_t[ids] = 0; self.qland[ids] = 0
        self.last_foul[ids] = False; self.foul_kind[ids] = 0

    def ref(self):
        t, ph, tp = self.t, self.phase, self.tph
        a = smooth((t - 0.3) / 0.4)[:, None]; b = smooth((t - 0.7) / 0.2)[:, None]
        r0 = (1 - a) * STAND + a * CROUCH; r0 = (1 - b) * r0 + b * EXT
        c = smooth(tp / 0.12)[:, None]; r1 = (1 - c) * EXT + c * FLY
        e = smooth(tp / 0.1)[:, None]; f = smooth((tp - 0.3) / 0.7)[:, None]
        r2 = (1 - e) * FLY + e * LAND; r2 = (1 - f) * r2 + f * STAND
        return np.where(ph[:, None] == 0, r0, np.where(ph[:, None] == 1, r1, r2))

    def predict(self, com, v, h=None):
        # time and CoM position when the CoM reaches the target-surface landing height h
        if h is None: h = self.h_com_land
        disc = np.maximum(v[:, 2] ** 2 + 2 * G * (com[:, 2] - h), 0)
        tl = np.maximum((v[:, 2] + np.sqrt(disc)) / G, 0.0)
        return tl, com + v * tl[:, None] + np.stack([0 * tl, 0 * tl, -0.5 * G * tl ** 2], 1)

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
                            v * 0.5, (com[:, 2:3] - (0.6 + self.z_start)[:, None]) * 5, tch, np.where(fl, tl[:, None], 0),
                            np.where(fl, (pl - com)[:, :2], 0),
                            feet * 2, self.off_t[:, None], L * 0.5, (com[:, :2] - self.feet0)], 1)
        if V6:
            o = np.concatenate([o, self.foot_target_err(com, v)], 1)
        if ARM:
            ar = arm_ref(self.t, self.phase, self.tph)[:, None]
            o = np.concatenate([o, q[:, self.arm_q] - ar, qv[:, self.arm_d] * 0.05, self.last_a[:, 36:38]], 1)
        # 5 commanded step scalars (appended so a flat-jump policy can be loaded with zero new weights)
        extra = np.stack([self.H, self.mode, self.x_near - com[:, 0], self.z_land, self.x_far - com[:, 0]], 1)
        o = np.concatenate([o, extra], 1)
        return o.astype(np.float32)

    def foot_target_err(self, com, v):
        tl, pl = self.predict(com, v)
        fl = np.stack([self.s('left_foot_pos'), self.s('right_foot_pos')], 1)
        tx = np.where(self.phase == 1, pl[:, 0] + v[:, 0] * T_ABS / 2,
                      np.where(self.phase == 0, self.feet0[:, 0] + self.D, fl[:, :, 0].mean(1)))
        ex = np.clip(tx[:, None] - fl[:, :, 0], -1.5, 1.5)
        ey = np.stack([com[:, 1] + 0.1 - fl[:, 0, 1], com[:, 1] - 0.1 - fl[:, 1, 1]], 1)
        return np.concatenate([ex * 2, ey * 5], 1)

    def _on_target(self, pts, contact=None):
        """pts (n,6,3): heel/meta/toe of L then R.  On-target = every point fully on the landing surface."""
        up = self.mode > 0
        # jump up: all points over the box top (in-plane and near z = H)
        over = ((pts[:, :, 0] > self.x_near[:, None] + 0.015) & (pts[:, :, 0] < self.x_far[:, None] - 0.015)
                & (np.abs(pts[:, :, 1]) < HALF_Y - 0.04))
        near_top = np.abs(pts[:, :, 2] - self.H[:, None]) < 0.06
        on_up = over.all(1) & near_top.all(1)
        # jump down: all points on the floor and past the front edge
        past = pts[:, :, 0] > self.x_near[:, None] + 0.025
        near_fl = pts[:, :, 2] < 0.07
        on_dn = past.all(1) & near_fl.all(1)
        return np.where(up, on_up, on_dn)

    def _edge_hit(self, pts, contact):
        """Contact with the vertical face of the step (hanging off is handled as a wrong-surface foul)."""
        face = ((np.abs(pts[:, :, 0] - self.x_near[:, None]) < 0.045)
                & (pts[:, :, 2] > 0.015) & (pts[:, :, 2] < self.H[:, None] - 0.01))
        return contact & face.any(1)

    def step(self, a):
        n, m = self.n, self.m
        a = np.clip(a, -3, 3)
        base = self.ref()
        tgt = DEFAULT_POSE[None].repeat(n, 0); tgt[:, :12] = base + 0.3 * a[:, :12]
        if ARM:
            tgt[:, self.arm_i] = np.clip(arm_ref(self.t, self.phase, self.tph)[:, None] + 0.5 * a[:, 36:38], -2.8, 1.2)
        kp = KP[:12] * np.clip(1 + 0.5 * a[:, 12:24], *KP_RANGE); kd = KD[:12] * np.clip(1 + 0.5 * a[:, 24:36], *KD_RANGE)
        st = self._snap(self.state); sd_all = []
        for sub in range(self.nsub):
            q = st[:, 1:1 + m.nq][:, self.qadr[:12]]; qd = st[:, 1 + m.nq:1 + m.nq + m.nv][:, self.dadr[:12]]
            tau = kp * (tgt[:, :12] - q) - kd * qd
            f, tdir, direct = motor_limit(tau, qd)
            tau_del = np.where(direct, tdir, tau * f)
            kpe = np.where(direct, 0.0, kp * f); kde = np.where(direct, 0.0, kd * f)
            ctrl = tgt.copy(); ctrl[:, :12] = np.where(direct, tdir, kpe * tgt[:, :12])
            if ARM and ARM_LIM:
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
            st = self._snap(self.st1[:, 0])
            sd_all.append(self.sd1[:, 0].copy())
        sd = np.stack(sd_all, 1)
        bad = np.isnan(st).any(1); st[bad] = self._snap(np.repeat(self.st0[None], n, 0))[bad]
        # keep each robot's own box even if we had to restore st0
        st = self._snap(st)
        self.state = st; self.sdata = sd[:, -1].copy()
        self.t += self.dtc; self.tph += self.dtc
        return self._reward(a, sd, bad)

    def _reward(self, a, sd, bad):
        n = self.n; M, mg = self.M, self.mg
        com, v, L = self.s('com'), self.s('comvel'), self.s('angmom')
        vs = self.s('comvel', sd)
        vprev = np.concatenate([self.prev_v[:, None], vs[:, :-1]], 1)
        Fz_sub = M * (vs[:, :, 2] - vprev[:, :, 2]) / self.dt + mg; Fpk = Fz_sub.max(1) / mg
        F = M * (v - self.prev_v) / self.dtc + np.array([0, 0, mg]); Mo = (L - self.prev_L) / self.dtc
        Fn = np.linalg.norm(F, axis=1); loaded = F[:, 2] > 0.3 * mg
        arm = np.where(loaded, np.linalg.norm(Mo[:, :2], axis=1) / np.maximum(Fn, 1e-6), 0.0)
        tch = self.touch(sd)
        contact = tch.max(1).max(1) > 1.0
        q = self.qpos(); qv = self.qvel()
        g = quat_rot_inv(q[:, 3:7], np.tile([0, 0, -1.0], (n, 1))); tilt = np.linalg.norm(g[:, :2], axis=1)
        feet = np.stack([self.s('left_foot_pos'), self.s('right_foot_pos')], 1)
        fmid = feet.mean(1)
        ql = q[:, self.qadr[:12]]
        ph = self.phase.copy(); r = {}
        pts = self.foot_pts()
        on_tgt = self._on_target(pts)
        edge = self._edge_hit(pts, contact)
        # ---------------- phase 0: stand -> crouch -> push
        p0 = ph == 0
        r['ref'] = 0.3 * np.exp(-2.0 * ((ql - self.ref()) ** 2).sum(1)) * (p0 | (ph == 1))
        push = p0 & (self.t > 0.6)
        r['push_v'] = np.where(push, 0.5 * np.exp(-((v - self.vt) ** 2).sum(1) / 0.5), 0)
        r['arm_push'] = np.where(p0 & (self.t > 0.3), -W_ARM * np.clip(arm / 0.05, 0, 4), 0)
        still0 = p0 & (self.t <= 0.3)
        r['still0'] = np.where(still0, 0.2 * np.exp(-(v ** 2).sum(1) / 0.05), 0)
        to = p0 & ~contact & (self.t > 0.45) & (v[:, 2] > 0.1)
        r['to_vel'] = np.where(to, 4.0 * np.exp(-((v - self.vt) ** 2).sum(1) / 0.25), 0)
        Ln = np.linalg.norm(L, axis=1)
        r['to_L'] = np.where(to, -W_L * 1.5 * np.minimum(Ln, 8.0), 0)
        tl, pl = self.predict(com, v)
        self.pred_land = np.where(to[:, None], pl, self.pred_land); self.pred_t = np.where(to, tl, self.pred_t)
        self.log_to_v = np.where(to[:, None], v, getattr(self, 'log_to_v', np.zeros((n, 3))))
        # ---------------- phase 1: flight  (prediction uses the TARGET surface height)
        p1 = ph == 1
        e_f = (fmid[:, 0] - com[:, 0]) - self.off_t
        r['fly_feet'] = np.where(p1, W_FEET * 0.6 * np.exp(-(e_f / 0.06) ** 2) * np.exp(-tl / 0.15), 0)
        wid = np.abs(feet[:, 0, 1] - feet[:, 1, 1])
        r['fly_up'] = np.where(p1, 0.2 * np.exp(-10 * tilt ** 2), 0)
        # a landing before MIN_FLY is a step, not a jump — do not treat it as touchdown
        short = p1 & contact & (self.tph < MIN_FLY)
        td = p1 & contact & (self.tph >= MIN_FLY)
        dist = np.min(feet[:, :, 0] - self.feet0_lr[:, :, 0], axis=1)
        # distance reward only counts when the feet are actually on the target surface
        r['td_dist'] = np.where(td & on_tgt, 5.0 * np.exp(-((dist - self.D) / 0.15) ** 2), 0)
        r['td_on'] = np.where(td, np.where(on_tgt, 3.0, -3.0), 0)
        off_act = v[:, 0] * T_ABS / 2
        e_td = (fmid[:, 0] - com[:, 0]) - off_act
        r['td_feet'] = np.where(td, W_FEET * 2.0 * np.exp(-(e_td / 0.06) ** 2), 0)
        r['td_width'] = np.where(td, -2.0 * np.abs(wid - 0.2), 0)
        stag = feet[:, 0, 0] - feet[:, 1, 0]
        if V6:
            ysym = (feet[:, 0, 1] - com[:, 1]) + (feet[:, 1, 1] - com[:, 1])
            qerr = np.minimum(((ql[:, :6] - ql[:, 6:] * MSIGN6) ** 2).sum(1), 2.0)
            r['fly_sym'] = np.where(p1, -1.0 * np.abs(stag) - 0.5 * np.abs(ysym), 0)
            r['td_sym'] = np.where(td, -3.0 * (np.abs(stag) / 0.05).clip(0, 6) * 0.5 - 2.0 * np.abs(ysym) / 0.05 * 0.5, 0)
            r['q_sym'] = np.where(td | to, -1.0 * qerr, np.where(p1 | (p0 & (self.t > 0.3)), -0.1 * qerr, 0))
            ftx = (pl[:, 0] + v[:, 0] * T_ABS / 2)[:, None] - feet[:, :, 0]
            r['fly_feet2'] = np.where(p1, W_FEET * 0.3 * np.exp(-(ftx / 0.06) ** 2).sum(1) * np.exp(-tl / 0.15), 0)
            ang = np.degrees(np.arctan2(v[:, 2], np.maximum(v[:, 0], 1e-3)))
            r['to_ang'] = np.where(to, 2.0 * np.exp(-((ang - self.th) / 6.0) ** 2) + 2.0 * np.exp(-((v[:, 0] - self.vt[:, 0]) / 0.25) ** 2), 0)
        qd = np.exp(-((dist - self.D) / (0.3 * self.D + 0.1)) ** 2) * on_tgt.astype(float)
        self.qland = np.where(td, qd, self.qland); gate = 0.1 + 0.9 * self.qland
        # ---------------- phase 2: landed (must stay fully on the target surface and stand)
        p2 = ph == 2
        early = p2 & (self.tph < 0.6)
        r['impact'] = np.where(p2 | td, -0.4 * np.maximum(Fpk - 3.0, 0), 0)
        if W_IMP > 0:
            early_imp = ((p2 & (self.tph < 0.25)) | td)
            kqd = qv[:, self.dadr[KNEE_I]]
            r.update(impact_rewards(W_IMP * getattr(self, 'imp_scale', 1.0), early_imp, td,
                                    Fpk, Fz_sub, tch, self.dt, mg, self.last_tau_frac, kqd, self.tph))
        r['arm_land'] = np.where(early | td, -W_ARM * np.clip(arm / 0.05, 0, 4), 0)
        r['stop'] = np.where(p2, 0.5 * np.exp(-(v[:, :2] ** 2).sum(1) / 0.2), 0) * gate
        r['up'] = np.where(p2, 0.4 * np.exp(-10 * tilt ** 2), 0) * gate
        z_stand = self.z_com_stand + self.z_land
        r['height'] = np.where(p2 & (self.tph > 0.4), 0.3 * np.exp(-((com[:, 2] - z_stand) / 0.05) ** 2), 0) * gate
        r['pose'] = np.where(p2 & (self.tph > 0.6), 0.3 * np.exp(-2.0 * ((ql - STAND) ** 2).sum(1)), 0) * gate
        fv = np.stack([self.s('left_foot_linvel'), self.s('right_foot_linvel')], 1)
        incont = np.stack([tch[:, -1, :3].max(1) > 1, tch[:, -1, 3:].max(1) > 1], 1)
        r['slip'] = np.where(p2, -0.3 * ((np.linalg.norm(fv[:, :, :2], axis=2) ** 2) * incont).sum(1), 0)
        r['alive2'] = np.where(p2, 0.3, 0) * gate
        r['stay_on'] = np.where(p2, np.where(on_tgt, 0.2, -1.5), 0)
        r['act_rate'] = -0.005 * ((a - self.last_a) ** 2).sum(1)
        if W_TW > 0:
            lat = [1, 2, 7, 8]
            dev = (ql[:, lat] - self.ref()[:, lat]) ** 2
            r['tw_hip'] = -W_TW * np.where(p1, 1.0, 0.5) * dev.sum(1)
            r['tw_rate'] = -W_TW * 0.05 * ((a[:, [1, 2, 7, 8]] - self.last_a[:, [1, 2, 7, 8]]) ** 2).sum(1)
            qb = self.qpos()[:, 3:7]; byaw = np.arctan2(2 * (qb[:, 0] * qb[:, 3] + qb[:, 1] * qb[:, 2]), 1 - 2 * (qb[:, 2] ** 2 + qb[:, 3] ** 2))
            ly = np.stack([-np.sin(byaw), np.cos(byaw)], 1)
            fx = np.stack([self.s('left_foot_x'), self.s('right_foot_x')], 1)[:, :, :2]
            sw = (fx * ly[:, None, :]).sum(2)
            r['tw_foot'] = -W_TW * 1.0 * (sw ** 2 * np.where(incont, 1.0, 0.3)).sum(1)
            r['tw_slide'] = -W_TW * 2.0 * ((fv[:, :, 1] ** 2) * incont).sum(1)
            gap = feet[:, 0, 1] - feet[:, 1, 1]
            r['tw_gap'] = np.where(p1, -W_TW * 0.3 * np.clip((np.abs(gap - 0.22) - 0.03) / 0.05, 0, 4), 0)
        if W_KV > 0:
            ws = W_KV * getattr(self, 'kv_scale', 1.0)
            qb = q[:, 3:7]; byaw = np.arctan2(2 * (qb[:, 0] * qb[:, 3] + qb[:, 1] * qb[:, 2]), 1 - 2 * (qb[:, 2] ** 2 + qb[:, 3] ** 2))
            lyv = np.stack([-np.sin(byaw), np.cos(byaw), 0 * byaw], 1)
            vg = []
            for s_, sg in (('left', -1.0), ('right', 1.0)):
                h, k_, an = self.s(f'{s_}_hip_roll_link_p'), self.s(f'{s_}_knee_link_p'), self.s(f'{s_}_ankle_roll_link_p')
                u = an - h; u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
                pp = h + ((k_ - h) * u).sum(1, keepdims=True) * u
                vg.append(sg * ((k_ - pp) * lyv).sum(1))
            vg = np.stack(vg, 1)
            self.last_valgus = vg
            win = p0 & (self.t > 0.3)
            win2 = p2 | td
            wt = np.where(win, 1.0, np.where(win2, 0.5, 0.0))
            r['kv_knee'] = -ws * wt * np.minimum((np.maximum(vg - 0.02, 0) / 0.04) ** 2, 4.0).sum(1)
            r['kv_align'] = ws * KV_POS * 0.15 * wt * np.exp(-(np.maximum(vg, 0) / 0.03) ** 2).sum(1)
            fx2 = np.stack([self.s('left_foot_x'), self.s('right_foot_x')], 1)[:, :, :2]
            sw2 = (fx2 * lyv[:, None, :2]).sum(2)
            r['kv_fyaw'] = -ws * KV_YAW * 3.0 * wt * (sw2 ** 2).sum(1)
            hy = np.stack([ql[:, 2], -ql[:, 8]], 1)
            r['kv_hyaw'] = -ws * KV_YAW * 1.0 * wt * (hy ** 2).sum(1)
        if V6:
            self.land_lr = np.where(td[:, None, None], feet[:, :, :2], self.land_lr)
            r['stand_sym'] = np.where(p2, -0.5 * np.abs(stag), 0)
            mv = np.linalg.norm(feet[:, :, :2] - self.land_lr, axis=2).max(1)
            r['step2'] = np.where(p2, -2.0 * np.maximum(mv - 0.05, 0), 0)
        self.q_to = np.where(to[:, None], ql, self.q_to)
        land_info = dict(td=td.copy(), dist=dist.copy(), e_td=e_td.copy(), off_act=off_act.copy(),
                         to=to.copy(), stag=stag.copy(), on_tgt=on_tgt.copy())
        land_err = np.linalg.norm((com - self.pred_land)[:, :2], axis=1)
        self.phase = np.where(to, 1, np.where(td, 2, self.phase)); self.tph = np.where(to | td, 0.0, self.tph)
        # ---------------- termination
        zmin = np.where(self.phase == 0, 0.38 + self.z_start,
                        np.where(self.phase == 1, 0.22 + np.minimum(self.z_start, self.z_land),
                                 0.38 + self.z_land))
        tlim = np.where(self.phase == 1, 9.0, np.where((self.phase == 2) & (self.tph < 0.5), 0.8, 0.6))
        fell = (tilt > tlim) | (com[:, 2] < zmin) | bad
        timeout0 = (self.phase == 0) & (self.t > 1.6)
        long_fly = (self.phase == 1) & (self.tph > 1.2)
        term = fell | timeout0 | long_fly
        success_trunc = (self.phase == 2) & (self.tph >= 2.0) & on_tgt
        trunc = success_trunc | (self.t >= self.ep_max)
        # fouls
        foul = np.zeros(n, bool); kind = np.zeros(n, int)
        if RULES:
            cs = tch.max(2) > 1.0
            relanded = np.zeros(cs.shape[0], bool); run = self.air_run.copy()
            for j in range(cs.shape[1]):
                relanded |= cs[:, j] & (run >= 4); run = np.where(cs[:, j], 0, run + 1)
            self.air_run = np.where(to | (ph != 0), 0, run)
            disp = np.linalg.norm(feet[:, :, :2] - self.feet0_lr, axis=2).max(1)
            shuffle = (ph == 0) & (relanded | ((disp > 0.10) & cs[:, -1]))
            foul = foul | shuffle; kind = np.where(shuffle, 1, kind)
            r['hop2'] = np.where(p2 & ~contact, -1.0, 0)
            if RULES >= 2:
                run2 = self.air2.copy(); hop = np.zeros(cs.shape[0], bool)
                for j in range(cs.shape[1]):
                    run2 = np.where(cs[:, j], 0, run2 + 1); hop |= run2 >= 4
                self.air2 = np.where(ph == 2, run2, 0)
                hopf = (ph == 2) & hop
                foul = foul | hopf; kind = np.where(hopf, 2, kind)
            if V6:
                stg = td & (np.abs(stag) > self.stag_lim)
                foul = foul | stg; kind = np.where(stg, 3, kind)
        # step-specific fouls
        shortf = short
        foul = foul | shortf; kind = np.where(shortf, 4, kind)
        # hitting the face / hanging off, once a jump is underway (ignore pre-takeoff face contact? no: running into the box is a foul)
        edge_go = edge & ((ph == 1) | (ph == 2) | ((ph == 0) & (self.t > 0.45) & contact & (fmid[:, 0] > self.feet0[:, 0] + 0.12)))
        foul = foul | edge_go; kind = np.where(edge_go, 5, kind)
        # landed on the wrong surface (or left the target after a good touchdown)
        wrong = ((td & ~on_tgt) | (p2 & ~on_tgt & contact))
        foul = foul | wrong; kind = np.where(wrong, 6, kind)
        fell = fell | foul; term = term | foul
        self.last_foul = foul; self.foul_kind = kind
        rew = sum(r.values()) + np.where(fell, -5.0, 0) + np.where(timeout0, -3.0, 0)
        self.prev_v = v.copy(); self.prev_L = L.copy(); self.last_a = a.copy()
        info = {k: v_ for k, v_ in r.items()}
        info.update(Fpk=Fpk, arm=arm, loaded=loaded, land_err=land_err, phase=ph, fell=fell,
                    success=success_trunc & ~fell, foul_kind=kind, H=self.H, mode=self.mode, **land_info)
        return rew.astype(np.float32), term, trunc & ~term, info
