"""Stage 1b: CoM-command balance on top of walking policy F1 (best/walk_cand_Qup075_it100.pt).

Read-only use of the public repo (k1_mp_gait56_ankle_spring): K1Walk4Batch is subclassed here, nothing is edited.
  * maker torque caps: motor.motor_limit (used by MotorRollout every physics step) is replaced at runtime by
    jump/maker_lim.motor_limit_maker (QC080 72.6 Nm, QC060 30 Nm, same torque-speed curve shape) when MAKER_LIM=1.
  * command = CoM target position p* (world xy) + target velocity v* (forward walking 0..vmax, shifts fwd/lateral, stand).
  * gait trigger (theory rule, env side): F1's gait (cmd / v_cmd) is switched on when the CoM target moves or is far
    (|e| > 6/4 cm) or the instantaneous capture point (ICP = c + v/w0) leaves the support area; F1 v_cmd =
    clip(v*_fwd + K_E e_fwd, 0, 1.65). Stepping is held 1 s after the last need, then F1's own stop rule closes the legs.
  * new observations (17, appended, zero-initialised weights so F1 behaviour is unchanged at the start):
    e (heading frame), v*, CoM velocity, ICP - CoM, ICP - feet midpoint, GRF-CoM moment-arm vector (dL/dt)/|F|,
    angular momentum about the CoM, need-step flag, hold timer.
  * extra rewards: CoM position + velocity tracking, foot placement at the ICP when recovering, small moment arm,
    fall penalty.  F1's own rewards (speed tracking of its v_ref, posture, energy, ...) are unchanged.
  * random pushes (instantaneous root dv, the same convention as eval_walk_push.py / balance_env), curriculum push_max.
"""
import os, sys
import numpy as np, mujoco
SRC = '/workspace/k1-mp-ecowalk-public/k1_mp_gait56_ankle_spring'
sys.path.insert(0, SRC); sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/jump/code')
# (no chdir: the walk env loads its data files via absolute HERE paths)
import motor
if os.environ.get('MAKER_LIM', '1') == '1':
    from maker_lim import motor_limit_maker, MAKER_TLIM
    motor.motor_limit = motor_limit_maker
from k1env_walk4 import K1Walk4Batch
from k1env import DEFAULT_POSE

G = 9.81
NADD = 17
W_CP = float(os.environ.get('BW_CP', '0.4'))
W_CV = float(os.environ.get('BW_CV', '0.3'))
W_ST = float(os.environ.get('BW_ST', '0.5'))
W_ARM = float(os.environ.get('BW_ARM', '0.05'))
W_FALL = float(os.environ.get('BW_FALL', '3.0'))
K_E = float(os.environ.get('BAL_KE', '1.0'))
HOLD = float(os.environ.get('BAL_HOLD', '1.0'))
TRIG = int(os.environ.get('BAL_TRIG', '1'))
BOOST = int(os.environ.get('BAL_BOOST', '0'))       # recovery: start the gait at once with the right leg first
BPH = float(os.environ.get('BAL_BPH', '0.10')); BRATE = float(os.environ.get('BAL_BRATE', '0.2'))
RMULT = float(os.environ.get('BAL_RMULT', '1.0'))  # recovery: step-rate multiplier
PBACK = float(os.environ.get('BAL_PBACK', '0'))
ICPFF = float(os.environ.get('BAL_ICPFF', '0'))      # capture-step feed-forward gain (0 = off)


def quat_mat(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)
# mirror signs of the 17 added inputs (heading frame: forward, lateral; pseudo-vectors flip x and z)
ADD_SIGN = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1, 1, 1], float)


class F1BalBatch(K1Walk4Batch):
    def __init__(self, n, vmax=0.5, push_max=0.4, pushes=True, **kw):
        self._bal = False
        self.vmax = vmax; self.push_max = push_max; self.bal_pushes = pushes
        self.cmd_fixed = None            # eval: callable(t_sec) -> (v_fwd, v_lat) or None
        super().__init__(n, **kw)
        m = self.m
        self.M = float(m.body_subtreemass[1])
        self._d = mujoco.MjData(m)
        self.c = np.zeros((n, 3)); self.vc = np.zeros((n, 3)); self.L = np.zeros((n, 3))
        self.arm = np.zeros(n); self.armv = np.zeros((n, 2))
        self.p_tgt = np.zeros((n, 2)); self.v_tgt = np.zeros((n, 2)); self.hd = np.zeros(n)
        self.seg_end = np.zeros(n); self.next_push = np.zeros(n); self.hold = np.zeros(n)
        self.need = np.zeros(n, bool); self.icp_out = np.zeros(n, bool); self.rec_t = np.zeros(n)
        self.unl2 = np.zeros((n, 2)); self.prev_load = np.zeros((n, 2), bool)
        self.pushed = np.zeros(n); self.n_push = np.zeros(n); self.nstep = np.zeros(n)
        self.td_log = []                 # eval: (robot, t, foot, dx, dy) heading-frame foot - (ICP target)
        self.log_td = False
        self._bal = True
        self.reset(np.arange(n))

    # ---------------- CoM / ICP ----------------
    def _com(self, ids):
        m, d = self.m, self._d
        nq, nv = m.nq, m.nv
        c = np.zeros((len(ids), 3)); v = np.zeros((len(ids), 3)); L = np.zeros((len(ids), 3))
        for j, i in enumerate(ids):
            d.qpos[:] = self.state[i, 1:1 + nq]; d.qvel[:] = self.state[i, 1 + nq:1 + nq + nv]
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_comVel(m, d); mujoco.mj_subtreeVel(m, d)
            c[j] = d.subtree_com[1]; v[j] = d.subtree_linvel[1]; L[j] = d.subtree_angmom[1]
        return c, v, L

    def feet(self):
        return np.stack([self.s('left_foot_pos'), self.s('right_foot_pos')], 1)

    def icp(self):
        w0 = np.sqrt(G / np.maximum(self.c[:, 2], 0.3))
        return self.c[:, :2] + self.vc[:, :2] / w0[:, None]

    def _rot(self, v, yaw):          # world xy -> frame with heading yaw
        cy, sy = np.cos(yaw), np.sin(yaw)
        return np.stack([cy * v[..., 0] + sy * v[..., 1], -sy * v[..., 0] + cy * v[..., 1]], -1)

    def _support(self):
        """ICP relative to the feet midpoint (heading frame) and whether it is outside the support area"""
        f = self.feet()[:, :, :2]; mid = f.mean(1)
        yaw = self.yaw()
        r = self._rot(self.icp() - mid, yaw)
        half = np.abs(self._rot(f[:, 0] - f[:, 1], yaw)[:, 1]) / 2
        out = (r[:, 0] > 0.10) | (r[:, 0] < -0.06) | (np.abs(r[:, 1]) > half + 0.04)
        return r, out

    # ---------------- reset / commands ----------------
    def reset(self, ids):
        super().reset(ids)
        if not getattr(self, '_bal', False) or len(ids) == 0:
            return
        ids = np.asarray(ids)
        c, v, L = self._com(ids)
        self.c[ids], self.vc[ids], self.L[ids] = c, v, L
        self.hd[ids] = self.yaw_t[ids]
        self.p_tgt[ids] = c[:, :2]
        walk = self.alpha[ids] > 0.5
        hv = np.stack([np.cos(self.hd[ids]), np.sin(self.hd[ids])], 1)
        self.v_tgt[ids] = np.where(walk[:, None], hv * self.v_cmd[ids, None], 0.0)
        self.seg_end[ids] = self.rng.uniform(2, 4, len(ids))
        self.next_push[ids] = self.rng.uniform(1.0, 3.0, len(ids))
        self.hold[ids] = np.where(walk, HOLD, 0.0); self.rec_t[ids] = 0
        self.w_cmd[ids] = 0.0; self.brake[ids] = 0.0
        self.unl2[ids] = 0; self.prev_load[ids] = True; self.pushed[ids] = 0; self.n_push[ids] = 0; self.nstep[ids] = 0

    def _new_seg(self, i):
        u = self.rng.random()
        hv = np.array([np.cos(self.hd[i]), np.sin(self.hd[i])]); lv = np.array([-hv[1], hv[0]])
        if u < 0.35:                                  # stand at the current target
            self.v_tgt[i] = 0
        elif u < 0.70:                                # forward walking (20 % of them faster, keeps F1's range)
            vm = self.vmax if self.rng.random() < 0.8 else 1.0
            self.v_tgt[i] = hv * self.rng.uniform(0.1, max(vm, 0.15))
        elif u < 0.85:                                # forward CoM shift
            self.v_tgt[i] = 0; self.p_tgt[i] = self.c[i, :2] + hv * self.rng.uniform(0.1, 0.3)
        else:                                         # lateral CoM shift
            self.v_tgt[i] = 0; self.p_tgt[i] = self.c[i, :2] + lv * self.rng.choice([-1, 1]) * self.rng.uniform(0.05, 0.15)
        self.seg_end[i] = self.t[i] / self.CTRL_HZ + self.rng.uniform(2, 4)

    def _schedule(self):
        if not getattr(self, '_bal', False):
            return
        ts = self.t / self.CTRL_HZ
        if self.cmd_fixed is not None:
            vf, vl = self.cmd_fixed(ts[0])
            hv = np.stack([np.cos(self.hd), np.sin(self.hd)], 1); lv = np.stack([-hv[:, 1], hv[:, 0]], 1)
            self.v_tgt = hv * vf + lv * vl
        else:
            for i in np.where(ts >= self.seg_end)[0]:
                self._new_seg(i)
        self.p_tgt += self.v_tgt / self.CTRL_HZ
        d = self.p_tgt - self.c[:, :2]; dn = np.linalg.norm(d, axis=1)            # leash 0.4 m
        k = dn > 0.4
        self.p_tgt[k] = self.c[k, :2] + d[k] / dn[k, None] * 0.4
        e = self._rot(self.p_tgt - self.c[:, :2], self.hd)
        vh = self._rot(self.v_tgt, self.hd)
        _, out = self._support()
        self.icp_out = out
        self.rec_t = np.where(out, 1.0, np.maximum(self.rec_t - 1.0 / self.CTRL_HZ, 0))
        if TRIG == 2:     # F1 cannot walk backwards and drifts forward while stepping: no stepping for a target behind the CoM
            self.need = (np.linalg.norm(self.v_tgt, axis=1) > 0.05) | (e[:, 0] > 0.06) | ((np.abs(e[:, 1]) > 0.04) & (e[:, 0] > -0.08)) | out
        else:
            self.need = (np.linalg.norm(self.v_tgt, axis=1) > 0.05) | (np.abs(e[:, 0]) > 0.06) | (np.abs(e[:, 1]) > 0.04) | out
        self.hold = np.where(self.need, HOLD, np.maximum(self.hold - 1.0 / self.CTRL_HZ, 0))
        go = self.hold > 0
        if BOOST:
            r_mid, _ = self._support()
            st = out & (self.alpha <= 0.0)
            self.ph = np.where(st, np.where(r_mid[:, 1] >= 0, BPH, BPH + 0.5), self.ph)      # leg on the falling side swings first
            self.alpha = np.where(out, np.minimum(1.0, self.alpha + BRATE), self.alpha)
        # F1 re-stance (feet re-placement) only while no stepping is needed
        if self.RESTANCE:
            busy = self.restance_update(~go | (self.rs > 0))
            go = go & ~busy
        self.cmd = np.where(go, 1.0, np.where(self.rs > 0, self.cmd, 0.0))
        self.v_cmd = np.where(go, np.clip(vh[:, 0] + K_E * e[:, 0], 0.0, 1.65), np.where(self.rs > 0, self.v_cmd, 0.0))
        self.w_cmd[:] = 0.0; self.yaw_t = np.where(go, self.hd, self.yaw_t)
        self.brake[:] = 0.0

    def _rate_mult(self, Tv):
        r = super()._rate_mult(Tv)
        if RMULT != 1.0 and getattr(self, '_bal', False):
            r = r * np.where(self.rec_t > 0, RMULT, 1.0)
        return r

    # ---------------- capture-step feed-forward ----------------
    def _extra_targets(self, tgt, a):
        super()._extra_targets(tgt, a)
        if ICPFF <= 0 or not getattr(self, '_bal', False):
            return
        if not hasattr(self, 'corr2'):
            self.corr2 = np.zeros((self.n, 12))
        c = self.lib.sample(self.ph, self.v_lib)['contact']
        act = (self.rec_t > 0) & (self.alpha > 0.5)
        want = self.corr2.copy(); swm = np.zeros((self.n, 12), bool)
        q12 = self.qpos()[:, self.qadr[:12]]
        Rp = quat_mat(self.qpos()[:, 3:7]); pp = self.qpos()[:, 0:3]
        for side, k0, o0 in (('left', 0, 6), ('right', 6, 0)):
            sw = ~(c[:, 0 if side == 'left' else 1] > 0.5).any(1) & act
            if not sw.any():
                continue
            i = np.where(sw)[0]
            po, Ro = self.legfk.fk('right' if side == 'left' else 'left', q12[i, o0:o0 + 6])   # stance foot, pelvis frame
            ps, _ = self.legfk.fk(side, tgt[i, k0:k0 + 6])                                     # swing target, pelvis frame
            icp_w = np.c_[self.icp()[i], np.zeros(len(i))]
            st_w = pp[i] + np.einsum('nij,nj->ni', Rp[i], po)
            icp_w[:, 2] = st_w[:, 2]
            icp_p = np.einsum('nji,nj->ni', Rp[i], icp_w - pp[i])                               # ICP in pelvis frame
            sg = 1.0 if side == 'left' else -1.0
            des = icp_p - po
            des[:, 1] += sg * self.sep0 / 2                                                       # ICP between the feet
            des[:, 1] = sg * np.maximum(sg * des[:, 1], 0.6 * self.sep0)                          # never cross over
            cur = ps - po
            sx = np.clip(ICPFF * (des[:, 0] - cur[:, 0]), -0.20, 0.20); sy = np.clip(ICPFF * (des[:, 1] - cur[:, 1]), -0.12, 0.12)
            dp = np.stack([sx, sy, np.zeros(len(i))], 1)
            dq, _ = self.legfk.ik_shift(side, tgt[i, k0:k0 + 6], dp, np.zeros(len(i)))
            want[i, k0:k0 + 6] = np.clip(dq, -0.5, 0.5); swm[i, k0:k0 + 6] = True
        # swing leg: move toward the capture target; stance leg: keep the landed correction while recovering, else fade
        keep = (self.alpha > 0.5)[:, None] & ((self.rec_t > 0) | (self.hold > 0))[:, None]
        self.corr2 = np.where(swm, self.corr2 + 0.3 * (want - self.corr2), np.where(keep, self.corr2, 0.95 * self.corr2))
        tgt[:, :12] += self.corr2

    # ---------------- observation ----------------
    def obs(self):
        oa, oc = super().obs()
        if not getattr(self, '_bal', False):
            return oa, oc
        yaw = self.yaw()
        e = self._rot(self.p_tgt - self.c[:, :2], yaw)
        r_mid, _ = self._support()
        ex = np.concatenate([np.clip(e / 0.2, -3, 3), self._rot(self.v_tgt, yaw) / 0.5, self._rot(self.vc[:, :2], yaw) / 0.5,
                             np.clip(self._rot(self.icp() - self.c[:, :2], yaw) / 0.2, -3, 3), np.clip(r_mid / 0.2, -3, 3),
                             np.clip(self.armv / 0.05, -4, 4), np.clip(self._rot3(self.L, yaw) / 2.0, -3, 3),
                             self.need[:, None].astype(float), self.hold[:, None] / HOLD], 1).astype(np.float32)
        na = oa.shape[1]
        return np.concatenate([oa, ex], 1), np.concatenate([oc[:, :na], ex, oc[:, na:]], 1)

    def _rot3(self, v, yaw):
        return np.concatenate([self._rot(v[:, :2], yaw), v[:, 2:3]], 1)

    # ---------------- step ----------------
    def apply_push(self, ids, dv):
        vo = 1 + self.m.nq
        self.state[ids, vo:vo + 2] += dv
        self.pushed[ids] = self.t[ids] / self.CTRL_HZ; self.n_push[ids] += 1

    def step(self, a):
        n = self.n
        if self.bal_pushes:
            ts = self.t / self.CTRL_HZ
            hit = np.where(ts >= self.next_push)[0]
            if len(hit):
                k = len(hit); pm = self.push_max
                mag = np.where(self.rng.random(k) < 0.5, pm * self.rng.uniform(0.6, 1.0, k), pm * self.rng.uniform(0, 1, k))
                ang = self.rng.uniform(-np.pi, np.pi, k)
                bk = self.rng.random(k) < PBACK                                    # extra backward pushes (hardest case)
                ang = np.where(bk, self.hd[hit] + np.pi + self.rng.uniform(-0.5, 0.5, k), ang)
                mag = np.where(bk, self.rng.uniform(0.15, max(0.6, 0.75 * pm), k), mag)
                self.apply_push(hit, np.stack([np.cos(ang), np.sin(ang)], 1) * mag[:, None])
                self.next_push[hit] = ts[hit] + self.rng.uniform(1.5, 4.0, k)
        vc0, L0 = self.vc.copy(), self.L.copy()
        rec_t = self.rec_t.copy(); icp_prev = self.icp()
        rew, term, trunc, info = super().step(a)
        ids = np.arange(n)
        self.c, self.vc, self.L = self._com(ids)
        F = self.M * ((self.vc - vc0) * self.CTRL_HZ + np.array([0, 0, G]))
        Mo = (self.L - L0) * self.CTRL_HZ
        Fn = np.maximum(np.linalg.norm(F, axis=1), 0.2 * self.M * G)
        self.armv = self._rot(Mo[:, :2], self.yaw()) / Fn[:, None]
        self.arm = np.linalg.norm(Mo[:, :2], axis=1) / Fn
        # tracking (heading frame of the command)
        e = self._rot(self.p_tgt - self.c[:, :2], self.hd)
        dv = self.vc[:, :2] - self.v_tgt
        r_cp = np.exp(-(e ** 2).sum(1) / 0.02); r_cv = np.exp(-(dv ** 2).sum(1) / 0.04)
        # touchdowns: foot loaded after >= 0.1 s unloaded
        touch = np.stack([sum(self.s(f'{s}_{p}_touch')[:, 0] for p in ('heel', 'meta', 'toe')) for s in ('left', 'right')], 1)
        load = touch > 20.0
        td = load & (self.unl2 >= 0.1 * self.CTRL_HZ)
        self.unl2 = np.where(load, 0, self.unl2 + 1)
        self.nstep += td.sum(1)
        r_st = np.zeros(n)
        if td.any():
            f = self.feet()[:, :, :2]
            for i, j in zip(*np.where(td)):
                side = 1.0 if j == 0 else -1.0
                d_h = self._rot((f[i, j] - icp_prev[i])[None], self.yaw()[i:i + 1])[0] - np.array([0.0, side * 0.055])
                if rec_t[i] > 0:          # stepping to recover (ICP was outside the support within the last 1 s)
                    r_st[i] += np.exp(-(d_h ** 2).sum() / 0.01)
                if self.log_td:
                    self.td_log.append((int(i), float(self.t[i] / self.CTRL_HZ), int(j), float(d_h[0]), float(d_h[1]), bool(rec_t[i] > 0)))
        ex = W_CP * r_cp + W_CV * r_cv + W_ST * r_st - W_ARM * np.clip(self.arm / 0.05, 0, 4) - W_FALL * term
        rew = rew + ex.astype(np.float32)
        info.update(r_cp=r_cp, r_cv=r_cv, r_st=r_st, arm=self.arm, en=np.linalg.norm(e, axis=1), need=self.need.astype(float),
                    icp_out=self.icp_out.astype(float), pmax=np.full(n, self.push_max), vmaxc=np.full(n, self.vmax),
                    sat=motor_sat(self))
        return rew, term, trunc, info


def motor_sat(env):
    s = getattr(env.roll, 'sat', None)
    return np.zeros(env.n) if s is None else s


def stand_all(env):
    """deterministic standing start for every robot (as Gait56.reset): default pose, gait off, heading = current yaw"""
    m = env.m; d = env.datas[0]
    for i in range(env.n):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = m.key_qpos[0]; d.qpos[env.qadr] = DEFAULT_POSE; d.qpos[2] = env.ref.z_stand + 0.002
        mujoco.mj_forward(m, d)
        st = np.zeros(env.nstate); mujoco.mj_getState(m, d, st, env.spec_state)
        env.state[i] = st; env.sdata[i] = d.sensordata
    for k in ('ph', 'alpha', 'cmd', 'v_cmd', 'v_ref', 'w_cmd', 'w_ref', 'brake'):
        getattr(env, k)[:] = 0
    env.yaw_t[:] = env.yaw(); env.t[:] = 0; env.last_a[:] = 0; env.last_a2[:] = 0
    env.kp_scale[:] = 1; env.kd_scale[:] = 1
    env.restance_cancel(np.arange(env.n))
    ids = np.arange(env.n)
    env.c, env.vc, env.L = env._com(ids)
    env.hd[:] = env.yaw_t; env.p_tgt[:] = env.c[:, :2]; env.v_tgt[:] = 0
    env.seg_end[:] = 1e9; env.next_push[:] = 1e9; env.hold[:] = 0; env.rec_t[:] = 0
    env.unl2[:] = 0; env.pushed[:] = 0; env.n_push[:] = 0; env.nstep[:] = 0
