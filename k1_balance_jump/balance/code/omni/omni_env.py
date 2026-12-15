"""Stage 1e: omni-directional (backward / sideways / diagonal) stepping skill, started from F1 weights.

Reference (IK-built, legkin.LegFK.ik_shift, read-only import): F1's v = 0 stepping-in-place reference (phase clock,
contact schedule, swing height unchanged) + a per-foot sawtooth displacement of the foot in the pelvis frame:
  stance: foot moves at -v relative to the pelvis (touchdown at +A/2, lift-off at -A/2), swing: smooth return.
  A = v * T_stance.  Grid over (vx, vy) x phase, joint deltas solved once by damped-LS IK and cached.
Command: heading-frame velocity (vx_c, vy_c); ramped reference (vxr, vyr) at 0.6 m/s^2.
Reward: F1's reward with its forward-speed term replaced by an omni velocity term on 0.5 s averaged velocity, plus a
symmetric speed-error penalty (no slowing down to save power). Observation: F1's 81 + [vx_c, vy_c, vxr, vyr].
Maker torque limits (MAKER_LIM=1) as stage 1b.  Time-based re-stance off (RS_MAX=0).
"""
import os, sys
import numpy as np
SRC = '/workspace/k1-mp-ecowalk-public/k1_mp_gait56_ankle_spring'
sys.path.insert(0, SRC); sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/jump/code')
import motor
if os.environ.get('MAKER_LIM', '1') == '1':
    from maker_lim import motor_limit_maker
    motor.motor_limit = motor_limit_maker
from k1env_walk4 import K1Walk4Batch
from legkin import LegFK

HERE = os.path.dirname(os.path.abspath(__file__))
NADD_O = 4
ADD_SIGN_O = np.array([1, -1, 1, -1], float)
VX_G = np.round(np.arange(-0.35, 0.351, 0.05), 3)
VY_G = np.round(np.arange(-0.25, 0.251, 0.05), 3)
ACC_O = float(os.environ.get('OM_ACC', '0.6'))
W_OV = float(os.environ.get('OM_WV', '0.5'))
W_OE = float(os.environ.get('OM_WE', '2.0'))
K_OV = float(os.environ.get('OM_KV', '40'))
OM_WY = float(os.environ.get('OM_WY', '1.0'))   # weight of the lateral velocity error
TC_OM = float(os.environ.get('OM_TC', '0.95'))   # omni step cycle [s] (F1 in-place: 1.38 s)


def build_grid(base, m, path):
    if os.path.exists(path):
        L = np.load(path); return L['dq'], L['dp']
    fk = LegFK(m)
    q0 = base.q[0][:, :12].astype(float)            # (M,12) v = 0 reference legs
    c0 = base.contact[0]                             # (M,2,2)
    M = q0.shape[0]; Tc = float(base.Tc[0])
    st = (c0 > 0.5).any(2)                           # (M,2) stance per foot
    s = np.zeros((M, 2))
    for k in range(2):
        on = st[:, k]
        td = [i for i in range(M) if on[i] and not on[i - 1]][0]
        idx = [(td + j) % M for j in range(M)]
        Ns = int(on.sum()); Nw = M - Ns
        for j, i in enumerate(idx):
            s[i, k] = 0.5 - j / Ns if j < Ns else -0.5 + (1 - np.cos(np.pi * (j - Ns + 1) / Nw)) / 2
    Tst = st.mean(0) * TC_OM                            # stance time per foot
    dq = np.zeros((len(VX_G), len(VY_G), M, 12)); dp = np.zeros((len(VX_G), len(VY_G), M, 2, 3))
    for a, vx in enumerate(VX_G):
        for b, vy in enumerate(VY_G):
            for k, side in enumerate(('left', 'right')):
                d = np.zeros((M, 3)); d[:, 0] = s[:, k] * vx * Tst[k]; d[:, 1] = s[:, k] * vy * Tst[k]
                q, _ = fk.ik_shift(side, q0[:, 6 * k:6 * k + 6], d, np.zeros(M), iters=4)
                dq[a, b, :, 6 * k:6 * k + 6] = q; dp[a, b, :, k] = d
    np.savez(path, dq=dq, dp=dp, s=s, Tst=Tst)
    return dq, dp


class OmniLib:
    """wraps the F1 RefLib; sample() adds the IK foot displacement for the env's current (vxr, vyr)"""
    def __init__(self, base, env, dq, dp):
        self.base, self.env, self.dq, self.dp = base, env, dq, dp
        self.M = dq.shape[2]

    def __getattr__(self, k):
        return getattr(self.base, k)

    def T(self, v):
        return self.base.T(v)

    def shift(self, ph, vx, vy):
        u = np.interp(vx, VX_G, np.arange(len(VX_G))); w = np.interp(vy, VY_G, np.arange(len(VY_G)))
        a0 = np.clip(np.floor(u).astype(int), 0, len(VX_G) - 2); b0 = np.clip(np.floor(w).astype(int), 0, len(VY_G) - 2)
        fa = u - a0; fb = w - b0
        f = ph * self.M; i0 = np.floor(f).astype(int) % self.M; i1 = (i0 + 1) % self.M; fp = f - np.floor(f)
        out = []
        for A in (self.dq, self.dp):
            sh = (-1,) + (1,) * (A.ndim - 3)
            def at(aa, bb):
                return A[aa, bb, i0] * (1 - fp.reshape(sh)) + A[aa, bb, i1] * fp.reshape(sh)
            r = (at(a0, b0) * ((1 - fa) * (1 - fb)).reshape(sh) + at(a0 + 1, b0) * (fa * (1 - fb)).reshape(sh)
                 + at(a0, b0 + 1) * ((1 - fa) * fb).reshape(sh) + at(a0 + 1, b0 + 1) * (fa * fb).reshape(sh))
            out.append(r)
        return out

    def sample(self, ph, v):
        r = self.base.sample(ph, v)
        e = self.env
        if not getattr(e, '_om', False) or np.shape(ph)[0] != e.n:
            return r
        k = np.clip(1.0 - np.asarray(v) / 0.3, 0, 1) * e.om_on
        dq, dp = self.shift(ph, e.vxr, e.vyr)
        r = dict(r); r['q'] = r['q'].copy(); r['q'][:, :12] += k[:, None] * dq
        r['ank'] = r['ank'] + k[:, None, None] * dp
        return r


class OmniBatch(K1Walk4Batch):
    def __init__(self, n, **kw):
        self._om = False
        super().__init__(n, **kw)
        dq, dp = build_grid(self.lib, self.m, os.path.join(HERE, f'omni_grid_T{TC_OM:.2f}.npz'))
        self.lib = OmniLib(self.lib, self, dq, dp)
        self.vx_c = np.zeros(n); self.vy_c = np.zeros(n); self.vxr = np.zeros(n); self.vyr = np.zeros(n)
        self.om_on = np.ones(n)
        self.ve = np.zeros((n, 2)); self.vte = np.zeros((n, 2))
        self.cmd_fixed = None           # eval: callable(t_sec) -> (vx, vy) or None (= stop)
        self._om = True
        self.reset(np.arange(n))

    def reset(self, ids):
        super().reset(ids)
        if not getattr(self, '_om', False) or len(ids) == 0:
            return
        ids = np.asarray(ids)
        self.v_cmd[ids] = 0.0; self.w_cmd[ids] = 0.0; self.brake[ids] = 0.0
        self.vxr[ids] = 0; self.vyr[ids] = 0; self.ve[ids] = 0; self.vte[ids] = 0
        for i in ids:
            self._new_cmd(i)
        self.next_evt[ids] = self.t[ids] + self.rng.integers(25, 150, len(ids))

    def _new_cmd(self, i):
        u = self.rng.random(); sg = self.rng.choice([-1.0, 1.0])
        if u < 0.30:   vx, vy = self.rng.uniform(-0.35, -0.05), 0.0
        elif u < 0.60: vx, vy = 0.0, sg * self.rng.uniform(0.05, 0.25)
        elif u < 0.85: vx, vy = self.rng.uniform(-0.35, 0.2), sg * self.rng.uniform(0.05, 0.25)
        else:          vx, vy = 0.0, 0.0
        self.vx_c[i] = vx; self.vy_c[i] = vy

    def _schedule(self):
        if self.cmd_fixed is not None:
            c = self.cmd_fixed(self.t[0] / self.CTRL_HZ)
            if c is None:
                self.cmd[:] = 0.0; self.vx_c[:] = 0; self.vy_c[:] = 0
            else:
                self.cmd[:] = 1.0; self.vx_c[:] = c[0]; self.vy_c[:] = c[1]
            self.v_cmd[:] = 0; self.w_cmd[:] = 0
            return
        ev = self.t >= self.next_evt
        for i in np.where(ev)[0]:
            if self.cmd[i] > 0.5 and self.rng.random() < float(os.environ.get('OM_PSTOP', '0.25')):
                self.cmd[i] = 0.0; self.vx_c[i] = 0; self.vy_c[i] = 0
            else:
                self.cmd[i] = 1.0; self._new_cmd(i)
            self.v_cmd[i] = 0.0; self.w_cmd[i] = 0.0
            self.next_evt[i] = self.t[i] + self.rng.integers(75, 250)

    def _rate_mult(self, Tv):
        return super()._rate_mult(Tv) * (Tv / TC_OM if getattr(self, '_om', False) else 1.0) ** (self.om_on if getattr(self, '_om', False) else 0)

    def _close_ok(self, settled, walking):
        ok = super()._close_ok(settled, walking)
        return ok & (np.abs(self.vxr) < 0.03) & (np.abs(self.vyr) < 0.03)

    def obs(self):
        oa, oc = super().obs()
        if not getattr(self, '_om', False):
            return oa, oc
        ex = np.stack([self.vx_c / 0.3, self.vy_c / 0.2, self.vxr / 0.3, self.vyr / 0.2], 1).astype(np.float32)
        na = oa.shape[1]
        return np.concatenate([oa, ex], 1), np.concatenate([oc[:, :na], ex, oc[:, na:]], 1)

    def step(self, a):
        # ramp the omni reference (before the parent step samples the library)
        walking = self.cmd > 0.5
        tx = np.where(walking, self.vx_c, 0.0); ty = np.where(walking, self.vy_c, 0.0)
        d = ACC_O / self.CTRL_HZ
        self.vxr = np.where(self.alpha > 0, self.vxr + np.clip(tx - self.vxr, -d, d), 0.0)
        self.vyr = np.where(self.alpha > 0, self.vyr + np.clip(ty - self.vyr, -d, d), 0.0)
        rew, term, trunc, info = super().step(a)
        # omni velocity term replaces F1's forward-speed term
        vw = self.qvel()[:, 0:2]; c, s_ = np.cos(self.yaw_t), np.sin(self.yaw_t)
        v = np.stack([c * vw[:, 0] + s_ * vw[:, 1], -s_ * vw[:, 0] + c * vw[:, 1]], 1)
        vt = self.alpha[:, None] * np.stack([self.vxr, self.vyr], 1)
        k = 1.0 / (0.5 * self.CTRL_HZ); rs = (self.t <= 1)[:, None]
        self.ve = np.where(rs, v, self.ve + k * (v - self.ve)); self.vte = np.where(rs, vt, self.vte + k * (vt - self.vte))
        dv_ = self.ve - self.vte; err = np.sqrt(dv_[:, 0] ** 2 + (OM_WY * dv_[:, 1]) ** 2)
        r_o = np.exp(-K_OV * err ** 2)
        pen = np.clip(err - 0.03, 0, None) * (self.alpha > 0.9)
        rew = rew - self.w_vel * info['r_vel'] + W_OV * r_o - W_OE * pen
        info.update(r_om=r_o, om_err=err, vxm=self.ve[:, 0], vym=self.ve[:, 1],
                    vxt=self.vte[:, 0], vyt=self.vte[:, 1])
        return rew.astype(np.float32), term, trunc, info
