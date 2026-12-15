"""Stage 2 catch step (runtime patch of F1OmniBatch / OmniLib; nothing in the repos is edited).
Fall predictor (pred_*.pt, features from feat.py) -> p_fall. Trigger when p_fall > CAT_THR and the ICP is outside the
support area (direction CAT_DIR: back | all), from standing or slow in-place stepping:
  - gait forced on (omni mode, in-place reference, vxr = 0), alpha = 1, phase set to lift-off of the catch leg
    (leg on the ICP's lateral side);
  - catch leg reference displaced by IK (legkin.ik_shift) by D: during its swing D rises smoothly to the predicted
    touchdown capture point  xi_td = p + (xi - p) exp(w0 T_rem)  (+ margin), |D| <= CAT_DMAX; D is frozen after 60 % of
    the swing; during the following stance D decays to 0 (pelvis is pulled over the catch foot), the other leg swings
    in place next to it. One gait cycle, then normal control.
env vars: CAT=1, CAT_PRED (path), CAT_THR 0.9, CAT_DIR back, CAT_DMAX 0.45, CAT_MARG 0.03, CAT_LAT 0.05 (max crossing)"""
import os, numpy as np, torch, torch.nn as nn
import f1omni_env as FO
import omni_env as OE
from feat import features
from legkin import LegFK
ON = os.environ.get('CAT', '0') == '1'
PRED = os.environ.get('CAT_PRED', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pred_mlp_H1.0.pt'))
THR = float(os.environ.get('CAT_THR', '0.9')); DIR = os.environ.get('CAT_DIR', 'back')
DMAX = float(os.environ.get('CAT_DMAX', '0.45')); MARG = float(os.environ.get('CAT_MARG', '0.03')); LAT = float(os.environ.get('CAT_LAT', '0.05'))
HAND = os.environ.get('HAND', '0') == '1'; HTHR = float(os.environ.get('HAND_THR', '0.98')); HREACH = float(os.environ.get('HAND_REACH', '0.35'))
HKF = float(os.environ.get('HAND_KF', '1')); HELB = float(os.environ.get('HAND_ELB', '0.35'))
HTILT = float(os.environ.get('HAND_TILT', '0.3')); HSQ = float(os.environ.get('HAND_SQ', '0'))
COBS = os.environ.get('CAT_OBS', '0') == '1'
RWIN = float(os.environ.get('CAT_RWIN', '1.05'))
TANY = os.environ.get('CAT_TRIGANY', '0') == '1'
HIPF = float(os.environ.get('CAT_HIPF', '0'))
STIFF = float(os.environ.get('CAT_STIFF', '0')); RESZ = float(os.environ.get('CAT_RESZ', '0'))
GAIN = float(os.environ.get('CAT_GAIN', '1.0')); POST = float(os.environ.get('CAT_POST', '0')); PKIC = float(os.environ.get('CAT_PKIC', '3.0'))
FREEZE = float(os.environ.get('CAT_FREEZE', '0.6')); DECAY = float(os.environ.get('CAT_DECAY', '1.0'))


def load_pred(path):
    d = torch.load(path, map_location='cpu', weights_only=False); h = d['hid']
    net = nn.Linear(21, 1) if h == 0 else nn.Sequential(nn.Linear(21, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
    net.load_state_dict(d['net']); net.eval(); mu = torch.tensor(d['mu']); sd = torch.tensor(d['sd'])
    def f(X):
        with torch.no_grad(): return torch.sigmoid(net((torch.from_numpy(np.nan_to_num(X)) - mu) / sd)[:, 0]).numpy()
    return f


def _sched_info(lib):
    c0 = lib.base.contact[0]; M = c0.shape[0]; st = (c0 > 0.5).any(2)
    lo = np.zeros(2); sw = np.zeros(2)
    for k in range(2):
        on = st[:, k]; lo[k] = [i for i in range(M) if on[i - 1] and not on[i]][0] / M; sw[k] = 1 - on.mean()
    return lo, sw


def install():
    if not (ON or HAND) or getattr(FO.F1OmniBatch, '_cat', False):
        return
    pf = load_pred(PRED)
    o_init, o_reset, o_sched, o_step, o_obs = FO.F1OmniBatch.__init__, FO.F1OmniBatch.reset, FO.F1OmniBatch._schedule, FO.F1OmniBatch.step, FO.F1OmniBatch.obs
    o_close = FO.F1OmniBatch._close_ok; o_sample = OE.OmniLib.sample

    def __init__(self, n, **kw):
        self.cat_on = np.zeros(n, bool); self.cat_leg = np.zeros(n, int); self.cat_u = np.zeros(n); self.cat_D = np.zeros((n, 2))
        self.cat_f0 = np.zeros((n, 2)); self.cat_p0 = np.zeros((n, 2)); self.cat_cool = np.zeros(n); self.p_fall = np.zeros(n)
        self.cat_n = np.zeros(n); self._cat_ph = np.zeros(n); self.cat_post = np.zeros(n)
        self.hand_on = np.zeros(n, bool); self.hand_dir = np.zeros((n, 2)); self.hand_n = np.zeros(n)
        o_init(self, n, **kw)
        self._fk = LegFK(self.m); self._lo, self._sw = _sched_info(self.lib)

    def reset(self, ids):
        o_reset(self, ids)
        if hasattr(self, 'cat_on') and len(ids):
            self.cat_on[ids] = False; self.cat_u[ids] = 0; self.cat_D[ids] = 0; self.cat_cool[ids] = 0; self.p_fall[ids] = 0; self.cat_n[ids] = 0; self.cat_post[ids] = 0; self.hand_on[ids] = False; self.hand_n[ids] = 0

    def _schedule(self):
        o_sched(self)
        if not hasattr(self, 'cat_on'):
            return
        self.p_fall = pf(features(self))
        r, out = self._support()
        if DIR == 'back':
            dok = (r[:, 0] < -0.06) & (-r[:, 0] > 0.7 * np.abs(r[:, 1]))
        elif DIR == 'nofront':
            dok = ~((r[:, 0] > 0.06) & (r[:, 0] > 0.7 * np.abs(r[:, 1])))
            THRS = float(os.environ.get('CAT_THRS', '0'))
            if THRS > 0:     # side falls: hand over to the catch skill only when the fall is nearly certain
                bk = (r[:, 0] < -0.06) & (-r[:, 0] > 0.7 * np.abs(r[:, 1]))
                dok = dok & (bk | (getattr(self, 'p_fall', np.zeros(self.n)) > THRS))
                if os.environ.get('CAT_SIDESTAND'): dok = dok & (bk | (self.alpha <= 0.05))
        elif DIR == 'none':
            dok = np.zeros(self.n, bool)
        else:
            dok = np.ones(self.n, bool)
        if HAND:     # protective hands: fall predicted and beyond what a step can catch -> arms toward the fall, latched
            _, g = self.base_frame(); tilt = np.linalg.norm(g[:, :2], axis=1)
            far = (np.linalg.norm(r, axis=1) > HREACH) | (tilt > HTILT)
            hon = ~self.hand_on & (self.p_fall > HTHR) & far
            if hon.any():
                d = self._rot(self.icp() - self.c[:, :2], self.yaw()); d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
                self.hand_dir[hon] = d[hon]; self.hand_n += hon
            self.hand_on = (self.hand_on | hon) & ~((tilt < 0.1) & (self.p_fall < 0.3))
        self.cat_cool = np.maximum(self.cat_cool - 1.0 / self.CTRL_HZ, 0)
        trig = ON & ~self.cat_on & (self.p_fall > THR) & out & dok & (self.cat_cool <= 0) & (TANY | (self.alpha <= 0.05) | (self.mode & (np.abs(self.vxr) < 0.15) & (self.v_ref < 0.1)))
        if os.environ.get('CAT_DBG') and (self.p_fall > THR).any(): print('dbg t', self.t[0], 'pf>thr', np.where(self.p_fall > THR)[0][:8], 'out', np.where(out & (self.p_fall > THR))[0][:8], 'dok', np.where(dok & out & (self.p_fall > THR))[0][:8], 'trig', np.where(trig)[0][:8], flush=True)
        if trig.any():
            leg = np.where(r[:, 1] >= 0, 0, 1)
            f = self.feet()[:, :, :2]
            self.cat_leg = np.where(trig, leg, self.cat_leg)
            self.cat_f0[trig] = f[trig, leg[trig]]; self.cat_p0[trig] = self.qpos()[trig, :2]
            self.ph = np.where(trig, (self._lo[self.cat_leg] - 0.005) % 1.0, self.ph)
            self.alpha = np.where(trig, 1.0, self.alpha)
            self.cat_u[trig] = 0; self.cat_D[trig] = 0; self.cat_on |= trig; self.cat_n += trig; self._cat_ph[trig] = self.ph[trig]
        self.cat_post = np.maximum(self.cat_post - 1.0 / self.CTRL_HZ, 0)
        pc = (self.cat_post > 0) & ~self.cat_on & (self.alpha > 0)
        if pc.any():     # after the catch: keep the omni skill with a capture command (no hand-over to forward F1)
            ic = self._rot(self.icp() - self.c[:, :2], self.hd)
            self.cmd = np.where(pc, 1.0, self.cmd); self.mode = self.mode | pc; self.om_on = self.mode.astype(float)
            self.vx_c = np.where(pc, np.clip(PKIC * ic[:, 0], FO.VXMIN, FO.VXMAX), self.vx_c)
            self.vy_c = np.where(pc, np.clip(PKIC * ic[:, 1], -FO.VYMAX, FO.VYMAX), self.vy_c); self.v_cmd = np.where(pc, 0.0, self.v_cmd)
        c = self.cat_on
        if c.any():
            self.cmd = np.where(c, 1.0, self.cmd); self.mode = self.mode | c; self.om_on = self.mode.astype(float)
            self.vx_c = np.where(c, 0.0, self.vx_c); self.vy_c = np.where(c, 0.0, self.vy_c); self.v_cmd = np.where(c, 0.0, self.v_cmd)
            # target update during the first FREEZE of the swing
            sw = self._sw[self.cat_leg]; tau = self.cat_u / sw
            upd = c & (tau < FREEZE)
            if upd.any():
                w0 = np.sqrt(9.81 / np.maximum(self.c[:, 2], 0.3))
                Trem = np.maximum(sw * (1 - tau), 0.0) * OE.TC_OM
                f = self.feet()[:, :, :2]; p = f[np.arange(self.n), 1 - self.cat_leg]
                xi = self.icp(); xtd = p + (xi - p) * np.exp(w0 * Trem)[:, None]
                dv = xtd - p; dn = np.linalg.norm(dv, axis=1, keepdims=True); xtd = xtd + dv / np.maximum(dn, 1e-6) * MARG
                nom = self.cat_f0 + (self.qpos()[:, :2] - self.cat_p0) + self.vc[:, :2] * Trem[:, None]
                D = self._rot(xtd - nom, self.yaw()) * GAIN
                D[:, 1] = np.where(self.cat_leg == 0, np.maximum(D[:, 1], -LAT), np.minimum(D[:, 1], LAT))
                dn = np.linalg.norm(D, axis=1, keepdims=True); D = D * np.minimum(1, DMAX / np.maximum(dn, 1e-6))
                self.cat_D = np.where(upd[:, None], D, self.cat_D)

    def _close_ok(self, settled, walking):
        ok = o_close(self, settled, walking)
        return ok & ~self.cat_on if hasattr(self, 'cat_on') else ok

    def step(self, a):
        if hasattr(self, 'cat_on'):
            self._cat_ph = self.ph.copy()
            if (STIFF or RESZ) and self.cat_on.any():
                a = a.copy(); ids = np.where(self.cat_on & (self.cat_u < self._sw[self.cat_leg] * RWIN))[0]
                for i in ids:
                    j0 = 6 * self.cat_leg[i]
                    if RESZ: a[i, j0:j0 + 6] *= (1 - RESZ)
                    if STIFF: a[i, 12 + j0:12 + j0 + 6] = np.maximum(a[i, 12 + j0:12 + j0 + 6], STIFF)
        out = o_step(self, a)
        if hasattr(self, 'cat_on'):
            dph = (self.ph - self._cat_ph) % 1.0
            self.cat_u = np.where(self.cat_on, self.cat_u + dph, 0.0)
            done = self.cat_on & (self.cat_u >= 0.995)
            self.cat_on &= ~done; self.cat_cool = np.where(done, 0.5, self.cat_cool); self.cat_post = np.where(done, POST, self.cat_post)
            out[3]['cat'] = self.cat_on.astype(float)
        return out

    def sample(self, ph, v):
        r = o_sample(self, ph, v)
        e = self.env
        if not hasattr(e, 'cat_on') or np.shape(ph)[0] != e.n or not e.cat_on.any():
            return r
        ids = np.where(e.cat_on)[0]; leg = e.cat_leg[ids]; sw = e._sw[leg]
        u = ((ph[ids] - e._lo[leg]) % 1.0)
        u = np.where(e.cat_u[ids] < 0.02, 0.0, u)      # just before lift-off at trigger
        tau = np.clip(u / sw, 0, 1); s_sw = 0.5 - 0.5 * np.cos(np.pi * tau)
        ts = np.clip((u - sw) / ((1 - sw) * DECAY), 0, 1)
        amp = np.where(u < sw, s_sw, 1 - ts)
        d3 = np.zeros((len(ids), 3)); d3[:, :2] = e.cat_D[ids] * amp[:, None]
        r = dict(r); r['q'] = r['q'].copy()
        if HIPF:
            r['q'][ids, 0] -= HIPF * np.minimum(1, 3 * e.cat_u[ids]); r['q'][ids, 6] -= HIPF * np.minimum(1, 3 * e.cat_u[ids])
        for k in (0, 1):
            j = np.where(leg == k)[0]
            if len(j):
                side = 'left' if k == 0 else 'right'
                q0 = r['q'][ids[j], 6 * k:6 * k + 6].astype(float)
                dq, _ = e._fk.ik_shift(side, q0, d3[j], np.zeros(len(j)), iters=3)
                r['q'][ids[j], 6 * k:6 * k + 6] += dq
        return r

    def obs(self):
        oa, oc = o_obs(self)
        if COBS and hasattr(self, 'cat_on') and self.cat_on.any() and oa.shape[1] >= 103:
            c = self.cat_on
            oa = oa.copy(); oc = oc.copy()
            for X in (oa, oc):
                X[c, 98] = self.cat_D[c, 0] / 0.3; X[c, 99] = self.cat_D[c, 1] / 0.2
        return oa, oc

    FO.F1OmniBatch.obs = obs
    o_stand = FO.stand_all
    def stand_all(env):
        o_stand(env)
        if hasattr(env, 'cat_on'):
            env.cat_on[:] = False; env.cat_u[:] = 0; env.cat_D[:] = 0; env.cat_cool[:] = 0; env.p_fall[:] = 0; env.cat_post[:] = 0
            env.hand_on[:] = False
    FO.stand_all = stand_all
    if HAND:
        o_extra = FO.F1OmniBatch._extra_targets
        def _extra_targets(self, tgt, a):
            o_extra(self, tgt, a)
            h = getattr(self, 'hand_on', None)
            if h is None or not h.any():
                return
            dx, dy = self.hand_dir[h, 0], self.hand_dir[h, 1]
            bk, fw = np.clip(-dx, 0, 1), np.clip(dx, 0, 1)
            # [shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist]  (+pitch = arm backward, roll >= 0 = outward for both sides)
            for side, sg in ((0, 1.0), (1, -1.0)):
                out_ = np.clip(sg * dy, 0, 1)
                pitch = 1.1 * bk - 1.3 * fw
                roll = 0.3 + 1.1 * out_
                j = 13 + 5 * side
                tgt[h, j] = pitch; tgt[h, j + 1] = roll if side == 0 else -roll; tgt[h, j + 2] = 0.0; tgt[h, j + 3] = HELB; tgt[h, j + 4] = 0.0
            if HKF > 1:     # stiffer arms by target scaling (servo kp = env.arm_kp); torque kept <= QC060 30 Nm
                qa = self.qpos()[:, self.aadr][h]; kp_ = np.asarray(self.arm_kp, float)
                lim = 30.0 / np.maximum(kp_, 1e-6)
                tgt[h, 13:23] = qa + np.clip(HKF * (tgt[h, 13:23] - qa), -lim, lim)
            if HSQ > 0:
                for k in (0, 6):
                    tgt[h, k + 0] += -0.6 * HSQ; tgt[h, k + 3] += 1.2 * HSQ; tgt[h, k + 4] += -0.6 * HSQ
        FO.F1OmniBatch._extra_targets = _extra_targets
    FO.F1OmniBatch.__init__ = __init__; FO.F1OmniBatch.reset = reset; FO.F1OmniBatch._schedule = _schedule
    FO.F1OmniBatch._close_ok = _close_ok; FO.F1OmniBatch.step = step; OE.OmniLib.sample = sample
    FO.F1OmniBatch._cat = True
