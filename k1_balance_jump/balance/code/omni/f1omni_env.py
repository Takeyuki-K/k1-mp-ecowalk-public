"""Stage 1e integration: quiet stand (C2) / F1 forward walking / omni skill (back, side, diagonal), one balance env.

F1OmniBatch = f1learn.F1LearnBatch (CoM target, pushes, policy step gate a[41]) + skill selection a[42] (> 0 = omni),
latched while the gait is running (alpha > 0): a skill is chosen when a gait starts.
Omni mode: F1's gait runs with v_cmd = 0 (in-place clock) and the omni IK reference (omni_env.OmniLib) with the
velocity command u = clip(v*_h + KE_O e_h + KIC_O (ICP - c)_h, box), ramped (OM_ACC; OM_ACCR while recovering).
OM_SEL=rule: a[42] ignored, theory rule (forward target / forward fall -> F1, everything else -> omni).
Observation: F1Learn 98 + [vx_c, vy_c, vxr, vyr] (omni skill inputs) + omni-active flag = 103.
'need' includes targets behind / beside the CoM (BAL_NEEDBACK semantics).  Re-stance off (RS_MAX=0)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/f1learn'); sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/f1base')
import numpy as np
import omni_env as OE
from omni_env import OmniLib, build_grid, TC_OM
import f1bal_env as FB
from f1learn_env import F1LearnBatch, stand_all as _stand_all

SEL = os.environ.get('OM_SEL', 'rule')
KE_O = float(os.environ.get('OM_KE', '1.0')); KIC_O = float(os.environ.get('OM_KIC', '3.0'))
SIDEIC = float(os.environ.get('OM_SIDEIC', '0'))
SIDEST = float(os.environ.get('OM_SIDEST', '0'))
SIDEIC2 = float(os.environ.get('OM_SIDEIC2', '9'))
SWHOLD = float(os.environ.get('OM_SWHOLD', '0'))
OCLOSE = float(os.environ.get('OM_CLOSE', '2.0'))
CAPT = float(os.environ.get('OM_CAPT', '1.5'))
UMIN = float(os.environ.get('OM_UMIN', '0'))
SIDEF1 = int(os.environ.get('OM_SIDEF1', '1'))   # sideways pushes -> F1 (its own lateral capture), backward -> omni
OBOOST = int(os.environ.get('OM_BOOST', '1')); OBRATE = float(os.environ.get('OM_BRATE', '0.2')); OBPH = float(os.environ.get('OM_BPH', '0.10'))
VXMIN = float(os.environ.get('OM_VXMIN', '-0.35')); VXMAX = float(os.environ.get('OM_VXMAX', '0.2')); VYMAX = float(os.environ.get('OM_VYMAX', '0.2'))
ACCR = float(os.environ.get('OM_ACCR', '2.0'))
SWV = float(os.environ.get('OM_SWV', '0.15'))
PDIR = float(os.environ.get('BAL_PDIR', '0.35'))
NADD_F = 5


class F1OmniBatch(F1LearnBatch):
    nact = 41
    nact_pol = 43

    def __init__(self, n, **kw):
        self._om = False
        self.sel = np.full(n, -1.0); self.mode = np.zeros(n, bool)
        self.vx_c = np.zeros(n); self.vy_c = np.zeros(n); self.vxr = np.zeros(n); self.vyr = np.zeros(n)
        self.ve = np.zeros((n, 2)); self.vte = np.zeros((n, 2)); self.cap_t = np.zeros(n); self.hold_t = np.zeros(n); self.st_t = np.zeros(n)
        super().__init__(n, **kw)
        dq, dp = build_grid(self.lib, self.m, os.path.join(HERE, f'omni_grid_T{TC_OM:.2f}.npz'))
        self.lib = OmniLib(self.lib, self, dq, dp)
        self.om_on = np.zeros(n)
        self._om = True

    def reset(self, ids):
        super().reset(ids)
        if getattr(self, '_om', False) and len(ids):
            ids = np.asarray(ids)
            self.mode[ids] = False; self.om_on[ids] = 0; self.sel[ids] = -1
            for k in (self.vx_c, self.vy_c, self.vxr, self.vyr):
                k[ids] = 0
            self.ve[ids] = 0; self.vte[ids] = 0; self.cap_t[ids] = 0; self.hold_t[ids] = 0; self.st_t[ids] = 1.0

    def _new_seg(self, i):
        if self.rng.random() >= PDIR:
            return super()._new_seg(i)
        hv = np.array([np.cos(self.hd[i]), np.sin(self.hd[i])]); lv = np.array([-hv[1], hv[0]])
        u = self.rng.random()
        if u < 0.4:   dx, dy = -self.rng.uniform(0.05, 0.3), 0.0
        elif u < 0.8: dx, dy = 0.0, self.rng.choice([-1, 1]) * self.rng.uniform(0.05, 0.3)
        else:         dx, dy = self.rng.uniform(-0.2, 0.2), self.rng.choice([-1, 1]) * self.rng.uniform(0.05, 0.2)
        self.v_tgt[i] = 0; self.p_tgt[i] = self.c[i, :2] + hv * dx + lv * dy
        self.seg_end[i] = self.t[i] / self.CTRL_HZ + self.rng.uniform(3, 5)

    def rule_sel(self, target_only=False):
        e = self._rot(self.p_tgt - self.c[:, :2], self.hd); vh = self._rot(self.v_tgt, self.hd)
        r_mid, out = self._support()
        fwd = (vh[:, 0] > 0.05) | ((e[:, 0] > 0.06) & (e[:, 0] > 1.5 * np.abs(e[:, 1]))) | \
              (out & (r_mid[:, 0] > 0.10) & (r_mid[:, 0] > np.abs(r_mid[:, 1])))
        if target_only:
            fwd = (vh[:, 0] > 0.05) | ((e[:, 0] > 0.06) & (e[:, 0] > 1.5 * np.abs(e[:, 1])))
        elif SIDEF1:
            fwd = fwd | (out & (r_mid[:, 0] > -0.06))
        return ~fwd

    def _schedule(self):
        super()._schedule()
        if not getattr(self, '_om', False):
            return
        e = self._rot(self.p_tgt - self.c[:, :2], self.hd); self.e_h = e
        self.need = self.need | (e[:, 0] < -0.06) | (np.abs(e[:, 1]) > 0.04)
        want = self.rule_sel() if SEL == 'rule' else (self.sel > 0)
        if SIDEIC > 0:      # side fall (lateral capture-point offset, not backward) starts with F1 (better lateral catching)
            ic0 = self._rot(self.icp() - self.c[:, :2], self.hd)
            self.st_t = np.where(self.alpha <= 0, self.st_t + 1.0 / self.CTRL_HZ, 0.0)     # time standing (feet together)
            want = want & ~((np.abs(ic0[:, 1]) > SIDEIC) & (ic0[:, 0] > -0.04) & ((self.st_t > SIDEST) | (np.abs(ic0[:, 1]) > SIDEIC2)))
        want_mid = self.rule_sel(True) if SEL == 'rule' else want     # mid-gait hand-over: target-based only
        free = self.alpha <= 0
        # mid-gait hand-over (in-place speed only): F1 -> omni when F1 is nearly stepping in place, omni -> F1 when the
        # omni reference is back at zero; otherwise the skill is latched until the feet are together
        sw_o = ~self.mode & want_mid & (self.v_ref < SWV)
        if SWHOLD > 0:      # no F1 -> omni hand-over while F1 is catching a fall (ICP out) and SWHOLD s after
            _, out1 = self._support()
            self.hold_t = np.where(out1 & ~self.mode, SWHOLD, np.maximum(self.hold_t - 1.0 / self.CTRL_HZ, 0))
            sw_o = sw_o & (self.hold_t <= 0)
        sw_f = self.mode & ~want_mid & (np.abs(self.vxr) < 0.05) & (np.abs(self.vyr) < 0.05)
        self.mode = np.where(free, want & self.on, np.where(sw_o | sw_f, ~self.mode, self.mode))
        self.om_on = self.mode.astype(float)
        vh = self._rot(self.v_tgt, self.hd)
        ic = self._rot(self.icp() - self.c[:, :2], self.hd)
        # capture command only for a fall that starts from standing (ICP out with the feet together), held CAPT s;
        # ICP out while already stepping must not feed back into the command (runaway)
        _, out0 = self._support()
        self.cap_t = np.where(out0 & (self.alpha <= 0.05), CAPT, np.maximum(self.cap_t - 1.0 / self.CTRL_HZ, 0))
        rec = (self.cap_t > 0)[:, None]
        ue = KE_O * e
        if UMIN > 0:     # small residual errors: command at least UMIN (the skill has a dead band at tiny speeds)
            en_ = np.linalg.norm(e, axis=1, keepdims=True)
            ue = np.where(en_ > 0.03, e / np.maximum(en_, 1e-6) * np.maximum(KE_O * en_, UMIN), ue)
            ue = np.where(en_ < 0.03, 0.0, ue)      # dead band: residual < 3 cm -> zero command so the gait can close
        w0 = np.sqrt(9.81 / np.maximum(self.c[:, 2], 0.3))[:, None]
        u = vh + np.where(rec, KIC_O * (ic - vh / w0), ue)      # capture: ICP relative to the commanded motion (no runaway)
        if OBOOST:      # fast capture start: falling-side leg swings first, gait amplitude ramps at +OBRATE per step
            r_mid, out = self._support()
            st = self.mode & self.on & ~self.prev_on & (self.alpha <= 0.0) & out
            self.ph = np.where(st, np.where(r_mid[:, 1] >= 0, OBPH, OBPH + 0.5), self.ph)
            bo = self.mode & self.on & (self.cmd > 0.5) & out & (self.alpha < 1)
            self.alpha = np.where(bo, np.minimum(1.0, self.alpha + OBRATE), self.alpha)
        go = self.mode & (self.cmd > 0.5)
        self.vx_c = np.where(go, np.clip(u[:, 0], VXMIN, VXMAX), 0.0)
        self.vy_c = np.where(go, np.clip(u[:, 1], -VYMAX, VYMAX), 0.0)
        self.v_cmd = np.where(self.mode, 0.0, self.v_cmd)
        if OCLOSE > 1:      # omni stop: close the legs faster once the omni reference is back at zero (less drift)
            cl = self.mode & (self.cmd < 0.5) & (self.alpha > 0) & (np.abs(self.vxr) < 0.03) & (np.abs(self.vyr) < 0.03)
            self.alpha = np.where(cl, np.maximum(self.alpha - (OCLOSE - 1) / (TC_OM * self.CTRL_HZ), 0.0), self.alpha)

    def _rate_mult(self, Tv):
        r = super()._rate_mult(Tv)
        if getattr(self, '_om', False):
            r = r * np.where(self.om_on > 0, Tv / TC_OM, 1.0)
        return r

    def _close_ok(self, settled, walking):
        ok = super()._close_ok(settled, walking)
        if getattr(self, '_om', False):
            ok = ok & ((self.om_on == 0) | ((np.abs(self.vxr) < 0.03) & (np.abs(self.vyr) < 0.03)))
        return ok

    def obs(self):
        oa, oc = super().obs()
        if not getattr(self, '_om', False):
            return oa, oc
        act = self.mode & ((self.alpha > 0) | self.on)
        ex = np.stack([self.vx_c / 0.3, self.vy_c / 0.2, self.vxr / 0.3, self.vyr / 0.2, act.astype(float)], 1).astype(np.float32)
        na = oa.shape[1]
        return np.concatenate([oa, ex], 1), np.concatenate([oc[:, :na], ex, oc[:, na:]], 1)

    def step(self, a):
        self.sel = np.clip(a[:, 42], -4, 4)
        d = np.where(self.rec_t > 0, ACCR, OE.ACC_O) / self.CTRL_HZ
        self.vxr = np.where((self.alpha > 0) & self.mode, self.vxr + np.clip(self.vx_c - self.vxr, -d, d), 0.0)
        self.vyr = np.where((self.alpha > 0) & self.mode, self.vyr + np.clip(self.vy_c - self.vyr, -d, d), 0.0)
        rew, term, trunc, info = super().step(a[:, :42])
        vw = self.qvel()[:, 0:2]; c, s_ = np.cos(self.yaw_t), np.sin(self.yaw_t)
        v = np.stack([c * vw[:, 0] + s_ * vw[:, 1], -s_ * vw[:, 0] + c * vw[:, 1]], 1)
        vt = self.alpha[:, None] * np.stack([self.vxr, self.vyr], 1)
        k = 1.0 / (0.5 * self.CTRL_HZ); rs = (self.t <= 1)[:, None]
        self.ve = np.where(rs, v, self.ve + k * (v - self.ve)); self.vte = np.where(rs, vt, self.vte + k * (vt - self.vte))
        if 'r_vel' in info and FB_F1R():
            err = np.linalg.norm(self.ve - self.vte, axis=1)
            r_o = np.exp(-OE.K_OV * err ** 2)
            m = self.mode
            rew = rew + (m * (-self.w_vel * info['r_vel'] + OE.W_OV * r_o)).astype(np.float32)
            info['om_err'] = err * m
        info['omni'] = self.mode.astype(float)
        return rew, term, trunc, info


def FB_F1R():
    return int(os.environ.get('BAL_F1R', '1')) == 1


def stand_all(env):
    _stand_all(env)
    env.mode[:] = False; env.om_on[:] = 0; env.sel[:] = -1
    for k in (env.vx_c, env.vy_c, env.vxr, env.vyr):
        k[:] = 0
    env.ve[:] = 0; env.vte[:] = 0; env.cap_t[:] = 0; env.hold_t[:] = 0; env.st_t[:] = 1.0
