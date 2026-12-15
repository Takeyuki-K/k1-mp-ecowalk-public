"""crosscatch.py : big side pushes -> crossover catch step (t70s535: crossing allowed for big side pushes). Runtime patch over
stage2/catch.py; use with CAT_DIR=nofront and instead of CFX.
XC=1. When a catch starts (catch.py trigger: p_fall > THR, DCM out of support):
  * DCM really backward (icx < -|icy|, rel. CoM, heading frame)      -> back catch as before (G1_180 / TB2 via catch2)
  * lateral and |icy| > XC_R                                          -> CROSS catch: the trail (unloaded) leg swings first, crossing
    in front of the stance leg; landing target = DCM-based (catch.py formula) without the no-crossing clamp; swing path bowed forward
    by XC_BOW*sin(pi*tau) so the legs pass, not hit; env.xc_side marks it for the side skill in catch2 (CAT_SKILL_SIDE)
  * otherwise (small side fall)                                        -> catch cancelled, stack handles it exactly as before
XC_DMAX (0.45): max catch shift; XC_MARG: extra beyond the DCM (0.03)."""
import os, numpy as np
ON = int(os.environ.get('XC', '0')); R = float(os.environ.get('XC_R', '0.20')); BOW = float(os.environ.get('XC_BOW', '0.06'))
DMAX = float(os.environ.get('XC_DMAX', '0.45')); MARG = float(os.environ.get('XC_MARG', '0.03')); DBG = os.environ.get('XC_DBG'); RATE = float(os.environ.get('XC_RATE', '1.0'))
MODE = os.environ.get('XC_MODE', 'cat'); FFG = float(os.environ.get('XC_FFG', '1.0')); FFT = float(os.environ.get('XC_FFT', '0.8')); FFMAX = float(os.environ.get('XC_FFMAX', '0.15')); FFX = float(os.environ.get('XC_FFX', '0.04'))  # phase-rate multiplier while crossing (faster swing)

def install():
    if not ON: return
    import f1omni_env as FO, omni_env as OE, catch as CA
    if getattr(FO, '_xc', False): return
    FO._xc = True
    osch = FO.F1OmniBatch._schedule; osamp = OE.OmniLib.sample
    def _schedule(self):
        on0 = self.cat_on.copy() if hasattr(self, 'cat_on') else None
        osch(self)
        if on0 is None: return
        n = self.n
        if not hasattr(self, 'xc_on'): self.xc_on = np.zeros(n, bool); self.xc_side = np.zeros(n, bool); self.xc_cnt = 0; self.xc_cancel = 0
        new = self.cat_on & ~on0
        if new.any():
            ic = self._rot(self.icp() - self.c[:, :2], self.hd)
            back = ic[:, 0] < -np.abs(ic[:, 1])
            cross = new & ~back & (np.abs(ic[:, 1]) > R)
            bad = new & ~back & ~cross
            if MODE == 'ff':
                if not hasattr(self, 'xff_t'): self.xff_t = np.zeros(n)
                self.xff_t = np.where(cross, FFT, self.xff_t); self.xc_cnt += int(cross.sum())
                if DBG: print('xff start', self.t[0], int(cross.sum()), flush=True)
                bad = bad | cross; cross = cross & False
            self.xc_side = np.where(new, cross, self.xc_side)
            if bad.any():
                self.cat_on &= ~bad; self.cat_u[bad] = 0; self.cat_D[bad] = 0; self.cat_n -= bad
                self.mode[bad] = False; self.om_on[bad] = 0; self.alpha[bad] = 0; self.cmd[bad] = 0; self.xc_cancel += int(bad.sum())
            if cross.any():
                lead = np.where(ic[:, 1] >= 0, 0, 1); trail = 1 - lead; f = self.feet()[:, :, :2]
                self.cat_leg = np.where(cross, trail, self.cat_leg); self.cat_f0[cross] = f[cross, trail[cross]]
                self.ph = np.where(cross, (self._lo[self.cat_leg] - 0.005) % 1.0, self.ph); self._cat_ph[cross] = self.ph[cross]; self.cat_u[cross] = 0
                self.xc_on |= cross; self.xc_cnt += int(cross.sum())
                if DBG: print('xc start t', self.t[0], np.where(cross)[0][:8], 'ic', np.round(ic[cross][:3], 3), flush=True)
        self.xc_on &= self.cat_on
        x = self.xc_on
        if x.any():      # DCM-based landing target without the crossing clamp (same formula as catch.py)
            sw = self._sw[self.cat_leg]; tau = self.cat_u / sw; upd = x & (tau < CA.FREEZE)
            if upd.any():
                w0 = np.sqrt(9.81 / np.maximum(self.c[:, 2], 0.3)); Trem = np.maximum(sw * (1 - tau), 0.0) * OE.TC_OM
                f = self.feet()[:, :, :2]; p = f[np.arange(n), 1 - self.cat_leg]
                xi = self.icp(); xtd = p + (xi - p) * np.exp(w0 * Trem)[:, None]
                dv = xtd - p; dn = np.linalg.norm(dv, axis=1, keepdims=True); xtd = xtd + dv / np.maximum(dn, 1e-6) * MARG
                nom = self.cat_f0 + (self.qpos()[:, :2] - self.cat_p0) + self.vc[:, :2] * Trem[:, None]
                D = self._rot(xtd - nom, self.yaw()) * CA.GAIN
                dn = np.linalg.norm(D, axis=1, keepdims=True); D = D * np.minimum(1, DMAX / np.maximum(dn, 1e-6))
                self.cat_D = np.where(upd[:, None], D, self.cat_D)
    def sample(self, ph, v):
        r = osamp(self, ph, v); e = self.env
        if BOW <= 0 or not hasattr(e, 'xc_on') or np.shape(ph)[0] != e.n or not e.xc_on.any(): return r
        ids = np.where(e.xc_on)[0]; leg = e.cat_leg[ids]; sw = e._sw[leg]
        u = (ph[ids] - e._lo[leg]) % 1.0; tau = np.clip(u / sw, 0, 1); b = BOW * np.sin(np.pi * tau) * (u < sw)
        d3 = np.zeros((len(ids), 3)); d3[:, 0] = b
        r = dict(r); r['q'] = r['q'].copy()
        for k in (0, 1):
            j = np.where(leg == k)[0]
            if len(j):
                q0 = r['q'][ids[j], 6 * k:6 * k + 6].astype(float)
                dq, _ = e._fk.ik_shift('left' if k == 0 else 'right', q0, d3[j], np.zeros(len(j)), iters=3)
                r['q'][ids[j], 6 * k:6 * k + 6] += dq
        return r
    orm = FO.F1OmniBatch._rate_mult
    def _rate_mult(self, Tv):
        r = orm(self, Tv)
        if RATE != 1.0 and hasattr(self, 'xc_on'): r = r * np.where(self.xc_on, RATE, 1.0)
        return r
    FO.F1OmniBatch._rate_mult = _rate_mult
    oet = FO.F1OmniBatch._extra_targets
    def _extra_targets(self, tgt, a):
        oet(self, tgt, a)
        if MODE != 'ff' or not hasattr(self, 'xff_t'): return
        self.xff_t = np.maximum(self.xff_t - 1.0 / self.CTRL_HZ, 0.0)
        on = (self.xff_t > 0) & ~self.mode
        if DBG and (self.xff_t > 0).any() and int(self.t[0]) % 5 == 0: print('xff t', self.t[0], 'timer', int((self.xff_t > 0).sum()), 'on', int(on.sum()), 'mode', int(self.mode.sum()), 'corr', np.round(np.abs(self.xff_c).max(), 3), flush=True)
        if not hasattr(self, 'xff_c'): self.xff_c = np.zeros((self.n, 12))
        want = np.zeros((self.n, 12)); swm = np.zeros((self.n, 12), bool)
        if on.any():
            from f1bal_env import quat_mat
            fz = self.feet()[:, :, 2]; fz = fz - fz.min(1, keepdims=True); q12 = self.qpos()[:, self.qadr[:12]]
            Rp = quat_mat(self.qpos()[:, 3:7]); pp = self.qpos()[:, 0:3]
            for side, k0, o0 in (('left', 0, 6), ('right', 6, 0)):
                sw = (fz[:, 0 if side == 'left' else 1] > 0.008) & on
                if not sw.any(): continue
                i = np.where(sw)[0]
                po, _ = self.legfk.fk('right' if side == 'left' else 'left', q12[i, o0:o0 + 6])
                ps, _ = self.legfk.fk(side, tgt[i, k0:k0 + 6])
                icp_w = np.c_[self.icp()[i], np.zeros(len(i))]; st_w = pp[i] + np.einsum('nij,nj->ni', Rp[i], po); icp_w[:, 2] = st_w[:, 2]
                icp_p = np.einsum('nji,nj->ni', Rp[i], icp_w - pp[i]); des = icp_p - po
                des[:, 1] += np.sign(des[:, 1]) * MARG                       # land just beyond the ICP; crossing allowed
                cur = ps - po; sg = 1.0 if side == 'left' else -1.0
                crossing = sg * des[:, 1] < 0
                sy = np.clip(FFG * (des[:, 1] - cur[:, 1]), -FFMAX, FFMAX)
                sx = np.where(crossing, FFX, np.clip(FFG * (des[:, 0] - cur[:, 0]), -0.1, 0.1))
                dq, _ = self.legfk.ik_shift(side, tgt[i, k0:k0 + 6], np.stack([sx, sy, np.zeros(len(i))], 1), np.zeros(len(i)))
                if os.environ.get('XC_FFONLY'): dq = dq * crossing[:, None]
                want[i, k0:k0 + 6] = np.clip(dq, -0.5, 0.5); swm[i, k0:k0 + 6] = True
        hold = on[:, None] & ~swm
        self.xff_c = np.where(swm, self.xff_c + 0.3 * (want - self.xff_c), np.where(hold, self.xff_c, 0.93 * self.xff_c))
        tgt[:, :12] += self.xff_c
    FO.F1OmniBatch._extra_targets = _extra_targets
    FO.F1OmniBatch._schedule = _schedule; OE.OmniLib.sample = sample
