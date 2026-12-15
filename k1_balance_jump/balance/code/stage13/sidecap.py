"""sidecap.py (stage 11): T11_SDMAX>0 caps |cat_D| of BIG SIDE catches (cat_side & t6_big) -> shorter, earlier lateral touchdown.
T11_STICK=1: cap from the trigger tick; 2: from the 2nd tick (like stage-9 FDMAX). T11_STS=1: side multi-step: at touchdown of a big side
catch step, if the DCM is still OUTSIDE the new foot (outward lateral offset > T11_STS_D, heading frame), start the next catch step at once
with the other leg (ftwostep mechanics), up to T11_STS_N steps."""
import os, numpy as np
def _side(e):
    s = getattr(e, 'cat_side', None)
    return s if s is not None else (getattr(e, 'xc_side', np.zeros(e.n, bool)) & ~getattr(e, 't7_front', np.zeros(e.n, bool)))
SD = float(os.environ.get('T11_SDMAX', '0')); TRV = float(os.environ.get('T12_TRAVEL', '0')); TICK = int(os.environ.get('T11_STICK', '1'))
STS = int(os.environ.get('T11_STS', '0')); SD_D = float(os.environ.get('T11_STS_D', '0.05')); SN = int(os.environ.get('T11_STS_N', '3'))
def install():
    print('sidecap', dict(SD=SD, TICK=TICK, STS=STS, D=SD_D, N=SN), flush=True)
    import f1omni_env as FO
    if getattr(FO, '_t11', False): return
    FO._t11 = True
    if SD > 0 or TRV > 0:
        osch = FO.F1OmniBatch._schedule
        def _schedule(self):
            on0 = self.cat_on.copy() if hasattr(self, 'cat_on') else None
            osch(self)
            if on0 is None or not hasattr(self, 't6_big'): return
            m = self.cat_on & _side(self) & self.t6_big
            if TICK == 2: m &= on0
            if TRV > 0 and m.any():     # stage 12: clamp the ABSOLUTE landing point: travel of the swing foot from its lift-off point <= TRV
                import catch as CA, omni_env as OE
                sw = self._sw[self.cat_leg]; tau = self.cat_u / sw; upd = m & (tau < CA.FREEZE)
                if upd.any():
                    w0 = np.sqrt(9.81 / np.maximum(self.c[:, 2], 0.3)); Trem = np.maximum(sw * (1 - tau), 0.0) * OE.TC_OM
                    f = self.feet()[:, :, :2]; p = f[np.arange(self.n), 1 - self.cat_leg]; xi = self.icp()
                    xtd = p + (xi - p) * np.exp(w0 * Trem)[:, None]; dv = xtd - p
                    xtd = xtd + dv / np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-6) * CA.MARG
                    tr = xtd - self.cat_f0; tn = np.linalg.norm(tr, axis=1, keepdims=True); xtd = self.cat_f0 + tr * np.minimum(1, TRV / np.maximum(tn, 1e-6))
                    nom = self.cat_f0 + (self.qpos()[:, :2] - self.cat_p0) + self.vc[:, :2] * Trem[:, None]
                    D = self._rot(xtd - nom, self.yaw())
                    self.cat_D = np.where(upd[:, None], D, self.cat_D); self.t12_tgt = np.where(upd[:, None], xtd, getattr(self, 't12_tgt', np.full((self.n, 2), np.nan)))
            if SD > 0 and m.any():
                dn = np.linalg.norm(self.cat_D, axis=1, keepdims=True); sc = np.minimum(1, SD / np.maximum(dn, 1e-6))
                self.cat_D = np.where(m[:, None], self.cat_D * sc, self.cat_D)
        FO.F1OmniBatch._schedule = _schedule
    if STS:
        ostep = FO.F1OmniBatch.step
        def step(self, a):
            pre = self.cat_u.copy() if hasattr(self, 'cat_on') else None
            on0 = self.cat_on.copy() if pre is not None else None
            out = ostep(self, a)
            if pre is None or not hasattr(self, 't6_big'): return out
            if not hasattr(self, 'sts_n'): self.sts_n = np.zeros(self.n)
            self.sts_n = np.where(on0 | self.cat_on, self.sts_n, 0)
            sw = self._sw[self.cat_leg]
            td = _side(self) & self.t6_big & on0 & (pre < sw) & ((self.cat_u >= sw) | ~self.cat_on)
            if td.any():
                f = self.feet()[:, :, :2]; n = np.arange(self.n)
                r = self._rot(self.icp() - f[n, self.cat_leg], self.yaw())
                o = np.where(self.cat_leg == 0, r[:, 1], -r[:, 1])          # outward (catch-side) DCM offset from the new foot
                go = td & (o > SD_D) & (self.sts_n + 1 < SN)
                if go.any():
                    leg = 1 - self.cat_leg
                    self.cat_leg = np.where(go, leg, self.cat_leg)
                    self.cat_f0[go] = f[go, leg[go]]; self.cat_p0[go] = self.qpos()[go, :2]
                    self.ph = np.where(go, (self._lo[self.cat_leg] - 0.005) % 1.0, self.ph)
                    self.cat_u[go] = 0; self.cat_D[go] = 0; self.cat_on |= go; self.cat_n += go; self.sts_n += go
                    self.cat_post[go] = 0; self.alpha = np.where(go, 1.0, self.alpha)
                    self.sts_cnt = getattr(self, 'sts_cnt', 0) + int(go.sum())
            return out
        FO.F1OmniBatch.step = step
