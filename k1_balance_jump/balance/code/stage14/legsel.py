"""legsel.py (stage 14): catch-leg re-selection for RIGHT forward-oblique falls with the right foot loaded.
Selection at a NEW catch (after all stage-13 hooks): catch leg = right, DCM rel. CoM (heading frame) ic_y < 0 and ic_x > L14_FX*|ic_y|,
right-foot load share > L14_LD (touch sensors). L14_MODE:
  front : route to the FRONT catch (t7_front=1 -> SB_20 skill, FDMAX cap, front multi-step), leg unchanged
  cross : catch with the LEFT (unloaded) leg, crossing in front: DCM-based target without the no-crossing clamp (|D|<=L14_DMAX),
          swing path bowed forward by L14_BOW, swing rate x L14_RATE
  pre   : short weight-shift pre-step with the LEFT leg (target shift (L14_PDX, -L14_PDY) heading frame, rate x L14_RATE),
          at its touchdown the RIGHT catch step starts at once (normal DCM target)
  none  : no leg change (use with L14_EARLY)
L14_EARLY=1: EARLY trigger for the same situation BEFORE p_fall reaches THR: no catch running, DCM to the right (ic_y < -L14_EIC), fwd-oblique,
          right foot carries the weight and the LEFT foot is in the air (left load < L14_ELA N) -> catch threshold lowered to L14_ETHR.
L14_NET: keep (stage-13 routing decides the net) | back (crossing / pre step driven by the generic catch net: xc_side=0)."""
import os, numpy as np
MODE = os.environ.get('L14_MODE', ''); FX = float(os.environ.get('L14_FX', '0.35')); LD = float(os.environ.get('L14_LD', '0.9'))
DMAX = float(os.environ.get('L14_DMAX', '0.45')); BOW = float(os.environ.get('L14_BOW', '0.06')); RATE = float(os.environ.get('L14_RATE', '1.0'))
PDX = float(os.environ.get('L14_PDX', '0.0')); PDY = float(os.environ.get('L14_PDY', '0.04')); NET = os.environ.get('L14_NET', 'keep')
SEL_SIDE = int(os.environ.get('L14_SIDEONLY', '1')); FRAME = os.environ.get('L14_FRAME', 'yaw')
EARLY = int(os.environ.get('L14_EARLY', '0')); EIC = float(os.environ.get('L14_EIC', '0.17')); ELA = float(os.environ.get('L14_ELA', '20')); ETHR = float(os.environ.get('L14_ETHR', '0.3')); EWIN = int(os.environ.get('L14_EWIN', '0')); ESD = float(os.environ.get('L14_SD', '0'))   # reach cap for early-triggered catches (replaces T11_SDMAX for them)

def loads(e):
    sd = e.sd_out_all
    return np.stack([sum(sd[:, :, e.sens[f'{s}_{p}_touch'][0]].mean(1) for p in ('heel', 'meta', 'toe')) for s in ('left', 'right')], 1)

def install():
    print('legsel', dict(MODE=MODE, FX=FX, LD=LD, DMAX=DMAX, BOW=BOW, RATE=RATE, PDX=PDX, PDY=PDY, NET=NET), flush=True)
    if not MODE: return
    import f1omni_env as FO, omni_env as OE, catch as CA
    if getattr(FO, '_l14', False): return
    FO._l14 = True
    osch = FO.F1OmniBatch._schedule
    THR0 = CA.THR
    def _schedule(self):
        on0 = self.cat_on.copy() if hasattr(self, 'cat_on') else None
        if EARLY and on0 is not None and hasattr(self, 'sd_out_all'):
            ic = self._rot(self.icp() - self.c[:, :2], self.yaw() if FRAME == 'yaw' else self.hd)
            ld = loads(self); sh = ld[:, 1] / np.maximum(ld.sum(1), 1e-6)
            self.l14_q = np.where(self.alpha <= 0.05, 0, getattr(self, 'l14_q', np.zeros(self.n)) + 1)   # control ticks since the robot last stood quietly
            e = ~on0 & (ic[:, 1] < -EIC) & (ic[:, 0] > FX * np.abs(ic[:, 1])) & (sh > LD) & (ld[:, 0] < ELA)
            if EWIN > 0: e &= self.l14_q <= EWIN
            self.l14_early = e; CA.THR = np.where(e, ETHR, THR0)
        osch(self)
        CA.THR = THR0
        if on0 is None: return
        n = self.n
        if not hasattr(self, 'l14_on'): self.l14_on = np.zeros(n, bool); self.l14_pre = np.zeros(n, bool); self.l14_cnt = 0; self.l14_sel = np.zeros(n, bool)
        new = self.cat_on & ~on0
        if new.any():
            ic = self._rot(self.icp() - self.c[:, :2], self.yaw() if FRAME == 'yaw' else self.hd)
            ld = loads(self); sh = ld[:, 1] / np.maximum(ld.sum(1), 1e-6)
            sel = new & (self.cat_leg == 1) & (ic[:, 1] < 0) & (ic[:, 0] > FX * np.abs(ic[:, 1])) & (sh > LD)
            if SEL_SIDE: sel &= getattr(self, 'xc_side', np.ones(n, bool))
            self.l14_sel = np.where(new, sel, self.l14_sel)
            if os.environ.get('L14_DBG'):
                i = np.where(new & (np.arange(n) >= 96))[0]
                for k in i[np.isin(i, [117, 120, 121, 123, 124])]: print('l14dbg', k, 'leg', self.cat_leg[k], 'ic', np.round(ic[k], 3), 'sh', round(float(sh[k]), 2), 'ld', np.round(ld[k], 1), 'xc', getattr(self, 'xc_side', np.ones(n))[k], flush=True)
            if sel.any():
                self.l14_cnt += int(sel.sum())
                if MODE == 'none': pass
                elif MODE == 'front':
                    self.t7_front = np.where(sel, True, getattr(self, 't7_front', np.zeros(n, bool)))
                else:
                    f = self.feet()[:, :, :2]
                    self.cat_leg = np.where(sel, 0, self.cat_leg); self.cat_f0[sel] = f[sel, 0]; self.cat_p0[sel] = self.qpos()[sel, :2]
                    self.ph = np.where(sel, (self._lo[self.cat_leg] - 0.005) % 1.0, self.ph); self._cat_ph[sel] = self.ph[sel]; self.cat_u[sel] = 0; self.cat_D[sel] = 0
                    if MODE == 'cross': self.l14_on |= sel
                    else: self.l14_pre |= sel
                    if NET == 'back': self.xc_side = np.where(sel, False, self.xc_side)
                    if hasattr(self, 't7_front'): self.t7_front = np.where(sel, False, self.t7_front)
        if not hasattr(self, 'l14_ec'): self.l14_ec = np.zeros(n, bool)
        if EARLY and hasattr(self, 'l14_early'): self.l14_ec = np.where(new, self.l14_early & new, self.l14_ec)
        self.l14_ec &= self.cat_on
        self.l14_on &= self.cat_on; self.l14_pre &= self.cat_on
        if ESD > 0:
            sw_ = self._sw[self.cat_leg]; tau_ = self.cat_u / sw_
            y = self.l14_ec & (tau_ < CA.FREEZE) & (self.cat_leg == 1) & ~self.l14_pre
            if y.any():     # same DCM target as catch.py, cap ESD instead of the stage-11 side cap
                w0 = np.sqrt(9.81 / np.maximum(self.c[:, 2], 0.3)); Trem = np.maximum(sw_ * (1 - tau_), 0.0) * OE.TC_OM
                f = self.feet()[:, :, :2]; p_ = f[np.arange(n), 1 - self.cat_leg]
                xi = self.icp(); xtd = p_ + (xi - p_) * np.exp(w0 * Trem)[:, None]
                dv = xtd - p_; dn = np.linalg.norm(dv, axis=1, keepdims=True); xtd = xtd + dv / np.maximum(dn, 1e-6) * CA.MARG
                nom = self.cat_f0 + (self.qpos()[:, :2] - self.cat_p0) + self.vc[:, :2] * Trem[:, None]
                D = self._rot(xtd - nom, self.yaw()) * CA.GAIN
                D[:, 1] = np.minimum(D[:, 1], CA.LAT)
                dn = np.linalg.norm(D, axis=1, keepdims=True); D = D * np.minimum(1, ESD / np.maximum(dn, 1e-6))
                self.cat_D = np.where(y[:, None], D, self.cat_D)
        sw = self._sw[self.cat_leg]; tau = self.cat_u / sw
        x = self.l14_on & (tau < CA.FREEZE)
        if x.any():     # crossing catch: DCM target, no crossing clamp
            w0 = np.sqrt(9.81 / np.maximum(self.c[:, 2], 0.3)); Trem = np.maximum(sw * (1 - tau), 0.0) * OE.TC_OM
            f = self.feet()[:, :, :2]; p = f[np.arange(n), 1 - self.cat_leg]
            xi = self.icp(); xtd = p + (xi - p) * np.exp(w0 * Trem)[:, None]
            dv = xtd - p; dn = np.linalg.norm(dv, axis=1, keepdims=True); xtd = xtd + dv / np.maximum(dn, 1e-6) * CA.MARG
            nom = self.cat_f0 + (self.qpos()[:, :2] - self.cat_p0) + self.vc[:, :2] * Trem[:, None]
            D = self._rot(xtd - nom, self.yaw()) * CA.GAIN
            dn = np.linalg.norm(D, axis=1, keepdims=True); D = D * np.minimum(1, DMAX / np.maximum(dn, 1e-6))
            self.cat_D = np.where(x[:, None], D, self.cat_D)
        p = self.l14_pre
        if p.any():
            self.cat_D = np.where(p[:, None], np.array([PDX, -PDY])[None], self.cat_D)
    FO.F1OmniBatch._schedule = _schedule
    ostep = FO.F1OmniBatch.step
    def step(self, a):
        pre = self.cat_u.copy() if hasattr(self, 'cat_on') else None
        on0 = self.cat_on.copy() if pre is not None else None
        p0 = self.l14_pre.copy() if hasattr(self, 'l14_pre') else None
        out = ostep(self, a)
        if p0 is None or not p0.any(): return out
        sw = self._sw[self.cat_leg]
        td = p0 & on0 & (pre < sw) & ((self.cat_u >= sw) | ~self.cat_on)
        if td.any():     # pre-step landed -> right catch step at once
            f = self.feet()[:, :, :2]
            self.cat_leg = np.where(td, 1, self.cat_leg); self.cat_f0[td] = f[td, 1]; self.cat_p0[td] = self.qpos()[td, :2]
            self.ph = np.where(td, (self._lo[self.cat_leg] - 0.005) % 1.0, self.ph)
            self.cat_u[td] = 0; self.cat_D[td] = 0; self.cat_on |= td; self.cat_post[td] = 0; self.alpha = np.where(td, 1.0, self.alpha)
            self.l14_pre &= ~td
            if NET == 'back': self.xc_side = np.where(td, True, self.xc_side)
        return out
    FO.F1OmniBatch.step = step
    osamp = OE.OmniLib.sample
    def sample(self, ph, v):
        r = osamp(self, ph, v); e = self.env
        if BOW <= 0 or not hasattr(e, 'l14_on') or np.shape(ph)[0] != e.n or not e.l14_on.any(): return r
        ids = np.where(e.l14_on)[0]; leg = e.cat_leg[ids]; sw = e._sw[leg]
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
    OE.OmniLib.sample = sample
    orm = FO.F1OmniBatch._rate_mult
    def _rate_mult(self, Tv):
        r = orm(self, Tv)
        if RATE != 1.0 and hasattr(self, 'l14_on'): r = r * np.where(self.l14_on | self.l14_pre, RATE, 1.0)
        return r
    FO.F1OmniBatch._rate_mult = _rate_mult
