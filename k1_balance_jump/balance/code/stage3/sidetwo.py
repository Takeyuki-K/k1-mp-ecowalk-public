"""sidetwo.py : crab-style sideways catch, two steps (runtime patch over stage2/catch.py, CAT_DIR=nofront).
ST2=1: when a catch starts for a side fall (not back), the first catch step is taken by the TRAIL (unloaded) leg, placed to the
inside next to the lead foot at lateral separation ST2_SEP (no crossing) so it takes the weight; at its touchdown the LEAD leg
starts a second catch step at once (phase jump), target planned by catch.py from the DCM (crab step outward).
ST2_X: forward/back offset of the inside step (0)."""
import os, numpy as np
ON = int(os.environ.get('ST2', '0')); SEP = float(os.environ.get('ST2_SEP', '0.13')); DBG = os.environ.get('ST2_DBG')

def install():
    if not ON: return
    import f1omni_env as FO
    if getattr(FO, '_st2', False): return
    FO._st2 = True
    osch = FO.F1OmniBatch._schedule; ostep = FO.F1OmniBatch.step
    def _schedule(self):
        on0 = self.cat_on.copy() if hasattr(self, 'cat_on') else None
        osch(self)
        if on0 is None: return
        if not hasattr(self, 'st2_in'): self.st2_in = np.zeros(self.n, bool); self.st2_sg = np.zeros(self.n)
        new = self.cat_on & ~on0
        if new.any():
            r, _ = self._support(); bk = (r[:, 0] < -0.06) & (-r[:, 0] > 0.7 * np.abs(r[:, 1]))
            sd = new & ~bk
            if sd.any():
                lead = np.where(r[:, 1] >= 0, 0, 1); trail = 1 - lead; f = self.feet()[:, :, :2]
                self.cat_leg = np.where(sd, trail, self.cat_leg)
                self.cat_f0[sd] = f[sd, trail[sd]]
                self.ph = np.where(sd, (self._lo[self.cat_leg] - 0.005) % 1.0, self.ph); self._cat_ph[sd] = self.ph[sd]; self.cat_u[sd] = 0
                self.st2_in |= sd; self.st2_sg = np.where(sd, np.where(lead == 0, 1.0, -1.0), self.st2_sg)
                if DBG: print('st2 start t', self.t[0], np.where(sd)[0], flush=True)
        ii = self.st2_in & self.cat_on
        if ii.any():     # inside step target: next to the lead foot (heading frame), D relative to the trail foot's start
            f = self.feet()[:, :, :2]; yaw = self.yaw(); n = np.arange(self.n)
            lead = 1 - self.cat_leg
            dl = self._rot(f[n, lead] - self.cat_f0, yaw)
            D = np.stack([dl[:, 0], dl[:, 1] - self.st2_sg * SEP], 1)
            self.cat_D = np.where(ii[:, None], D, self.cat_D)
    def step(self, a):
        pre = self.cat_u.copy() if hasattr(self, 'cat_on') else None
        on0 = self.cat_on.copy() if pre is not None else None
        out = ostep(self, a)
        if pre is None or not hasattr(self, 'st2_in'): return out
        sw = self._sw[self.cat_leg]
        td = self.st2_in & on0 & (pre < sw) & ((self.cat_u >= sw) | ~self.cat_on)
        if td.any():
            leg = 1 - self.cat_leg; f = self.feet()[:, :, :2]
            self.cat_leg = np.where(td, leg, self.cat_leg)
            self.cat_f0[td] = f[td, leg[td]]; self.cat_p0[td] = self.qpos()[td, :2]
            self.ph = np.where(td, (self._lo[self.cat_leg] - 0.005) % 1.0, self.ph)
            self.cat_u[td] = 0; self.cat_D[td] = 0; self.cat_on |= td; self.cat_post[td] = 0; self.alpha = np.where(td, 1.0, self.alpha)
            self.st2_in &= ~td
            if DBG: print('st2 lead t', self.t[0], np.where(td)[0], flush=True)
        self.st2_in &= self.cat_on
        return out
    FO.F1OmniBatch._schedule = _schedule; FO.F1OmniBatch.step = step
