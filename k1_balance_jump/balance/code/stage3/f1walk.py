"""f1walk.py : F1W=1 -> walking commands that are lateral or diagonal (and forward) are executed by F1 itself (omni mode off),
pure backward commands (heading-frame v_x < -0.05 and |v_y| < F1W_BK*|v_x|) and catch / post-catch windows keep the stack's choice.
Used for stage A of the F1 fine-tune (t72u: learn sideways / diagonal walking in F1 first)."""
import os, numpy as np
ON = int(os.environ.get('F1W', '0')); BK = float(os.environ.get('F1W_BK', '0.3')); TGT = int(os.environ.get('F1W_TGT', '1'))
PSEG = float(os.environ.get('F1W_SEG', '0')); VMIN = float(os.environ.get('F1W_VMIN', '0.1')); VMAX = float(os.environ.get('F1W_VMAX', '0.4'))
LEASH = float(os.environ.get('F1W_LEASH', '0'))
GATE = int(os.environ.get('F1W_GATE', '0')); GV = float(os.environ.get('F1W_GV', '0.05')); GE = float(os.environ.get('F1W_GE', '0.05'))
FFK = float(os.environ.get('F1W_FF', '0')); FFMAX = float(os.environ.get('F1W_FFMAX', '0.3')); FFSW = int(os.environ.get('F1W_FFSW', '1'))
ANGS = [float(x) for x in os.environ.get('F1W_ANGS', '90,-90,45,-45,135,-135').split(',')]

def install():
    if not ON: return
    import f1omni_env as FO
    if getattr(FO, '_f1w', False): return
    FO._f1w = True; osch = FO.F1OmniBatch._schedule
    def _schedule(self):
        osch(self)
        if not getattr(self, '_om', False): return
        vh = self._rot(self.v_tgt, self.hd)
        e = self._rot(self.p_tgt - self.c[:, :2], self.hd)
        bk = (vh[:, 0] < -0.05) & (np.abs(vh[:, 1]) < BK * np.abs(vh[:, 0]))
        if TGT:   # static CoM targets: backward-dominant shifts stay with the stack
            bk = bk | ((np.linalg.norm(vh, axis=1) < 0.05) & (e[:, 0] < -0.06) & (np.abs(e[:, 1]) < BK * np.abs(e[:, 0])))
        keep = bk
        if hasattr(self, 'cat_on'): keep = keep | self.cat_on | ((self.cat_post > 0) & (self.alpha > 0))
        f = ~keep & self.mode
        if f.any():
            self.mode = self.mode & ~f; self.om_on = self.mode.astype(float)
        if LEASH > 0 and hasattr(self, 'f1w_new'):    # training only: the moving target stays within LEASH m of the CoM (keeps r_cp informative)
            d = self.p_tgt - self.c[:, :2]; dn = np.linalg.norm(d, axis=1)
            k = self.f1w_new & ~self.mode & (dn > LEASH)
            if k.any(): self.p_tgt[k] = self.c[k, :2] + d[k] / dn[k, None] * LEASH
    FO.F1OmniBatch._schedule = _schedule
    if GATE:     # F1 gait gate forced on while F1 executes a lateral / diagonal command (F1's own gate never learned it)
        ost = FO.F1OmniBatch.step
        def step(self, a):
            if getattr(self, '_om', False):
                vh = self._rot(self.v_tgt, self.hd); e = self._rot(self.p_tgt - self.c[:, :2], self.hd)
                lat = ~self.mode & ((np.abs(vh[:, 1]) > GV) | (np.abs(e[:, 1]) > GE))
                self.f1w_gate = lat
                if lat.any():
                    a = a.copy(); a[:, 41] = np.where(lat, np.maximum(a[:, 41], 2.0), a[:, 41])
                if FFK and lat.any():     # lateral foot-placement prior: hip-roll offset on the swing leg toward the commanded side
                    d = np.clip(FFK * vh[:, 1], -FFMAX, FFMAX) * lat
                    if FFSW:
                        fz = self.feet()[:, :, 2]; fz = fz - fz.min(1, keepdims=True); sw = fz > 0.01
                    else:
                        sw = np.ones((self.n, 2), bool)
                    a = a.copy(); a[:, 1] += d * sw[:, 0]; a[:, 7] += d * sw[:, 1]
                    self.f1w_ff = d
            return ost(self, a)
        FO.F1OmniBatch.step = step
    if PSEG > 0:     # training segments: all-direction walking commands (moving CoM target) with prob PSEG
        onew = FO.F1OmniBatch._new_seg
        def _new_seg(self, i):
            if not hasattr(self, 'f1w_new'): self.f1w_new = np.zeros(self.n, bool)
            if self.rng.random() >= PSEG:
                self.f1w_new[i] = False; return onew(self, i)
            hv = np.array([np.cos(self.hd[i]), np.sin(self.hd[i])]); lv = np.array([-hv[1], hv[0]])
            an = np.radians(ANGS[self.rng.integers(len(ANGS))]); v = self.rng.uniform(VMIN, VMAX)
            self.v_tgt[i] = (hv * np.cos(an) + lv * np.sin(an)) * v; self.f1w_new[i] = True
            self.seg_end[i] = self.t[i] / self.CTRL_HZ + self.rng.uniform(3, 5)
        FO.F1OmniBatch._new_seg = _new_seg
