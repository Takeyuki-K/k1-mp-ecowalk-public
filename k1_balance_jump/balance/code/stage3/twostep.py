"""twostep.py : two-step back catch (runtime patch on top of stage2/catch.py).
TS=1: at the planned touchdown of a catch step (cat_u crosses sw[leg]), if the DCM is still behind the new foot by more than TS_D
(heading frame, backward: r_x < -TS_D and -r_x > TS_R |r_y|) and the robot has made < TS_N catch steps, a second catch step starts
at once with the other leg: gait phase jumps to that leg's lift-off (no idle double support), catch target re-planned from its foot.
TS_P: optional p_fall gate (default 0 = off)."""
import os, numpy as np
ON = int(os.environ.get('TS', '0')); D = float(os.environ.get('TS_D', '0.06')); R = float(os.environ.get('TS_R', '0.7'))
NMAX = int(os.environ.get('TS_N', '2')); PG = float(os.environ.get('TS_P', '0'))

def install():
    if not ON: return
    import f1omni_env as FO
    if getattr(FO, '_ts', False): return
    FO._ts = True
    ostep = FO.F1OmniBatch.step
    def step(self, a):
        pre = self.cat_u.copy() if hasattr(self, 'cat_on') else None
        on0 = self.cat_on.copy() if pre is not None else None
        out = ostep(self, a)
        if pre is None: return out
        if not hasattr(self, 'ts_n'): self.ts_n = np.zeros(self.n)
        self.ts_n = np.where(on0 | self.cat_on, self.ts_n, 0)
        sw = self._sw[self.cat_leg]
        td = on0 & (pre < sw) & ((self.cat_u >= sw) | ~self.cat_on)
        if td.any() and os.environ.get('TS_DBG'):
            f_ = self.feet()[:, :, :2]; r_ = self._rot(self.icp() - f_[np.arange(self.n), self.cat_leg], self.yaw()); ii = np.where(td)[0][:6]
            print('ts td t', self.t[0], 'ids', ii, 'r', np.round(r_[ii], 3), 'n', self.ts_n[ii], 'pf', np.round(self.p_fall[ii], 2), flush=True)
        if td.any():
            f = self.feet()[:, :, :2]; yaw = self.yaw(); n = np.arange(self.n)
            r = self._rot(self.icp() - f[n, self.cat_leg], yaw)
            go = td & (r[:, 0] < -D) & (-r[:, 0] > R * np.abs(r[:, 1])) & (self.ts_n + 1 < NMAX) & (self.p_fall >= PG)
            if go.any():
                leg = 1 - self.cat_leg
                self.cat_leg = np.where(go, leg, self.cat_leg)
                self.cat_f0[go] = f[go, leg[go]]; self.cat_p0[go] = self.qpos()[go, :2]
                self.ph = np.where(go, (self._lo[self.cat_leg] - 0.005) % 1.0, self.ph)
                self.cat_u[go] = 0; self.cat_D[go] = 0; self.cat_on |= go; self.cat_n += go; self.ts_n += go
                self.cat_post[go] = 0; self.alpha = np.where(go, 1.0, self.alpha)
                self.ts_cnt = getattr(self, 'ts_cnt', 0) + int(go.sum())
                if os.environ.get('TS_DBG'): print('ts GO', np.where(go)[0], 'ph', np.round(self.ph[go], 3), flush=True)
        return out
    FO.F1OmniBatch.step = step
