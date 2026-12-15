"""ftwostep.py (stage 7): multi-step FRONT catch. T7_FTS=1: for robots in a big front catch (env.t7_front), at the planned touchdown of a
catch step, if the DCM is still AHEAD of the new foot by more than T7_FTS_D (heading frame, r_x > D and r_x > T7_FTS_R |r_y|) and fewer than
T7_FTS_N catch steps were made, the next catch step starts at once with the other leg (same mechanics as stage3/twostep.py, which only
handles backward). T7_FTS=0 -> no change."""
import os, numpy as np
ON = int(os.environ.get('T7_FTS', '0')); D = float(os.environ.get('T7_FTS_D', '0.06')); R = float(os.environ.get('T7_FTS_R', '0.7'))
NMAX = int(os.environ.get('T7_FTS_N', '3'))

def install():
    print('ftwostep', dict(ON=ON, D=D, R=R, N=NMAX), flush=True)
    if not ON: return
    import f1omni_env as FO
    if getattr(FO, '_fts', False): return
    FO._fts = True
    ostep = FO.F1OmniBatch.step
    def step(self, a):
        pre = self.cat_u.copy() if hasattr(self, 'cat_on') else None
        on0 = self.cat_on.copy() if pre is not None else None
        out = ostep(self, a)
        if pre is None or not hasattr(self, 't7_front'): return out
        if not hasattr(self, 'fts_n'): self.fts_n = np.zeros(self.n)
        self.fts_n = np.where(on0 | self.cat_on, self.fts_n, 0)
        sw = self._sw[self.cat_leg]
        td = self.t7_front & on0 & (pre < sw) & ((self.cat_u >= sw) | ~self.cat_on)
        if td.any():
            f = self.feet()[:, :, :2]; yaw = self.yaw(); n = np.arange(self.n)
            r = self._rot(self.icp() - f[n, self.cat_leg], yaw)
            go = td & (r[:, 0] > D) & (r[:, 0] > R * np.abs(r[:, 1])) & (self.fts_n + 1 < NMAX)
            if go.any():
                leg = 1 - self.cat_leg
                self.cat_leg = np.where(go, leg, self.cat_leg)
                self.cat_f0[go] = f[go, leg[go]]; self.cat_p0[go] = self.qpos()[go, :2]
                self.ph = np.where(go, (self._lo[self.cat_leg] - 0.005) % 1.0, self.ph)
                self.cat_u[go] = 0; self.cat_D[go] = 0; self.cat_on |= go; self.cat_n += go; self.fts_n += go
                self.cat_post[go] = 0; self.alpha = np.where(go, 1.0, self.alpha)
                self.fts_cnt = getattr(self, 'fts_cnt', 0) + int(go.sum())
        return out
    FO.F1OmniBatch.step = step
