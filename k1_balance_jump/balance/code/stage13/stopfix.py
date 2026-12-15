"""stopfix.py (stage 6, step 3 rule): T6_QA=hold_s. After a disturbance (grfcap env.g_dist) with no velocity command, a robot that is
STANDING STILL (gait closed alpha <= 0.05, |v_CoM| < T6_QV, |L| < T6_QL) for hold_s gets its CoM target re-anchored to its CoM
(env.p_tgt = c) even if grfcap's capture test (DCM inside the soles with margin) never fires.  Found (stage 6): lingering
'steppers' at 12 s were robots that stood still ~2.5 s after the catch with the DCM just outside the sole polygon, so they were
never 'captured' and later walked back ~0.9 m to the pre-push spot.  Installed from tcatch.install (after grfcap)."""
import os, numpy as np
HOLD = float(os.environ.get('T6_QA', '0')); QV = float(os.environ.get('T6_QV', '0.08')); QL = float(os.environ.get('T6_QL', '1.0'))


def install():
    if HOLD <= 0: return
    import f1omni_env as FO
    C = FO.F1OmniBatch
    if getattr(C, '_t6qa', False): return
    C._t6qa = True; ost = C.step
    def step(self, a):
        out = ost(self, a)
        if hasattr(self, 'g_dist') and hasattr(self, 'g_v') and len(self.g_dist) == self.n:
            if not hasattr(self, 't6_qt') or len(self.t6_qt) != self.n: self.t6_qt = np.zeros(self.n); self.t6_qn = 0
            nocmd = np.linalg.norm(self.v_tgt, axis=1) < 0.02
            q = self.g_dist & nocmd & (self.alpha <= 0.05) & (np.linalg.norm(self.g_v[:, :2], axis=1) < QV) & (np.linalg.norm(self.g_L[:, :2], axis=1) < QL)
            if hasattr(self, 'cat_on'): q &= ~self.cat_on
            self.t6_qt = np.where(q, self.t6_qt + 1.0 / self.CTRL_HZ, 0.0)
            re = self.t6_qt >= HOLD
            dbg = os.environ.get('T6_QDBG')
            if dbg and self.t[0] % 25 == 0:
                for i in map(int, dbg.split(',')):
                    print('qdbg t', int(self.t[0]), i, 'dist', bool(self.g_dist[i]), 'nocmd', bool(nocmd[i]), 'alpha', round(float(self.alpha[i]), 2), 'v', round(float(np.linalg.norm(self.g_v[i, :2])), 3), 'L', round(float(np.linalg.norm(self.g_L[i, :2])), 2), 'cat', bool(self.cat_on[i]) if hasattr(self, 'cat_on') else None, 'gfz', getattr(self, 'gfz_on', [None] * self.n)[i] if hasattr(self, 'gfz_on') else None, 'ptgt', np.round(self.p_tgt[i], 2), 'c', np.round(self.c[i, :2], 2), flush=True)
            if re.any():
                self.p_tgt[re] = self.c[re, :2]; self.g_dist[re] = False; self.t6_qt[re] = 0; self.t6_qn += int(re.sum())
        return out
    C.step = step
