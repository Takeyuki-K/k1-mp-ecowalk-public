"""armtrig.py (stage 12, t93u): pre-exit GRF trigger. T12_ARM>0: a catch may start when the GRF line of action is more than T12_ARM (m)
from the CoM (grfcap g_dline) for T12_ARMN consecutive control ticks, with no velocity command and no catch running, and
|DCM-CoM| > T12_ICMIN, WITHOUT waiting for the DCM to leave the support (catch.py 'out') or for p_fall > THR (T12_ARMPF=0 bypasses it)."""
import os, numpy as np
TH = float(os.environ.get('T12_ARM', '0')); NS = int(os.environ.get('T12_ARMN', '2')); ICMIN = float(os.environ.get('T12_ICMIN', '0.08'))
NOPF = int(os.environ.get('T12_ARMPF', '1')) == 0; PREONLY = int(os.environ.get('T12_PREONLY', '0'))
CUR = [None]
def install():
    print('armtrig', dict(TH=TH, N=NS, ICMIN=ICMIN, NOPF=NOPF), flush=True)
    if TH <= 0: return
    import f1omni_env as FO, catch as CA
    if getattr(FO, '_t12a', False): return
    FO._t12a = True
    osup = FO.F1OmniBatch._support
    def _support(self, *a, **k):
        r, out = osup(self, *a, **k); pre = getattr(self, '_a12', None)
        if pre is not None and len(pre) == len(out): out = out | pre
        return r, out
    FO.F1OmniBatch._support = _support
    THR0 = CA.THR
    osch = FO.F1OmniBatch._schedule
    def _schedule(self):
        if hasattr(self, 'g_dline') and hasattr(self, 'cat_on') and len(self.g_dline) == self.n:
            nocmd = np.linalg.norm(self.v_tgt, axis=1) < 0.02
            ic = np.linalg.norm(self.icp() - self.c[:, :2], axis=1)
            hit = (self.g_dline > TH) & nocmd & ~self.cat_on & (ic > ICMIN)
            self._a12n = np.where(hit, getattr(self, '_a12n', np.zeros(self.n)) + 1, 0)
            pre = self._a12n >= NS
            r0, out0 = osup(self)
            self._a12 = pre & ~out0; CUR[0] = self
            if NOPF: CA.THR = np.where(self._a12 if PREONLY else pre, -1.0, THR0)
            self.a12_first = np.where(np.isnan(getattr(self, 'a12_first', np.full(self.n, np.nan))) & pre, self.t, getattr(self, 'a12_first', np.full(self.n, np.nan)))
        osch(self)
        self._a12 = None; CA.THR = THR0
    FO.F1OmniBatch._schedule = _schedule
