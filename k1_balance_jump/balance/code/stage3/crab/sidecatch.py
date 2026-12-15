"""sidecatch.py : sideways push catch with the crab skill (runtime patch, rule level, no learning yet).
SC=1: a lateral fall (|ICP_y| > SC_IC in heading frame, ICP_x > SC_XB, i.e. not a backward fall) while standing or in omni mode
forces the omni (crab) skill instead of F1 (F1 crosses the unloaded leg over). The omni capture command
u = vh + KIC*(ICP - vh/w0) (held OM_CAPT s) then drives crab steps toward the ICP, clipped to OM_VYMAX.
SC=2: diagnostic opposite: force F1 (crossover-capable) for lateral falls.
SC_KIC: optional override of the capture gain; SC_PH=1: lead (push-side) leg swings first."""
import os, numpy as np
ON = int(os.environ.get('SC', '0')); IC = float(os.environ.get('SC_IC', '0.03')); XB = float(os.environ.get('SC_XB', '-0.04'))
KIC = os.environ.get('SC_KIC'); PH = int(os.environ.get('SC_PH', '0'))

def install():
    if not ON: return
    import f1omni_env as FO
    if getattr(FO, '_sc', False): return
    FO._sc = True
    if ON == 1: FO.SIDEIC = 0.0; FO.SIDEF1 = 0
    if KIC: FO.KIC_O = float(KIC)
    osch = FO.F1OmniBatch._schedule
    def _schedule(self):
        if getattr(self, '_om', False):
            ic = self._rot(self.icp() - self.c[:, :2], self.hd)
            sf = (np.abs(ic[:, 1]) > IC) & (ic[:, 0] > XB) & ((self.alpha <= 0.05) | self.mode)
            self.sc_on = np.where(sf, 1.0, np.maximum(getattr(self, 'sc_on', np.zeros(len(sf))) - 1.0 / self.CTRL_HZ, 0))
            self.sel = np.where(self.sc_on > 0, 4.0 if ON == 1 else -4.0, self.sel)
        osch(self)
    FO.F1OmniBatch._schedule = _schedule
