"""catchfix.py : CFX=1 cancels a newly triggered BACK catch when the DCM (rel. CoM, heading frame) is not actually backward
(icx > -CFX_R * |icy|). Found: right side pushes triggered the back catch skill at 0.02 s (support-centre based direction test)
and the back skill then fell. Runs after catch.py's _schedule (CAT_DIR=back only)."""
import os, numpy as np
ON = int(os.environ.get('CFX', '0')); R = float(os.environ.get('CFX_R', '1.0'))

def install():
    if not ON: return
    import f1omni_env as FO
    if getattr(FO, '_cfx', False): return
    FO._cfx = True; osch = FO.F1OmniBatch._schedule
    def _schedule(self):
        on0 = self.cat_on.copy() if hasattr(self, 'cat_on') else None
        osch(self)
        if on0 is None: return
        new = self.cat_on & ~on0
        if new.any():
            ic = self._rot(self.icp() - self.c[:, :2], self.hd)
            bad = new & (ic[:, 0] > -R * np.abs(ic[:, 1]))
            if bad.any():
                self.cat_on &= ~bad; self.cat_u[bad] = 0; self.cat_D[bad] = 0; self.cat_n -= bad
                self.mode[bad] = False; self.om_on[bad] = 0; self.alpha[bad] = 0; self.cmd[bad] = 0
                self.cfx_n = getattr(self, 'cfx_n', 0) + int(bad.sum())
    FO.F1OmniBatch._schedule = _schedule
