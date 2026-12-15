"""BIG=1: omni backward step range extended (grid vx down to BIG_VX, default -0.9), capture command limit FO.VXMIN = BIG_VMIN,
reference ramp while recovering ACCR = BIG_ACCR. Grid cached as omni_grid_T{TC}_big{vx}.npz in stage2/."""
import os, numpy as np
import omni_env as OE, f1omni_env as FO
ON = os.environ.get('BIG', '0') == '1'
VX = float(os.environ.get('BIG_VX', '-0.9')); VMIN = float(os.environ.get('BIG_VMIN', '-0.7')); ACCR = float(os.environ.get('BIG_ACCR', '4'))
KIC = os.environ.get('BIG_KIC')

def install():
    if not ON: return
    OE.VX_G = np.round(np.arange(VX, 0.351, 0.05), 3)
    ob = OE.build_grid
    here = os.path.dirname(os.path.abspath(__file__))
    def bg(base, m, path):
        return ob(base, m, os.path.join(here, f'omni_grid_T{OE.TC_OM:.2f}_big{VX:.2f}.npz'))
    FO.build_grid = bg; FO.VXMIN = VMIN; FO.ACCR = ACCR
    if KIC: FO.KIC_O = float(KIC)
