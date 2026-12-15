"""Mirror maps for the step-jump obs (114) and action (38): first 109 dims match the flat jump (V6+ARM),
then 5 commanded scalars (H, mode, edge-com, z_land, far-com) that do not flip."""
import os, sys
os.environ.setdefault('JUMP_ARM', '1')
sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/jump/code')
from jmirror import mobs as _mobs, mact, OBS_PERM as _P, OBS_SIGN as _S, ACT_PERM, ACT_SIGN
import numpy as np
# append 5 'same' scalars
OBS_PERM = np.r_[_P, 109, 110, 111, 112, 113]
OBS_SIGN = np.r_[_S, 1, 1, 1, 1, 1]
assert len(OBS_PERM) == 114 and sorted(OBS_PERM) == list(range(114))


def mobs(o):
    return (o[..., OBS_PERM] * OBS_SIGN).astype(o.dtype)
