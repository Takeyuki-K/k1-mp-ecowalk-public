"""Sagittal-plane (x-z) mirror maps for the K1 jump: obs (v6 layout, 103) and action (36). M(x) = sign * x[perm].
K1 leg joint axes (MJCF): hip_pitch y, hip_roll x, hip_yaw z, knee y, ankle_pitch y, ankle_roll x - identical on both sides,
so mirroring swaps L<->R and negates the x-axis (roll) and z-axis (yaw) joints."""
import numpy as np
J_SIGN = np.array([1, -1, -1, 1, 1, -1.0])
def _joint12():
    perm = np.r_[6:12, 0:6]; sign = np.r_[J_SIGN, J_SIGN]; return perm, sign
def _build(sizes):
    perm, sign, o = [], [], 0
    for kind, k in sizes:
        idx = np.arange(o, o + k)
        if kind == 'same': p, s_ = idx, np.ones(k)
        elif kind == 'pv':   p, s_ = idx, np.array([-1, 1, -1.0])            # pseudo-vector (angular): -x, +y, -z
        elif kind == 'vec':  p, s_ = idx, np.array([1, -1, 1.0])[:k] if k == 3 else np.array([1, -1.0])
        elif kind == 'j12':  jp, js = _joint12(); p, s_ = o + jp, js
        elif kind == 'swap3': p, s_ = np.r_[idx[3:], idx[:3]], np.ones(6)    # touch L(heel,meta,toe) <-> R
        elif kind == 'feet6': p, s_ = np.r_[idx[3:], idx[:3]], np.array([1, -1, 1, 1, -1, 1.0])
        elif kind == 'swap2': p, s_ = idx[::-1], np.ones(2)
        elif kind == 'swap2n': p, s_ = idx[::-1], -np.ones(2)
        perm.append(p); sign.append(s_); o += k
    return np.concatenate(perm).astype(int), np.concatenate(sign)
ACT_PERM, ACT_SIGN = _build([('j12', 12), ('j12', 12), ('j12', 12)])
ACT_SIGN[12:] = 1.0                                     # Kp / Kd scales: swapped, never negated
OBS_SIZES = [('pv', 3), ('vec', 3), ('j12', 12), ('j12', 12), ('j12', 12), ('j12', 12), ('j12', 12),
             ('same', 3), ('same', 1), ('same', 1), ('same', 1), ('same', 2), ('vec', 3), ('same', 1), ('swap3', 6),
             ('same', 1), ('vec', 2), ('feet6', 6), ('same', 1), ('pv', 3), ('vec', 2), ('swap2', 2), ('swap2n', 2)]
OBS_PERM, OBS_SIGN = _build(OBS_SIZES)
OBS_SIGN[30 + 12:30 + 36] = 1.0                         # last_a Kp/Kd part
import os as _os
if _os.environ.get('JUMP_ARM', '0') == '1':   # round 4c: + shoulder pitch (q-ref, qd, last arm action): L<->R swap, sign +
    _P, _S = _build([('swap2', 2)] * 3); OBS_PERM = np.r_[OBS_PERM, 103 + _P]; OBS_SIGN = np.r_[OBS_SIGN, _S]
    _AP = np.r_[ACT_PERM, 37, 36]; _AS = np.r_[ACT_SIGN, 1.0, 1.0]; ACT_PERM, ACT_SIGN = _AP, _AS
assert len(OBS_PERM) in (103, 109) and sorted(OBS_PERM) == list(range(len(OBS_PERM)))
def mobs(o): return (o[..., OBS_PERM] * OBS_SIGN).astype(o.dtype)
def mact(a): return (a[..., ACT_PERM] * ACT_SIGN).astype(a.dtype)
