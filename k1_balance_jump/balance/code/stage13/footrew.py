"""footrew.py (stage 8): sole pitch of each foot in the world frame from pelvis quat + leg FK (no XML change).
sole_pitch(env) -> (n, 2) rad, + = toe down (front edge lower) / - = heel-first."""
import numpy as np, sys
sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_mp_gait56_ankle_spring')
from legkin import LegFK
_FK = {}
def quat_R(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
def sole_pitch_q(m, q):
    if id(m) not in _FK:
        _FK[id(m)] = (LegFK(m), [m.jnt_qposadr[m.joint(f'left_{j}_joint').id] for j in ('hip_pitch',)][0], m.jnt_qposadr[m.joint('right_hip_pitch_joint').id])
    fk, la, ra = _FK[id(m)]
    Rp = quat_R(q[:, 3:7]); out = []
    for side, a in (('left', la), ('right', ra)):
        _, Rl = fk.fk(side, q[:, a:a + 6]); Rw = Rp @ Rl
        out.append(-np.arcsin(np.clip(Rw[:, 2, 0], -1, 1)))
    return np.stack(out, 1)
def sole_pitch(env):
    return sole_pitch_q(env.m, env.qpos())
