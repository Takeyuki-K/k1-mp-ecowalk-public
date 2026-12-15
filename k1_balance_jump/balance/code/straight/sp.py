"""Straight-leg standing pose (runtime patch only; the public repo files are not edited).
STAND_KNEE  : stand knee [deg]; hip/ankle pitch scaled with the knee (feet flat, trunk upright).
STAND_OBS   : '1' obs offsets relative to the new pose | '0' original | 'blend' (1-b)*stand + b*orig, b = gait blend
STAND_FAST  : KB>1: pose blend stand->gait ref uses b = min(1, KB*alpha) (knees bend quickly at a step start)
STAND_CR=1  : pre-flex: stand pose -> original (bent) pose when disturbed (|ICP-CoM| > STAND_CR_IC) or stepping/gate on,
              ramp up STAND_CR_UP s, back to straight STAND_CR_DN s after quiet."""
import os, sys, numpy as np
D0 = None; P = None

def stand_pose(P0, k_deg):
    Q = P0.copy(); s = np.radians(k_deg) / P0[3]
    for o in (0, 6):
        Q[o + 0] = P0[o + 0] * s; Q[o + 3] = P0[o + 3] * s; Q[o + 4] = P0[o + 4] * s
        dA = np.radians(float(os.environ.get('STAND_ANK', '0')))   # whole-leg lean: ankle +dA, hip -dA (trunk/feet unchanged)
        Q[o + 4] += dA; Q[o + 0] -= dA
    return Q

KB = float(os.environ.get('STAND_FAST', '1'))
CR_ON = os.environ.get('STAND_CR', '0') == '1'; CR_IC = float(os.environ.get('STAND_CR_IC', '0.03'))
CR_UP = float(os.environ.get('STAND_CR_UP', '0.1')); CR_DN = float(os.environ.get('STAND_CR_DN', '1.0')); CR_HOLD = float(os.environ.get('STAND_CR_HOLD', '0')); CR_EX = float(os.environ.get('STAND_CR_EX', '9')); CR_PF = float(os.environ.get('STAND_CR_PF', '9')); CR_EY = float(os.environ.get('STAND_CR_EY', '9'))

def pose_of(env):
    c = getattr(env, 'crouch', None)
    if not CR_ON or c is None or len(c) != env.n: return np.repeat(P[None], env.n, 0)
    return (1 - c[:, None]) * P[None] + c[:, None] * D0[None]

def patch(k_deg=None):
    global D0, P
    k_deg = float(os.environ.get('STAND_KNEE', 'nan')) if k_deg is None else k_deg
    if not np.isfinite(k_deg): return None
    import k1env, k1env_speed, k1env_walk3
    D0 = k1env.DEFAULT_POSE.copy() if D0 is None else D0
    P = stand_pose(D0, k_deg)
    keep_obs = os.environ.get('STAND_OBS', '1') in ('0', 'blend'); BLEND = os.environ.get('STAND_OBS') == 'blend'
    for nm, mod in list(sys.modules.items()):
        if mod is None or not hasattr(mod, 'DEFAULT_POSE'): continue
        if isinstance(getattr(mod, 'DEFAULT_POSE'), np.ndarray) and getattr(mod, 'DEFAULT_POSE').shape == D0.shape:
            setattr(mod, 'DEFAULT_POSE', P.copy())
    if keep_obs and not getattr(k1env_speed.K1SpeedBatch.obs, '_sp', False):
        orig = k1env_speed.K1SpeedBatch.obs
        def obs(self, *a, **k):
            cur = k1env_speed.DEFAULT_POSE
            if BLEND:
                al = np.clip(max(KB, 1.0) * np.asarray(self.alpha, float)[:, None], 0, 1); Pn = pose_of(self)
                class _B:
                    def __getitem__(s_, ix): return (1 - al) * Pn[:, ix] + al * D0[ix][None]
                k1env_speed.DEFAULT_POSE = _B()
            else:
                k1env_speed.DEFAULT_POSE = D0
            try: return orig(self, *a, **k)
            finally: k1env_speed.DEFAULT_POSE = cur
        obs._sp = True; k1env_speed.K1SpeedBatch.obs = obs
    if (KB > 1 or CR_ON) and not getattr(k1env_walk3.K1Walk3Batch.step, '_sp', False):
        # qbase = (1-al) X + al ref with X = ((1-b) Pn + (b-al) ref)/(1-al)  => (1-b) Pn + b ref
        ostep = k1env_walk3.K1Walk3Batch.step
        def step(self, a):
            env = self
            if CR_ON:
                if not hasattr(env, 'crouch') or len(env.crouch) != env.n: env.crouch = np.zeros(env.n)
                try: ic = np.linalg.norm(env.icp() - env.c[:, :2], axis=1)
                except Exception: ic = np.zeros(env.n)
                dist = (ic > CR_IC) | (np.asarray(env.alpha) > 0) | (np.asarray(getattr(env, 'on', np.zeros(env.n))) > 0.5)
                pf_ = getattr(env, 'p_fall', None)
                if pf_ is not None and len(pf_) == env.n: dist = dist | (pf_ > CR_PF)
                eh = getattr(env, 'e_h', None)
                if eh is not None and len(eh) == env.n: dist = dist | (eh[:, 0] > CR_EX) | (np.abs(eh[:, 1]) > CR_EY)
                if not hasattr(env, 'cr_q') or len(env.cr_q) != env.n: env.cr_q = np.zeros(env.n)
                env.cr_q = np.where(dist, 0.0, env.cr_q + 0.02)
                down = env.cr_q >= CR_HOLD
                env.crouch = np.where(dist, np.minimum(env.crouch + 1.0 / (CR_UP * 50), 1.0), np.where(down, np.maximum(env.crouch - 1.0 / (CR_DN * 50), 0.0), env.crouch))
            class _X:
                def __getitem__(s_, ix):
                    al = env.alpha[:, None]; b = np.clip(KB * al, 0, 1); Pn = pose_of(env)
                    rq = env.lib.sample(env.ph, env.v_lib)['q']
                    return np.where(al < 0.999, ((1 - b) * Pn + (b - al) * rq) / np.maximum(1 - al, 1e-3), rq)
            cur = k1env_walk3.DEFAULT_POSE; k1env_walk3.DEFAULT_POSE = _X()
            try: return ostep(self, a)
            finally: k1env_walk3.DEFAULT_POSE = cur
        step._sp = True; k1env_walk3.K1Walk3Batch.step = step
    return P
