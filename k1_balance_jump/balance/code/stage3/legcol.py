"""legcol.py : leg-leg self-contact monitor (LEGCOL=1). After each env.step, mj_forward on the last substep state of each robot and
count (only while upright, CoM z > 0.45) contacts between a left-leg geom and a right-leg geom (legs collide in this model: contype/conaffinity 1).
env.lc_now (bool per robot, this step), env.lc_n (steps with contact per robot). At exit prints a summary line 'legcol {...}'."""
import os, atexit, json, numpy as np
ON = int(os.environ.get('LEGCOL', '0'))

def setup(m):
    import mujoco
    L, R = set(), set()
    lroot, rroot = m.body('left_hip_pitch_link').id, m.body('right_hip_pitch_link').id
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        while b > 0:
            if b == lroot: L.add(g); break
            if b == rroot: R.add(g); break
            b = m.body_parentid[b]
    return L, R

def check(env):
    import mujoco
    if not hasattr(env, '_lc'):
        env._lc = (mujoco.MjData(env.m),) + setup(env.m); env.lc_n = np.zeros(env.n)
    d, L, R = env._lc; m = env.m; st = env.st_out[:, -1]; out = np.zeros(env.n, bool)
    for i in range(env.n):
        d.qpos[:] = st[i, 1:1 + m.nq]; mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d)
        for c in d.contact[:d.ncon]:
            g1, g2 = c.geom1, c.geom2
            if (g1 in L and g2 in R) or (g1 in R and g2 in L): out[i] = True; break
    up = env.c[:, 2] > 0.45
    if not hasattr(env, 'lc_fell'): env.lc_fell = np.zeros(env.n, bool)
    env.lc_fell |= env.c[:, 2] < 0.35
    out = out & up; env.lc_now = out; env.lc_n += out
    return out

def install():
    if not ON: return
    import f1omni_env as FO
    if getattr(FO, '_lcol', False): return
    FO._lcol = True; ostep = FO.F1OmniBatch.step; S = {}
    def step(self, a):
        o = ostep(self, a); check(self); S['env'] = self; return o
    FO.F1OmniBatch.step = step
    def rep():
        e = S.get('env')
        if e is not None: print('legcol', json.dumps(dict(robots_with_contact=int((e.lc_n > 0).sum()), survivors_with_contact=int(((e.lc_n > 0) & ~e.lc_fell).sum()), survivors=int((~e.lc_fell).sum()), n=int(e.n), steps_max=int(e.lc_n.max()), steps_total=int(e.lc_n.sum()))), flush=True)
    atexit.register(rep)
