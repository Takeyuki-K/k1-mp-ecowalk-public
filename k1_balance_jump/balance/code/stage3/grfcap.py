"""grfcap.py : GRF/CoM-based capture state (runtime patch of F1OmniBatch.step).
Every control step, per robot: mj_forward on the current state -> contact wrench per foot, CoP, CMP
(= CoM - F_xy/F_z * z_com), GRF-line distance from CoM (|tau_com| / |F|), centroidal angular momentum L.
Exposes env.g_cop, g_cmp, g_L, g_dline, g_F (N,2,3), g_cap (captured flag), g_dist (disturbance flag).
GCAP=1 : after a disturbance (p_fall > GC_PF, catch on, or ICP out of support with no velocity command),
  once 'captured' for GC_HOLD s -> CoM target re-anchored to the CoM (no walking back to the pre-push spot).
  captured = DCM inside the support capsule (segment between the feet, radius GC_R - margin GC_M)
             & |L_xy| < GC_L & |v_com| < GC_V
Commanded targets (shift / velocity commands) are untouched: re-anchor only with zero velocity command and
only inside a disturbance episode."""
import os, numpy as np, mujoco
ON = int(os.environ.get('GCAP', '0')); LOG = int(os.environ.get('GLOG', '0'))
PF = float(os.environ.get('GC_PF', '0.5')); HOLD = float(os.environ.get('GC_HOLD', '0.3'))
R = float(os.environ.get('GC_R', '0.05')); MARG = float(os.environ.get('GC_M', '0.015'))
LMAX = float(os.environ.get('GC_L', '0.8')); VMAX = float(os.environ.get('GC_V', '0.15'))
EXT = int(os.environ.get('GC_EXT', '0')); OUTS = int(os.environ.get('GC_OUTS', '0')); POLY = int(os.environ.get('GC_POLY', '1')); STOP = int(os.environ.get('GSTOP', '0')); DLMAX = float(os.environ.get('GC_DL', '9'))
FX0, FX1, FY = -0.04, 0.15, 0.045   # foot sole rectangle around feet() point (from the contact geoms)
def poly_margin(xi, fe, hd):
    '''signed distance of xi inside the convex hull of both foot soles (positive = inside)'''
    from scipy.spatial import ConvexHull
    n = len(xi); out = np.zeros(n); c, s_ = np.cos(hd), np.sin(hd)
    loc = np.array([[FX0, -FY], [FX0, FY], [FX1, -FY], [FX1, FY]])
    for i in range(n):
        R = np.array([[c[i], -s_[i]], [s_[i], c[i]]]); P = np.concatenate([fe[i, j] + loc @ R.T for j in range(2)])
        try: h = ConvexHull(P); out[i] = -np.max(h.equations[:, :2] @ xi[i] + h.equations[:, 2])
        except Exception: out[i] = -1
    return out

def seg_dist(p, a, b):
    ab = b - a; t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)

def install():
    if not (ON or LOG): return
    import f1omni_env
    C = f1omni_env.F1OmniBatch
    if getattr(C.step, '_gc', False): return
    ostep = C.step
    def measure(env):
        m = env.m
        if not hasattr(env, '_gd'):
            env._gd = mujoco.MjData(m); env._fr6 = np.zeros(6)
            fb = {m.body('left_ankle_roll_link').id: 0, m.body('right_ankle_roll_link').id: 1}
            gs = np.full(m.ngeom, -1)
            for g in range(m.ngeom):
                b = m.geom_bodyid[g]
                while b > 0 and b not in fb: b = m.body_parentid[b]
                if b in fb: gs[g] = fb[b]
            env._gside = gs
        d = env._gd; n = env.n; st = env.st_out[:, -1]
        F = np.zeros((n, 2, 3)); cop = np.full((n, 2), np.nan); cmp_ = np.full((n, 2), np.nan); L = np.zeros((n, 3)); dl = np.zeros(n); vc = np.zeros((n, 3))
        for i in range(n):
            mujoco.mj_setState(m, d, st[i], env.spec_state); d.ctrl[:] = env._gct[i] if hasattr(env, '_gct') else 0
            mujoco.mj_forward(m, d); mujoco.mj_subtreeVel(m, d)
            c = d.subtree_com[1]; tau = np.zeros(3); cp = np.zeros(3); fz = 0.0
            for ci in range(d.ncon):
                con = d.contact[ci]; s1, s2 = env._gside[con.geom1], env._gside[con.geom2]
                mujoco.mj_contactForce(m, d, ci, env._fr6); fw = con.frame.reshape(3, 3).T @ env._fr6[:3]
                if s1 >= 0 and s2 < 0: fw = -fw
                s = max(s1, s2, 0); F[i, s] += fw; tau += np.cross(con.pos - c, fw); cp += fw[2] * con.pos; fz += fw[2]
            Ft = F[i].sum(0); L[i] = d.subtree_angmom[1]; vc[i] = d.subtree_linvel[1]
            if fz > 1: cop[i] = cp[:2] / fz
            if Ft[2] > 1: cmp_[i] = c[:2] - Ft[:2] / Ft[2] * c[2]
            dl[i] = np.linalg.norm(tau) / max(np.linalg.norm(Ft), 1)
        env.g_F, env.g_cop, env.g_cmp, env.g_L, env.g_dline, env.g_v = F, cop, cmp_, L, dl, vc
    host_ok = {}
    def step(self, a):
        env = self
        if not host_ok.get(id(env)):
            h = env
            while hasattr(h.roll, 'roll'): h = h.roll
            class Rec:
                def __init__(s, inner): s.inner = inner
                def rollout(s, models, datas, state0, ctrl, nstep, **kw):
                    if ctrl.shape[0] == env.n: env._gct = np.array(ctrl[:, nstep - 1])
                    return s.inner.rollout(models, datas, state0, ctrl, nstep=nstep, **kw)
                def __getattr__(s, k): return getattr(s.inner, k)
            h.roll = Rec(h.roll); host_ok[id(env)] = True
        n = env.n
        if EXT and hasattr(env, 'g_pt') and len(env.g_pt) == n and hasattr(env, 'g_dist'):
            ext = np.linalg.norm(env.p_tgt - env.g_pt, axis=1) > 1e-9     # target set from outside (commanded shift) -> not a disturbance
            env.g_dist &= ~ext; env.g_stop &= ~ext
        out = ostep(self, a)
        measure(env)
        if not hasattr(env, 'g_dist') or len(env.g_dist) != n:
            env.g_dist = np.zeros(n, bool); env.g_ct = np.zeros(n); env.g_cap = np.zeros(n, bool); env.g_nre = np.zeros(n); env.g_stop = np.zeros(n, bool)
        fe = np.asarray(env.feet()).reshape(n, 2, -1)[:, :, :2]; xi = env.icp()
        if POLY: env.g_marg = poly_margin(xi, fe, env.hd); din = env.g_marg > MARG
        else: env.g_marg = R - seg_dist(xi, fe[:, 0], fe[:, 1]); din = env.g_marg > MARG
        Lh = np.linalg.norm(env.g_L[:, :2], axis=1); vh = np.linalg.norm(env.g_v[:, :2], axis=1)
        cap = din & (Lh < LMAX) & (vh < VMAX) & (env.g_dline < DLMAX); env.g_cap = cap
        nocmd = np.linalg.norm(env.v_tgt, axis=1) < 0.02
        _, outs = env._support()
        pf = getattr(env, 'p_fall', np.zeros(n)); con = np.asarray(getattr(env, 'cat_on', np.zeros(n)), bool)
        env.g_dist = env.g_dist | (nocmd & ((pf > PF) | con | (bool(OUTS) & outs & (Lh > 1.0)) | ((env.alpha <= 0.05) & (env.g_marg < -0.02))))   # push from standing: DCM leaves the soles while not stepping
        env.g_dist = env.g_dist.astype(bool)
        env.g_ct = np.where(cap & env.g_dist, env.g_ct + 1.0 / env.CTRL_HZ, 0.0)
        if ON:
            re = env.g_dist & (env.g_ct >= HOLD) & nocmd
            if os.environ.get("GC_DBG") and env.t[0] % 100 == 0: print("gcdbg t", env.t[0], "re", re.sum(), "nocmd", nocmd.sum(), "ct>=", (env.g_ct >= HOLD).sum(), "dist", env.g_dist.sum(), flush=True)
            if re.any():
                env.p_tgt[re] = env.c[re, :2]; env.g_dist[re] = False; env.g_ct[re] = 0; env.g_nre[re] += 1
                if STOP: env.g_stop[re] = True
                if os.environ.get("GC_DBG") and env.t[0] % 100 == 0: print("after", env.g_ct[re][:3], env.g_dist[re][:3], env.g_nre.sum(), type(env.g_dist), env.g_dist.dtype, flush=True)
            if STOP:     # stop latch: zero gait command until the gait has closed, then re-anchor once more
                done = env.g_stop & (env.alpha <= 0)
                env.p_tgt[done] = env.c[done, :2]; env.g_stop &= ~done
                env.g_stop &= nocmd
        env.g_pt = env.p_tgt.copy()
        return out
    step._gc = True; C.step = step
    if STOP:
        osch = C._schedule
        def _schedule(self):
            osch(self)
            gs = getattr(self, 'g_stop', None)
            if gs is not None and len(gs) == self.n and gs.any():
                self.vx_c = np.where(gs, 0.0, self.vx_c); self.vy_c = np.where(gs, 0.0, self.vy_c)
                self.p_tgt[gs] = self.c[gs, :2]
        C._schedule = _schedule
    os_ = f1omni_env.stand_all
    def stand_all(env, *a, **k):
        r = os_(env, *a, **k)
        if hasattr(env, 'g_dist'): env.g_dist[:] = False; env.g_ct[:] = 0
        return r
    f1omni_env.stand_all = stand_all
