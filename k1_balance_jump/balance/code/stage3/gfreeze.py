"""gfreeze.py : 'stand where you are' after a captured push (user t70u: stop where captured, no neat stance needed,
feet need not be together as long as the robot can walk off; humans do not place themselves to a few cm).
GFZ=1 (needs grfcap GCAP=1 GSTOP=1): when grfcap re-anchors a captured robot (g_stop latch) and both feet are loaded,
  * the gait is ended at once: gate/cmd forced off, gait clock frozen, alpha ramped to 0 in GFZ_T s (no closing steps,
    no home / alignment steps);
  * the standing pose is the straight-knee stand pose re-shaped by leg IK to the CURRENT foot placement
    (front-back offset, separation, relative yaw from leg FK), offset added to the leg targets with weight (1 - alpha);
  * while frozen without a command the CoM target follows the CoM (no few-cm position criterion).
Released (normal control again) on: velocity command, commanded target change, DCM leaving the soles
(margin < GFZ_M), fall prediction > GFZ_PF, or catch skill on. The stance offset then fades out with the gait
amplitude (first step starts from the irregular stance)."""
import os, numpy as np
ON = int(os.environ.get('GFZ', '0')); FZT = float(os.environ.get('GFZ_T', '0.3')); FZM = float(os.environ.get('GFZ_M', '-0.03'))
FZPF = float(os.environ.get('GFZ_PF', '0.6')); FZIK = int(os.environ.get('GFZ_IK', '1')); FZSC = float(os.environ.get('GFZ_SC', '1.0'))
FZLIM = float(os.environ.get('GFZ_LIM', '0.25')); FZAL = float(os.environ.get('GFZ_ALL', '0'))
FZDY = float(os.environ.get('GFZ_DYAW', '9')); FZDX = float(os.environ.get('GFZ_DX', '9')); FZDS = float(os.environ.get('GFZ_DS', '9'))
FZLEG = int(os.environ.get('GFZ_LEG', '0')); FZLA = float(os.environ.get('GFZ_LA', '0.5')); FZLD = float(os.environ.get('GFZ_LD', '0.85'))
FZST = float(os.environ.get('GFZ_ST', '0'))
FZEH = int(os.environ.get('GFZ_EH', '1'))
FZDSL = float(os.environ.get('GFZ_DSL', '-9')); FZMIN = float(os.environ.get('GFZ_MIN', '-9'))
FZPRE = float(os.environ.get('GFZ_PRE', '0')); FZPH = int(os.environ.get('GFZ_PH', '0'))
FZSOFT = int(os.environ.get('GFZ_SOFT', '0'))
FZSTD = float(os.environ.get('GFZ_STD', '0'))
FZV = float(os.environ.get('GFZ_V', '9')); FZDR = float(os.environ.get('GFZ_DR', '9'))
FZBL = int(os.environ.get('GFZ_BL', '0'))
FZDRS = int(os.environ.get('GFZ_DRSTEP', '1'))
FZTG = int(os.environ.get('GFZ_TGT', '1')); FZCX = float(os.environ.get('GFZ_CX', '0.018')); FZK = float(os.environ.get('GFZ_K', '0.05')); FZL = float(os.environ.get('GFZ_L', '0.5'))

def install():
    if not ON: return
    import f1omni_env, sp
    C = f1omni_env.F1OmniBatch
    if getattr(C.step, '_fz', False): return
    ostep = C.step; osch = C._schedule; oext = C._extra_targets
    def ensure(env):
        if not hasattr(env, 'fz') or len(env.fz) != env.n:
            env.fz = np.zeros(env.n, bool); env.fz_off = np.zeros((env.n, 12)); env.fz_n = np.zeros(env.n); env.fz_pt = None; env.fz_m0 = np.zeros(env.n); env.fz_offb = np.zeros((env.n, 12)); env.fz_soft = np.zeros(env.n, bool); env.fz_st = np.zeros(env.n); env.fz_pre = np.zeros(env.n); env.fz_ph0 = -np.ones(env.n); env.fz_crp = np.zeros(env.n)
    def stance_off(env, ids, base=None):
        q12 = env.qpos()[ids][:, env.qadr[:12]]
        B0 = sp.P if base is None else base
        if not FZIK: return np.clip(q12 - B0[None, :12], -FZLIM, FZLIM)
        dx, dy, dyaw = env.legfk.foot_offsets(q12)
        sep0 = env.sep0; P = np.repeat(B0[None, :12], len(ids), 0); off = np.zeros((len(ids), 12))
        for side, k0, sg in (('left', 0, 1.0), ('right', 6, -1.0)):
            h2 = (dx / 2) ** 2 + ((dy - sep0) / 2) ** 2
            dp = np.stack([sg * dx / 2 * FZSC, sg * (dy - sep0) / 2 * FZSC, h2 / (2 * FZL) * (FZL > 0)], 1)   # feet up = pelvis lower: keep leg length (no over-straight knee)
            dq, _ = env.legfk.ik_shift(side, P[:, k0:k0 + 6], dp, sg * dyaw / 2 * FZSC)
            off[:, k0:k0 + 6] = dq
        return np.clip(off, -FZLIM, FZLIM)
    def release_mask(env):
        n = env.n
        vcmd = np.linalg.norm(env.v_tgt, axis=1) > 0.02
        ext = np.zeros(n, bool)
        if env.fz_pt is not None and len(env.fz_pt) == n: ext = np.linalg.norm(env.p_tgt - env.fz_pt, axis=1) > 1e-9
        mg = getattr(env, 'g_marg', np.zeros(n)); pf = getattr(env, 'p_fall', np.zeros(n)); con = np.asarray(getattr(env, 'cat_on', np.zeros(n)), bool)
        if len(mg) != n: mg = np.zeros(n)
        dr = (env.fz_m0 - mg > FZDR) if FZDR < 9 else np.zeros(n, bool)
        return vcmd | ext | (mg < FZM) | (pf > FZPF) | con | (dr & env.fz)
    def step(self, a):
        env = self; ensure(env); n = env.n
        rel = env.fz & release_mask(env)
        if FZST > 0:     # walk-off from an irregular stance: first FZST s in-place steps (feet re-placed while swinging), then the command
            vrel = rel & (np.linalg.norm(env.v_tgt, axis=1) > 0.02) & (np.abs(env.fz_off).max(1) > 0.02)
            mg = getattr(env, 'g_marg', np.zeros(n))
            sel_ = vrel & (mg > FZM); env.fz_st[sel_] = FZST; env.fz_pre[sel_] = FZPRE
            if FZPH and sel_.any():   # first swing = the less loaded leg (CoM side stays as stance)
                f = env.feet()[:, :, :2]; mid = f.mean(1); r = env._rot(env.c[:, :2] - mid, env.hd)
                env.fz_ph0[sel_] = np.where(r[sel_, 1] < 0, 0.10, 0.60)
        if FZST > 0:     # irregular stance left without freeze (released) + a command now -> same walk-off start
            vs = ~env.fz & (env.fz_st <= 0) & (env.alpha <= 0) & (np.linalg.norm(env.v_tgt, axis=1) > 0.02) & (np.abs(env.fz_off).max(1) > 0.02)
            env.fz_st[vs] = FZST; env.fz_pre[vs] = FZPRE
        if FZSTD > 0:    # released because the DCM drifted towards the edge: corrective in-place steps (feet re-placed), then normal closing
            mg2 = getattr(env, 'g_marg', np.zeros(n)); dr = rel & ((mg2 < FZM) | ((env.fz_m0 - mg2 > FZDR) & bool(FZDRS))) & (np.linalg.norm(env.v_tgt, axis=1) <= 0.02)
            env.fz_st[dr] = FZSTD; env.fz_pre[dr] = 0
        env.fz &= ~rel
        env.fz_st = np.maximum(env.fz_st - 1.0 / env.CTRL_HZ, 0); env.fz_pre = np.maximum(env.fz_pre - 1.0 / env.CTRL_HZ, 0)
        pre = env.fz_pre > 0
        if FZPH:
            go1 = (env.fz_ph0 >= 0) & ~pre & (env.alpha <= 0)
            env.ph = np.where(go1, env.fz_ph0, env.ph); env.fz_ph0[go1 | (env.fz_st <= 0)] = -1
        if FZSOFT:   # soft variant: captured -> gate off, normal gait closing (finish the step, close the legs), no freeze
            gs0 = getattr(env, 'g_stop', np.zeros(n, bool))
            if len(gs0) == n: env.fz_soft |= gs0 & ~release_mask(env)
            env.fz_soft &= ~release_mask(env) & (env.alpha > 0)
            if FZSOFT == 1: return _post(env, ostep(self, a))
        # enter: captured (grfcap stop latch) and both feet loaded
        gs = getattr(env, 'g_stop', np.zeros(n, bool))
        if FZAL:   # also every standing robot without command (not only after pushes)
            gs = gs | ((env.alpha > 0) & (np.linalg.norm(env.v_tgt, axis=1) < 0.02) & (env.cmd < 0.5))
        if len(gs) == n and gs.any():
            touch = np.concatenate([env.s(f'{s}_{p}_touch') for s in ('left', 'right') for p in ('heel', 'meta', 'toe')], 1)
            ds = (touch[:, :3].sum(1) > 5) & (touch[:, 3:].sum(1) > 5)
            new = gs & ds & ~env.fz & ~release_mask(env)
            if new.any() and FZMIN > -9: new &= getattr(env, 'g_marg', np.ones(n)) > FZMIN
            if new.any() and FZV < 9: new &= np.linalg.norm(env.g_v[:, :2], axis=1) < FZV
            if new.any() and (min(FZDY, FZDX, FZDS) < 9 or FZDSL > -9):   # only stances the gait can start from (else normal closing steps)
                dx, dy, dyaw = env.legfk.foot_offsets(env.qpos()[:, env.qadr[:12]])
                new &= (np.abs(dyaw) < FZDY) & (np.abs(dx) < FZDX) & (dy - env.sep0 < FZDS) & (dy - env.sep0 > FZDSL)
            if new.any():
                ids = np.where(new)[0]; env.fz[ids] = True; env.fz_m0[ids] = env.g_marg[ids]; env.fz_n[ids] += 1; env.fz_off[ids] = stance_off(env, ids)
                if FZBL and sp.D0 is not None: env.fz_offb[ids] = stance_off(env, ids, sp.D0)
        fz = env.fz.copy()
        if fz.any():
            env.alpha = np.where(fz, np.maximum(env.alpha - 1.0 / (FZT * env.CTRL_HZ), 0.0), env.alpha)
        ph0 = env.ph.copy()
        out = ostep(self, a)
        if FZSOFT: env.fz_soft &= env.alpha > 0
        env.ph = np.where(fz, ph0, env.ph)
        if FZPRE > 0 and hasattr(env, 'crouch') and len(env.crouch) == n:
            p = env.fz_pre > 0
            if p.any(): env.crouch[p] = np.minimum(1.0, np.maximum(env.crouch[p], env.fz_crp[p]) ); env.fz_crp[p] = np.minimum(1.0, env.fz_crp[p] + 1.0 / (FZPRE * env.CTRL_HZ))
            env.fz_crp[~p] = env.crouch[~p]
        if fz.any():
            if FZTG:     # CoM target -> centre of the (irregular) support: feet midpoint + nominal forward offset
                f = env.feet()[:, :, :2]; mid = f.mean(1); hv = np.stack([np.cos(env.hd), np.sin(env.hd)], 1)
                tg = mid + FZCX * hv
                nw = fz & ~getattr(env, '_fzprev', np.zeros(n, bool))
                env.p_tgt[nw] = env.c[nw, :2]
                env.p_tgt[fz] += FZK * (tg[fz] - env.p_tgt[fz])
            else:
                env.p_tgt[fz] = env.c[fz, :2]
        env._fzprev = fz
        if FZEH and env.fz.any() and hasattr(env, 'e_h'): env.e_h[env.fz] = 0.0     # crouch rule: no few-cm target error while frozen -> knees straighten
        if FZLEG:    # offset of each leg removed only while that leg is swinging (a loaded foot cannot move)
            if env.fz_off.any():
                c = env.lib.sample(env.ph, env.v_lib)['contact']
                for j, k0 in ((0, 0), (1, 6)):
                    sw = (~env.fz) & (env.alpha > FZLA) & ~(c[:, j] > 0.5).any(1)
                    env.fz_off[sw, k0:k0 + 6] *= FZLD; env.fz_offb[sw, k0:k0 + 6] *= FZLD
                z_ = np.abs(env.fz_off).max(1) < 1e-3; env.fz_off[z_] = 0; env.fz_offb[z_] = 0
        else:
            env.fz_off[(~env.fz) & (env.alpha >= 0.99)] = 0
        env.fz_pt = env.p_tgt.copy()
        return out
    def _post(env, out):
        env.fz_soft &= env.alpha > 0; env.fz_pt = env.p_tgt.copy(); return out
    def _schedule(self):
        osch(self); ensure(self)
        q = self.fz_soft
        if q.any():
            self.cmd[q] = 0.0; self.v_cmd[q] = 0.0; self.on[q] = False; self.gf[q] = np.minimum(self.gf[q], -1.0); self.vx_c[q] = 0.0; self.vy_c[q] = 0.0
        f = self.fz
        if f.any():
            self.cmd[f] = 0.0; self.v_cmd[f] = 0.0; self.on[f] = False; self.gf[f] = np.minimum(self.gf[f], -1.0)
            self.vx_c[f] = 0.0; self.vy_c[f] = 0.0; self.mode[f] = False; self.om_on[f] = 0
        s = (self.fz_st > 0) & (self.fz_pre <= 0)
        p = self.fz_pre > 0
        if p.any():
            self.cmd[p] = 0.0; self.v_cmd[p] = 0.0; self.on[p] = False; self.vx_c[p] = 0.0; self.vy_c[p] = 0.0; self.mode[p] = False
        if s.any():
            self.cmd[s] = 1.0; self.on[s] = True; self.gf[s] = np.maximum(self.gf[s], 1.0); self.v_cmd[s] = 0.0
            self.vx_c[s] = 0.0; self.vy_c[s] = 0.0; self.mode[s] = self.mode[s] & (self.alpha[s] > 0)
    def _extra_targets(self, tgt, a):
        oext(self, tgt, a); ensure(self)
        if self.fz_off.any():
            w = np.ones(self.n) if FZLEG else (1.0 - self.alpha)
            off = self.fz_off
            if FZBL and hasattr(self, 'crouch') and len(self.crouch) == self.n:   # offset for the current stand pose (straight <-> pre-flexed)
                c = self.crouch[:, None]; sc = np.where(np.abs(self.fz_off) > 0, 1.0, 0.0)
                off = (1 - c) * self.fz_off + c * self.fz_offb * sc
            tgt[:, :12] += w[:, None] * off
    step._fz = True; C.step = step; C._schedule = _schedule; C._extra_targets = _extra_targets
    os_ = f1omni_env.stand_all
    def stand_all(env, *a, **k):
        r = os_(env, *a, **k)
        if hasattr(env, "fz"): env._fzprev = np.zeros(env.n, bool); env.fz[:] = False; env.fz_off[:] = 0; env.fz_offb[:] = 0; env.fz_n[:] = 0; env.fz_pt = None; env.fz_soft[:] = False; env.fz_st[:] = 0; env.fz_pre[:] = 0; env.fz_ph0[:] = -1
        return r
    f1omni_env.stand_all = stand_all
