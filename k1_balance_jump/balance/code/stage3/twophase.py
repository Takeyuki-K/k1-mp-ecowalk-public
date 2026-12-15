"""twophase.py : XT=1 two-phase side catch for big side pushes (t70s546: "浅く交差してから素早く外に踏み出す").
Phase 1 (shallow cross): when the DCM (rel. CoM, heading frame) is sideways (|icy| > |icx|) and |icy| > XT_R, F1 keeps control
  (its natural trail-leg crossover); optional cap of the cross depth XT_XMAX (trail foot may pass the lead foot laterally by at most
  XT_XMAX; F1 swing target is pulled back by a joint-space feed-forward).
Phase 2 (fast outward step): at trail touchdown (or XT_TMAX after the start) a catch is started on the LEAD (pushed-side) leg:
  catch.py DCM-based landing target (outward, LAT clamp only forbids crossing), phase rate x XT_RATE, env.xc_side -> CAT_SKILL_SIDE.
Install after catchfix (outer wrapper), so CFX cannot cancel the phase-2 catch."""
import os, numpy as np
ON = int(os.environ.get('XT', '0')); R = float(os.environ.get('XT_R', '0.20')); TMAX = float(os.environ.get('XT_TMAX', '0.6'))
RATE = float(os.environ.get('XT_RATE', '1.0')); XMAX = float(os.environ.get('XT_XMAX', '9')); FFG = float(os.environ.get('XT_FFG', '1.0'))
DBG = os.environ.get('XT_DBG'); P1 = int(os.environ.get('XT_P1', '0')); MODE = os.environ.get('XT_MODE', 'cat'); WIN = float(os.environ.get('XT_WIN', '1.5')); HOLD = float(os.environ.get('XT_HOLD', '2.0'))

def install():
    if not ON: return
    import f1omni_env as FO
    if getattr(FO, '_xt', False): return
    FO._xt = True
    osch = FO.F1OmniBatch._schedule; orm = FO.F1OmniBatch._rate_mult; oet = FO.F1OmniBatch._extra_targets; ores = FO.F1OmniBatch.reset
    def _init(self):
        n = self.n
        self.xt_st = np.zeros(n, int); self.xt_t = np.zeros(n); self.xt_lead = np.zeros(n, int); self.xt_lift = np.zeros(n, bool)
        self.xt_n1 = 0; self.xt_n2 = 0; self.xt_ff = np.zeros((n, 12)); self.xt_xd = np.zeros(n)   # max cross depth seen
        if not hasattr(self, 'xc_side'): self.xc_side = np.zeros(n, bool)
    def reset(self, ids):
        ores(self, ids)
        if hasattr(self, 'xt_st') and len(ids):
            self.xt_st[ids] = 0; self.xt_t[ids] = 0; self.xt_lift[ids] = False; self.xt_ff[ids] = 0; self.xt_xd[ids] = 0; self.xc_side[ids] = False
    def _schedule(self):
        osch(self)
        if not hasattr(self, 'cat_on'): return
        if not hasattr(self, 'xt_st'): _init(self)
        n = self.n; dt = 1.0 / self.CTRL_HZ
        ic = self._rot(self.icp() - self.c[:, :2], self.hd)
        fz = self.feet()[:, :, 2]; fz = fz - fz.min(1, keepdims=True)
        # start phase 1
        st = (self.xt_st == 0) & ~self.cat_on & ((getattr(self, 'xt_cool', np.zeros(n)) <= 0) if MODE == 'res' else True) & (np.abs(ic[:, 1]) > np.abs(ic[:, 0])) & (np.abs(ic[:, 1]) > R)
        if st.any():
            self.xt_st[st] = 1; self.xt_t[st] = 0; self.xt_lead = np.where(st, np.where(ic[:, 1] >= 0, 0, 1), self.xt_lead); self.xt_lift[st] = False
            self.xt_n1 += int(st.sum())
            if DBG: print('xt p1', self.t[0], np.where(st)[0][:8], np.round(ic[st][:2], 3), flush=True)
        p1 = self.xt_st == 1
        if p1.any():
            self.xt_t = np.where(p1, self.xt_t + dt, self.xt_t)
            tr = 1 - self.xt_lead; ztr = fz[np.arange(n), tr]
            self.xt_lift |= p1 & (ztr > 0.015)
            # cross depth: how far the trail foot passed the lead foot laterally (heading frame, toward the fall side)
            f = self._rot((self.feet()[:, :, :2] - self.c[:, None, :2]).reshape(-1, 2), np.repeat(self.hd, 2)).reshape(n, 2, 2)[:, :, 1]
            sg = np.where(self.xt_lead == 0, 1.0, -1.0); d = sg * (f[np.arange(n), tr] - f[np.arange(n), self.xt_lead])
            self.xt_xd = np.where(p1, np.maximum(self.xt_xd, d), self.xt_xd)
            go = p1 & ~self.cat_on & ((self.xt_lift & (ztr < 0.006)) | (self.xt_t > TMAX))
            if MODE == 'res': go = go & False
            if go.any():     # phase 2: catch step with the lead leg (same set-up as catch.py's trigger)
                leg = self.xt_lead; fe = self.feet()[:, :, :2]
                self.cat_leg = np.where(go, leg, self.cat_leg)
                self.cat_f0[go] = fe[go, leg[go]]; self.cat_p0[go] = self.qpos()[go, :2]
                self.ph = np.where(go, (self._lo[self.cat_leg] - 0.005) % 1.0, self.ph)
                self.alpha = np.where(go, 1.0, self.alpha)
                self.cat_u[go] = 0; self.cat_D[go] = 0; self.cat_on |= go; self.cat_n += go; self._cat_ph[go] = self.ph[go]
                self.cmd = np.where(go, 1.0, self.cmd); self.mode = self.mode | go; self.om_on = self.mode.astype(float)
                self.xc_side |= go; self.xt_st[go] = 2; self.xt_t[go] = 0; self.xt_n2 += int(go.sum())
                if DBG: print('xt p2', self.t[0], np.where(go)[0][:8], 'xd', np.round(self.xt_xd[go][:4], 3), flush=True)
            p1b = p1 & (self.xt_st == 1) & self.cat_on     # another catch took over in phase 1 -> leave it alone
            self.xt_st[p1b] = 3
        if MODE == 'res':
            if not hasattr(self, 'xt_up'): self.xt_up = np.zeros((n, 2), bool); self.xt_cool = np.zeros(n)
            up = fz > 0.015; dn = fz < 0.006
            self.xt_td = ((self.xt_st == 1)[:, None] & self.xt_up & dn).any(1)
            self.xt_up = np.where(up, True, np.where(dn, False, self.xt_up))
            self.xt_cool = np.maximum(self.xt_cool - dt, 0)
            end = (self.xt_st == 1) & ((self.xt_t > WIN) | self.cat_on)
            self.xt_st[end] = 0; self.xt_xd[end] = 0; self.xt_cool[end] = 1.0; self.xt_n2 += int(end.sum())
        if P1 and hasattr(self, 'cat_side'):     # side skill also drives phase 1 (shallow cross)
            q = self.xt_st == 1; self.cat_side = self.cat_side | q; self.cat_big = self.cat_big & ~q
        p2 = self.xt_st >= 2
        self.xt_t = np.where(p2, self.xt_t + dt, self.xt_t)
        rel = p2 & ~self.cat_on & (self.xt_t > HOLD)
        self.xt_st[rel] = 0; self.xc_side[rel] = False; self.xt_xd[rel] = 0
    def _rate_mult(self, Tv):
        r = orm(self, Tv)
        if RATE != 1.0 and hasattr(self, 'xt_st'): r = r * np.where((self.xt_st == 2) & self.cat_on, RATE, 1.0)
        return r
    def _extra_targets(self, tgt, a):
        oet(self, tgt, a)
        if XMAX >= 9 or not hasattr(self, 'xt_st'): return
        # phase 1 cross-depth cap: pull the trail swing target back toward the stance foot if it would cross more than XMAX
        on = (self.xt_st == 1) & ~self.mode
        want = np.zeros((self.n, 12)); swm = np.zeros((self.n, 12), bool)
        if on.any():
            from f1bal_env import quat_mat
            q12 = self.qpos()[:, self.qadr[:12]]
            for side, k0, o0, lead in (('left', 0, 6, 1), ('right', 6, 0, 0)):
                i = np.where(on & (self.xt_lead == lead))[0]     # trail = this side
                if not len(i): continue
                po, _ = self.legfk.fk('right' if side == 'left' else 'left', q12[i, o0:o0 + 6])
                ps, _ = self.legfk.fk(side, tgt[i, k0:k0 + 6])
                sgf = -1.0 if side == 'left' else 1.0       # fall direction (toward the lead side) in pelvis y
                depth = sgf * (ps[:, 1] - po[:, 1])
                sy = -sgf * np.clip(FFG * (depth - XMAX), 0, 0.15)
                dq, _ = self.legfk.ik_shift(side, tgt[i, k0:k0 + 6], np.stack([np.zeros(len(i)), sy, np.zeros(len(i))], 1), np.zeros(len(i)))
                want[i, k0:k0 + 6] = np.clip(dq, -0.5, 0.5); swm[i, k0:k0 + 6] = True
        self.xt_ff = np.where(swm, self.xt_ff + 0.3 * (want - self.xt_ff), 0.9 * self.xt_ff)
        tgt[:, :12] += self.xt_ff
    FO.F1OmniBatch._schedule = _schedule; FO.F1OmniBatch._rate_mult = _rate_mult; FO.F1OmniBatch._extra_targets = _extra_targets
    FO.F1OmniBatch.reset = reset
    if P1:
        import catchskill as CS
        oact = CS.active
        def active(env):
            a = oact(env)
            return a | (env.xt_st == 1) if hasattr(env, 'xt_st') else a
        CS.active = active
