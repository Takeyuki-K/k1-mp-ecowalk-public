"""tcatch.py : stage-5 computed-target catch on top of BGF2c (runtime patch, installed after runp3's patches).
The touchdown target stays catch.py's LIPM formula  xi_td = p + (xi - p) exp(w T_rem)  fed to the trained catch skills
(CAT_OBS command slots + reference IK shift). Stage 5 changes only:
 (a) margin model (phase a, while the push acts): target = xi_td + b * unit(xi_td - p),  b = T5_B + T5_K |xi - c|, b <= T5_BMAX
     -> the landed CMP lies beyond the DCM by b, so the force line passes OUTSIDE the CoM on the push side and the DCM is driven back.
     Phase b (recovery) is catch.py's own: after touchdown D decays to 0 and the post-catch capture command (CAT_POST/PKIC) brings
     CMP -> DCM -> CoM (stop where caught).
 (b) T5_LAT: allowed crossing of the catch target (catch.LAT, default 0.05).
 (c) trigger/direction from the push (T5_DIR=1): side-vs-back of a new catch is latched from the initial DCM jump (xi - c, heading
     frame), not from the DCM relative to the support centre; passed to catch2 via env.xc_side.
T5=0 -> BGF2c exactly.
Stage 7 additions:
 (e) T7_FRONT=1: front catches allowed (catch.DIR='all', catchfix front-cancel disabled). A new FRONT catch (ic_x > T7_FKR |ic_y|) is cancelled
     while |xi - c| < T7_FGATE (small/medium front pushes keep BGF2c's natural forward stepping). Latched env.t7_front -> front skill (tcmirror T7_SFRONT).
 (f) env.t7_bxl latched for BACK catches with |xi - c| > T7_BXR at the trigger -> extra-large back skill (tcmirror T7_SBXL).
Stage 6 additions:
 (d) T6_GATE=g (m): a newly triggered SIDE catch is cancelled (as catchfix does) when |xi - c| < g at the trigger -> small side pushes
     keep BGF2c's natural F1 recovery instead of the side catch skill. T6_GFIRST=1 (default): only the first catch of an episode is gated.  Default 0 = off."""
import os, numpy as np
ON = int(os.environ.get('T5', '0')); B = float(os.environ.get('T5_B', '0.03')); K = float(os.environ.get('T5_K', '0.0'))
BMAX = float(os.environ.get('T5_BMAX', '0.15')); LAT = os.environ.get('T5_LAT'); DIRL = int(os.environ.get('T5_DIR', '1'))
GATE = float(os.environ.get('T6_GATE', '0')); FRONT = int(os.environ.get('T7_FRONT', '0')); FGATE = float(os.environ.get('T7_FGATE', '0')); FKR = float(os.environ.get('T7_FKR', '0.7')); BXR = float(os.environ.get('T7_BXR', '0.235')); FDMAX = float(os.environ.get('T9_FDMAX', '0')); BXF = int(os.environ.get('T7_BXF', '0')); SBR = float(os.environ.get('T6_SBIG_R', '0.235')); SBRR = float(os.environ['T13_SBR_RIGHT']) if os.environ.get('T13_SBR_RIGHT') else None; FIRST = int(os.environ.get('T6_GFIRST', '1')); BKR = float(os.environ.get('T5_BKR', '0.7')); COOL = os.environ.get('T5_COOL')   # re-trigger cool-down after a catch (hop / re-step allowed)


def install():
    print('tcatch', dict(ON=ON, B=B, K=K, BMAX=BMAX, LAT=LAT, DIR=DIRL, GATE=GATE), flush=True)
    if not ON: return
    import tcmirror; tcmirror.install()
    import ftwostep; ftwostep.install()
    import stopfix; stopfix.install()
    import f1omni_env as FO, catch as CA
    if getattr(FO, '_t5', False): return
    FO._t5 = True
    if LAT is not None: CA.LAT = float(LAT)
    if FRONT:     # exact CAT_DIR=nofront + catchfix for every robot, except big front ones (Q) which may trigger a front catch
        CA.DIR = 'all'
        import catchfix as CF; R0 = CF.R
        print('tcatch: front catches ON, FGATE', FGATE, flush=True)
    osch = FO.F1OmniBatch._schedule
    def _schedule(self):
        if hasattr(self, 'cat_on'):
            ic = np.linalg.norm(self.icp() - self.c[:, :2], axis=1)
            CA.MARG = np.minimum(B + K * ic, BMAX)[:, None]
            on0 = self.cat_on.copy()
        else: on0 = None
        if FRONT and on0 is not None:
            r, _ = self._support(); frr = (r[:, 0] > 0.06) & (r[:, 0] > 0.7 * np.abs(r[:, 1]))
            ic_ = self._rot(self.icp() - self.c[:, :2], self.hd)
            Q = frr & (ic_[:, 0] > 0) & (ic_[:, 0] > FKR * np.abs(ic_[:, 1])) & (np.linalg.norm(ic_, axis=1) > FGATE) & ~self.cat_on
            blk = frr & ~Q; cool0 = self.cat_cool.copy(); self.cat_cool[blk] = np.maximum(cool0[blk], 1.0)
            CF.R = -1e9 if Q.any() else R0
        osch(self)
        if FRONT and on0 is not None:
            self.cat_cool[blk] = np.maximum(cool0[blk] - 1.0 / self.CTRL_HZ, 0); CF.R = R0
            if Q.any():     # catchfix for the non-Q robots of this step (it was disabled above)
                nw = self.cat_on & ~on0 & ~Q
                if nw.any():
                    icq = self._rot(self.icp() - self.c[:, :2], self.hd); bad = nw & (icq[:, 0] > -R0 * np.abs(icq[:, 1]))
                    if bad.any():
                        self.cat_on &= ~bad; self.cat_u[bad] = 0; self.cat_D[bad] = 0; self.cat_n -= bad
                        self.mode[bad] = False; self.om_on[bad] = 0; self.alpha[bad] = 0; self.cmd[bad] = 0
                        self.cfx_n = getattr(self, 'cfx_n', 0) + int(bad.sum())
        if on0 is None: return
        if not hasattr(self, 't5_tgt'): self.t5_tgt = np.full((self.n, 2), np.nan)
        c = self.cat_on
        if c.any():     # world touchdown target (same formula as catch.py incl. margin), frozen after FREEZE of the swing
            import omni_env as OE
            sw = self._sw[self.cat_leg]; tau = self.cat_u / sw; upd = c & (tau < CA.FREEZE)
            w0 = np.sqrt(9.81 / np.maximum(self.c[:, 2], 0.3)); Trem = np.maximum(sw * (1 - tau), 0.0) * OE.TC_OM
            f = self.feet()[:, :, :2]; pp = f[np.arange(self.n), 1 - self.cat_leg]; xi = self.icp()
            xtd = pp + (xi - pp) * np.exp(w0 * Trem)[:, None]; dv = xtd - pp
            xtd = xtd + dv / np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-6) * CA.MARG
            dd = xtd - pp; dn = np.linalg.norm(dd, axis=1, keepdims=True); xtd = pp + dd * np.minimum(1, (CA.DMAX + 0.15) / np.maximum(dn, 1e-6))
            self.t5_tgt = np.where(upd[:, None], xtd, self.t5_tgt)
        if FDMAX > 0 and hasattr(self, 't7_front'):     # stage 9: modest forward reach for big FRONT catches (earlier touchdown)
            fm = self.cat_on & self.t7_front
            if fm.any():
                dn = np.linalg.norm(self.cat_D, axis=1, keepdims=True); sc = np.minimum(1, FDMAX / np.maximum(dn, 1e-6))
                self.cat_D = np.where(fm[:, None], self.cat_D * sc, self.cat_D)
        if COOL is not None: self.cat_cool = np.minimum(self.cat_cool, float(COOL))
        if not DIRL: return
        new = self.cat_on & ~on0
        if not hasattr(self, 'xc_side'): self.xc_side = np.zeros(self.n, bool)
        if new.any():
            ic = self._rot(self.icp() - self.c[:, :2], self.hd)
            bk = (ic[:, 0] < 0) & (-ic[:, 0] > BKR * np.abs(ic[:, 1]))
            self.xc_side = np.where(new, ~bk, self.xc_side)
            _sbr = np.where(ic[:, 1] < 0, SBRR, SBR) if SBRR is not None else SBR   # stage 13: separate big gate for RIGHT (ic_y<0) catches
            self.t6_big = np.where(new, np.linalg.norm(ic, axis=1) > _sbr, getattr(self, 't6_big', np.zeros(self.n, bool)))
            icn = np.linalg.norm(ic, axis=1)
            fr = (ic[:, 0] > 0) & (ic[:, 0] > FKR * np.abs(ic[:, 1]))
            self.t7_front = np.where(new, fr, getattr(self, 't7_front', np.zeros(self.n, bool)))
            self.t7_bxl = np.where(new, bk & (icn > BXR) & ((self.cat_n <= 1) if BXF else True), getattr(self, 't7_bxl', np.zeros(self.n, bool)))
            if not hasattr(self, 't7_ic0'): self.t7_ic0 = np.full(self.n, np.nan)
            self.t7_ic0 = np.where(new & np.isnan(self.t7_ic0), icn, self.t7_ic0)
            if FRONT and FGATE > 0:
                bad = new & fr & (icn < FGATE)
                if bad.any():
                    self.cat_on &= ~bad; self.cat_u[bad] = 0; self.cat_D[bad] = 0; self.cat_n -= bad
                    self.mode[bad] = False; self.om_on[bad] = 0; self.alpha[bad] = 0; self.cmd[bad] = 0
                    self.xc_side[bad] = False; self.t7_front[bad] = False; self.t7_fgated = getattr(self, 't7_fgated', 0) + int(bad.sum())
                    new = new & ~bad
            if GATE > 0:
                bad = new & ~bk & (np.linalg.norm(ic, axis=1) < GATE)
                if FIRST: bad &= (self.cat_n <= 1)
                if bad.any():
                    self.cat_on &= ~bad; self.cat_u[bad] = 0; self.cat_D[bad] = 0; self.cat_n -= bad
                    self.mode[bad] = False; self.om_on[bad] = 0; self.alpha[bad] = 0; self.cmd[bad] = 0
                    self.xc_side[bad] = False; self.t6_gated = getattr(self, 't6_gated', 0) + int(bad.sum())
    FO.F1OmniBatch._schedule = _schedule
    import sidecap; sidecap.install()
    import armtrig; armtrig.install()
    import legsel; legsel.install()
