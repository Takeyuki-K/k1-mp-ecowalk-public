"""ikcatch.py : stage-4 physics catch (IKC=1). Fall prediction (LIPM DCM) -> computed ankle touchdown point -> leg IK.
Nothing is learned about WHERE the foot goes. Optional per-robot 'style' parameters (RL layer c) via env.ikc_style.

Trigger (IKC_TRIG): 'cat' = take over exactly when the BGF2c catch logic fires (catch.py cat_on rising; front falls stay
with F1 walking as in BGF2c), 'all' = own rule: DCM outside the support (env._support out) and p_fall > IKC_THR, any dir.
Per robot, from the trigger:
  swing leg = leg on the DCM's lateral side (feet midpoint frame); stance leg = the other.
  target (world xy, recomputed each control step until IKC_FRZ of the swing):
     xi_td = p_s + (xi - p_s) exp(w T_rem)            p_s = stance ankle, xi = DCM, w = sqrt(g / z_c), T_rem = remaining swing
     a*    = xi_td + IKC_MARG * unit(xi_td - p_s)       (margin beyond the DCM -> the DCM converges back = stop, not only balance)
     clamps: |a* - p_s| <= IKC_DMAX (reach), lateral gap to the stance ankle >= IKC_SEP on the swing side unless crossing
     is allowed (IKC_CROSS=1) and the fore-aft offset is >= IKC_XSEP (legs pass in front/behind, legcol-free)
  swing ankle path: min-jerk xy from lift-off to a*, z = blend(z0 -> ground) + h sin(pi s); duration Ts.
  pelvis reference: level (roll = pitch = 0), yaw frozen at the trigger, height z_p0 - dz, xy = measured.
  joints: stance + swing ankle points -> 4-DOF IK each (null space: hip yaw -> yaw_pref), ankle pitch -> level sole,
          ankle roll passive spring; gravity / contact feed-forward tau = -J^T F_contact added as tau / Kp.
  touchdown (swing foot loaded after s > 0.5, or s > 1.4): 'hold' both ankles where they are; release when captured
  (grfcap g_cap for IKC_HOLD s) or after IKC_TL s -> gait off, CoM target = CoM (gfreeze stands where caught).
  A new trigger (cool-down IKC_COOL) can start another step if the DCM leaves the new support (multi-step)."""
import os, numpy as np
ON = int(os.environ.get('IKC', '0')); TRIG = os.environ.get('IKC_TRIG', 'cat'); THR = float(os.environ.get('IKC_THR', '0.7'))
MARG = float(os.environ.get('IKC_MARG', '0.04')); DMAX = float(os.environ.get('IKC_DMAX', '0.55')); SEP = float(os.environ.get('IKC_SEP', '0.14'))
CROSS = int(os.environ.get('IKC_CROSS', '0')); XSEP = float(os.environ.get('IKC_XSEP', '0.16'))
TS = float(os.environ.get('IKC_TS', '0.30')); H = float(os.environ.get('IKC_H', '0.05')); DZ = float(os.environ.get('IKC_DZ', '0.02'))
FRZ = float(os.environ.get('IKC_FRZ', '0.7')); HOLD = float(os.environ.get('IKC_HOLD', '0.3')); TL = float(os.environ.get('IKC_TL', '1.2'))
COOL = float(os.environ.get('IKC_COOL', '0.1')); KPS = float(os.environ.get('IKC_KP', '1.5')); KDS = float(os.environ.get('IKC_KD', '1.0'))
KPA_SW = float(os.environ.get('IKC_KPA', '1.0')); KPA_LD = float(os.environ.get('IKC_KPAL', '0.3'))
FF = float(os.environ.get('IKC_FF', '1.0')); YAWP = float(os.environ.get('IKC_YAW', '0.0')); ZG = float(os.environ.get('IKC_ZG', '0.067'))
STANCE = os.environ.get('IKC_STANCE', 'policy'); RCOP = float(os.environ.get('IKC_RCOP', '0.05')); KPSW = float(os.environ.get('IKC_KPSW', '2.5')); VFF = float(os.environ.get('IKC_VFF', '1.0')); SEQ = float(os.environ.get('IKC_SEQ', '1.5')); SEQM = float(os.environ.get('IKC_SEQM', '-0.01')); NMAX = int(os.environ.get('IKC_NMAX', '4')); ALT = float(os.environ.get('IKC_ALT', '0.10')); TDS = float(os.environ.get('IKC_TDS', '0.85')); TLD = float(os.environ.get('IKC_TLD', '0.06')); FRZ_ON = int(os.environ.get('IKC_FZ', '1')); DIRS = os.environ.get('IKC_DIRS', 'fblr'); PB = float(os.environ.get('IKC_PB', '0.4'))
LOAD = 40.0
CPATH = int(os.environ.get('IKC_CPATH', '1'))   # 1 = crossing swing goes fore/aft first + cross side fixed at trigger; 0 = straight min-jerk, side re-chosen each step (t6 runs)
LEGSEL = os.environ.get('IKC_LEGSEL', 'side')   # side = leg on the DCM side; unl = the less-loaded leg (crossover when it is on the far side)
XFWD = float(os.environ.get('IKC_XFWD', '1'))   # crossover passes in front (1) / behind (-1)


def install():
    print('ikcatch', dict(ON=ON, TRIG=TRIG, THR=THR, STANCE=STANCE, KPS=KPS, KPSW=KPSW, FF=FF, TS=TS, H=H, MARG=MARG, RCOP=RCOP, DIRS=DIRS, TL=TL, TLD=TLD), flush=True)
    if not ON: return
    import f1omni_env as FO
    from kin4 import Kin
    from k1env import KP, KD
    C = FO.F1OmniBatch
    if getattr(C, '_ikc', False): return
    C._ikc = True
    osch, oext, ostiff, ostep = C._schedule, C._extra_targets, C._stiff_floor, C.step

    def ensure(e):
        if hasattr(e, 'ik_on') and len(e.ik_on) == e.n: return
        n = e.n; e._kin = Kin(e.m)
        e.ik_on = np.zeros(n, bool); e.ik_ph = np.zeros(n, int); e.ik_t = np.zeros(n); e.ik_leg = np.zeros(n, int)
        e.ik_p0 = np.zeros((n, 3)); e.ik_ps = np.zeros((n, 3)); e.ik_tgt = np.zeros((n, 2)); e.ik_tl = np.zeros(n); e.ik_cap = np.zeros(n)
        e.ik_yaw = np.zeros(n); e.ik_z = np.zeros(n); e.ik_cool = np.zeros(n); e.ik_q = np.zeros((n, 12)); e.ik_n = np.zeros(n)
        e.ik_err = np.zeros(n); e.ik_land = np.zeros((n, 3)); e.ik_log = []; e.ik_pl = np.zeros((n, 2)); e.ik_qtd = np.zeros((n, 12)); e.ik_qd = np.zeros((n, 12)); e.ik_off = np.zeros((n, 2)); e.ik_xs = np.ones(n); e.ik_cr = np.zeros(n, bool)
        e.ikc_style = None       # optional (n, k) array set by an RL policy: [Ts, h, yaw_pref, kpa_land, dz]

    def loads(e):
        sd = e.sdata
        return np.stack([sum(sd[:, e.sens[f'{s}_{p}_touch'][0]] for p in ('heel', 'meta', 'toe')) for s in ('left', 'right')], 1)

    def style(e, i):
        s = e.ikc_style
        if s is None: return TS, H, YAWP, KPA_LD, DZ
        return float(s[i, 0]), float(s[i, 1]), float(s[i, 2]), float(s[i, 3]), float(s[i, 4])

    def Rz(y):
        c, s = np.cos(y), np.sin(y); R = np.zeros((len(y), 3, 3)); R[:, 0, 0] = c; R[:, 0, 1] = -s; R[:, 1, 0] = s; R[:, 1, 1] = c; R[:, 2, 2] = 1
        return R

    def target(e, ids, Trem):
        """computed touchdown ankle point (world xy) for robots ids"""
        leg = e.ik_leg[ids]; ps = e.ik_ps[ids, :2]
        w = np.sqrt(9.81 / np.maximum(e.c[ids, 2] - ZG + 0.067, 0.3))
        xi = e.icp()[ids]
        dps = xi - ps; dn0 = np.linalg.norm(dps, axis=1, keepdims=True)
        pc = ps + dps * np.minimum(1.0, RCOP / np.maximum(dn0, 1e-6))      # stance CoP saturated at the sole edge toward the DCM (verify1: best predictor)
        xtd = pc + (xi - pc) * np.exp(w * Trem)[:, None]
        d = xtd - pc; dn = np.linalg.norm(d, axis=1, keepdims=True)
        a = xtd + d / np.maximum(dn, 1e-6) * MARG
        # heading frame of the trigger yaw, relative to the stance ankle
        cy, sy = np.cos(e.ik_yaw[ids]), np.sin(e.ik_yaw[ids]); r = a - ps
        rx = cy * r[:, 0] + sy * r[:, 1]; ry = -sy * r[:, 0] + cy * r[:, 1]
        sg = np.where(leg == 0, 1.0, -1.0)                  # swing side (+y for the left leg)
        lat = sg * ry
        if CROSS == 1:   # crossing allowed: a target inside the SEP band is reached by passing the legs fore/aft by >= XSEP
            need = lat < SEP
            sgx = e.ik_xs[ids] if CPATH else np.where(rx < -0.06, -1.0, np.where(rx > 0.06, 1.0, XFWD))
            rx = np.where(need, sgx * np.maximum(np.abs(rx), XSEP), rx)
            lat = np.maximum(lat, -0.45)
        else:
            lat = np.maximum(lat, SEP)
        ry = sg * lat
        rn = np.hypot(rx, ry); f = np.minimum(1.0, DMAX / np.maximum(rn, 1e-6)); rx, ry = rx * f, ry * f
        return ps + np.stack([cy * rx - sy * ry, sy * rx + cy * ry], 1), xtd

    def _schedule(self):
        osch(self); e = self; ensure(e)
        n = e.n; dt = 1.0 / e.CTRL_HZ
        e.ik_cool = np.maximum(e.ik_cool - dt, 0)
        r, out = e._support()
        if TRIG == 'force':      # test: scripted step of the left leg at t = IKC_FT s by (IKC_FX, IKC_FY) from its start
            trig = (np.abs(e.t / e.CTRL_HZ - float(os.environ.get('IKC_FT', '1.0'))) < 0.5 * dt) & ~e.ik_on
            r = r.copy(); r[:, 1] = 1.0
        elif TRIG == 'cat':
            trig = np.asarray(getattr(e, 'cat_on', np.zeros(n, bool)), bool) & ~e.ik_on
        else:
            pf = getattr(e, 'p_fall', np.ones(n))
            trig = out & (pf > THR) & ~e.ik_on
        # follow-up steps: a robot this controller already stepped (within IKC_SEQ s) whose DCM is still outside the soles
        if not hasattr(e, 'ik_last'): e.ik_last = np.full(n, -9.0); e.ik_prev = np.zeros(n, int)
        tnow = e.t / e.CTRL_HZ
        mg = getattr(e, 'g_marg', np.zeros(n))
        seq = (e.ik_n > 0) & (tnow - e.ik_last < SEQ) & ~e.ik_on & (mg < SEQM) & (e.ik_cool <= 0) & (e.ik_n < NMAX)
        trig = trig | seq
        dirok = np.zeros(n, bool)
        ang = np.arctan2(r[:, 1], r[:, 0])
        if 'f' in DIRS: dirok |= np.abs(ang) < np.pi / 4
        if 'b' in DIRS: dirok |= np.abs(ang) > 3 * np.pi / 4
        if 'l' in DIRS: dirok |= (ang >= np.pi / 4) & (ang <= 3 * np.pi / 4)
        if 'r' in DIRS: dirok |= (ang <= -np.pi / 4) & (ang >= -3 * np.pi / 4)
        trig &= (dirok | seq) & (e.ik_cool <= 0)
        if trig.any():
            ids = np.where(trig)[0]; f = e.feet()
            q = e.qpos()
            leg = np.where(r[ids, 1] >= 0, 0, 1)
            if LEGSEL == 'unl':
                ld0 = loads(e)[ids]; leg = np.where(ld0[:, 0] < ld0[:, 1], 0, 1)
            # follow-up step: alternate legs (the leg that just landed carries the weight) unless the fall is clearly sideways
            again = seq[ids]
            leg = np.where(again & (np.abs(r[ids, 1]) < ALT), 1 - e.ik_prev[ids], leg)
            e.ik_prev[ids] = leg
            e.ik_n[ids] = np.where(again, e.ik_n[ids], 0)
            e.ik_leg[ids] = leg; e.ik_on[ids] = True; e.ik_ph[ids] = 0; e.ik_t[ids] = 0; e.ik_cap[ids] = 0
            e.ik_p0[ids] = f[ids, leg]; e.ik_ps[ids] = f[ids, 1 - leg]; e.ik_yaw[ids] = e.yaw()[ids]
            xr = e.icp()[ids, 0] - e.ik_ps[ids, 0]
            e.ik_xs[ids] = np.where(xr < -0.06, -1.0, np.where(xr > 0.06, 1.0, XFWD)); e.ik_cr[ids] = False
            e.ik_z[ids] = q[ids, 2]; e.ik_n[ids] += 1; e.ik_off[ids] = q[ids, :2] - e.c[ids, :2]
            if hasattr(e, 'cat_on'): e.cat_on[ids] = False; e.cat_u[ids] = 0; e.cat_D[ids] = 0
            for i in ids: e.ik_log.append((int(i), float(e.t[i] / e.CTRL_HZ), int(e.ik_leg[i]), float(r[i, 0]), float(r[i, 1])))
        c = e.ik_on
        if not c.any(): return
        ids = np.where(c)[0]
        # keep the gait / catch / omni machinery off while the IK catch owns the legs
        e.cmd[ids] = 0; e.alpha[ids] = 0; e.v_cmd[ids] = 0; e.mode[ids] = False; e.om_on[ids] = 0
        e.p_tgt[ids] = e.c[ids, :2]; e.v_tgt[ids] = 0
        if hasattr(e, 'cat_on'): e.cat_on[ids] = False; e.cat_cool[ids] = 0.5
        if hasattr(e, 'g_dist'): e.g_dist[ids] = True
        if hasattr(e, 'fz'): e.fz[ids] = False
        e.ik_t[ids] += dt
        ld = loads(e)
        q = e.qpos(); P = q[ids, :3].copy()
        q12 = q[ids][:, e.qadr[:12]]
        f = e.feet()
        Ts = np.array([style(e, i)[0] for i in ids]); Hh = np.array([style(e, i)[1] for i in ids]); Yp = np.array([style(e, i)[2] for i in ids]); DZi = np.array([style(e, i)[4] for i in ids])
        s = e.ik_t[ids] / Ts
        leg = e.ik_leg[ids]
        sw_ld = ld[ids, leg]
        # phase changes
        sw = e.ik_ph[ids] == 0
        td = sw & (((s > TDS) & (sw_ld > LOAD)) | (s > 1.4))
        if td.any():
            j = ids[td]; e.ik_ph[j] = 1; e.ik_tl[j] = 0; e.ik_qtd[j] = e.qpos()[j][:, e.qadr[:12]]; e.ik_land[j] = f[j, e.ik_leg[j]]; e.ik_pl[j] = q[j, :2]
        hold = e.ik_ph[ids] == 1
        e.ik_tl[ids[hold]] += dt
        gc = np.asarray(getattr(e, 'g_cap', np.zeros(n)), bool)
        e.ik_cap[ids] = np.where(hold & gc[ids], e.ik_cap[ids] + dt, 0)
        rel = hold & ((e.ik_cap[ids] >= HOLD) | (e.ik_tl[ids] >= TL) | ((STANCE != 'ik') & (e.ik_tl[ids] >= TLD)))
        # retarget during the first FRZ of the swing
        upd = sw & (s < FRZ)
        if upd.any() and TRIG == 'force':
            j = ids[upd]; e.ik_tgt[j] = e.ik_p0[j, :2] + np.array([float(os.environ.get('IKC_FX', '0')), float(os.environ.get('IKC_FY', '0'))])
        elif upd.any():
            j = ids[upd]; tg, _ = target(e, j, np.maximum(Ts[upd] * (1 - s[upd]), 0))
            e.ik_tgt[j] = tg
        # ankle references (world)
        sig = np.clip(s, 0, 1); mj = sig ** 3 * (10 - 15 * sig + 6 * sig ** 2)
        p0 = e.ik_p0[ids]
        aw_sw = np.zeros((len(ids), 3))
        aw_sw[:, :2] = p0[:, :2] + mj[:, None] * (e.ik_tgt[ids] - p0[:, :2])
        if CROSS == 1 and CPATH:   # crossing: fore/aft first, lateral later -> the swing ankle passes the stance ankle with >= XSEP fore/aft clearance
            cyy, syy = np.cos(e.ik_yaw[ids]), np.sin(e.ik_yaw[ids]); sg = np.where(leg == 0, 1.0, -1.0)
            lat_t = sg * (-syy * (e.ik_tgt[ids, 0] - e.ik_ps[ids, 0]) + cyy * (e.ik_tgt[ids, 1] - e.ik_ps[ids, 1]))
            e.ik_cr[ids] = e.ik_cr[ids] | (lat_t < SEP)
            cr = e.ik_cr[ids]
            if cr.any():
                sx = np.clip(sig / 0.45, 0, 1); mx = sx ** 3 * (10 - 15 * sx + 6 * sx ** 2)
                sy_ = np.clip((sig - 0.25) / 0.75, 0, 1); my = sy_ ** 3 * (10 - 15 * sy_ + 6 * sy_ ** 2)
                d = e.ik_tgt[ids] - p0[:, :2]
                dx = cyy * d[:, 0] + syy * d[:, 1]; dy = -syy * d[:, 0] + cyy * d[:, 1]
                lx, ly = mx * dx, my * dy
                pc = p0[:, :2] + np.stack([cyy * lx - syy * ly, syy * lx + cyy * ly], 1)
                aw_sw[cr, :2] = pc[cr]
        aw_sw[:, 2] = p0[:, 2] + (ZG - 0.01 - p0[:, 2]) * mj + Hh * np.sin(np.pi * sig)
        aw_sw[:, 2] = np.where(s > 1, ZG - 0.01 - 0.02 * np.clip(s - 1, 0, 0.4), aw_sw[:, 2])
        aw_sw = np.where(hold[:, None], e.ik_land[ids], aw_sw)
        aw_st = e.ik_ps[ids]
        Rd = Rz(e.ik_yaw[ids]); Pd = P.copy(); Pd[:, 2] = e.ik_z[ids] - DZi
        if hold.any():   # after touchdown: pelvis reference moves from where it landed to above the new support centre (CoM over the feet)
            j = ids[hold]; mid = 0.5 * (e.ik_land[j, :2] + e.ik_ps[j, :2]) + e.ik_off[j]
            b = np.clip(e.ik_tl[j] / PB, 0, 1)[:, None]; b = b * b * (3 - 2 * b)
            Pd[hold, :2] = (1 - b) * e.ik_pl[j] + b * mid
        qc = q12.copy(); Rm_all = _quat_R(q[ids, 3:7])
        for k, (side, sl) in enumerate((('left', slice(0, 6)), ('right', slice(6, 12)))):
            a_w = np.where((leg == k)[:, None], aw_sw, aw_st)
            if STANCE == 'ik': Rk, Pk = Rd, Pd
            elif STANCE == 'hz':   # stance leg: measured pelvis attitude + xy, desired height (pushes the pelvis back up, no xy fight)
                Pk = P.copy(); Ph = P.copy(); Ph[:, 2] = np.maximum(P[:, 2], e.ik_z[ids] - DZi)
                Pk = np.where((leg == k)[:, None], P, Ph); Rk = Rm_all
            else: Rk, Pk = Rm_all, P          # swing leg in the MEASURED pelvis frame -> world-accurate ankle placement
            pt = np.einsum('nji,nj->ni', Rk, a_w - Pk)
            qs, err = e._kin.ik_ankle(side, q12[:, sl], pt, yaw_pref=np.where(leg == k, Yp, 0.0) * (1 if k == 0 else -1))
            qs[:, 4] = e._kin.level_ankle_pitch(side, qs, Rk); qs[:, 5] = 0
            if FF > 0:   # contact force feed-forward on the 4 position joints: tau = -J^T F (pelvis frame)
                Rm = _quat_R(q[ids, 3:7]); Fw = getattr(e, 'g_F', np.zeros((n, 2, 3)))[ids, k]
                Fp = np.einsum('nji,nj->ni', Rm, Fw); J = e._kin.jac4(side, q12[:, sl])
                tau = -np.einsum('nji,nj->ni', J, Fp) * FF
                kp = KP[sl][:4] * KPS
                qs[:, :4] += np.clip(tau / kp, -0.4, 0.4)
            qc[:, sl] = qs
            e.ik_err[ids] = np.where(leg == k, err, e.ik_err[ids])
        # joint velocity feed-forward (cancels the D-term drag of the PD while the reference moves): tgt += Kd qd_ref / Kp
        newst = e.ik_t[ids] <= dt + 1e-9
        qd_ref = np.where(newst[:, None], 0.0, (qc - e.ik_q[ids]) * e.CTRL_HZ)
        e.ik_qd[ids] = np.clip(qd_ref, -11.5, 11.5)
        e.ik_q[ids] = qc
        if rel.any():
            j = ids[rel]; e.ik_on[j] = False; e.ik_cool[j] = COOL; e.p_tgt[j] = e.c[j, :2]; e.ik_last[j] = e.t[j] / e.CTRL_HZ
            if hasattr(e, 'g_ct'): e.g_ct[j] = 1e3 * (e.ik_cap[j] >= HOLD)    # captured -> grfcap re-anchors / gfreeze freezes now
            if FRZ_ON and hasattr(e, 'fz'):   # stand where caught: gfreeze stance shaped to the landed feet (policy keeps the balance)
                e.fz[j] = True; e.fz_m0[j] = getattr(e, 'g_marg', np.zeros(n))[j]; e.fz_n[j] += 1; e.fz_off[j] = stance_off(e, j)

    def _extra_targets(self, tgt, a):
        oext(self, tgt, a)
        if hasattr(self, 'ik_on') and self.ik_on.any():
            c = self.ik_on
            if STANCE == 'ik': tgt[c, :12] = self.ik_q[c]
            if STANCE == 'hz':   # stance leg hip/knee from the height-holding IK (ankle pitch + roll stay with the policy)
                for k in (0, 1):
                    sl = slice(6 * k, 6 * k + 4); m = c & (self.ik_leg != k) & (self.ik_ph == 0)
                    tgt[m, sl] = self.ik_q[m, sl]
            if STANCE != 'ik':      # swing leg only (stance leg = the stack's standing policy); after touchdown the landed leg holds its joints
                for k in (0, 1):
                    sl = slice(6 * k, 6 * k + 6); m = c & (self.ik_leg == k)
                    sw = m & (self.ik_ph == 0); hd = m & (self.ik_ph == 1)
                    kd_kp = np.where(KP[sl] > 0, (KD[sl] * KDS) / np.maximum(KP[sl] * KPSW, 1e-6), 0.0)
                    tgt[sw, sl] = self.ik_q[sw, sl] + VFF * kd_kp * self.ik_qd[sw, sl]; tgt[hd, sl] = self.ik_qtd[hd, sl]
                    tgt[hd, 6 * k + 4] = self.ik_q[hd, 6 * k + 4]

    def _stiff_floor(self):
        ostiff(self)
        if hasattr(self, 'ik_on') and self.ik_on.any():
            c = np.where(self.ik_on)[0]
            if STANCE == 'ik': self.kp_scale[c] = KPS; self.kd_scale[c] = KDS
            else:
                for k in (0, 1):
                    m = c[self.ik_leg[c] == k]; self.kp_scale[m, 6 * k:6 * k + 6] = np.where((self.ik_ph[m] == 0)[:, None], KPSW, KPS); self.kd_scale[m, 6 * k:6 * k + 6] = KDS
            kpa = np.array([style(self, i)[3] for i in c])
            for k in (0, 1):
                swing = self.ik_leg[c] == k
                if STANCE == 'ik': self.kp_scale[c, 6 * k + 4] = np.where(swing, np.where(self.ik_ph[c] == 1, kpa, KPA_SW), KPS)   # stance ankle pitch stays stiff
                else: self.kp_scale[c[swing], 6 * k + 4] = np.where(self.ik_ph[c[swing]] == 1, kpa[swing], KPA_SW)

    C._schedule = _schedule; C._extra_targets = _extra_targets; C._stiff_floor = _stiff_floor
    o_stand = FO.stand_all
    def stand_all(env, *a, **k):
        r = o_stand(env, *a, **k)
        if hasattr(env, 'ik_on'): env.ik_on[:] = False; env.ik_cool[:] = 0; env.ik_n[:] = 0; env.ik_log = []; env.ikc_style = None
        return r
    FO.stand_all = stand_all


def _quat_R(qt):
    w, x, y, z = qt[:, 0], qt[:, 1], qt[:, 2], qt[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)


def stance_off(env, ids, FZSC=1.0, FZL=0.5, FZLIM=0.25):
    """= gfreeze.stance_off: straight-knee stand pose re-shaped by leg IK to the current foot placement"""
    import sp
    q12 = env.qpos()[ids][:, env.qadr[:12]]
    dx, dy, dyaw = env.legfk.foot_offsets(q12)
    sep0 = env.sep0; P = np.repeat(sp.P[None, :12], len(ids), 0); off = np.zeros((len(ids), 12))
    for side, k0, sg in (('left', 0, 1.0), ('right', 6, -1.0)):
        h2 = (dx / 2) ** 2 + ((dy - sep0) / 2) ** 2
        dp = np.stack([sg * dx / 2 * FZSC, sg * (dy - sep0) / 2 * FZSC, h2 / (2 * FZL) * (FZL > 0)], 1)
        dq, _ = env.legfk.ik_shift(side, P[:, k0:k0 + 6], dp, sg * dyaw / 2 * FZSC)
        off[:, k0:k0 + 6] = dq
    return np.clip(off, -FZLIM, FZLIM)
