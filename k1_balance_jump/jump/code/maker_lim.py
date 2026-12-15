"""Maker torque limits (ROBOTIS provisional max) and landing-impact reward terms.

Does not edit the public motor.py / k1env_eco.  Curve shape matches motor.py:
full torque to 60 % of speed limit, then linear to 0 at the limit; braking always available.
Peak torque is capped at the maker maximum (QC080 72.6 Nm, QC060 30 Nm) instead of the
sim/URDF values (96.864 / 47.277).  Continuous ratings 24.2 / 10.6 Nm are for reporting only.
"""
import os, sys
import numpy as np

SRC = '/workspace/k1-mp-ecowalk-public/k1_mp_gait56_ankle_spring'
sys.path.insert(0, SRC)
from k1env import ACT_JOINTS
from motor import QD_LIM, KNEE_FRAC

MAKER_QC080 = 72.6
MAKER_QC060 = 30.0
CONT_QC080 = 24.2
CONT_QC060 = 10.6
SIM_QC080 = 96.864
SIM_QC060 = 47.277
QD_LEG = 11.5
QD_ARM = 20.9

MAKER_TLIM = np.array([MAKER_QC060 if j.endswith('ankle_roll_joint') else MAKER_QC080
                       for j in ACT_JOINTS[:12]])
CONT_TLIM = np.array([CONT_QC060 if j.endswith('ankle_roll_joint') else CONT_QC080
                      for j in ACT_JOINTS[:12]])
# ankle-roll is a spring when ANKLE_SPRING=1: exclude from torque-fraction penalties
ROLL_MASK = np.array([j.endswith('ankle_roll_joint') for j in ACT_JOINTS[:12]])
KNEE_I = np.array([i for i, j in enumerate(ACT_JOINTS[:12]) if 'knee_joint' in j])


def motor_limit_tlim(tau, qd, tlim, qd_lim=QD_LIM, knee_frac=KNEE_FRAC):
    """Same curve as motor.motor_limit, with a caller-supplied peak-torque array."""
    w = np.abs(qd); s = np.sign(qd)
    lim = tlim * np.clip((qd_lim - w) / ((1 - knee_frac) * qd_lim), -1.0, 1.0)
    tpar = tau * s
    over = tpar > lim
    f = np.where(over & (lim > 0), lim / np.maximum(np.abs(tau), 1e-6), 1.0)
    direct = over & (lim <= 0)
    return f, lim * s, direct


def motor_limit_maker(tau, qd):
    """Speed curve as in motor.py, then a hard peak cap |tau| <= maker max (including the braking quadrant)."""
    f, tdir, direct = motor_limit_tlim(tau, qd, MAKER_TLIM)
    tau_del = np.where(direct, tdir, tau * f)
    tclip = np.clip(tau_del, -MAKER_TLIM, MAKER_TLIM)
    over = np.abs(tau_del) > MAKER_TLIM + 1e-9
    f = np.divide(tclip, tau, out=np.array(f, copy=True, dtype=float), where=over & (np.abs(tau) > 1e-8))
    tdir = np.clip(tdir, -MAKER_TLIM, MAKER_TLIM)
    return f, tdir, direct


def arm_limit(tgt, qa, qda, kp=40.0, kd=1.0, tlim=MAKER_QC060, qdlim=QD_ARM):
    """Shoulder-pitch QC060 torque-speed cap. Returns the position command that yields the limited tau."""
    taua = np.clip(kp * (tgt - qa) - kd * qda, -tlim, tlim)
    lim = tlim * np.clip((qdlim - np.abs(qda)) / ((1 - KNEE_FRAC) * qdlim), -1.0, 1.0)
    sg = np.sign(qda)
    taul = np.where(taua * sg > lim, lim * sg, taua)
    cmd = qa + (taul + kd * qda) / kp
    return cmd, taul


def impact_rewards(ws, early, td, Fpk, Fz_sub, tch, dt, mg, tau_frac, kqd, tph):
    """Landing-impact terms.  ws already includes JW_IMP * imp_scale.

    imp_peak  : total Fz peak above 4 BW (first 0.25 s after touchdown)
    imp_foot  : per-foot Fz (total Fz split by touch) above 3 BW
    imp_rate  : dFz/dt above 250 BW/s (stretch the spike)
    imp_tau   : delivered |tau|/tlim above 0.85, landing only (push-off is not cut)
    imp_kflex : reward moderate knee-flexion velocity at touchdown
    imp_band  : reward Fz in a 1.5–4 BW absorption band after the first 10 ms
    """
    r = {}
    n = Fpk.shape[0]
    z = np.zeros(n)
    if ws <= 0:
        return dict(imp_peak=z, imp_foot=z, imp_rate=z, imp_tau=z, imp_kflex=z, imp_band=z)

    r['imp_peak'] = np.where(early, -ws * 0.8 * np.minimum((np.maximum(Fpk - 4.0, 0) / 4.0) ** 2, 4.0), 0)

    wL = tch[:, :, :3].sum(2); wR = tch[:, :, 3:].sum(2)
    den = np.maximum(wL + wR, 1e-6)
    FzL = (Fz_sub * (wL / den)).max(1) / mg
    FzR = (Fz_sub * (wR / den)).max(1) / mg
    foot = (np.minimum((np.maximum(FzL - 3.0, 0) / 3.0) ** 2, 4.0)
            + np.minimum((np.maximum(FzR - 3.0, 0) / 3.0) ** 2, 4.0))
    r['imp_foot'] = np.where(early, -ws * 0.6 * foot, 0)

    if Fz_sub.shape[1] >= 2:
        rate = (np.abs(np.diff(Fz_sub, axis=1)) / dt).max(1) / mg   # BW/s
    else:
        rate = z
    r['imp_rate'] = np.where(early, -ws * 0.5 * np.minimum((np.maximum(rate - 250.0, 0) / 500.0) ** 2, 4.0), 0)

    r['imp_tau'] = np.where(early, -ws * 0.8 * np.minimum((np.maximum(tau_frac - 0.85, 0) / 0.15) ** 2, 4.0), 0)

    flex = np.clip(kqd, 0.0, 8.0).mean(1)           # rad/s, flexion is + for these knees
    r['imp_kflex'] = np.where(td, ws * 0.4 * np.clip(flex / 6.0, 0, 1), 0)

    Fz_mean = Fz_sub.mean(1) / mg
    band = np.exp(-((Fz_mean - 2.5) / 1.5) ** 2)
    r['imp_band'] = np.where(early & (tph > 0.01), ws * 0.25 * band, 0)
    return r
