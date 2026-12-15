# Ballistic plan for a jump onto / down from a step: landing surface height may differ from takeoff.
# Same form as plan.py, with h0 / h1 set from the start and landing surfaces, and takeoff angle raised
# if a 40° plan would not clear the height change.
import sys
sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/jump/code')
from plan import plan, g, T_ABS, TH, H0, H1
import numpy as np


def plan_step(D, h0=H0, h1=H1, th_deg=TH, t_abs=T_ABS):
    th = float(th_deg)
    last = None
    for _ in range(8):
        th_r = np.radians(th)
        x_to = 0.18 * D
        off = 0.2 * D
        ok = True
        v = X = 0.0
        for _it in range(30):
            X = max(D - x_to - off, 0.02)
            denom = 2.0 * np.cos(th_r) ** 2 * (h0 - h1 + X * np.tan(th_r))
            if denom <= 1e-4:
                ok = False
                break
            v = np.sqrt(g * X ** 2 / denom)
            off = v * np.cos(th_r) * t_abs / 2
        if ok and np.isfinite(v):
            T = X / max(v * np.cos(th_r), 1e-6)
            apex = h0 + (v * np.sin(th_r)) ** 2 / (2 * g)
            return dict(D=D, X_flight=X, v=v, vx=v * np.cos(th_r), vz=v * np.sin(th_r),
                        T_flight=T, apex=apex, h0=h0, h1=h1, x_to=x_to, off=off,
                        theta=th, capture_point_offset=v * np.cos(th_r) * np.sqrt(max(h1, 0.05) / g))
        last = dict(D=D, th=th, denom=float(h0 - h1))
        th = min(th + 5.0, 70.0)
    # last-resort hop: enough vz to change height plus a little, modest vx
    dz = max(h1 - h0, 0) + 0.08
    vz = np.sqrt(2 * g * dz)
    vx = max(D, 0.2) * 0.8
    v = np.hypot(vx, vz)
    return dict(D=D, X_flight=max(D - 0.2, 0.02), v=v, vx=vx, vz=vz, T_flight=0.4,
                apex=h0 + dz, h0=h0, h1=h1, x_to=0.1, off=vx * t_abs / 2, theta=float(np.degrees(np.arctan2(vz, vx))),
                capture_point_offset=vx * np.sqrt(max(h1, 0.05) / g))
