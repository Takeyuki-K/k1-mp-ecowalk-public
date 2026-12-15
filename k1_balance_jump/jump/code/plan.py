# Ballistic plan for a standing broad jump of distance D (measured at the feet: start stance -> landing stance).
#   D = x_to (CoM ahead of the start feet at takeoff) + X_flight (ballistic CoM travel) + off (feet ahead of CoM at touchdown)
#   off = vx * T_ABS / 2 : feet placed so that a constant deceleration over the absorption time T_ABS brings the CoM
#   to rest right above the feet (same form as the running finding foot = CoM_land + v*T_stance/2).
import numpy as np, json
g = 9.81; T_ABS = 0.25; TH = 40.0; H0 = 0.72; H1 = 0.62
def plan(D, h0=H0, h1=H1, th_deg=TH, t_abs=T_ABS):
    th = np.radians(th_deg); x_to = 0.18 * D; off = 0.2 * D
    for _ in range(30):
        X = max(D - x_to - off, 0.02)
        v = np.sqrt(g * X ** 2 / (2 * np.cos(th) ** 2 * (h0 - h1 + X * np.tan(th))))
        off = v * np.cos(th) * t_abs / 2
    T = X / (v * np.cos(th)); apex = h0 + (v * np.sin(th)) ** 2 / (2 * g)
    return dict(D=D, X_flight=X, v=v, vx=v * np.cos(th), vz=v * np.sin(th), T_flight=T, apex=apex, h0=h0, h1=h1, x_to=x_to, off=off,
                theta=th_deg, capture_point_offset=v * np.cos(th) * np.sqrt(h1 / g))
if __name__ == '__main__':
    out = {}
    for D in (0.3, 0.5, 0.7, 1.0):
        p = plan(D); out[str(D)] = p; print({k: round(float(v), 3) for k, v in p.items()})
    json.dump(out, open('plan.json', 'w'), indent=1, default=float)
