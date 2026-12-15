"""fall-predictor features (heading frame), computable online from the env state."""
import numpy as np
NF = 21
def features(env):
    yaw = env.yaw(); f = env.feet(); mid = f[:, :, :2].mean(1)
    r, out = env._support()
    half = np.abs(env._rot(f[:, 0, :2] - f[:, 1, :2], yaw)[:, 1]) / 2
    # signed distance of ICP outside the support box (>0 outside)
    mx = np.maximum(r[:, 0] - 0.10, -0.06 - r[:, 0]); my = np.abs(r[:, 1]) - (half + 0.04)
    marg = np.maximum(mx, my)
    v = env._rot(env.vc[:, :2], yaw)
    _, g = env.base_frame()
    gh = env._rot(g[:, :2], yaw)
    w = env.qvel()[:, 3:6]
    cm = env._rot(env.c[:, :2] - mid, yaw)
    fz = f[:, :, 2]
    X = np.concatenate([r, marg[:, None], half[:, None], v, env.vc[:, 2:3], gh, w, env.c[:, 2:3] - 0.68, cm,
                        fz, env.alpha[:, None], env.mode[:, None].astype(float), env._rot(env.L[:, :2], yaw) / 5.0], 1)
    return X.astype(np.float32)
