"""trq5.py SCRIPT args : run SCRIPT with a recorder on the motor limiter: peak APPLIED leg torque per joint (after the maker cap,
i.e. what the motors deliver) over all robots alive (incl. fallen; see also rec alive) -> $TRQ_OUT json; 12 leg joints in ACT_JOINTS order."""
import os, sys, json, runpy, atexit, numpy as np
import f1omni_env  # noqa: ensures omni_env patched motor.motor_limit = maker
import motor, maker_lim
from k1env import ACT_JOINTS
lim0 = motor.motor_limit; PK = np.zeros(12); PKD = np.zeros(12); RPK = {}; RSAT = {}
def rec_limit(tau, qd):
    f, tdir, direct = lim0(tau, qd)
    app = np.where(direct, tdir, tau * f)
    np.maximum(PK, np.abs(app).max(0), out=PK); np.maximum(PKD, np.abs(tau).max(0), out=PKD)
    n = tau.shape[0]                       # per-robot peaks / at-cap counts (filtered by survival afterwards)
    if n not in RPK: RPK[n] = np.zeros((n, 12)); RSAT[n] = np.zeros((n, 12)); RSAT[(n, 'cnt')] = 0
    np.maximum(RPK[n], np.abs(app), out=RPK[n]); RSAT[n] += np.abs(app) >= maker_lim.MAKER_TLIM - 1e-3; RSAT[(n, 'cnt')] += 1
    return f, tdir, direct
motor.motor_limit = rec_limit
def dump():
    r = dict(joints=list(ACT_JOINTS[:12]), applied_peak=PK.round(2).tolist(), demand_peak=PKD.round(2).tolist(), maker_lim=maker_lim.MAKER_TLIM.tolist(),
             over=[bool(a > l + 1e-6) for a, l in zip(PK, maker_lim.MAKER_TLIM)])
    k = max(RPK) if RPK else None
    if k: np.savez(os.environ.get('TRQ_OUT', 'trq.json').replace('.json', '_robot.npz'), peak=RPK[k], satfrac=RSAT[k] / max(RSAT[(k, 'cnt')], 1))
    json.dump(r, open(os.environ.get('TRQ_OUT', 'trq.json'), 'w'), indent=1); print('trq', json.dumps(r), flush=True)
atexit.register(dump)
scr = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(scr, run_name='__main__')
