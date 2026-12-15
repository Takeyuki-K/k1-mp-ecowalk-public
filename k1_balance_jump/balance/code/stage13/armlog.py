"""armlog.py EVAL_SCRIPT args : tcatch + log env.g_dline (grf_arm) every control step, split by state; dumps percentiles to $ARM_OUT."""
import os, sys, json, runpy, atexit, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tcatch; tcatch.install()
import f1omni_env as FO
S = {k: [] for k in ('stand', 'walk', 'catch')}
ost = FO.F1OmniBatch.step
def step(self, a):
    out = ost(self, a)
    if hasattr(self, 'g_dline') and self.t[0] > 25:
        con = np.asarray(getattr(self, 'cat_on', np.zeros(self.n)), bool); w = (self.alpha > 0.05) & ~con; st = (self.alpha <= 0.05) & ~con
        al = self.g_F.sum(1)[:, 2] > 50
        S['stand'].append(self.g_dline[st & al].copy()); S['walk'].append(self.g_dline[w & al].copy()); S['catch'].append(self.g_dline[con & al].copy())
    return out
FO.F1OmniBatch.step = step
def dump():
    r = {}
    for k, v in S.items():
        x = np.concatenate(v) * 1e3 if v else np.zeros(0)
        r[k] = dict(n=int(len(x)), **({f'p{q}': float(np.percentile(x, q)) for q in (50, 90, 99, 99.9, 100)} if len(x) else {}))
    json.dump(r, open(os.environ.get('ARM_OUT', 'arm.json'), 'w'), indent=1); print('armlog', json.dumps(r), flush=True)
atexit.register(dump)
scr = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(scr, run_name='__main__')
