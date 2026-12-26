import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_sensor_agreement as T
from onboard_sensor import OnboardTerrainSensor
m, z_nom, labels, ts, ty, th, te = T.collect_trajectories(260)
_orig = OnboardTerrainSensor
def factory(pe, mit):
    def f(*a, **kw):
        kw['pose_error'] = pe; kw['mitigation'] = mit
        return _orig(*a, **kw)
    return f
out = sys.argv[1]
cfgs = [tuple(c) for c in json.loads(sys.argv[2])]
res = []
for name, pe, mit in cfgs:
    T.OnboardTerrainSensor = factory(pe, mit)
    r = T.eval_sensor_cfg(m, z_nom, labels, ts, ty, th, te, name, 'chest_depth', True, True, True)
    r['pose_error'] = pe; r['mitigation'] = mit
    res.append(r)
json.dump(res, open(out, 'w'), indent=2, ensure_ascii=False)
