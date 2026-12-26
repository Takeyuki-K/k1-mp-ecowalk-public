"""Sensitivity analysis: ground-truth agreement under real-hardware-like pose/extrinsic/odometry errors."""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_sensor_agreement as T
from onboard_sensor import OnboardTerrainSensor, POSE_ERROR_PRESETS

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(HERE, '..', 'results', 'repro', 'pose_error_sensitivity.json'))
ap.add_argument('--configs', default='')
a = ap.parse_args()

print("Collecting Stage 2 reference trajectories...")
m, z_nom, labels, ts, ty, th, te = T.collect_trajectories(260)

_orig = OnboardTerrainSensor
def make_factory(pose_error, mitigation):
    def f(*args, **kw):
        kw['pose_error'] = pose_error
        kw['mitigation'] = mitigation
        return _orig(*args, **kw)
    return f

configs = [
    ('baseline_v31_noisy', 'none', 'none'),
    ('imu_only(realistic)', 'imu', 'none'),
    ('extrinsic_only(realistic)', 'ext', 'none'),
    ('odometry_only(realistic)', 'odom', 'none'),
    ('realistic_all', 'realistic', 'none'),
    ('imu_only(harsh)', 'imu_harsh', 'none'),
    ('extrinsic_only(harsh)', 'ext_harsh', 'none'),
    ('odometry_only(harsh)', 'odom_harsh', 'none'),
    ('harsh_all', 'harsh', 'none'),
]
if a.configs:
    want = a.configs.split(',')
    extra = [c for c in json.loads(os.environ.get('EXTRA_CFG', '[]'))]
    configs = [c for c in configs if c[0] in want] + [tuple(c) for c in extra]

results = []
for name, pe, mit in configs:
    T.OnboardTerrainSensor = make_factory(pe, mit)
    r = T.eval_sensor_cfg(m, z_nom, labels, ts, ty, th, te, name, 'chest_depth', True, True, True)
    r['pose_error'] = pe
    r['mitigation'] = mit
    r['params'] = POSE_ERROR_PRESETS[pe]
    results.append(r)
json.dump(results, open(a.out, 'w'), indent=2, ensure_ascii=False)
print('saved', a.out)
