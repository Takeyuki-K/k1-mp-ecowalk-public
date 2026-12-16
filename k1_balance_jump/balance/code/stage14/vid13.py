"""0.25x video of a balance eval recording.  python3 vid_bal.py REC.npz ROBOT side|front OUT.mp4 "title" [t0 t1]
Overlays: red dot = CoM, red X = CoM ground projection, green X = commanded CoM target, yellow X = capture point (ICP),
white arrow = push (velocity change) for 0.3 s after it is applied."""
import sys, os, numpy as np, mujoco, subprocess, imageio_ffmpeg
HERE = '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/stage4'; sys.path.insert(0, HERE); sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/f1base')
sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_mp_gait56_ankle_spring')
from k1env import load_model
from PIL import Image, ImageDraw, ImageFont
P, rb, VIEW, OUT, TITLE = os.path.abspath(sys.argv[1]), int(sys.argv[2]), sys.argv[3], os.path.abspath(sys.argv[4]), sys.argv[5]
t0 = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0; t1 = float(sys.argv[7]) if len(sys.argv) > 7 else 1e9
X = np.load(P); rb = int(np.where(X['ids'] == rb)[0][0]) if 'ids' in X else rb; QP = X['qpos'][:, rb].reshape(-1, X['qpos'].shape[-1]).astype(float); com, tgt, icp, t = X['com'][:, rb], X['tgt'][:, rb], X['icp'][:, rb], X['t']
dv = X['dv'][rb] if 'dv' in X else None
RB0 = int(sys.argv[2]); GR = os.environ.get('GRF_REC'); GZ = np.load(GR) if GR else None
GCOP, GCMP, GCOM = (GZ['cop'][:, RB0], GZ['cmp'][:, RB0], GZ['com'][:, RB0]) if GR else (None, None, None)
HUD = GR is not None and 'arm' in GZ.files
if HUD:
    GARM = GZ['arm'][:, RB0] * 1e3; KP0 = int(GZ['KP'][RB0]); _o = np.where(GZ['out'][KP0:, RB0])[0]; _c = np.where(GZ['cat'][KP0:, RB0])[0]
    _a = np.where(GARM[KP0:] > float(os.environ.get('HUD_TH', '60')))[0]
    T_OUT = _o[0] * 20 if len(_o) else None; T_CAT = _c[0] * 20 if len(_c) else None; T_ARM = _a[0] * 20 if len(_a) else None
    _ld = GZ['load'][:, RB0]; _lg = int(GZ['catleg'][KP0 + _c[0], RB0]) if len(_c) else 0
    _td = [k for k in range(KP0 + (_c[0] if len(_c) else 0) + 2, min(KP0 + 80, len(_ld))) if _ld[k, _lg] > 50 and _ld[k - 1, _lg] <= 50]
    T_TD = (_td[0] - KP0) * 20 if _td else None
m = load_model(0.005); d = mujoco.MjData(m); DT = 0.005
nsub = 4; K = QP.shape[0]
Wd, Hd = 1100, 720
m.vis.global_.offwidth = max(Wd, m.vis.global_.offwidth); m.vis.global_.offheight = max(Hd, m.vis.global_.offheight)
rd = mujoco.Renderer(m, Hd, Wd); opt = mujoco.MjvOption(); cam = mujoco.MjvCamera()
cam.distance = 3.0; cam.elevation = -8.0; cam.azimuth = 90.0
if VIEW == 'front': cam.azimuth = 180.0; cam.distance = 3.4
fovy = np.radians(m.vis.global_.fovy); fpx = (Hd / 2) / np.tan(fovy / 2)
FN = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'; f1, f2 = ImageFont.truetype(FN, 24), ImageFont.truetype(FN, 18)
def basis():
    az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
    fw = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    pos = np.array(cam.lookat) - cam.distance * fw; rt = np.cross(fw, [0, 0, 1]); rt /= np.linalg.norm(rt); return pos, fw, rt, np.cross(rt, fw)
def proj(p, B):
    pos, fw, rt, up = B; x = np.asarray(p) - pos; z = x @ fw; return (Wd / 2 + fpx * (x @ rt) / z, Hd / 2 - fpx * (x @ up) / z)
def X_(dr, p, B, col, s=10, w=4):
    x, y = proj(p, B); dr.line([(x - s, y - s), (x + s, y + s)], fill=col, width=w); dr.line([(x - s, y + s), (x + s, y - s)], fill=col, width=w)
def arrow(dr, a, b, col, w=6):
    dr.line([a, b], fill=col, width=w); v = np.subtract(b, a); L = np.hypot(*v)
    if L < 4: return
    u = v / L; nn = np.array([-u[1], u[0]]); hl = min(22, 0.35 * L)
    dr.polygon([tuple(b), tuple(np.array(b) - hl * u + 0.5 * hl * nn), tuple(np.array(b) - hl * u - 0.5 * hl * nn)], fill=col)
look = com[0].copy()
tp = float(X['tpush'][rb]) if dv is not None else None
ff = imageio_ffmpeg.get_ffmpeg_exe()
p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{Wd}x{Hd}', '-r', '50', '-i', '-',
                      '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-preset', 'medium', '-movflags', '+faststart', OUT], stdin=subprocess.PIPE)
for i in range(K):
    kc = min(i // nsub, len(t) - 1); tt = (i + 1) * DT
    if tt < t0 or tt > t1: continue
    d.qpos[:] = QP[i]; mujoco.mj_forward(m, d)
    c = d.subtree_com[1].copy(); look = 0.95 * look + 0.05 * c
    cam.lookat[:] = [look[0], look[1], 0.45]
    rd.update_scene(d, cam, scene_option=opt); im = Image.fromarray(rd.render()); dr = ImageDraw.Draw(im, 'RGBA'); B = basis()
    if np.isfinite(tgt[kc, 0]): X_(dr, [tgt[kc, 0], tgt[kc, 1], 0.0], B, (40, 220, 60)); X_(dr, [icp[kc, 0], icp[kc, 1], 0.0], B, (255, 210, 0))
    X_(dr, [c[0], c[1], 0.0], B, (230, 30, 30), s=7, w=3)
    if GR is not None and np.isfinite(GCOP[kc, 0]) and np.isfinite(GCMP[kc, 0]):   # GRF line of action: from CoP, direction CoM-CMP (cyan); CoP = cyan dot
        cp3 = np.r_[GCOP[kc], 0.0]; u = np.r_[GCOM[kc, :2] - GCMP[kc], GCOM[kc, 2]]; u = u / np.linalg.norm(u); e3 = cp3 + u * 1.05
        dr.line([proj(cp3, B), proj(e3, B)], fill=(0, 230, 255), width=5); x0, y0 = proj(cp3, B); dr.ellipse([x0 - 7, y0 - 7, x0 + 7, y0 + 7], fill=(0, 230, 255))
    x, y = proj(c, B); dr.ellipse([x - 8, y - 8, x + 8, y + 8], fill=(230, 30, 30), outline=(255, 255, 255), width=2)
    txt2 = ''
    if dv is not None and tp <= tt < tp + 0.3:
        a_ = proj(c - np.r_[dv, 0] * 0.35, B); b_ = proj(c, B); arrow(dr, a_, b_, (255, 255, 255))
        txt2 = f'PUSH  dv {np.linalg.norm(dv):.1f} m/s  (impulse {35.7 * np.linalg.norm(dv):.0f} N·s)'
    dr.rectangle([0, 0, Wd, 70], fill=(0, 0, 0, 175))
    dr.text((10, 2), ('[FRONT] ' if VIEW == 'front' else '[SIDE] ') + f'{TITLE}   slow 0.25x   t {tt:4.2f} s', font=f1, fill=(255, 255, 255))
    dr.text((10, 38), txt2 or ('cyan = GRF line of action from CoP   ' if GR else 'green X = foot target   ') + 'yellow X = DCM   red = CoM', font=f2, fill=(255, 200, 120) if txt2 else (220, 220, 220))
    if HUD:
        dr.rectangle([0, Hd - 64, Wd, Hd], fill=(0, 0, 0, 175)); f_ = lambda v: f'{v} ms' if v is not None else '-'
        dr.text((10, Hd - 60), f'grf_arm {GARM[kc]:5.0f} mm   (cyan line vs red CoM)', font=f2, fill=(0, 230, 255))
        dr.text((10, Hd - 32), f'after push: grf_arm>{os.environ.get("HUD_TH", "60")}mm {f_(T_ARM)}  |  DCM out {f_(T_OUT)}  |  catch start {f_(T_CAT)}  |  first touchdown {f_(T_TD)}', font=f2, fill=(255, 255, 255))
    p.stdin.write(np.array(im).tobytes())
p.stdin.close(); p.wait(); print('done', OUT)
