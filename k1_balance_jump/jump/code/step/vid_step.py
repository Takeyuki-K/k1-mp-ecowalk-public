"""Side / front 0.25x video of a step jump.  python3 vid_step.py EVALDIR robot(0-3) [slow=0.25] [side|front]"""
import sys, os, json, numpy as np, mujoco, subprocess, imageio_ffmpeg
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/jump/code')
from step_env import build_model, T_ABS, H1, G, HALF_Z
from PIL import Image, ImageDraw, ImageFont

E, rb = sys.argv[1], int(sys.argv[2]); slow = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
VIEW = sys.argv[4] if len(sys.argv) > 4 else 'side'
J = json.load(open(E + '/eval.json')); S = J['summary']; r = J['robots'][rb]; X = dict(np.load(E + '/eval_data.npz', allow_pickle=True))
m = build_model(); d = mujoco.MjData(m); spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
PRE, CT, t = X['PRE'][:, rb], X['CT'][:, rb], X['t']; dt = float(t[1] - t[0]); mg = m.body_subtreemass[1] * G
com = X['com'][rb]; Fl, Fr = X['Fl'][rb], X['Fr'][rb]; vc = X['v'][rb]; K = len(t)
kend = int(round(X['done_t'][rb] / dt)) if not np.isnan(X['done_t'][rb]) else K
H = float(S['H']); mode = S['mode']; z_land = H if mode == 'up' else 0.0
h_pred = H1 + z_land
jumped = 't_liftoff' in r
if jumped:
    lo, td = int(round(r['t_liftoff'] / dt)), int(round(r['t_touchdown'] / dt))
    n = np.arange(0, td - lo + 40); arc = com[lo] + vc[lo] * (n * dt)[:, None]; arc[:, 2] -= G * dt * dt * n * (n + 1) / 2
    j = np.where(arc[:, 2] <= h_pred)[0]; pB = arc[j[0]] if len(j) else arc[-1]
    tgt_foot = pB[0] + vc[lo, 0] * T_ABS / 2
Wd, Hd = 1100, 720
m.vis.global_.offwidth = max(Wd, m.vis.global_.offwidth); m.vis.global_.offheight = max(Hd, m.vis.global_.offheight)
rd = mujoco.Renderer(m, Hd, Wd); opt = mujoco.MjvOption(); cam = mujoco.MjvCamera()
x0 = com[0, 0]; zlook = 0.45 + 0.5 * max(H, 0.1)
cam.distance = 3.5; cam.elevation = -4.0; cam.azimuth = 90.0
cam.lookat[:] = [x0 + 0.5 * S['D'], com[0, 1], zlook]
if VIEW == 'front': cam.azimuth = 180.0; cam.distance = 4.0; cam.elevation = -6.0
SC = 0.0015
fovy = np.radians(m.vis.global_.fovy); fpx = (Hd / 2) / np.tan(fovy / 2)
FN = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'; f1, f2 = ImageFont.truetype(FN, 22), ImageFont.truetype(FN, 16)
COLS = {'l': (255, 150, 30), 'r': (40, 140, 255)}

def basis():
    az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
    fw = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    pos = np.array(cam.lookat) - cam.distance * fw; rt = np.cross(fw, [0, 0, 1]); rt /= np.linalg.norm(rt); return pos, fw, rt, np.cross(rt, fw)

def proj(p, B):
    pos, fw, rt, up = B; x = np.asarray(p) - pos; z = x @ fw; return (Wd / 2 + fpx * (x @ rt) / z, Hd / 2 - fpx * (x @ up) / z)

def arrow(dr, a, b, col, w=6):
    dr.line([a, b], fill=col, width=w); v = np.subtract(b, a); L = np.hypot(*v)
    if L < 4: return
    u = v / L; nn = np.array([-u[1], u[0]]); hl = min(20, 0.35 * L)
    dr.polygon([tuple(b), tuple(np.array(b) - hl * u + 0.5 * hl * nn), tuple(np.array(b) - hl * u - 0.5 * hl * nn)], fill=col)

def X_(p, B, col, s=9, w=3):
    x, y = proj(p, B); dr.line([(x - s, y - s), (x + s, y + s)], fill=col, width=w); dr.line([(x - s, y + s), (x + s, y - s)], fill=col, width=w)

def frame(i):
    global dr
    mujoco.mj_setState(m, d, PRE[i], spec); d.ctrl[:] = CT[i]; mujoco.mj_forward(m, d)
    rd.update_scene(d, cam, scene_option=opt); im = Image.fromarray(rd.render()); dr = ImageDraw.Draw(im, 'RGBA'); B = basis()
    tag = '跳び乗り' if mode == 'up' else '跳び降り'
    ph = 'ground (crouch / push)'
    if jumped and i >= lo:
        dr.line([proj(p, B) for p in arc], fill=(255, 60, 60, 220), width=3)
        x, y = proj(pB, B); dr.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(255, 60, 60), width=3)
        X_([pB[0], pB[1], z_land], B, (255, 60, 60)); X_([tgt_foot, pB[1], z_land], B, (60, 220, 60))
        ph = 'flight: red = parabola to TARGET surface, red X = predicted CoM, green X = foot target' if i < td else 'landed: absorb -> stand on the target surface'
    for s, F, cop in (('r', Fr[i], X['copr'][rb, i]), ('l', Fl[i], X['copl'][rb, i])):
        if F[2] < 5 or np.isnan(cop[0]): continue
        p = np.array([cop[0], cop[1], cop[2] if not np.isnan(cop[2]) else z_land]); q = p + SC * F
        ext = p + F / np.linalg.norm(F) * 1.3
        dr.line([proj(p, B), proj(ext, B)], fill=COLS[s] + (110,), width=2); arrow(dr, proj(p, B), proj(q, B), COLS[s] + (255,))
    x, y = proj(com[i], B); dr.ellipse([x - 8, y - 8, x + 8, y + 8], fill=(230, 30, 30), outline=(255, 255, 255), width=2)
    dr.rectangle([0, 0, Wd, 100], fill=(0, 0, 0, 175))
    ok = 'SUCCESS' if (i >= kend - 2 and r.get('success')) else ('FAIL' if i >= kend - 2 else '')
    dr.text((10, 2), ('[FRONT] ' if VIEW == 'front' else '') + f'K1 {tag}  H {H:.2f} m  D {S["D"]:.2f} m  {"slow %.2gx" % slow if slow < 1 else "real time"}   t {t[i]:4.2f} s', font=f1, fill=(255, 255, 255))
    dr.text((10, 32), f"CoM dx {com[i, 0] - x0:+.2f} m  z {com[i, 2]:.2f}  v ({vc[i, 0]:+.2f}, {vc[i, 2]:+.2f}) m/s   L Fz {Fl[i, 2] / mg:4.2f} BW   R Fz {Fr[i, 2] / mg:4.2f} BW  {ok}", font=f2, fill=(230, 230, 230))
    dr.text((10, 56), ph, font=f2, fill=(255, 140, 140))
    dr.text((10, 76), 'red = GRF/CoM ballistic to landing height; green X = foot target (CoM_land + vx·T/2)', font=f2, fill=(200, 200, 200))
    return np.array(im)

step = 4 if slow >= 1 else max(1, int(round(4 * slow)))
tag = 'realtime' if slow >= 1 else f'slow{int(slow * 100):03d}x'
out = f'{E}/jump_robot{rb}_{tag}' + ('_front' if VIEW == 'front' else '') + '.mp4'; ff = imageio_ffmpeg.get_ffmpeg_exe()
p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{Wd}x{Hd}', '-r', '50', '-i', '-',
                      '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-preset', 'medium', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
i1 = min(kend, (td + int(2.2 / dt)) if jumped else kend); i0 = max(0, (lo - int(0.6 / dt)) if (jumped and slow < 1) else 0)
for k, i in enumerate(range(i0, i1, step)):
    fr = frame(i); p.stdin.write(fr.tobytes())
p.stdin.close(); p.wait(); print('done', out)
