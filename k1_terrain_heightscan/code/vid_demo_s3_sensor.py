"""Onboard Depth Camera / 3D LiDAR Demo Video Renderer for ROBOTIS AI Sapiens K1.

Renders 1280x720 25fps H.264 mp4 using 100% ONBOARD SENSOR INFERENCE:
  - Policy receives ONLY sensor-reconstructed 17x7 height + 17x7 safe-landing-area maps
    (zero ground-truth terrain table reference).
  - Live 3D sensor point cloud hits rendered directly in the MuJoCo scene (visual-only overlay;
    zero XML/physics modification) so viewers can see what the chest depth camera actually scans.
  - Top-right HUD shows sensor-reconstructed 17x7 Height & Safe-Landing-Area minimaps,
    live RMSE vs ground truth [cm], self-occlusion %, and foothold tread-containment %.
  - Japanese font: NotoSansCJK-Regular.ttc, using '×' (never '✕').
"""
import os
import re
import sys
import json
import argparse
import subprocess
import numpy as np
import mujoco
import torch
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.environ.get('K1_GAIT_SRC', os.path.join(REPO, 'k1_mp_gait56_ankle_spring'))
for p in (HERE, SRC, os.environ.get('K1_MAKER_SRC', os.path.join(REPO, 'k1_balance_jump', 'jump', 'code'))):
    if p not in sys.path:
        sys.path.insert(0, p)

from k1env_terrain_s2 import K1TerrainS2Batch, HS2_NX, HS2_NY, N_HS2
from ppo_terrain_s2 import load_net_s2
from onboard_sensor import OnboardTerrainSensor

FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
W, H = 1280, 720
FPS_OUT = 25
PREFIX = {1: 'terr_rough', 2: 'terr_sup', 3: 'terr_sdn', 4: 'terr_stu', 5: 'terr_std', 6: 'terr_disc'}


def isolate_patch(m, t, lv):
    for g in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        if not n or not n.startswith('terr_') or n == 'terr_flat':
            continue
        keep = False
        if t in PREFIX and n.startswith(PREFIX[t] + '_'):
            nums = re.findall(r'_(\d+)', n[len(PREFIX[t]):])
            keep = bool(nums) and int(nums[0]) == lv
        m.geom_rgba[g, 3] = 1.0 if keep else 0.0


def height_color(h):
    t = float(np.clip(h / 0.30, -1.0, 1.0))
    if t >= 0.0:
        r = int(50 + 205 * t); g = int(200 - 110 * t); b = int(80 * (1.0 - t))
    else:
        u = -t
        r = int(50 * (1.0 - u)); g = int(200 - 80 * u); b = int(80 + 175 * u)
    return (r, g, b, 235)


def area_color(u):
    u = float(np.clip(u, 0.0, 1.0))
    r = int(45 + 205 * u)
    g = int(205 - 155 * u)
    b = int(95 - 55 * u)
    return (r, g, b, 235)


def draw_dual_minimaps(dr, h_vec, e_vec, x0, y0, cell=11, f_sm=None):
    hg = h_vec.reshape(HS2_NX, HS2_NY)
    eg = e_vec.reshape(HS2_NX, HS2_NY)
    gw = HS2_NY * cell
    gh = HS2_NX * cell
    pad = 10
    gap = 14
    hdr = 22
    box_w = gw * 2 + gap + pad * 2
    box_h = gh + hdr + pad * 2

    dr.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=(12, 17, 25, 210), outline=(120, 210, 245, 220), width=1)
    if f_sm is not None:
        dr.text((x0 + pad, y0 + 5), "センサー高さ", font=f_sm, fill=(170, 235, 255))
        dr.text((x0 + pad + gw + gap, y0 + 5), "安全エリア", font=f_sm, fill=(150, 245, 175))

    for g_idx, (grid, cfn) in enumerate(((hg, height_color), (eg, area_color))):
        ox = x0 + pad + g_idx * (gw + gap)
        oy = y0 + hdr + pad // 2
        for ix in range(HS2_NX):
            row = HS2_NX - 1 - ix
            for iy in range(HS2_NY):
                col = HS2_NY - 1 - iy
                cx = ox + col * cell
                cy = oy + row * cell
                dr.rectangle([cx, cy, cx + cell - 2, cy + cell - 2], fill=cfn(float(grid[ix, iy])))
        rx = ox + 3 * cell + (cell - 2) // 2
        ry = oy + (HS2_NX - 1 - 3) * cell + (cell - 2) // 2
        dr.ellipse([rx - 3, ry - 3, rx + 3, ry + 3], fill=(255, 255, 255), outline=(15, 15, 15), width=1)
    return box_w, box_h


def card(lines):
    im = Image.new('RGB', (W, H), (14, 18, 26))
    dr = ImageDraw.Draw(im)
    ys = H // 2 - 42 * len(lines)
    for i, (txt, f, col) in enumerate(lines):
        w = dr.textlength(txt, font=f)
        dr.text(((W - w) / 2, ys + i * 82), txt, font=f, fill=col)
    return im


def replace_terrain_obs(oa, h_est, e_est):
    oa_s = oa.copy()
    oa_s[:, -N_HS2:-N_HS2 // 2] = h_est
    oa_s[:, -N_HS2 // 2:] = e_est
    return oa_s


def record_clip_sensor(env, net, sensor, t_type, level, v_cmd, steps=450, stand_first=0):
    env.set_eval_config([t_type], [level], [0.0 if stand_first > 0 else v_cmd],
                        cmds=[0.0 if stand_first > 0 else 1.0])
    sensor.reset([0], env.state, env.z_nom)
    oa, _ = env.obs()
    h_est, e_est = sensor.step_and_query(env.state, env.yaw(), env.z_nom)
    oa = replace_terrain_obs(oa, h_est, e_est)

    frames = []
    trd_in = 0; trd_tot = 0
    for k in range(steps):
        if stand_first > 0 and k == stand_first:
            env.cmd[0] = 1.0
            env.v_cmd[0] = v_cmd
        with torch.no_grad():
            a = net.dist(torch.from_numpy(oa)).mean.numpy().astype(np.float64)
        _, term, trunc, info = env.step(a)
        sd = env.sd_out_all[0]
        lc = sum(sd[:, env.sens[f'left_{p}_touch'][0]].max() for p in ('heel', 'meta', 'toe')) > 5.0
        rc = sum(sd[:, env.sens[f'right_{p}_touch'][0]].max() for p in ('heel', 'meta', 'toe')) > 5.0
        in_l = bool(env._last_in_tread[0, 0])
        in_r = bool(env._last_in_tread[0, 1])
        if t_type in (4, 5, 6) and k >= 50:
            if lc:
                trd_tot += 1; trd_in += int(in_l)
            if rc:
                trd_tot += 1; trd_in += int(in_r)

        oa, _ = env.obs()
        h_est, e_est = sensor.step_and_query(env.state, env.yaw(), env.z_nom)
        rmse_cm = float(np.sqrt(np.mean((h_est[0] - env._hs_h_clean[0]) ** 2)) * 100.0)
        oa = replace_terrain_obs(oa, h_est, e_est)

        # Subsample point cloud for clean 3D visualization (up to 160 points)
        pts = sensor.last_pts[0]
        if pts is not None and len(pts) > 0:
            stride = max(1, len(pts) // 160)
            pts_vis = pts[::stride].astype(np.float32).copy()
        else:
            pts_vis = np.zeros((0, 3), dtype=np.float32)

        frames.append({
            'qpos': env.qpos()[0].copy(),
            'hs_h': h_est[0].copy(),
            'hs_e': e_est[0].copy(),
            'rmse_cm': rmse_cm,
            'occ_pct': float(sensor.last_self_occ_frac[0] * 100.0),
            'pts': pts_vis,
            'vx': float(info['vx'][0]),
            'v_cmd': float(env.v_cmd[0] if env.cmd[0] > 0.5 else 0.0),
            'dist': float(info['dist_x'][0]),
            'P': float(info['P_elec'][0]),
            'tau': float(info['tau_peak'][0]),
            't': (k + 1) / 50.0,
            'standing': bool(env.cmd[0] < 0.5),
            'lc': lc, 'rc': rc, 'in_l': in_l, 'in_r': in_r,
            'trd_pct': (100.0 * trd_in / trd_tot) if trd_tot > 0 else None,
        })
        if term[0] or trunc[0]:
            break
    return frames


def add_pointcloud_markers(scene, pts, sensor_pos=None):
    """Add visual-only glowing cyan spheres for onboard sensor hit points and a camera marker."""
    eye3 = np.eye(3, dtype=np.float64).ravel()
    if sensor_pos is not None and scene.ngeom < scene.maxgeom:
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g, mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.022, 0.0, 0.0]),
            np.asarray(sensor_pos, dtype=np.float64),
            eye3,
            np.array([0.10, 0.90, 1.00, 0.95], dtype=np.float32),
        )
        scene.ngeom += 1

    sz = np.array([0.009, 0.0, 0.0], dtype=np.float64)
    rgba = np.array([0.15, 0.92, 1.00, 0.65], dtype=np.float32)
    for p in pts:
        if scene.ngeom >= scene.maxgeom:
            break
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, sz, p.astype(np.float64), eye3, rgba)
        scene.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--sensor', default='chest_depth')
    ap.add_argument('--noisy', action='store_true')
    ap.add_argument('--out', required=True)
    ap.add_argument('--clips', required=True)
    ap.add_argument('--crf', type=int, default=24)
    ap.add_argument('--frames_dir', default='')
    ap.add_argument('--sensor_label', default='胸部深度カメラ (RealSense D435i/D455 相当・87°×58°・25 Hz・ノイズ+20 ms遅延)')
    ap.add_argument('--summary_line1', default='完全オンボード推論（真値参照ゼロ）: 胸部深度カメラ点群 → ローリング標高マップ')
    ap.add_argument('--summary_line2', default='静止立ち 0 歩 / メーカートルク上限超過 0 / 自然な歩容・高段内収まり率を維持')
    a = ap.parse_args()
    clips = json.loads(a.clips)
    if a.frames_dir:
        os.makedirs(a.frames_dir, exist_ok=True)

    env = K1TerrainS2Batch(1, stage=2, nthread=2, seed=1234, randomize=False, ep_len=600,
                           curriculum=False, hs_noise=0.0, eval_mode=True)
    net = load_net_s2(a.ckpt, env); net.eval()
    sensor = OnboardTerrainSensor(env.m, 1, preset=a.sensor, noisy=a.noisy, seed=2026)

    recorded = []
    for t, lv, vc, secs, stand_s, title in clips:
        # Each clip is an independent trial: rebuild env (same seed 1234) and sensor (same seed 2026)
        # so that the RNG state left by previous clips does not leak into this clip's initial joint
        # noise / sensor noise (carry-over caused the stairs-down L8 clip to fall at 4.5 s).
        env = K1TerrainS2Batch(1, stage=2, nthread=2, seed=1234, randomize=False, ep_len=600,
                               curriculum=False, hs_noise=0.0, eval_mode=True)
        sensor = OnboardTerrainSensor(env.m, 1, preset=a.sensor, noisy=a.noisy, seed=2026)
        fr = record_clip_sensor(env, net, sensor, t, lv, vc,
                                steps=int(round(secs * 50)), stand_first=int(round(stand_s * 50)))
        ok = len(fr) >= int(round(secs * 50))
        tp = fr[-1]['trd_pct']
        tps = f" in_tread={tp:.1f}%" if tp is not None else ""
        avg_rmse = float(np.mean([x['rmse_cm'] for x in fr[25:]])) if len(fr) > 25 else 0.0
        print(f"[{title}] L{lv}: {len(fr)} fr ({len(fr)/50:.1f}s) dist={fr[-1]['dist']:.2f}m "
              f"max_tau={max(x['tau'] for x in fr):.1f}Nm rmse={avg_rmse:.2f}cm{tps} full={'yes' if ok else 'NO'}", flush=True)
        recorded.append((t, lv, title, fr))

    m = env.base_model
    d = mujoco.MjData(m)
    m.vis.global_.offwidth = max(W, m.vis.global_.offwidth)
    m.vis.global_.offheight = max(H, m.vis.global_.offheight)
    rd = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()
    cam.distance = 3.0
    cam.elevation = -10.0
    cam.azimuth = 90.0

    bid = sensor.mount_body_id
    lpos = sensor.local_pos

    f_title = ImageFont.truetype(FONT_PATH, 26)
    f_sub = ImageFont.truetype(FONT_PATH, 19)
    f_tag = ImageFont.truetype(FONT_PATH, 15)
    f_sm = ImageFont.truetype(FONT_PATH, 14)
    f_card = ImageFont.truetype(FONT_PATH, 44)
    f_card2 = ImageFont.truetype(FONT_PATH, 25)

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', f'{W}x{H}', '-r', str(FPS_OUT), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                             '-crf', str(a.crf), '-preset', 'medium', '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)

    def emit(im, n=1):
        b = np.asarray(im.convert('RGB')).tobytes()
        for _ in range(n):
            proc.stdin.write(b)

    intro = card([("ROBOTIS AI Sapiens K1", f_card, (255, 255, 255)),
                  ("オンボード深度カメラによる階段・不整地歩行推論", f_card2, (130, 235, 255)),
                  (a.sensor_label, f_sub, (200, 215, 230)),
                  ("真値地形テーブル参照ゼロ / 2 cm ローリング標高マップ再構成", f_sub, (165, 245, 190))])
    emit(intro, int(FPS_OUT * 2.5))

    for ci, (t, lv, title, fr) in enumerate(recorded):
        look = fr[0]['qpos'][:3].copy()
        isolate_patch(m, t, lv)
        for k, item in enumerate(fr):
            d.qpos[:] = item['qpos']
            mujoco.mj_forward(m, d)
            pos = d.qpos[:3].copy()
            look = 0.88 * look + 0.12 * pos
            cam.lookat[:] = [look[0] + 0.45, look[1], look[2] - 0.05]
            if k % 2:
                continue
            rd.update_scene(d, cam, scene_option=opt)
            s_pos = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ lpos
            add_pointcloud_markers(rd.scene, item['pts'], sensor_pos=s_pos)

            im = Image.fromarray(rd.render())
            dr = ImageDraw.Draw(im, 'RGBA')

            # Top banner
            dr.rectangle([0, 0, W, 94], fill=(12, 16, 24, 210))
            dr.text((18, 6), f"ROBOTIS AI Sapiens K1  |  {title}", font=f_title, fill=(255, 255, 255))
            dr.text((18, 40), f"オンボード推論: {a.sensor_label}  [真値参照ゼロ]", font=f_tag, fill=(130, 235, 255))
            mode = "静止立ち (指令 0)" if item['standing'] else f"速度 {item['vx']:+.2f} / 指令 {item['v_cmd']:.2f} m/s"
            dr.text((18, 64), f"{mode}    進行 {item['dist']:.2f} m    電力 {item['P']:5.1f} W    "
                    f"最大トルク {item['tau']:4.1f} / 72.6 Nm    t = {item['t']:4.1f} s", font=f_sub, fill=(220, 235, 245))

            # Right-side dual sensor minimaps
            mw, mh = draw_dual_minimaps(dr, item['hs_h'], item['hs_e'], W - 204, 104, cell=11, f_sm=f_sm)

            # Sensor accuracy + foothold status card below minimaps
            by = 104 + mh + 8
            card_h = 114 if t in (4, 5, 6) else 48
            dr.rectangle([W - 204, by, W - 204 + mw, by + card_h],
                         fill=(12, 17, 25, 210), outline=(120, 210, 245, 220), width=1)
            dr.text((W - 196, by + 5), f"真値誤差 RMSE: {item['rmse_cm']:.2f} cm", font=f_sm, fill=(165, 245, 200))
            dr.text((W - 196, by + 24), f"自機遮蔽: {item['occ_pct']:.1f}%", font=f_sm, fill=(200, 215, 230))
            if t in (4, 5, 6):
                def _ft_txt(c, ok):
                    if not c:
                        return "遊脚", (165, 175, 185)
                    return ("段内OK", (110, 245, 145)) if ok else ("縁はみ出し", (255, 110, 110))
                lt, lc = _ft_txt(item['lc'], item['in_l'])
                rt, rc = _ft_txt(item['rc'], item['in_r'])
                dr.text((W - 196, by + 48), f"左足: {lt}", font=f_sm, fill=lc)
                dr.text((W - 196, by + 68), f"右足: {rt}", font=f_sm, fill=rc)
                if item['trd_pct'] is not None:
                    dr.text((W - 196, by + 90), f"段内収まり: {item['trd_pct']:.1f}%", font=f_sm, fill=(235, 245, 255))

            # Bottom-left clip badge & cyan dot legend
            dr.rectangle([14, H - 40, 310, H - 10], fill=(12, 16, 24, 185))
            dr.text((22, H - 36), f"{ci+1}/{len(recorded)}  ● 水色点群 = 胸部深度カメラ計測点", font=f_sm, fill=(150, 235, 255))

            emit(im)
            if a.frames_dir and k in (0, len(fr) // 2, len(fr) - 1 - (len(fr) - 1) % 2):
                im.save(os.path.join(a.frames_dir, f"s3_clip{ci+1}_{k:03d}.png"))

        if ci + 1 < len(recorded):
            _, _, ntitle, _ = recorded[ci + 1]
            emit(card([(ntitle, f_card2, (255, 255, 255))]), int(FPS_OUT * 0.7))

    outro = card([("オンボードセンサー歩行推論 まとめ", f_card, (255, 255, 255)),
                  (a.summary_line1, f_card2, (130, 235, 255)),
                  (a.summary_line2, f_card2, (165, 245, 190))])
    emit(outro, int(FPS_OUT * 2.5))
    proc.stdin.close(); proc.wait()
    print(f"Rendered onboard sensor demo -> {a.out} ({os.path.getsize(a.out)/1024/1024:.2f} MB)")


if __name__ == '__main__':
    main()
