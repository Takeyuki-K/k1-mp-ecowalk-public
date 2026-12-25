"""Stage 2 Demo Video Renderer for ROBOTIS AI Sapiens K1 (Natural Gait + Safe-Landing-Area Awareness).

Renders 1280x720 25fps H.264 mp4 with:
  - Japanese title & terrain captions (NotoSansCJK-Regular.ttc, using '×')
  - Dual live 17x7 minimaps: (1) Relative Height Scan, (2) Safe-Landing-Area (Footprint) Map
  - Live left/right foothold status (段内OK / 縁はみ出し / 遊脚) & cumulative tread-containment %
  - Isolated current terrain patch rendering (visual only; physics untouched)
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

from k1env_terrain_s2 import K1TerrainS2Batch, HS2_NX, HS2_NY
from terrain_gen_s2 import FOOT_PTS_XY, footprint_overhang_metric
from ppo_terrain_s2 import load_net_s2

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
    # u in [0, 1]: 0 = safe green, 1 = unsafe step edge red
    u = float(np.clip(u, 0.0, 1.0))
    r = int(45 + 205 * u)
    g = int(205 - 155 * u)
    b = int(95 - 55 * u)
    return (r, g, b, 235)


def draw_dual_minimaps(dr, h_vec, e_vec, x0, y0, cell=11, f_sm=None):
    """Draw 17x7 Height map + 17x7 Safe-Landing-Area map side by side."""
    hg = h_vec.reshape(HS2_NX, HS2_NY)
    eg = e_vec.reshape(HS2_NX, HS2_NY)
    gw = HS2_NY * cell
    gh = HS2_NX * cell
    gap = 12
    box_w = 2 * gw + gap + 20
    box_h = gh + 36
    dr.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=(12, 17, 25, 205), outline=(140, 165, 190, 220), width=1)
    if f_sm is not None:
        dr.text((x0 + 10, y0 + 5), "高さ (17×7)", font=f_sm, fill=(225, 240, 255))
        dr.text((x0 + 10 + gw + gap, y0 + 5), "安全面積", font=f_sm, fill=(170, 255, 190))

    for ch, (grid, cfn, ox) in enumerate(((hg, height_color, x0 + 10), (eg, area_color, x0 + 10 + gw + gap))):
        oy = y0 + 26
        for ix in range(HS2_NX):
            row = HS2_NX - 1 - ix
            for iy in range(HS2_NY):
                col = HS2_NY - 1 - iy
                cx = ox + col * cell
                cy = oy + row * cell
                dr.rectangle([cx, cy, cx + cell - 2, cy + cell - 2], fill=cfn(float(grid[ix, iy])))
        # Robot pelvis marker (x=0 is ix=3, y=0 is iy=3)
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


def record_clip_s2(env, net, t_type, level, v_cmd, steps=450, stand_first=0):
    env.set_eval_config([t_type], [level], [0.0 if stand_first > 0 else v_cmd],
                        cmds=[0.0 if stand_first > 0 else 1.0])
    oa, _ = env.obs()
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
        frames.append({
            'qpos': env.qpos()[0].copy(),
            'hs_h': env._hs_h_clean[0].copy(),
            'hs_e': env._hs_e_clean[0].copy(),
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
        oa, _ = env.obs()
        if term[0] or trunc[0]:
            break
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--clips', required=True)
    ap.add_argument('--crf', type=int, default=24)
    ap.add_argument('--frames_dir', default='')
    ap.add_argument('--summary_line1', default='自然な歩容の回復 + 安全着地エリア (17×7) 認識')
    ap.add_argument('--summary_line2', default='静止立ち 足踏み 0 歩 / メーカートルク上限超過 0')
    a = ap.parse_args()
    clips = json.loads(a.clips)
    if a.frames_dir:
        os.makedirs(a.frames_dir, exist_ok=True)

    env = K1TerrainS2Batch(1, stage=2, nthread=2, seed=1234, randomize=False, ep_len=600,
                           curriculum=False, hs_noise=0.0, eval_mode=True)
    net = load_net_s2(a.ckpt, env); net.eval()

    recorded = []
    for t, lv, vc, secs, stand_s, title in clips:
        fr = record_clip_s2(env, net, t, lv, vc, steps=int(round(secs * 50)), stand_first=int(round(stand_s * 50)))
        ok = len(fr) >= int(round(secs * 50))
        tp = fr[-1]['trd_pct']
        tps = f" in_tread={tp:.1f}%" if tp is not None else ""
        print(f"[{title}] L{lv}: {len(fr)} fr ({len(fr)/50:.1f}s) dist={fr[-1]['dist']:.2f}m max_tau={max(x['tau'] for x in fr):.1f}Nm{tps} full={'yes' if ok else 'NO'}", flush=True)
        recorded.append((t, lv, title, fr))

    m = env.base_model
    d = mujoco.MjData(m)
    m.vis.global_.offwidth = max(W, m.vis.global_.offwidth)
    m.vis.global_.offheight = max(H, m.vis.global_.offheight)
    rd = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()
    cam.distance = 3.0
    cam.elevation = -9.0
    cam.azimuth = 90.0

    f_title = ImageFont.truetype(FONT_PATH, 28)
    f_sub = ImageFont.truetype(FONT_PATH, 20)
    f_sm = ImageFont.truetype(FONT_PATH, 14)
    f_card = ImageFont.truetype(FONT_PATH, 46)
    f_card2 = ImageFont.truetype(FONT_PATH, 28)

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', f'{W}x{H}', '-r', str(FPS_OUT), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                             '-crf', str(a.crf), '-preset', 'medium', '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)

    def emit(im, n=1):
        b = np.asarray(im.convert('RGB')).tobytes()
        for _ in range(n):
            proc.stdin.write(b)

    intro = card([("ROBOTIS AI Sapiens K1", f_card, (255, 255, 255)),
                  ("Stage 2: 自然な歩容 + 足裏面積認識 (安全着地エリア)", f_card2, (165, 235, 255)),
                  ("高さ＋安全面積スキャン 17×7×2 = 238点 / メーカートルク上限内", f_sub, (200, 210, 220))])
    emit(intro, FPS_OUT * 2)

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
            im = Image.fromarray(rd.render())
            dr = ImageDraw.Draw(im, 'RGBA')
            dr.rectangle([0, 0, W, 82], fill=(12, 16, 24, 200))
            dr.text((18, 6), f"ROBOTIS AI Sapiens K1  |  {title}", font=f_title, fill=(255, 255, 255))
            mode = "静止立ち (指令 0)" if item['standing'] else f"速度 {item['vx']:+.2f} / 指令 {item['v_cmd']:.2f} m/s"
            dr.text((18, 46), f"{mode}    進行 {item['dist']:.2f} m    電力 {item['P']:5.1f} W    "
                    f"最大トルク {item['tau']:4.1f} / 72.6 Nm    t = {item['t']:4.1f} s", font=f_sub, fill=(180, 230, 255))

            mw, mh = draw_dual_minimaps(dr, item['hs_h'], item['hs_e'], W - 196, 94, cell=11, f_sm=f_sm)

            # Live foothold containment indicator on stairs / discrete
            if t in (4, 5, 6):
                by = 94 + mh + 8
                dr.rectangle([W - 196, by, W - 196 + mw, by + 68], fill=(12, 17, 25, 205), outline=(140, 165, 190, 220), width=1)
                def _ft_txt(c, ok):
                    if not c:
                        return "遊脚", (165, 175, 185)
                    return ("段内OK", (110, 245, 145)) if ok else ("縁はみ出し", (255, 110, 110))
                lt, lc = _ft_txt(item['lc'], item['in_l'])
                rt, rc = _ft_txt(item['rc'], item['in_r'])
                dr.text((W - 188, by + 5), f"左足: {lt}", font=f_sm, fill=lc)
                dr.text((W - 188, by + 25), f"右足: {rt}", font=f_sm, fill=rc)
                if item['trd_pct'] is not None:
                    dr.text((W - 188, by + 46), f"段内収まり: {item['trd_pct']:.1f}%", font=f_sm, fill=(235, 245, 255))

            badge = f"{ci+1}/{len(recorded)}"
            dr.rectangle([14, H - 40, 80, H - 12], fill=(12, 16, 24, 180))
            dr.text((24, H - 38), badge, font=f_sub, fill=(230, 230, 230))
            emit(im)
            if a.frames_dir and k in (0, len(fr) // 2, len(fr) - 1 - (len(fr) - 1) % 2):
                im.save(os.path.join(a.frames_dir, f"s2_clip{ci+1}_{k:03d}.png"))

        if ci + 1 < len(recorded):
            _, _, ntitle, _ = recorded[ci + 1]
            emit(card([(ntitle, f_card2, (255, 255, 255))]), int(FPS_OUT * 0.7))

    outro = card([("Stage 2 まとめ", f_card, (255, 255, 255)),
                  (a.summary_line1, f_card2, (165, 235, 255)),
                  (a.summary_line2, f_card2, (165, 235, 255))])
    emit(outro, int(FPS_OUT * 2.5))
    proc.stdin.close(); proc.wait()
    print(f"Rendered Stage 2 demo -> {a.out} ({os.path.getsize(a.out)/1024/1024:.2f} MB)")


if __name__ == '__main__':
    main()

