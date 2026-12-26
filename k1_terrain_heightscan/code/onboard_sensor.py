"""Onboard Virtual Depth Camera & 3D LiDAR + Rolling Local Elevation Map (v3) for ROBOTIS AI Sapiens K1.

Strictly adheres to physical & onboard constraints:
  - Zero modification to k1.xml or robot physics.
  - Rays cast via MuJoCo mj_multiRay from live body pose (xpos, xmat) of head_link or torso_link.
  - Full self-occlusion: geomgroup=[1, 0, 1, 1, 0, 0] (terrain + all robot visual & collision geoms).
    Any ray hitting a robot body (geom_bodyid != 0) is discarded as self-occluded.
  - Zero access to ground-truth terrain height/edge tables during reconstruction.
  - Reconstructs both 17x7 relative height map and 17x7 safe-landing-area (unsafe_edge) map
    purely from onboard sensor point clouds fused into a rolling 2 cm local elevation grid.
  - v3 improvements:
      (1) Ray-Visibility Theorem shadow-gap filling (occluded gap between high & low surfaces
          belongs to the lower surface, recovering sharp descending-stair edges).
      (2) O(N) vectorized nearest-valid border extrapolation (eliminates fake cliff artifacts
          behind the robot at spawn when pelvis bobs, and removes slow iterative diffusion).
      (3) Odometry-compensated point-cloud latency buffering + exact dirty-flag caching.
"""
import numpy as np
import mujoco

from terrain_gen_s2 import FOOT_PTS_XY, footprint_overhang_metric
from k1env_terrain_s2 import HS2_LX, HS2_LY, N_HS2_PTS


SENSOR_PRESETS = {
    # Intel RealSense D435i / D455 on K1 head_link front face
    'head_depth': dict(
        mount_body='head_link',
        local_pos=(0.075, 0.0, 0.120),
        pitch_deg=56.0,
        hfov_deg=87.0,
        vfov_deg=58.0,
        nx=48, ny=32,            # 1,536 rays
        min_range=0.25, max_range=3.5,
        noise_a=0.002, noise_b=0.003,
        dropout=0.01,
        update_every=2,          # 25 Hz at 50 Hz control
        delay_steps=1,           # 20 ms point-cloud pipeline latency
    ),
    # Intel RealSense D435i / D455 on K1 torso_link front chest
    'chest_depth': dict(
        mount_body='torso_link',
        local_pos=(0.098, 0.0, 0.260),
        pitch_deg=54.0,
        hfov_deg=87.0,
        vfov_deg=58.0,
        nx=48, ny=32,            # 1,536 rays
        min_range=0.22, max_range=3.5,
        noise_a=0.002, noise_b=0.003,
        dropout=0.01,
        update_every=2,          # 25 Hz
        delay_steps=1,
    ),
    # Livox Mid-360 style wide-FOV 3D LiDAR on K1 torso_link front chest (tilted forward-down)
    'chest_lidar': dict(
        mount_body='torso_link',
        local_pos=(0.100, 0.0, 0.230),
        pitch_deg=50.0,
        hfov_deg=136.0,
        vfov_deg=68.0,
        nx=56, ny=28,            # 1,568 rays
        min_range=0.20, max_range=5.0,
        noise_a=0.008, noise_b=0.0005,
        dropout=0.01,
        update_every=2,          # 25 Hz
        delay_steps=1,
    ),
}


def build_ray_dirs(hfov_deg, vfov_deg, nx, ny, pitch_deg, spherical=False):
    """Build unit ray direction vectors (nray, 3) in the mount body's local frame (+X forward, +Z up)."""
    if spherical:
        az = np.linspace(-0.5 * np.deg2rad(hfov_deg), 0.5 * np.deg2rad(hfov_deg), nx)
        el = np.linspace(-0.5 * np.deg2rad(vfov_deg), 0.5 * np.deg2rad(vfov_deg), ny)
        AZ, EL = np.meshgrid(az, el, indexing='ij')
        vx = np.cos(EL) * np.cos(AZ)
        vy = np.cos(EL) * np.sin(AZ)
        vz = np.sin(EL)
    else:
        tx = np.tan(0.5 * np.deg2rad(hfov_deg))
        tz = np.tan(0.5 * np.deg2rad(vfov_deg))
        u = np.linspace(-tx, tx, nx)
        v = np.linspace(-tz, tz, ny)
        U, V = np.meshgrid(u, v, indexing='ij')
        vx = np.ones_like(U)
        vy = -U
        vz = V
    dirs = np.stack([vx, vy, vz], axis=-1).reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    th = np.deg2rad(pitch_deg)
    c, s = np.cos(th), np.sin(th)
    R_pitch = np.array([
        [ c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ], dtype=np.float64)
    return (dirs @ R_pitch.T).astype(np.float64)


def _rpy_matrix(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


# Real-hardware-like estimation errors for the terrain-perception pipeline only.
# Units: degrees / metres.  All ranges are symmetric uniform unless noted.
#   imu_bias_deg   : episode-constant roll/pitch bias, U(-b, b) each
#   imu_noise_deg  : white roll/pitch noise per 50 Hz control step, N(0, s)
#   imu_rw_deg     : low-frequency random walk increment per control step, N(0, s)
#   ext_ang_deg    : episode-constant camera mounting angle error, U(-a, a) per axis (r/p/y)
#   ext_pos_m      : episode-constant camera mounting position error, U(-p, p) per axis
#   odom_xy_frac   : XY scale error, U(-f, f), times distance travelled (+ random walk)
#   odom_z_m_per_m : Z drift, U(-v, v) [m per m travelled] (+ random walk)
#   odom_yaw_deg_per_m: yaw drift, U(-v, v) [deg per m travelled] (+ random walk)
_REAL = dict(imu_bias_deg=0.8, imu_noise_deg=0.3, imu_rw_deg=0.02,
             ext_ang_deg=1.0, ext_pos_m=0.005,
             odom_xy_frac=0.015, odom_z_m_per_m=0.008, odom_yaw_deg_per_m=1.0)
_HARSH = dict(imu_bias_deg=1.8, imu_noise_deg=0.5, imu_rw_deg=0.04,
              ext_ang_deg=2.0, ext_pos_m=0.010,
              odom_xy_frac=0.030, odom_z_m_per_m=0.020, odom_yaw_deg_per_m=2.0)
_ZERO = {k: 0.0 for k in _REAL}

def _mix(base, keys):
    d = dict(_ZERO)
    for k in keys:
        d[k] = base[k]
    return d

POSE_ERROR_PRESETS = {
    'none': None,
    'imu': _mix(_REAL, ['imu_bias_deg', 'imu_noise_deg', 'imu_rw_deg']),
    'ext': _mix(_REAL, ['ext_ang_deg', 'ext_pos_m']),
    'odom': _mix(_REAL, ['odom_xy_frac', 'odom_z_m_per_m', 'odom_yaw_deg_per_m']),
    'realistic': dict(_REAL),
    'harsh': dict(_HARSH),
    'imu_harsh': _mix(_HARSH, ['imu_bias_deg', 'imu_noise_deg', 'imu_rw_deg']),
    'ext_harsh': _mix(_HARSH, ['ext_ang_deg', 'ext_pos_m']),
    'odom_harsh': _mix(_HARSH, ['odom_xy_frac', 'odom_z_m_per_m', 'odom_yaw_deg_per_m']),
}


class RollingElevationMap:
    """World-aligned rolling 2D elevation map (2 cm resolution) for a single robot instance."""

    def __init__(self, res=0.02, half_x=1.00, half_y=0.70, max_weight=6.0,
                 temporal_fusion=True, shadow_min_fill=True, decay=0.97):
        self.res = float(res)
        self.nx = int(round(2 * half_x / res)) + 1
        self.ny = int(round(2 * half_y / res)) + 1
        self.cx_off = self.nx // 2
        self.cy_off = self.ny // 2
        self.max_weight = float(max_weight)
        self.temporal_fusion = bool(temporal_fusion)
        self.shadow_min_fill = bool(shadow_min_fill)
        self.decay = float(decay)

        self.origin_ix = 0
        self.origin_iy = 0
        self.z = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.w = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.initialized = False

        # Preallocated index grids for fast O(N) visibility fill
        self._ix_col = np.arange(self.nx, dtype=np.int32)[:, None]
        self._iy_row = np.arange(self.ny, dtype=np.int32)[None, :]
        self._ix_2d = np.broadcast_to(self._ix_col, (self.nx, self.ny))
        self._iy_2d = np.broadcast_to(self._iy_row, (self.nx, self.ny))

        # Exact dirty-cache (avoids recomputing fill/filter on non-update steps)
        self._dirty = True
        self._cache_z = None
        self._cache_v = None
        self._cache_ze = None
        self._cache_smooth = None

    def reset(self, px, py, z_est):
        self.origin_ix = int(np.floor(px / self.res)) - self.cx_off
        self.origin_iy = int(np.floor(py / self.res)) - self.cy_off
        self.z.fill(np.float32(z_est))
        self.w.fill(0.0)
        self.initialized = True
        self._dirty = True

    def _shift_to(self, px, py):
        new_ox = int(np.floor(px / self.res)) - self.cx_off
        new_oy = int(np.floor(py / self.res)) - self.cy_off
        dx = new_ox - self.origin_ix
        dy = new_oy - self.origin_iy
        if dx == 0 and dy == 0:
            return
        self._dirty = True
        if abs(dx) >= self.nx or abs(dy) >= self.ny:
            self.w.fill(0.0)
            self.origin_ix = new_ox
            self.origin_iy = new_oy
            return

        new_z = np.zeros_like(self.z)
        new_w = np.zeros_like(self.w)

        sx0 = max(0, dx); sx1 = min(self.nx, self.nx + dx)
        dx0 = max(0, -dx); dx1 = dx0 + (sx1 - sx0)
        sy0 = max(0, dy); sy1 = min(self.ny, self.ny + dy)
        dy0 = max(0, -dy); dy1 = dy0 + (sy1 - sy0)

        new_z[dx0:dx1, dy0:dy1] = self.z[sx0:sx1, sy0:sy1]
        new_w[dx0:dx1, dy0:dy1] = self.w[sx0:sx1, sy0:sy1]
        self.z = new_z
        self.w = new_w
        self.origin_ix = new_ox
        self.origin_iy = new_oy

    def update(self, px, py, pts_world, z_fallback=None):
        """Fuse a 3D point cloud (N, 3) in world coordinates into the rolling grid."""
        if not self.initialized:
            self.reset(px, py, 0.0 if z_fallback is None else z_fallback)
        self._shift_to(px, py)
        if not self.temporal_fusion:
            self.w.fill(0.0)
        else:
            self.w *= self.decay

        if pts_world is None or len(pts_world) == 0:
            return

        ix = np.floor(pts_world[:, 0] / self.res).astype(np.int64) - self.origin_ix
        iy = np.floor(pts_world[:, 1] / self.res).astype(np.int64) - self.origin_iy
        in_b = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        if not np.any(in_b):
            return

        ix = ix[in_b]
        iy = iy[in_b]
        zv = pts_world[in_b, 2].astype(np.float32)

        flat_idx = ix * self.ny + iy
        ncell = self.nx * self.ny
        cnt = np.bincount(flat_idx, minlength=ncell).astype(np.float32)
        z_sum = np.bincount(flat_idx, weights=zv, minlength=ncell).astype(np.float32)
        hit = cnt > 0
        if not np.any(hit):
            return

        z_new = np.zeros(ncell, dtype=np.float32)
        z_new[hit] = z_sum[hit] / cnt[hit]

        z_flat = self.z.ravel()
        w_flat = self.w.ravel()

        jump = hit & (w_flat > 0.1) & (np.abs(z_new - z_flat) > 0.045)
        w_eff = np.where(jump, 0.0, w_flat)

        w_add = np.minimum(cnt, 2.0)
        w_tot = w_eff[hit] + w_add[hit]
        z_flat[hit] = (w_eff[hit] * z_flat[hit] + w_add[hit] * z_new[hit]) / w_tot
        w_flat[hit] = np.minimum(w_tot, self.max_weight)
        self._dirty = True

    def _fill_grid(self, z_fallback):
        """Fast O(N) visibility-aware shadow-gap fill + nearest-valid border extrapolation."""
        valid = self.w > 0.05
        z_out = self.z.copy()
        if np.all(valid):
            return z_out, valid
        if not np.any(valid):
            z_out.fill(np.float32(z_fallback))
            return z_out, valid

        v = valid.copy()

        # Pass 1: 1D forward/backward scan along X (handles interior gaps AND front/back borders!)
        prev_ix = np.maximum.accumulate(np.where(v, self._ix_col, -1), axis=0)
        next_ix = np.minimum.accumulate(np.where(v, self._ix_col, self.nx)[::-1], axis=0)[::-1]

        has_p = prev_ix >= 0
        has_n = next_ix < self.nx
        has_both = (~v) & has_p & has_n
        if np.any(has_both):
            p_s = np.clip(prev_ix, 0, self.nx - 1)
            n_s = np.clip(next_ix, 0, self.nx - 1)
            z_p = z_out[p_s, self._iy_2d]
            z_n = z_out[n_s, self._iy_2d]
            if self.shadow_min_fill:
                is_step = has_both & (np.abs(z_p - z_n) > 0.030)
                if np.any(is_step):
                    z_out[is_step] = np.minimum(z_p[is_step], z_n[is_step])
                    v[is_step] = True
                is_sm = has_both & (~is_step)
            else:
                is_sm = has_both
            if np.any(is_sm):
                span = np.maximum((next_ix - prev_ix).astype(np.float32), 1.0)
                t_lin = (self._ix_col - prev_ix).astype(np.float32) / span
                z_out[is_sm] = (1.0 - t_lin[is_sm]) * z_p[is_sm] + t_lin[is_sm] * z_n[is_sm]
                v[is_sm] = True

        # Border extrapolation along X (e.g., behind robot at spawn -> copies nearest observed ground, NOT pz-z_nom!)
        only_n = (~v) & (~has_p) & has_n
        if np.any(only_n):
            z_out[only_n] = z_out[np.clip(next_ix, 0, self.nx - 1), self._iy_2d][only_n]
            v[only_n] = True
        only_p = (~v) & has_p & (~has_n)
        if np.any(only_p):
            z_out[only_p] = z_out[np.clip(prev_ix, 0, self.nx - 1), self._iy_2d][only_p]
            v[only_p] = True

        # Pass 2: 1D forward/backward scan along Y (handles any completely unobserved lateral columns)
        if not np.all(v):
            prev_iy = np.maximum.accumulate(np.where(v, self._iy_row, -1), axis=1)
            next_iy = np.minimum.accumulate(np.where(v, self._iy_row, self.ny)[:, ::-1], axis=1)[:, ::-1]
            hp_y = prev_iy >= 0
            hn_y = next_iy < self.ny
            hb_y = (~v) & hp_y & hn_y
            if np.any(hb_y):
                py_s = np.clip(prev_iy, 0, self.ny - 1)
                ny_s = np.clip(next_iy, 0, self.ny - 1)
                z_py = z_out[self._ix_2d, py_s]
                z_ny = z_out[self._ix_2d, ny_s]
                if self.shadow_min_fill:
                    is_st_y = hb_y & (np.abs(z_py - z_ny) > 0.030)
                    if np.any(is_st_y):
                        z_out[is_st_y] = np.minimum(z_py[is_st_y], z_ny[is_st_y])
                        v[is_st_y] = True
                    is_sm_y = hb_y & (~is_st_y)
                else:
                    is_sm_y = hb_y
                if np.any(is_sm_y):
                    span_y = np.maximum((next_iy - prev_iy).astype(np.float32), 1.0)
                    t_y = (self._iy_row - prev_iy).astype(np.float32) / span_y
                    z_out[is_sm_y] = (1.0 - t_y[is_sm_y]) * z_py[is_sm_y] + t_y[is_sm_y] * z_ny[is_sm_y]
                    v[is_sm_y] = True
            on_ny = (~v) & (~hp_y) & hn_y
            if np.any(on_ny):
                z_out[on_ny] = z_out[self._ix_2d, np.clip(next_iy, 0, self.ny - 1)][on_ny]
                v[on_ny] = True
            on_py = (~v) & hp_y & (~hn_y)
            if np.any(on_py):
                z_out[on_py] = z_out[self._ix_2d, np.clip(prev_iy, 0, self.ny - 1)][on_py]
                v[on_py] = True

        if not np.all(v):
            z_out[~v] = np.float32(z_fallback)
        return z_out, valid

    def query_height_and_edge(self, px, py, pz, psi, z_nom, edge_deadzone=0.004,
                              smooth_for_edge=False):
        """Query 17x7 relative height map and 17x7 unsafe_edge map purely from the elevation map."""
        z_fallback = pz - z_nom
        if self._dirty or self._cache_z is None or self._cache_smooth != smooth_for_edge:
            z_grid, valid_raw = self._fill_grid(z_fallback)
            if smooth_for_edge:
                zc = z_grid[1:-1, 1:-1]
                acc = zc.copy()
                wt = np.ones_like(zc)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nb = z_grid[1 + dx:self.nx - 1 + dx, 1 + dy:self.ny - 1 + dy]
                        close = (np.abs(nb - zc) < 0.022).astype(np.float32)
                        acc += nb * close
                        wt += close
                z_for_edge = z_grid.copy()
                z_for_edge[1:-1, 1:-1] = acc / wt
            else:
                z_for_edge = z_grid
            self._cache_z = z_grid
            self._cache_v = valid_raw
            self._cache_ze = z_for_edge
            self._cache_smooth = smooth_for_edge
            self._dirty = False
        else:
            z_grid = self._cache_z
            valid_raw = self._cache_v
            z_for_edge = self._cache_ze

        c = np.cos(psi)
        s = np.sin(psi)
        wx = px + c * HS2_LX - s * HS2_LY
        wy = py + s * HS2_LX + c * HS2_LY

        ix = np.clip(np.floor(wx / self.res).astype(np.int64) - self.origin_ix, 0, self.nx - 1)
        iy = np.clip(np.floor(wy / self.res).astype(np.int64) - self.origin_iy, 0, self.ny - 1)
        z_scan = z_grid[ix, iy]
        obs_mask = valid_raw[ix, iy]
        h_rel = np.clip(z_scan - (pz - z_nom), -1.0, 1.0).astype(np.float32)

        wx_fp = wx[:, None] + c * FOOT_PTS_XY[None, :, 0] - s * FOOT_PTS_XY[None, :, 1]
        wy_fp = wy[:, None] + s * FOOT_PTS_XY[None, :, 0] + c * FOOT_PTS_XY[None, :, 1]
        ix_fp = np.clip(np.floor(wx_fp / self.res).astype(np.int64) - self.origin_ix, 0, self.nx - 1)
        iy_fp = np.clip(np.floor(wy_fp / self.res).astype(np.int64) - self.origin_iy, 0, self.ny - 1)
        zh_fp = z_for_edge[ix_fp, iy_fp].astype(np.float64)
        _, _, err = footprint_overhang_metric(zh_fp)
        e_map = np.clip((err - edge_deadzone) / 0.026, 0.0, 1.0).astype(np.float32)

        return h_rel, e_map, obs_mask


class OnboardTerrainSensor:
    """Vectorized onboard depth camera / 3D LiDAR + rolling elevation map for K1TerrainS2Batch."""

    def __init__(
        self,
        model,
        n_envs,
        preset='chest_depth',
        noisy=False,
        temporal_fusion=True,
        shadow_min_fill=True,
        res=0.02,
        seed=0,
        overrides=None,
        pose_error='none',
        mitigation='none',
        map_decay=0.97,
    ):
        cfg = dict(SENSOR_PRESETS[preset])
        if overrides:
            cfg.update(overrides)
        self.cfg = cfg
        self.preset = preset
        self.m = model
        self.n = int(n_envs)
        self.noisy = bool(noisy)
        self.rng = np.random.default_rng(seed)

        self.mount_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg['mount_body'])
        assert self.mount_body_id > 0, f"Mount body {cfg['mount_body']} not found"
        self.local_pos = np.asarray(cfg['local_pos'], dtype=np.float64)

        spherical = ('lidar' in preset)
        self.ray_dirs_local = build_ray_dirs(
            cfg['hfov_deg'], cfg['vfov_deg'], cfg['nx'], cfg['ny'], cfg['pitch_deg'],
            spherical=spherical,
        )
        self.nray = len(self.ray_dirs_local)
        self.min_range = float(cfg['min_range'])
        self.max_range = float(cfg['max_range'])
        self.update_every = int(cfg['update_every']) if noisy else 1
        self.delay_steps = int(cfg['delay_steps']) if noisy else 0

        self.geomgroup = np.array([1, 0, 1, 1, 0, 0], dtype=np.uint8)
        self._geomid = np.empty(self.nray, dtype=np.int32)
        self._dist = np.empty(self.nray, dtype=np.float64)
        self._body_of_geom = model.geom_bodyid.copy()
        self._d_tmp = mujoco.MjData(model)

        self.maps = [
            RollingElevationMap(
                res=res, temporal_fusion=temporal_fusion, shadow_min_fill=shadow_min_fill,
                decay=map_decay,
            )
            for _ in range(self.n)
        ]

        # ---- real-hardware-like pose / extrinsic / odometry estimation errors (optional) ----
        if isinstance(pose_error, dict):
            self.perr_name = 'custom'
            self.perr = dict(_ZERO); self.perr.update(pose_error)
        else:
            self.perr_name = pose_error or 'none'
            self.perr = POSE_ERROR_PRESETS[self.perr_name]
        self.pose_error_on = self.perr is not None
        self.mitigation = mitigation or 'none'
        # mitigation tokens: 'zanchor' (stance-foot FK height anchoring), 'decayXX' (map forgetting)
        self.mit_tokens = set(self.mitigation.split('+')) if self.mitigation != 'none' else set()
        for tk in self.mit_tokens:
            if tk.startswith('decay'):
                for mp_ in self.maps:
                    mp_.decay = float(tk[5:]) / 100.0
        self.z_anchor = 'zanchor' in self.mit_tokens
        self.perr_rng = np.random.default_rng(seed + 7919)
        self._pe = [None] * self.n
        self._site_ids = None
        self._touch_adr = None
        if self.z_anchor:
            self._site_ids = {
                s_: [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f'{s_}_{p_}_site') for p_ in ('heel', 'meta', 'toe')]
                for s_ in ('left', 'right')
            }
            self._touch_adr = {
                s_: [model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f'{s_}_{p_}_touch')]
                     for p_ in ('heel', 'meta', 'toe')]
                for s_ in ('left', 'right')
            }
            self._z_corr = np.zeros(self.n)

        self._step_cnt = np.zeros(self.n, dtype=np.int64)
        self._pts_buf = [[] for _ in range(self.n)]
        self.last_obs_frac = np.zeros(self.n, dtype=np.float32)
        self.last_self_occ_frac = np.zeros(self.n, dtype=np.float32)
        self.last_terr_hit_frac = np.zeros(self.n, dtype=np.float32)
        self.last_pts = [None] * self.n

    def _sample_pose_error(self, i, states):
        """Episode-constant errors + zero drift at episode start."""
        pe = self.perr
        g = self.perr_rng
        d2r = np.pi / 180.0
        st = dict(
            imu_bias=g.uniform(-pe['imu_bias_deg'], pe['imu_bias_deg'], 2) * d2r,
            imu_rw=np.zeros(2),
            imu_cur=np.zeros(2),
            ext_R=_rpy_matrix(*(g.uniform(-pe['ext_ang_deg'], pe['ext_ang_deg'], 3) * d2r)),
            ext_dp=g.uniform(-pe['ext_pos_m'], pe['ext_pos_m'], 3),
            odo_xy_scale=g.uniform(-pe['odom_xy_frac'], pe['odom_xy_frac'], 2),
            odo_z_rate=g.uniform(-pe['odom_z_m_per_m'], pe['odom_z_m_per_m']),
            odo_yaw_rate=g.uniform(-pe['odom_yaw_deg_per_m'], pe['odom_yaw_deg_per_m']) * d2r,
            drift=np.zeros(4),   # dx, dy, dz, dyaw (estimated - true)
            prev_xy=np.array([float(states[i, 1]), float(states[i, 2])]),
            dist_acc=0.0,
        )
        st['imu_cur'] = st['imu_bias'].copy()
        self._pe[i] = st
        if self.z_anchor:
            self._z_corr[i] = 0.0

    def _update_pose_error(self, i, states):
        """Advance IMU noise / random walk and distance-dependent odometry drift (once per control step)."""
        st = self._pe[i]
        pe = self.perr
        g = self.perr_rng
        d2r = np.pi / 180.0
        st['imu_rw'] = st['imu_rw'] + g.normal(0.0, pe['imu_rw_deg'] * d2r, 2)
        st['imu_cur'] = st['imu_bias'] + st['imu_rw'] + g.normal(0.0, pe['imu_noise_deg'] * d2r, 2)
        xy = np.array([float(states[i, 1]), float(states[i, 2])])
        dxy = xy - st['prev_xy']
        ds = float(np.linalg.norm(dxy))
        st['prev_xy'] = xy
        st['dist_acc'] += ds
        drift = st['drift']
        drift[0:2] += st['odo_xy_scale'] * dxy
        drift[2] += st['odo_z_rate'] * ds
        drift[3] += st['odo_yaw_rate'] * ds
        # random-walk component: per-step std = (rate / 3) * sqrt(ds)
        sq = np.sqrt(ds)
        drift[0:2] += g.normal(0.0, pe['odom_xy_frac'] / 3.0 * sq, 2)
        drift[2] += g.normal(0.0, pe['odom_z_m_per_m'] / 3.0 * sq)
        drift[3] += g.normal(0.0, pe['odom_yaw_deg_per_m'] * d2r / 3.0 * sq)

    def _estimated_base(self, i, px, py, pz, psi):
        if not self.pose_error_on:
            return px, py, pz, psi
        d = self._pe[i]['drift']
        return px + d[0], py + d[1], pz + d[2], psi + d[3]

    def reset(self, ids, states, z_nom):
        for i in ids:
            px, py, pz = float(states[i, 1]), float(states[i, 2]), float(states[i, 3])
            if self.pose_error_on:
                self._sample_pose_error(i, states)
                px, py, pz, _ = self._estimated_base(i, px, py, pz, 0.0)
            self.maps[i].reset(px, py, pz - z_nom)
            self._step_cnt[i] = 0
            self._pts_buf[i] = []
            self.last_pts[i] = None

    def _cast_rays_one(self, state_i, idx=0):
        d = self._d_tmp
        mujoco.mj_setState(self.m, d, state_i, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        mujoco.mj_kinematics(self.m, d)

        bid = self.mount_body_id
        bpos = d.xpos[bid]
        bmat = d.xmat[bid].reshape(3, 3)

        if self.pose_error_on:
            # PHYSICAL camera: true body pose + TRUE (mis-mounted) extrinsics -> rays are cast from here
            st = self._pe[idx]
            pnt = bpos + bmat @ (self.local_pos + st['ext_dp'])
            dirs_w = (self.ray_dirs_local @ st['ext_R'].T) @ bmat.T
        else:
            pnt = bpos + bmat @ self.local_pos
            dirs_w = self.ray_dirs_local @ bmat.T

        mujoco.mj_multiRay(
            self.m, d, pnt, np.ascontiguousarray(dirs_w.ravel()),
            self.geomgroup, True, bid, self._geomid, self._dist, None,
            self.nray, self.max_range,
        )

        hit = self._geomid >= 0
        g_safe = np.maximum(self._geomid, 0)
        is_robot = hit & (self._body_of_geom[g_safe] != 0)
        is_terr = hit & (self._body_of_geom[g_safe] == 0) & (self._dist >= self.min_range) & (self._dist <= self.max_range)

        self_occ_frac = float(is_robot.mean())
        terr_hit_frac = float(is_terr.mean())

        if not np.any(is_terr):
            return np.zeros((0, 3), dtype=np.float64), self_occ_frac, terr_hit_frac

        dist_v = self._dist[is_terr].copy()
        dirs_v = dirs_w[is_terr]
        terr_idx = np.nonzero(is_terr)[0]

        if self.noisy:
            if self.cfg['dropout'] > 0:
                keep = self.rng.random(len(dist_v)) >= self.cfg['dropout']
                dist_v = dist_v[keep]
                dirs_v = dirs_v[keep]
                terr_idx = terr_idx[keep]
            if len(dist_v) > 0:
                sig = self.cfg['noise_a'] + self.cfg['noise_b'] * (dist_v ** 2)
                dist_v = np.clip(dist_v + self.rng.normal(0.0, sig), self.min_range, self.max_range)

        if not self.pose_error_on:
            pts_w = pnt[None, :] + dist_v[:, None] * dirs_v
            return pts_w, self_occ_frac, terr_hit_frac

        # ---- ONBOARD reconstruction with ESTIMATED attitude / NOMINAL extrinsics / ESTIMATED odometry ----
        st = self._pe[idx]
        # measured range along the true ray, back-projected with the nominal ray direction & nominal mount
        p_body_nom = self.local_pos[None, :] + dist_v[:, None] * self.ray_dirs_local[terr_idx]
        # estimated mount-body orientation = true orientation (x) IMU roll/pitch error (body frame)
        R_imu = _rpy_matrix(st['imu_cur'][0], st['imu_cur'][1], 0.0)
        R_est = bmat @ R_imu
        pts_true_frame = bpos[None, :] + p_body_nom @ R_est.T
        # express relative to the true base, rotate by estimated yaw drift, anchor at estimated base position
        base = np.array([float(state_i[1]), float(state_i[2]), float(state_i[3])])
        rel = pts_true_frame - base[None, :]
        dyaw = st['drift'][3]
        c, s_ = np.cos(dyaw), np.sin(dyaw)
        rel_r = rel.copy()
        rel_r[:, 0] = c * rel[:, 0] - s_ * rel[:, 1]
        rel_r[:, 1] = s_ * rel[:, 0] + c * rel[:, 1]
        pts_w = rel_r + (base + st['drift'][:3])[None, :]
        return pts_w, self_occ_frac, terr_hit_frac

    def _apply_z_anchor(self, i, state_i, px_hat, py_hat, h_now):
        """Stance-foot height anchoring (proprioceptive, no terrain table):
        the stance sole is on the ground, so the elevation map height under the stance foot
        (relative to the estimated base) should equal the FK sole height relative to the estimated base.
        Their difference estimates the vertical inconsistency (Z drift / tilt bias near the feet) and is
        low-pass filtered and subtracted from the relative height map."""
        d = self._d_tmp
        mujoco.mj_setState(self.m, d, state_i, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        mujoco.mj_forward(self.m, d)
        diffs = []
        mp_ = self.maps[i]
        for side in ('left', 'right'):
            contact = sum(float(np.max(d.sensordata[a:a + 1])) for a in self._touch_adr[side]) > 5.0
            if not contact:
                continue
            sole = np.mean([d.site_xpos[sid] for sid in self._site_ids[side]], axis=0)
            # foot position in the estimated frame (same transform as the point cloud)
            if self.pose_error_on:
                st = self._pe[i]
                base = np.array([float(state_i[1]), float(state_i[2]), float(state_i[3])])
                rel = sole - base
                dyaw = st['drift'][3]
                c, s_ = np.cos(dyaw), np.sin(dyaw)
                fx = base[0] + st['drift'][0] + c * rel[0] - s_ * rel[1]
                fy = base[1] + st['drift'][1] + s_ * rel[0] + c * rel[1]
                fz = sole[2] + st['drift'][2]
            else:
                fx, fy, fz = sole
            ix = int(np.clip(np.floor(fx / mp_.res) - mp_.origin_ix, 0, mp_.nx - 1))
            iy = int(np.clip(np.floor(fy / mp_.res) - mp_.origin_iy, 0, mp_.ny - 1))
            z_map = float(mp_._cache_z[ix, iy]) if mp_._cache_z is not None else float(mp_.z[ix, iy])
            diffs.append(z_map - fz)
        if diffs:
            target = float(np.mean(diffs))
            self._z_corr[i] = 0.8 * self._z_corr[i] + 0.2 * target
        return np.clip(h_now - self._z_corr[i], -1.0, 1.0).astype(np.float32)

    def step_and_query(self, states, yaws, z_nom, ids=None):
        if ids is None:
            ids = range(self.n)
        h_out = np.zeros((self.n, N_HS2_PTS), dtype=np.float32)
        e_out = np.zeros((self.n, N_HS2_PTS), dtype=np.float32)

        edge_dz = 0.004
        smooth_e = self.noisy

        for i in ids:
            px, py, pz = float(states[i, 1]), float(states[i, 2]), float(states[i, 3])
            psi = float(yaws[i])
            if self.pose_error_on:
                self._update_pose_error(i, states)
                px, py, pz, psi = self._estimated_base(i, px, py, pz, psi)

            do_scan = (self._step_cnt[i] % self.update_every == 0)
            if do_scan:
                pts_w, occ_f, terr_f = self._cast_rays_one(states[i], i)
                self.last_self_occ_frac[i] = occ_f
                self.last_terr_hit_frac[i] = terr_f
                self.last_pts[i] = pts_w
                self._pts_buf[i].append((self._step_cnt[i] + self.delay_steps, pts_w))

            fused_any = False
            while self._pts_buf[i] and self._pts_buf[i][0][0] <= self._step_cnt[i]:
                _, ready_pts = self._pts_buf[i].pop(0)
                self.maps[i].update(px, py, ready_pts, z_fallback=pz - z_nom)
                fused_any = True
            if not fused_any and not self.maps[i].initialized:
                self.maps[i].reset(px, py, pz - z_nom)

            h_now, e_now, obs_mask = self.maps[i].query_height_and_edge(
                px, py, pz, psi, z_nom, edge_deadzone=edge_dz, smooth_for_edge=smooth_e,
            )
            if self.z_anchor:
                h_now = self._apply_z_anchor(i, states[i], px, py, h_now)
            self.last_obs_frac[i] = float(obs_mask.mean())
            h_out[i] = h_now
            e_out[i] = e_now
            self._step_cnt[i] += 1

        return h_out, e_out
