"""Omniverse (Isaac Lab) style multi-terrain generator & O(1) exact height query for MuJoCo.

Original implementation on top of the Apache-2.0 K1 MuJoCo codebase.
Never modifies any K1 XML on disk; adds terrain geoms/hfields to an MjSpec in memory.

Terrain types (7) x difficulty levels (10, L=0..9):
  0: flat        - flat horizontal ground (z=0)
  1: rough       - smooth band-limited random undulating hfield (+-1.5 cm to +-8.0 cm)
  2: slope_up    - uphill ramp (2 deg to 16 deg)
  3: slope_down  - downhill ramp (-2 deg to -16 deg)
  4: stairs_up   - ascending stairs, 20 steps, 30 cm tread, riser 4.0 cm to 17.5 cm
  5: stairs_down - descending stairs, 20 steps, 30 cm tread, riser 4.0 cm to 17.5 cm
  6: discrete    - random height blocks (0.60 m x 0.867 m), +-2 cm to +-11 cm
"""
import numpy as np
import mujoco

TERRAIN_NAMES = [
    'flat',
    'rough',
    'slope_up',
    'slope_down',
    'stairs_up',
    'stairs_down',
    'discrete',
]
N_TYPES = len(TERRAIN_NAMES)
N_LEVELS = 10

# World layout:
#   type t in [0..6] -> y center = t * LANE_DY
#   level l in [0..9] -> x origin = l * PATCH_DX
LANE_W = 2.6
LANE_DY = 3.4
PATCH_L = 12.0
PATCH_DX = 15.0
START_L = 1.5      # flat spawn platform at x_local in [0, 1.5]
STAIR_N = 20
STAIR_TREAD = 0.30
SLOPE_RUN = 8.0

# Difficulty parameters by level 0..9
ROUGH_AMP = np.linspace(0.015, 0.080, N_LEVELS)       # half-amplitude [m]
SLOPE_DEG = np.linspace(2.0, 16.0, N_LEVELS)          # ramp angle [deg]
STAIR_RISER = np.linspace(0.040, 0.175, N_LEVELS)     # riser height [m] (4.0 cm -> 17.5 cm)
DISCRETE_AMP = np.linspace(0.020, 0.110, N_LEVELS)    # block +-height [m]

# Discrete grid per patch: 15 rows along X (0.60 m each, x in [1.5, 10.5]) x 3 cols along Y
DISC_NX = 15
DISC_NY = 3
DISC_DX = 0.60
DISC_DY = LANE_W / DISC_NY

# Rough hfield resolution per patch (covers x_local in [1.5, 12.0], y_local in [-1.3, 1.3])
HF_X0 = START_L
HF_X1 = PATCH_L
HF_NX = 106   # 0.10 m spacing: 105 cells = 10.5 m
HF_NY = 27    # 0.10 m spacing: 26 cells = 2.6 m


def _make_rough_grid(level, rng):
    """Smooth band-limited random height grid (HF_NY, HF_NX) in meters, tapering to 0 at x_local=HF_X0."""
    amp = float(ROUGH_AMP[level])
    xs = np.linspace(0.0, HF_X1 - HF_X0, HF_NX)
    ys = np.linspace(-LANE_W / 2, LANE_W / 2, HF_NY)
    X, Y = np.meshgrid(xs, ys)  # (HF_NY, HF_NX)
    Z = np.zeros_like(X)
    # Sum of random 2D sinusoids across wavelengths 0.55 m .. 2.2 m (walkable, realistic bumps/hollows)
    n_waves = 18
    for _ in range(n_waves):
        wl = rng.uniform(0.55, 2.2)
        ang = rng.uniform(0, 2 * np.pi)
        ph = rng.uniform(0, 2 * np.pi)
        kx = 2 * np.pi * np.cos(ang) / wl
        ky = 2 * np.pi * np.sin(ang) / wl
        Z += np.sin(kx * X + ky * Y + ph)
    Z = Z / (np.max(np.abs(Z)) + 1e-8) * amp
    # Smoothly taper from 0 over first 0.6 m so transition from flat start platform has no cliff
    taper = np.clip(X / 0.6, 0.0, 1.0)
    taper = taper * taper * (3.0 - 2.0 * taper)
    Z *= taper
    return Z.astype(np.float64)


class TerrainWorld:
    """Holds terrain parameters, builds MuJoCo geoms/hfields into an MjSpec, and answers exact height(x, y)."""

    def __init__(self, seed=42):
        self.seed = seed
        rng = np.random.default_rng(seed)
        # Pre-generate rough hfield grids and discrete block heights
        self.rough_z = np.zeros((N_LEVELS, HF_NY, HF_NX), dtype=np.float64)
        self.rough_zmin = np.zeros(N_LEVELS, dtype=np.float64)
        self.rough_zspan = np.zeros(N_LEVELS, dtype=np.float64)
        for lv in range(N_LEVELS):
            g = _make_rough_grid(lv, rng)
            self.rough_z[lv] = g
            zmin = float(g.min())
            zmax = float(g.max())
            self.rough_zmin[lv] = zmin
            self.rough_zspan[lv] = max(zmax - zmin, 1e-4)

        self.disc_h = np.zeros((N_LEVELS, DISC_NX, DISC_NY), dtype=np.float64)
        for lv in range(N_LEVELS):
            amp = float(DISCRETE_AMP[lv])
            # Quantize to 0.5 cm steps for clean stair-like slabs
            h = rng.uniform(-amp, amp, (DISC_NX, DISC_NY))
            # First row gentler so robot doesn't hit an immediate max cliff
            h[0, :] *= 0.5
            self.disc_h[lv] = np.round(h / 0.005) * 0.005

    def spawn_xy(self, t_type, level):
        """Return (x0, y0, z0) spawn point on the flat start platform of (t_type, level)."""
        x0 = level * PATCH_DX + 0.65
        y0 = t_type * LANE_DY
        z0 = float(self.height(np.array([x0]), np.array([y0]))[0])
        return x0, y0, z0

    def patch_origin(self, t_type, level):
        return level * PATCH_DX, t_type * LANE_DY

    def _add_box(self, wb, name, cx, cy, z_top, sx, sy, thickness, rgba, friction):
        # Box top surface sits at exact z_top; thickness extends downward
        hz = 0.5 * thickness
        g = wb.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[cx, cy, z_top - hz],
            size=[0.5 * sx, 0.5 * sy, hz],
            rgba=rgba,
            friction=[friction, 0.02, 0.001],
        )
        return g

    def add_to_spec(self, spec, friction=1.0):
        """Add all 7x10 terrain patches to an existing K1 MjSpec without modifying any K1 files."""
        # Lower the original flat floor plane to z=-5.0 so downhill/stairs_down never collide with it
        for g in spec.geoms:
            if g.name == 'floor':
                g.pos = [0.0, 0.0, -5.0]
                g.friction = [friction, 0.02, 0.001]

        wb = spec.worldbody

        # Color palettes per terrain type (clean, high-contrast for video)
        col_flat = [0.32, 0.38, 0.44, 1.0]
        col_rough = [0.45, 0.42, 0.34, 1.0]
        col_sup = [0.30, 0.48, 0.36, 1.0]
        col_sdn = [0.28, 0.44, 0.48, 1.0]
        col_st_a = [0.42, 0.45, 0.52, 1.0]
        col_st_b = [0.54, 0.57, 0.64, 1.0]
        col_plat = [0.36, 0.39, 0.44, 1.0]

        # Type 0: flat (one long strip covering all 10 levels)
        flat_len = N_LEVELS * PATCH_DX + 10.0
        self._add_box(wb, 'terr_flat', 0.5 * flat_len - 5.0, 0.0, 0.0,
                      flat_len, LANE_W, 0.4, col_flat, friction)

        for lv in range(N_LEVELS):
            x0 = lv * PATCH_DX

            # Type 1: rough (start platform + MuJoCo hfield)
            yc = 1 * LANE_DY
            self._add_box(wb, f'terr_rough_s_{lv}', x0 + 0.5 * START_L, yc, 0.0,
                          START_L, LANE_W, 0.4, col_plat, friction)
            # Hfield normalized data in [0, 1], stored row-major (nrow=HF_NY along +Y, ncol=HF_NX along +X)
            zgrid = self.rough_z[lv]
            zmin = self.rough_zmin[lv]
            zspan = self.rough_zspan[lv]
            norm_data = ((zgrid - zmin) / zspan).astype(np.float32)
            hf_name = f'hf_rough_{lv}'
            hf = spec.add_hfield(
                name=hf_name,
                nrow=HF_NY,
                ncol=HF_NX,
                size=[0.5 * (HF_X1 - HF_X0), 0.5 * LANE_W, zspan, 0.3],
                userdata=norm_data.ravel().tolist(),
            )
            wb.add_geom(
                name=f'terr_rough_hf_{lv}',
                type=mujoco.mjtGeom.mjGEOM_HFIELD,
                hfieldname=hf_name,
                pos=[x0 + 0.5 * (HF_X0 + HF_X1), yc, zmin],
                rgba=col_rough,
                friction=[friction, 0.02, 0.001],
            )

            # Type 2: slope_up
            yc = 2 * LANE_DY
            th = np.radians(SLOPE_DEG[lv])
            tan_th = np.tan(th)
            h_top = SLOPE_RUN * tan_th
            self._add_box(wb, f'terr_sup_s_{lv}', x0 + 0.5 * START_L, yc, 0.0,
                          START_L, LANE_W, 0.4, col_plat, friction)
            # Ramp box: top face passes through (x0+START_L, 0) and (x0+START_L+SLOPE_RUN, h_top)
            # Rotate about Y by -th so local +X points uphill (+cos(th), 0, +sin(th))
            # and local +Z normal points (-sin(th), 0, +cos(th))
            ramp_len = SLOPE_RUN / np.cos(th)
            thick = 0.30
            hz = 0.5 * thick
            mx = x0 + START_L + 0.5 * SLOPE_RUN
            mz = 0.5 * h_top
            # Box center is offset by -hz along surface normal (-sin(th), 0, cos(th))
            bx = mx + hz * np.sin(th)
            bz = mz - hz * np.cos(th)
            q_ramp = [np.cos(-0.5 * th), 0.0, np.sin(-0.5 * th), 0.0]
            wb.add_geom(
                name=f'terr_sup_r_{lv}',
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[bx, yc, bz],
                quat=q_ramp,
                size=[0.5 * ramp_len, 0.5 * LANE_W, hz],
                rgba=col_sup,
                friction=[friction, 0.02, 0.001],
            )
            end_l = PATCH_L - (START_L + SLOPE_RUN)
            self._add_box(wb, f'terr_sup_e_{lv}', x0 + START_L + SLOPE_RUN + 0.5 * end_l, yc, h_top,
                          end_l, LANE_W, 0.4 + h_top, col_plat, friction)

            # Type 3: slope_down
            yc = 3 * LANE_DY
            self._add_box(wb, f'terr_sdn_s_{lv}', x0 + 0.5 * START_L, yc, h_top,
                          START_L, LANE_W, 0.4 + h_top, col_plat, friction)
            # Rotate about Y by +th so local +X points downhill (+cos(th), 0, -sin(th))
            # local +Z normal is (+sin(th), 0, +cos(th))
            bx_d = mx - hz * np.sin(th)
            bz_d = mz - hz * np.cos(th)
            q_down = [np.cos(0.5 * th), 0.0, np.sin(0.5 * th), 0.0]
            wb.add_geom(
                name=f'terr_sdn_r_{lv}',
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[bx_d, yc, bz_d],
                quat=q_down,
                size=[0.5 * ramp_len, 0.5 * LANE_W, hz],
                rgba=col_sdn,
                friction=[friction, 0.02, 0.001],
            )
            self._add_box(wb, f'terr_sdn_e_{lv}', x0 + START_L + SLOPE_RUN + 0.5 * end_l, yc, 0.0,
                          end_l, LANE_W, 0.4, col_plat, friction)

            # Type 4: stairs_up
            yc = 4 * LANE_DY
            hr = float(STAIR_RISER[lv])
            self._add_box(wb, f'terr_stu_s_{lv}', x0 + 0.5 * START_L, yc, 0.0,
                          START_L, LANE_W, 0.4, col_plat, friction)
            for k in range(STAIR_N):
                zt = (k + 1) * hr
                cx = x0 + START_L + (k + 0.5) * STAIR_TREAD
                col = col_st_a if (k % 2 == 0) else col_st_b
                self._add_box(wb, f'terr_stu_{lv}_{k}', cx, yc, zt,
                              STAIR_TREAD, LANE_W, zt + 0.4, col, friction)
            st_end = START_L + STAIR_N * STAIR_TREAD
            rem = PATCH_L - st_end
            z_top_st = STAIR_N * hr
            self._add_box(wb, f'terr_stu_e_{lv}', x0 + st_end + 0.5 * rem, yc, z_top_st,
                          rem, LANE_W, z_top_st + 0.4, col_plat, friction)

            # Type 5: stairs_down
            yc = 5 * LANE_DY
            self._add_box(wb, f'terr_std_s_{lv}', x0 + 0.5 * START_L, yc, z_top_st,
                          START_L, LANE_W, z_top_st + 0.4, col_plat, friction)
            for k in range(STAIR_N):
                zt = (STAIR_N - 1 - k) * hr
                cx = x0 + START_L + (k + 0.5) * STAIR_TREAD
                col = col_st_a if (k % 2 == 0) else col_st_b
                self._add_box(wb, f'terr_std_{lv}_{k}', cx, yc, zt,
                              STAIR_TREAD, LANE_W, zt + 0.4, col, friction)
            self._add_box(wb, f'terr_std_e_{lv}', x0 + st_end + 0.5 * rem, yc, 0.0,
                          rem, LANE_W, 0.4, col_plat, friction)

            # Type 6: discrete blocks
            yc = 6 * LANE_DY
            self._add_box(wb, f'terr_disc_s_{lv}', x0 + 0.5 * START_L, yc, 0.0,
                          START_L, LANE_W, 0.4, col_plat, friction)
            for ix in range(DISC_NX):
                for iy in range(DISC_NY):
                    zh = float(self.disc_h[lv, ix, iy])
                    cx = x0 + START_L + (ix + 0.5) * DISC_DX
                    cy = yc - 0.5 * LANE_W + (iy + 0.5) * DISC_DY
                    shade = 0.42 + 0.14 * np.clip(zh / (DISCRETE_AMP[lv] + 1e-6), -1, 1)
                    col = [shade, shade * 0.92, shade * 0.78, 1.0]
                    self._add_box(wb, f'terr_disc_{lv}_{ix}_{iy}', cx, cy, zh,
                                  DISC_DX, DISC_DY, 0.4 + max(zh, 0.0) + 0.2, col, friction)
            d_end = START_L + DISC_NX * DISC_DX
            d_rem = PATCH_L - d_end
            self._add_box(wb, f'terr_disc_e_{lv}', x0 + d_end + 0.5 * d_rem, yc, 0.0,
                          d_rem, LANE_W, 0.4, col_plat, friction)

        return spec

    def height(self, x, y):
        """Vectorized O(1) exact terrain height z(x, y) matching MuJoCo geoms/hfields to < 0.1 mm.
        Accepts numpy arrays x, y of arbitrary identical shape; returns float64 array of same shape."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        shp = x.shape
        xf = x.ravel()
        yf = y.ravel()
        z = np.zeros_like(xf)

        # Determine lane (terrain type) and level
        t_idx = np.clip(np.rint(yf / LANE_DY).astype(np.int64), 0, N_TYPES - 1)
        lv = np.clip(np.floor(xf / PATCH_DX).astype(np.int64), 0, N_LEVELS - 1)
        xl = xf - lv * PATCH_DX
        yl = yf - t_idx * LANE_DY

        # Type 0: flat -> z = 0 (already 0)

        # Type 1: rough (MuJoCo hfield exact triangle interpolation)
        m1 = (t_idx == 1) & (xl >= HF_X0) & (xl <= HF_X1)
        if np.any(m1):
            lv1 = lv[m1]
            # Map (xl, yl) to continuous grid coordinates u in [0, HF_NX-1], v in [0, HF_NY-1]
            u = np.clip((xl[m1] - HF_X0) / (HF_X1 - HF_X0) * (HF_NX - 1), 0.0, HF_NX - 1 - 1e-9)
            v = np.clip((yl[m1] + 0.5 * LANE_W) / LANE_W * (HF_NY - 1), 0.0, HF_NY - 1 - 1e-9)
            iu = np.floor(u).astype(np.int64)
            iv = np.floor(v).astype(np.int64)
            fu = u - iu
            fv = v - iv
            # MuJoCo splits each cell along diagonal (iu, iv) -> (iu+1, iv+1):
            # if fu >= fv: triangle (0,0)-(1,0)-(1,1) -> z = z00 + fu*(z10-z00) + fv*(z11-z10)
            # else:        triangle (0,0)-(0,1)-(1,1) -> z = z00 + fv*(z01-z00) + fu*(z11-z01)
            z00 = self.rough_z[lv1, iv, iu]
            z10 = self.rough_z[lv1, iv, iu + 1]
            z01 = self.rough_z[lv1, iv + 1, iu]
            z11 = self.rough_z[lv1, iv + 1, iu + 1]
            z[m1] = np.where(fu >= fv,
                             z00 + fu * (z10 - z00) + fv * (z11 - z10),
                             z00 + fv * (z01 - z00) + fu * (z11 - z01))

        # Type 2: slope_up
        m2 = (t_idx == 2)
        if np.any(m2):
            tan_th = np.tan(np.radians(SLOPE_DEG[lv[m2]]))
            xr = np.clip(xl[m2] - START_L, 0.0, SLOPE_RUN)
            z[m2] = xr * tan_th

        # Type 3: slope_down
        m3 = (t_idx == 3)
        if np.any(m3):
            tan_th = np.tan(np.radians(SLOPE_DEG[lv[m3]]))
            xr = np.clip(xl[m3] - START_L, 0.0, SLOPE_RUN)
            z[m3] = (SLOPE_RUN - xr) * tan_th

        # Type 4: stairs_up
        m4 = (t_idx == 4)
        if np.any(m4):
            hr = STAIR_RISER[lv[m4]]
            xl4 = xl[m4]
            k = np.floor((xl4 - START_L) / STAIR_TREAD).astype(np.int64)
            z4 = np.where(xl4 < START_L, 0.0,
                          np.where(k >= STAIR_N, STAIR_N * hr, (k + 1) * hr))
            z[m4] = z4

        # Type 5: stairs_down
        m5 = (t_idx == 5)
        if np.any(m5):
            hr = STAIR_RISER[lv[m5]]
            xl5 = xl[m5]
            k = np.floor((xl5 - START_L) / STAIR_TREAD).astype(np.int64)
            z5 = np.where(xl5 < START_L, STAIR_N * hr,
                          np.where(k >= STAIR_N, 0.0, (STAIR_N - 1 - k) * hr))
            z[m5] = z5

        # Type 6: discrete
        m6 = (t_idx == 6) & (xl >= START_L) & (xl < START_L + DISC_NX * DISC_DX)
        if np.any(m6):
            lv6 = lv[m6]
            ix = np.clip(np.floor((xl[m6] - START_L) / DISC_DX).astype(np.int64), 0, DISC_NX - 1)
            iy = np.clip(np.floor((yl[m6] + 0.5 * LANE_W) / DISC_DY).astype(np.int64), 0, DISC_NY - 1)
            z[m6] = self.disc_h[lv6, ix, iy]

        return z.reshape(shp)
