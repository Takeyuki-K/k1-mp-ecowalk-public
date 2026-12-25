"""Stage 2 Terrain World with precomputed O(1) Safe-Landing-Area (Footprint) Map.

Wraps Stage 1 TerrainWorld (identical physical geometry: 7 types x 10 levels) and adds a
precomputed 2D planar-residual / edge-overhang map for K1's exact foot sole footprint:
  sole x_local in [-0.062, +0.126] m (18.8 cm length), y_local in [-0.046, +0.046] m (9.2 cm width)
  (+ safety margin -> [-0.065, +0.125] x [-0.045, +0.045]).

Value semantics:
  unsafe_edge(x, y) in [0.0, 1.0]:
    0.0 = entire K1 sole fits cleanly on a single planar surface (flat, smooth slope <= 20 deg,
          or interior of a stair tread / discrete block).
    1.0 = foot placed here would overhang a stair edge, straddle a discrete block seam, or hit a steep bump.
Because flat ground has unsafe_edge == 0.0 everywhere, zero-weight transfer from F1 is exact at iter 0.
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from terrain_gen import (
    TerrainWorld, TERRAIN_NAMES, N_TYPES, N_LEVELS,
    LANE_W, LANE_DY, PATCH_L, PATCH_DX, START_L,
    STAIR_N, STAIR_TREAD, SLOPE_RUN,
    ROUGH_AMP, SLOPE_DEG, STAIR_RISER, DISCRETE_AMP,
)

# Exact K1 sole footprint sample points in ankle_roll_link frame (x, y) [m]
# Left-right symmetric in Y so mirror symmetry holds identically.
FOOT_PTS_XY = np.array([
    [-0.062,  0.000],  # heel back edge
    [-0.047, -0.040],  # heel right
    [-0.047,  0.040],  # heel left
    [ 0.015, -0.045],  # midfoot right
    [ 0.015,  0.045],  # midfoot left
    [ 0.066, -0.045],  # metatarsal right
    [ 0.066,  0.045],  # metatarsal left
    [ 0.124, -0.034],  # toe right
    [ 0.124,  0.034],  # toe left
    [ 0.126,  0.000],  # toe front edge
], dtype=np.float64)

# Precompute Moore-Penrose pseudoinverse for closed-form 3D plane fit z ~ a + b*x + c*y
_A_PLANE = np.column_stack([np.ones(len(FOOT_PTS_XY)), FOOT_PTS_XY[:, 0], FOOT_PTS_XY[:, 1]])
_PINV_PLANE = np.linalg.pinv(_A_PLANE)  # (3, 10)

# Precomputed 2D lookup grid resolution per patch (covers x_local in [-0.3, 12.3], y_local in [-1.5, 1.5])
EDGE_X0 = -0.30
EDGE_X1 = PATCH_L + 0.30
EDGE_Y0 = -1.50
EDGE_Y1 = 1.50
EDGE_DX = 0.02   # 2 cm resolution (15 cells per 30 cm stair tread!)
EDGE_DY = 0.025  # 2.5 cm lateral resolution
EDGE_NX = int(round((EDGE_X1 - EDGE_X0) / EDGE_DX)) + 1
EDGE_NY = int(round((EDGE_Y1 - EDGE_Y0) / EDGE_DY)) + 1


def footprint_overhang_metric(zh):
    """Given heights zh of shape (..., 10) at FOOT_PTS_XY, return:
      - res_max: max absolute deviation from best-fit plane [m] (0 on flat & smooth ramps)
      - slope_mag: fitted plane slope sqrt(b^2 + c^2)
      - err: combined overhang error [m] (0 on flat & smooth ramps <= 19 deg; >0 on step edges/seams)
    """
    # coef shape (..., 3): [a, b, c]
    coef = np.einsum('ij,...j->...i', _PINV_PLANE, zh)
    z_fit = (coef[..., 0:1]
             + coef[..., 1:2] * FOOT_PTS_XY[:, 0]
             + coef[..., 2:3] * FOOT_PTS_XY[:, 1])
    res_max = np.max(np.abs(zh - z_fit), axis=-1)
    slope_mag = np.hypot(coef[..., 1], coef[..., 2])
    # Smooth slopes up to 16 deg have tan(16 deg) = 0.287; allow up to 0.35 (~19.3 deg) with 0 penalty
    slope_excess = np.clip(slope_mag - 0.35, 0.0, None) * 0.15
    err = np.maximum(res_max, slope_excess)
    return res_max, slope_mag, err


class TerrainWorldS2(TerrainWorld):
    """TerrainWorld with precomputed O(1) unsafe_edge(wx, wy) map for K1's foot footprint."""

    def __init__(self, seed=42):
        super().__init__(seed=seed)
        self._build_edge_maps()

    def _build_edge_maps(self):
        # Shape: (N_TYPES, N_LEVELS, EDGE_NX, EDGE_NY) float32 in [0, 1]
        self.edge_map = np.zeros((N_TYPES, N_LEVELS, EDGE_NX, EDGE_NY), dtype=np.float32)
        xs_loc = np.linspace(EDGE_X0, EDGE_X1, EDGE_NX)
        ys_loc = np.linspace(EDGE_Y0, EDGE_Y1, EDGE_NY)
        gx, gy = np.meshgrid(xs_loc, ys_loc, indexing='ij')  # (NX, NY)

        # Type 0 (flat) is 0.0 everywhere. Precompute for types 1..6.
        for t in range(1, N_TYPES):
            yc = t * LANE_DY
            for lv in range(N_LEVELS):
                x0 = lv * PATCH_DX
                wx = x0 + gx[..., None] + FOOT_PTS_XY[None, None, :, 0]
                wy = yc + gy[..., None] + FOOT_PTS_XY[None, None, :, 1]
                zh = self.height(wx, wy)
                _, _, err = footprint_overhang_metric(zh)
                # Map error [0.005 m .. 0.035 m] -> [0.0 .. 1.0]
                # Even a 4 cm L0 stair overhang gives res_max ~ 0.014..0.030 m -> bright unsafe signal!
                u = np.clip((err - 0.004) / 0.026, 0.0, 1.0)
                self.edge_map[t, lv] = u.astype(np.float32)

    def unsafe_edge(self, wx, wy):
        """O(1) vectorized lookup of unsafe_edge in [0, 1] for arbitrary world (wx, wy) arrays."""
        wx = np.asarray(wx, dtype=np.float64)
        wy = np.asarray(wy, dtype=np.float64)
        t = np.rint(wy / LANE_DY).astype(np.int64)
        lv = np.floor((wx + 1.5) / PATCH_DX).astype(np.int64)
        valid = (t >= 1) & (t < N_TYPES) & (lv >= 0) & (lv < N_LEVELS)

        out = np.zeros(wx.shape, dtype=np.float32)
        if not np.any(valid):
            return out

        tv = t[valid]
        lvv = lv[valid]
        xl = wx[valid] - lvv * PATCH_DX
        yl = wy[valid] - tv * LANE_DY

        ix = np.rint((xl - EDGE_X0) / EDGE_DX).astype(np.int64)
        iy = np.rint((yl - EDGE_Y0) / EDGE_DY).astype(np.int64)
        in_b = (ix >= 0) & (ix < EDGE_NX) & (iy >= 0) & (iy < EDGE_NY)

        vals = np.zeros(tv.shape, dtype=np.float32)
        if np.any(in_b):
            vals[in_b] = self.edge_map[tv[in_b], lvv[in_b], ix[in_b], iy[in_b]]
        out[valid] = vals
        return out


if __name__ == '__main__':
    import time
    t0 = time.time()
    tw = TerrainWorldS2(seed=42)
    print(f"Built TerrainWorldS2 edge maps in {time.time()-t0:.2f} s, shape={tw.edge_map.shape}")
    # Verify flat = 0, slope interior = 0, stairs tread interior = 0 vs edge > 0.5
    for t, name in enumerate(TERRAIN_NAMES):
        yc = t * LANE_DY
        x0 = 4 * PATCH_DX  # L4
        xs = np.linspace(x0 + 1.8, x0 + 7.2, 271)
        ys = np.full_like(xs, yc)
        u = tw.unsafe_edge(xs, ys)
        safe_frac = float((u < 0.05).mean())
        unsafe_frac = float((u > 0.5).mean())
        print(f"  {name:12s} L4: min={u.min():.3f} max={u.max():.3f} safe(<0.05)={safe_frac*100:5.1f}% unsafe(>0.5)={unsafe_frac*100:5.1f}%")
    # Verify exact stair tread profile on L4 (step 5: x_local in [2.70, 3.00])
    x0 = 4 * PATCH_DX
    yc = 4 * LANE_DY
    xl = np.linspace(2.70, 3.00, 16)
    u = tw.unsafe_edge(x0 + xl, np.full_like(xl, yc))
    print("Stairs Up L4 single tread x_local [2.70..3.00]:")
    for xv, uv in zip(xl, u):
        print(f"  x={xv:.2f} m (offset +{xv-2.70:.2f} m): unsafe={uv:.3f} {'SAFE' if uv<0.05 else 'EDGE'}")

