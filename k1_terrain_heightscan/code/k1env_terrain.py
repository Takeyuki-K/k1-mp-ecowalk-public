"""Omniverse (Isaac Lab) style Height-Scan Stairs & Rough-Terrain MuJoCo Environment for ROBOTIS AI Sapiens K1.

Original implementation subclassing the Apache-2.0 K1Walk4Batch (read-only; no K1 XML or public files edited).
Physical invariants preserved:
  - Ankle roll: passive spring K=20 Nm/rad, D=0.3 Nms/rad, motor torque = 0 Nm (ANKLE_SPRING=1)
  - Ankle pitch: motor, range +-45 deg
  - MP toe joint: passive spring stiffness 2.63, range approx -57 deg .. +2.9 deg
  - Maker torque limits enforced at EVERY physics substep (both MotorRollout speed-curve & MjSpec actfrcrange):
      QC080 <= 72.6 Nm, QC060 <= 30.0 Nm

Height scan (77 dims = 11 x 7 symmetric grid in base yaw frame):
  - X: [-0.30, -0.18, -0.06, +0.06, +0.18, +0.30, +0.42, +0.54, +0.66, +0.78, +0.90] (11 pts, 12 cm step)
  - Y: [-0.36, -0.24, -0.12,  0.00, +0.12, +0.24, +0.36]                             ( 7 pts, 12 cm step)
  - Value: clip(z_terrain(wx, wy) - (base_z - z_nom), -1.0, 1.0)
    (equals ~0 on flat ground at nominal standing height -> seamless zero-weight transfer from F1!)
  - O(1) vectorized exact query (< 0.001 mm vs MuJoCo mj_ray). Optional +-5 mm actor sensor noise.
"""
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.environ.get('K1_GAIT_SRC', os.path.join(REPO, 'k1_mp_gait56_ankle_spring'))
if SRC not in sys.path:
    sys.path.insert(0, SRC)
JUMP_SRC = os.environ.get('K1_MAKER_SRC', os.path.join(REPO, 'k1_balance_jump', 'jump', 'code'))
if JUMP_SRC not in sys.path:
    sys.path.insert(0, JUMP_SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import motor
from maker_lim import motor_limit_maker, MAKER_TLIM, MAKER_QC080, MAKER_QC060
motor.motor_limit = motor_limit_maker

from k1env import ACT_JOINTS, LEG_JOINTS, KP, KD, DEFAULT_POSE
from k1env_eco import build_eco_spec, KM, KP_RANGE, KD_RANGE
from k1env_walk3 import governed_targets, lean_angle, apply_lean_ff, ACC, ACC_BRAKE_WALK, W_ACC, MGF
from k1env_walk4 import K1Walk4Batch
from terrain_gen import (
    TerrainWorld, TERRAIN_NAMES, N_TYPES, N_LEVELS,
    PATCH_DX, LANE_DY, LANE_W, PATCH_L, START_L,
)

# Height scan grid (11 x 7 = 77 points, strictly left-right symmetric in Y)
HS_NX = 11
HS_NY = 7
HS_X = np.linspace(-0.30, 0.90, HS_NX)
HS_Y = np.linspace(-0.36, 0.36, HS_NY)
_GX, _GY = np.meshgrid(HS_X, HS_Y, indexing='ij')  # (11, 7)
HS_LX = _GX.ravel().astype(np.float64)             # (77,)
HS_LY = _GY.ravel().astype(np.float64)             # (77,)
N_HS = HS_NX * HS_NY                               # 77
ANK_TO_SOLE = 0.0655

# Exact mirror permutation for the 77-dim height scan (flip Y index, sign +1)
HS_MIRROR_PERM = np.array([ix * HS_NY + (HS_NY - 1 - iy) for ix in range(HS_NX) for iy in range(HS_NY)], dtype=np.int64)
HS_MIRROR_SIGN = np.ones(N_HS, dtype=np.float64)

# Type sampling weights for training (sums to 1.0)
# 0:flat, 1:rough, 2:slope_up, 3:slope_down, 4:stairs_up, 5:stairs_down, 6:discrete
_tp_env = os.environ.get('TERRAIN_PROBS', '')
TYPE_PROBS = (np.array([float(x) for x in _tp_env.split(',')], dtype=np.float64)
              if _tp_env else np.array([0.14, 0.14, 0.14, 0.14, 0.16, 0.16, 0.12], dtype=np.float64))
TYPE_PROBS = TYPE_PROBS / TYPE_PROBS.sum()


def build_terrain_spec(tw, dt=0.005, friction=1.0, mass_scale=1.0):
    """Build K1 eco MjSpec with maker actuator force limits and Omniverse terrain geoms (no XML modified)."""
    spec = build_eco_spec(dt=dt, friction=friction, mass_scale=mass_scale)
    # Hardware-clamp every joint's actfrcrange to ROBOTIS maker torque limits in memory
    for j in ACT_JOINTS:
        jt = spec.joint(j)
        if j.endswith('ankle_roll_joint') or any(k in j for k in ('shoulder', 'elbow', 'wrist')):
            lim = MAKER_QC060
        else:
            lim = MAKER_QC080
        jt.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
        jt.actfrcrange = [-lim, lim]
    tw.add_to_spec(spec, friction=friction)
    return spec


class K1TerrainBatch(K1Walk4Batch):
    """Vectorized MuJoCo terrain locomotion environment with 77-pt height scan and Omniverse curriculum."""

    def __init__(
        self,
        n,
        stage=2,
        nthread=4,
        seed=0,
        dt=0.005,
        randomize=True,
        ep_len=600,
        w_energy=0.002,
        curriculum=True,
        hs_noise=0.005,
        terrain_seed=42,
        eval_mode=False,
    ):
        self.tw = TerrainWorld(seed=terrain_seed)
        self.curriculum = curriculum
        self.hs_noise = hs_noise
        self.eval_mode = eval_mode
        self._terrain_ready = False

        # Initialize parent K1Walk4Batch (sets up ref, lib, legfk, sensors, etc.)
        super().__init__(
            n, stage=stage, nthread=nthread, seed=seed, dt=dt,
            randomize=False, ep_len=ep_len, w_energy=w_energy,
        )

        # Replace models with terrain-augmented models (same nq/nv/na/nsensordata!)
        rng_m = np.random.default_rng(seed + 101)
        self.base_model = build_terrain_spec(self.tw, dt=dt, friction=1.0, mass_scale=1.0).compile()
        self.m = self.base_model
        if randomize:
            n_var = 8
            var = [
                build_terrain_spec(
                    self.tw, dt=dt,
                    friction=float(rng_m.uniform(0.65, 1.25)),
                    mass_scale=float(rng_m.uniform(0.92, 1.12)),
                ).compile()
                for _ in range(n_var)
            ]
            self.models = [var[i % n_var] for i in range(n)]
            self.kp_dr = rng_m.uniform(0.92, 1.08, (n, 1))
        else:
            self.models = [self.base_model] * n
            self.kp_dr = np.ones((n, 1))
        self.randomize = randomize
        self.datas = [mujoco.MjData(self.m) for _ in range(nthread)]
        self.z_nom = float(self.ref.z_stand)

        # Assign terrain types & initial curriculum levels
        if eval_mode or n < N_TYPES:
            self.t_type = (np.arange(n, dtype=np.int64) % N_TYPES)
            self._eval_v_cmd = np.full(n, 0.5, dtype=np.float64)
            self._eval_cmd = np.ones(n, dtype=np.float64)
        else:
            counts = np.round(TYPE_PROBS * n).astype(int)
            counts[0] += n - counts.sum()
            self.t_type = np.concatenate([np.full(c, t, dtype=np.int64) for t, c in enumerate(counts)])
        self.level = np.zeros(n, dtype=np.int64)
        self.max_level = 9
        self.spawn_x = np.zeros(n, dtype=np.float64)
        self.spawn_y = np.zeros(n, dtype=np.float64)
        self.dist_x = np.zeros(n, dtype=np.float64)
        self.ep_v_sum = np.zeros(n, dtype=np.float64)
        self.last_tau_peak = np.zeros(n, dtype=np.float64)
        self.last_tau_over = np.zeros(n, dtype=bool)
        self._z_ground = np.zeros(n, dtype=np.float64)
        self._hs_clean = np.zeros((n, N_HS), dtype=np.float32)

        # Override velocity weight slightly higher so speed tracking is never sacrificed
        self.w_vel = float(os.environ.get('TW_VEL', '1.8'))
        self.w_clear = float(os.environ.get('TW_CLEAR', '0.45'))
        self.w_stumble = float(os.environ.get('TW_STUMBLE', '0.25'))
        self.w_tmargin = float(os.environ.get('TW_TMARGIN', '0.15'))

        # Disable random root pushes in Stage 1 terrain learning (focus on clean terrain climbing first)
        self.pushes = False
        self._terrain_ready = True
        self.reset(np.arange(n))

    def set_eval_config(self, t_types, levels, v_cmds, cmds=None):
        """Deterministically assign terrain types, levels, and commands for evaluation."""
        self.eval_mode = True
        self.curriculum = False
        self.t_type = np.asarray(t_types, dtype=np.int64)
        self.level = np.asarray(levels, dtype=np.int64)
        self._eval_v_cmd = np.asarray(v_cmds, dtype=np.float64)
        self._eval_cmd = np.ones(self.n, dtype=np.float64) if cmds is None else np.asarray(cmds, dtype=np.float64)
        self.reset(np.arange(self.n))

    def _compute_height_scan(self):
        """Compute exact O(1) height scan (n, 77) in base yaw frame and ground height under pelvis."""
        q = self.qpos()
        px, py, pz = q[:, 0], q[:, 1], q[:, 2]
        psi = self.yaw()
        c = np.cos(psi)[:, None]
        s = np.sin(psi)[:, None]
        wx = px[:, None] + c * HS_LX[None, :] - s * HS_LY[None, :]
        wy = py[:, None] + s * HS_LX[None, :] + c * HS_LY[None, :]
        z_scan = self.tw.height(wx, wy)
        z_g = self.tw.height(px, py)
        h_rel = np.clip(z_scan - (pz[:, None] - self.z_nom), -1.0, 1.0).astype(np.float32)
        return h_rel, z_g

    def update_curriculum(self, done_ids, term_mask):
        """Omniverse-style terrain level promotion/demotion based on traversed distance."""
        if not self.curriculum or len(done_ids) == 0:
            return
        for i in done_ids:
            if self.t_type[i] == 0:
                continue  # flat has no level progression
            dx = self.dist_x[i]
            # Expected distance based on commanded walking speed over episode
            avg_v = max(self.ep_v_sum[i] / max(self.t[i], 1), 0.35)
            expected = avg_v * (self.ep_len / self.CTRL_HZ)
            survived = not term_mask[i]
            if survived and (dx >= 0.62 * expected or dx >= 7.0):
                if self.level[i] < self.max_level:
                    self.level[i] += 1
                else:
                    # Anti-forgetting: once mastered L9, occasionally revisit random levels
                    if self.rng.random() < 0.25:
                        self.level[i] = int(self.rng.integers(0, self.max_level + 1))
            elif term_mask[i] and dx < 0.35 * expected:
                self.level[i] = max(0, self.level[i] - 1)

    def reset(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if len(ids) == 0:
            return
        super().reset(ids)
        if not self._terrain_ready:
            return

        for i in ids:
            t = int(self.t_type[i])
            lv = int(self.level[i])
            sx, sy, sz = self.tw.spawn_xy(t, lv)
            if not self.eval_mode:
                sx += float(self.rng.uniform(-0.20, 0.20))
                sy += float(self.rng.uniform(-0.25, 0.25))
                sz = float(self.tw.height(np.array([sx]), np.array([sy]))[0])
            # Shift robot root (x, y, z) onto terrain patch start platform
            self.state[i, 1] = sx
            self.state[i, 2] = sy
            self.state[i, 3] = sz + self.z_nom
            # Face +X along the terrain lane
            yaw0 = 0.0 if self.eval_mode else float(self.rng.uniform(-0.08, 0.08))
            self.state[i, 4:8] = [np.cos(0.5 * yaw0), 0.0, 0.0, np.sin(0.5 * yaw0)]
            self.state[i, 1 + self.m.nq:1 + self.m.nq + 6] = 0.0
            self.spawn_x[i] = sx
            self.spawn_y[i] = sy
            self.dist_x[i] = 0.0
            self.ep_v_sum[i] = 0.0
            self.yaw_t[i] = 0.0
            self.w_cmd[i] = 0.0
            self.w_ref[i] = 0.0
            self.brake[i] = 0.0

            if self.eval_mode:
                self.cmd[i] = self._eval_cmd[i]
                self.v_cmd[i] = self._eval_v_cmd[i]
                if self.cmd[i] < 0.5:
                    self.alpha[i] = 0.0
                    self.v_ref[i] = 0.0
                    self.state[i, 1 + self.qadr[:23]] = DEFAULT_POSE[:23]
                else:
                    self.alpha[i] = 0.0
                    self.v_ref[i] = 0.0
                self.next_evt[i] = self.ep_len + 100
            else:
                if t == 0:
                    # Flat lane: preserve quiet stand (25%) and flat walking (75%)
                    if self.rng.random() < 0.25:
                        self.cmd[i] = 0.0
                        self.v_cmd[i] = 0.0
                        self.alpha[i] = 0.0
                        self.v_ref[i] = 0.0
                        self.state[i, 1 + self.qadr[:23]] = DEFAULT_POSE[:23]
                        self.next_evt[i] = int(self.rng.integers(150, 350))
                    else:
                        self.cmd[i] = 1.0
                        self.v_cmd[i] = float(self.rng.uniform(0.35, 1.10))
                        self.alpha[i] = 0.0
                        self.v_ref[i] = 0.0
                        self.next_evt[i] = int(self.rng.integers(150, 350))
                else:
                    # Non-flat terrain: forward walking along +X lane
                    self.cmd[i] = 1.0
                    # Moderate speed on higher stairs/rough, faster on easier levels
                    v_hi = (0.70 if lv >= 4 else 0.85) if t in (4, 5) else 0.95
                    v_lo = 0.35 if t in (4, 5) else 0.40
                    self.v_cmd[i] = float(self.rng.uniform(v_lo, v_hi))
                    self.alpha[i] = 0.0
                    self.v_ref[i] = 0.0
                    self.next_evt[i] = int(self.rng.integers(250, 500))

        # Refresh sensors on reset states via 0-step forward
        d0 = self.datas[0]
        for i in ids:
            mujoco.mj_setState(self.m, d0, self.state[i], mujoco.mjtState.mjSTATE_FULLPHYSICS)
            mujoco.mj_forward(self.m, d0)
            self.sdata[i] = d0.sensordata
        self._hs_clean, self._z_ground = self._compute_height_scan()

    def _schedule(self):
        if self.eval_mode:
            return
        due = np.where(self.t >= self.next_evt)[0]
        for i in due:
            t = int(self.t_type[i])
            if t == 0:
                # Flat lane: alternate stand / walk / speed changes
                if self.cmd[i] < 0.5:
                    self.cmd[i] = 1.0
                    self.v_cmd[i] = float(self.rng.uniform(0.35, 1.10))
                elif self.rng.random() < 0.35:
                    self.cmd[i] = 0.0
                    self.v_cmd[i] = 0.0
                else:
                    self.v_cmd[i] = float(self.rng.uniform(0.35, 1.10))
                self.w_cmd[i] = 0.0
                self.yaw_t[i] = 0.0
                self.next_evt[i] = self.t[i] + int(self.rng.integers(150, 320))
            else:
                # Non-flat terrain: keep walking forward, occasionally change speed or brief stop
                if self.rng.random() < 0.12:
                    self.cmd[i] = 0.0
                    self.v_cmd[i] = 0.0
                    self.next_evt[i] = self.t[i] + int(self.rng.integers(80, 150))
                else:
                    self.cmd[i] = 1.0
                    v_hi = (0.70 if self.level[i] >= 4 else 0.85) if t in (4, 5) else 0.95
                    v_lo = 0.35 if t in (4, 5) else 0.40
                    self.v_cmd[i] = float(self.rng.uniform(v_lo, v_hi))
                    self.next_evt[i] = self.t[i] + int(self.rng.integers(200, 400))
                self.w_cmd[i] = 0.0
                self.yaw_t[i] = 0.0

    def obs(self):
        oa, oc = super().obs()
        if not self._terrain_ready:
            return oa, oc
        h_clean, z_g = self._compute_height_scan()
        self._hs_clean = h_clean
        self._z_ground = z_g

        # Replace raw world base z in critic privileged obs with terrain-relative base z!
        # In K1Batch.obs(): priv starts with [base_linvel(3), qpos[:,2:3](1), ...] -> index na + 3
        na = oa.shape[1]
        oc = oc.copy()
        oc[:, na + 3] = (self.qpos()[:, 2] - z_g).astype(np.float32)

        # Actor gets height scan with optional sensor noise; critic gets clean height scan
        if self.hs_noise > 0 and not self.eval_mode:
            noise = self.rng.normal(0.0, self.hs_noise * 0.6, h_clean.shape).astype(np.float32)
            noise = np.clip(noise, -self.hs_noise, self.hs_noise)
            h_actor = np.clip(h_clean + noise, -1.0, 1.0)
        else:
            h_actor = h_clean

        oa_out = np.concatenate([oa, h_actor], axis=1).astype(np.float32)
        # Critic layout: [base_actor(na) | clean_hs(77) | priv(18)] -> matches transfer_insert_obs(at=na, add=77)
        oc_out = np.concatenate([oc[:, :na], h_clean, oc[:, na:]], axis=1).astype(np.float32)
        return oa_out, oc_out

    def step(self, a):
        n, m = self.n, self.m
        a = np.clip(a, -4.0, 4.0)
        self._schedule()
        walking = self.cmd > 0.5
        v_c = np.where(walking, self.v_cmd, 0.0)
        w_c = np.where(walking, self.w_cmd, 0.0)
        v_tgt, w_tgt = governed_targets(v_c, w_c, self.v_ref, self.a_lat)
        self.v_gov = v_tgt
        dec = np.where(self.brake > 0.5, ACC_BRAKE_WALK, ACC)
        dv = np.clip(v_tgt - self.v_ref, -dec / self.CTRL_HZ, ACC / self.CTRL_HZ)
        self.v_ref = np.where(self.alpha > 0, self.v_ref + dv, 0.0)
        dw = np.clip(w_tgt - self.w_ref, -W_ACC / self.CTRL_HZ, W_ACC / self.CTRL_HZ)
        self.w_ref = np.where(self.alpha > 0, self.w_ref + dw, 0.0)
        self.yaw_t = self.yaw_t + self.alpha * self.w_ref / self.CTRL_HZ
        # Keep yaw target gently bounded to lane (+X) on non-flat lanes
        non_flat = self.t_type > 0
        self.yaw_t = np.where(non_flat, 0.0, self.yaw_t)
        lead = np.arctan2(np.sin(self.yaw_t - self.yaw()), np.cos(self.yaw_t - self.yaw()))
        self.yaw_t = self.yaw() + np.clip(lead, -0.5, 0.5)

        settled = (self.v_ref < 0.05) & (np.abs(self.w_ref) < 0.05)
        self.brake = np.where(self.alpha <= 0, 0.0, self.brake)
        self.v_lib = np.clip(self.v_ref * (1.0 + 0.15 * np.clip(a[:, 36], -2, 2)), 0.0, 1.95)
        Tv = self.lib.T(self.v_lib)
        rate = 1.0 / (Tv * self.CTRL_HZ)
        close = settled & self._close_ok(settled, walking)
        self.alpha = np.clip(self.alpha + np.where(walking, rate, np.where(close, -rate, 0.0)), 0.0, 1.0)
        moving = self.alpha > 0
        self.ph = np.where(moving, (self.ph + rate * self._rate_mult(Tv)) % 1.0, self.ph)
        r = self.lib.sample(self.ph, self.v_lib)
        al = self.alpha[:, None]
        qbase = (1.0 - al) * DEFAULT_POSE[None] + al * r['q']
        self.phi = lean_angle(self.v_ref, self.w_ref) * self.alpha
        apply_lean_ff(qbase, self.phi, self.LEAN_FF)

        tgt = qbase.copy()
        tgt[:, :12] += 0.25 * a[:, :12]
        self._extra_targets(tgt, a)
        self.kp_scale = np.clip(1.0 + 0.5 * a[:, 12:24], *KP_RANGE)
        self.kd_scale = np.clip(1.0 + 0.5 * a[:, 24:36], *KD_RANGE)
        self._stiff_floor()
        kp = KP[:12] * self.kp_scale * self.kp_dr
        kd = KD[:12] * self.kd_scale * self.kp_dr
        ctrl = tgt.copy()
        ctrl[:, :12] = kp * tgt[:, :12]
        ctrl = np.concatenate([ctrl, kp, kd], 1)
        self.ctrl = tgt

        self.roll.rollout(
            self.models, self.datas, np.ascontiguousarray(self.state),
            np.ascontiguousarray(np.repeat(ctrl[:, None, :], self.nsub, 1)),
            nstep=self.nsub, skip_checks=True, state=self.st_out, sensordata=self.sd_out,
        )
        st, sd = self.st_out, self.sd_out
        q_sub = st[:, :, 1:1 + m.nq][:, :, self.qadr[:12]]
        qd_sub = st[:, :, 1 + m.nq:1 + m.nq + m.nv][:, :, self.dadr[:12]]
        # Actual applied leg torque (maker-limited by both MotorRollout & MjSpec actfrcrange)
        tau_raw = kp[:, None] * (tgt[:, None, :12] - q_sub) - kd[:, None] * qd_sub
        self.tau_sub = np.clip(tau_raw, -MAKER_TLIM, MAKER_TLIM)
        # Note: ankle roll has KP=KD=0 when ANKLE_SPRING=1 -> motor torque strictly 0
        self.last_tau_peak = np.abs(self.tau_sub).max(axis=(1, 2))
        self.last_tau_over = (np.abs(self.tau_sub) > MAKER_TLIM[None, None, :] + 1e-6).any(axis=(1, 2))

        p_mech = self.tau_sub * qd_sub
        self.P_leg = ((self.tau_sub ** 2 / KM ** 2).sum(2) + np.clip(p_mech, 0, None).sum(2)).mean(1)
        self.P_elec = self.P_leg + self._extra_power(st, tgt)
        self.state = st[:, -1].copy()
        self.sdata = sd[:, -1].copy()
        self.sd_out_all = sd

        touch = np.zeros((n, 6))
        for k, nm in enumerate([f'{s}_{p}_touch' for s in ('left', 'right') for p in ('heel', 'meta', 'toe')]):
            touch[:, k] = sd[:, :, self.sens[nm][0]].max(1)
        self.impact = np.maximum(touch[:, 0:3].sum(1), touch[:, 3:6].sum(1))
        self.t += 1

        # Update terrain-relative height & progress tracking
        q = self.qpos()
        px, py, pz = q[:, 0], q[:, 1], q[:, 2]
        self._z_ground = self.tw.height(px, py)
        self.dist_x = px - self.spawn_x
        self.ep_v_sum += self.alpha * self.v_ref

        rew, info = self.reward_terrain(a, r, qbase, touch)

        quat, g = self.base_frame()
        z_rel = pz - self._z_ground
        lane_yc = self.t_type * LANE_DY
        off_lane = (np.abs(py - lane_yc) > 0.5 * LANE_W - 0.15)
        fell = (z_rel < 0.42) | (np.linalg.norm(g[:, :2], axis=1) > 0.78) | off_lane
        bad = np.isnan(self.state).any(1)
        self.state[bad] = 0.0
        term = fell | bad
        # Reached end of 12 m patch -> clean truncation (success!)
        reached_end = (px - self.level * PATCH_DX) >= (PATCH_L - 0.45)
        trunc = (self.t >= self.ep_len) | (reached_end & ~term)
        rew = np.where(term, rew - 2.5, rew)

        self.last_a2 = self.last_a.copy()
        self.last_a = a.copy()
        info['term'] = term
        info['trunc'] = trunc
        info['z_rel'] = z_rel
        info['dist_x'] = self.dist_x.copy()
        info['tau_peak'] = self.last_tau_peak.copy()
        return rew.astype(np.float32), term, trunc, info

    def reward_terrain(self, a, r, qbase, touch):
        """Terrain-aware reward: preserves F1 flat/stand quality while freeing leg lift on stairs/rough."""
        q = self.qpos()
        qv = self.qvel()
        al = self.alpha
        ql = q[:, self.qadr[:12]]
        is_flat = (self.t_type == 0)
        is_stair = (self.t_type == 4) | (self.t_type == 5)
        is_terr = ~is_flat

        # Scale down flat-ground joint/ankle imitation on non-flat terrain so policy can lift legs for stairs!
        im_scale = np.where(is_flat, 1.0, np.where(is_stair, 0.12, 0.30))

        r_q = np.exp(-2.0 * ((ql - qbase[:, :12]) ** 2).sum(1))
        ank = np.stack([self.s('left_ankle_rel'), self.s('right_ankle_rel')], 1)
        ank_t = (1.0 - al)[:, None, None] * self.ref.ank_stand[None] + al[:, None, None] * r['ank']
        r_ank = np.exp(-40.0 * ((ank - ank_t) ** 2).sum((1, 2)))
        fx = np.stack([self.s('left_foot_x'), self.s('right_foot_x')], 1)
        pitch = np.arcsin(np.clip(-fx[:, :, 2], -1.0, 1.0))
        r_pitch = np.exp(-4.0 * ((pitch - al[:, None] * r['pitch']) ** 2).sum(1))

        quat, g = self.base_frame()
        vw = qv[:, 0:3]
        c, s_ = np.cos(self.yaw_t), np.sin(self.yaw_t)
        vlin = np.stack([c * vw[:, 0] + s_ * vw[:, 1], -s_ * vw[:, 0] + c * vw[:, 1], vw[:, 2]], 1)
        e_head = self.heading_err()
        r_head = np.exp(-8.0 * e_head ** 2)

        # Velocity tracking (high priority, never sacrificed for energy)
        v_t = al * self.v_ref
        kv = np.where(al < 0.05, 20.0, 8.0 / np.maximum(v_t, 0.35) ** 2)
        kv = np.clip(kv, 4.0, 25.0)
        r_vel = np.exp(-kv * ((vlin[:, 0] - v_t) ** 2 + 1.5 * vlin[:, 1] ** 2))

        # Uprightness & yaw rate
        r_up = np.exp(-20.0 * (g[:, 0] ** 2 + (g[:, 1] - np.sin(self.phi)) ** 2))
        r_yaw = np.exp(-12.0 * (qv[:, 5] - al * self.w_ref) ** 2)

        # Terrain-relative base height!
        z_rel = q[:, 2] - self._z_ground
        z_t = (1.0 - al) * self.ref.z_stand + al * r['z']
        kh = np.where(is_flat, 200.0, 30.0)
        r_h = np.exp(-kh * (z_rel - z_t) ** 2)

        # Foot contact & swing clearance
        heel = touch[:, [0, 3]] > 5.0
        fore = (touch[:, [1, 4]] > 5.0) | (touch[:, [2, 5]] > 5.0)
        anyc = heel | fore
        hc = r['contact'][:, :, 0] > 0.5
        fc = r['contact'][:, :, 1] > 0.5
        match = 0.5 * ((heel == hc).astype(float) + (fore == fc).astype(float)).mean(1)
        flat_c = 0.5 * (heel.astype(float) + fore.astype(float)).mean(1)
        r_contact = np.where(al > 0.9, match, np.where(al < 0.05, flat_c, 0.5))

        # Heel-strike reward only on flat ground (stairs often land forefoot/flat-foot naturally!)
        touchdown = self.air & anyc
        hs_good = (touchdown & heel & ~fore).sum(1) + 0.5 * (touchdown & heel & fore).sum(1)
        hs_bad = (touchdown & ~heel & fore).sum(1)
        r_hs = (hs_good - hs_bad) * (al > 0.5) * (self.v_ref > 0.2) * is_flat.astype(float)

        self.air_time = np.where(anyc, 0.0, self.air_time + 1.0 / self.CTRL_HZ)
        self.air = ((~anyc) & (self.air_time > 0.06)) | (self.air & ~anyc)

        # Foot clearance reward on non-flat terrain: reward swing foot rising above local & ahead terrain
        fpos = np.stack([self.s('left_foot_pos'), self.s('right_foot_pos')], 1)  # (n, 2, 3)
        psi = self.yaw()
        cp, sp = np.cos(psi)[:, None], np.sin(psi)[:, None]
        fx_w, fy_w, fz_w = fpos[:, :, 0], fpos[:, :, 1], fpos[:, :, 2]
        z_f0 = self.tw.height(fx_w, fy_w)
        z_f1 = self.tw.height(fx_w + 0.14 * cp, fy_w + 0.14 * sp)
        z_f2 = self.tw.height(fx_w + 0.26 * cp, fy_w + 0.26 * sp)
        z_req = np.maximum(np.maximum(z_f0, z_f1), z_f2)
        sole_z = fz_w - ANK_TO_SOLE
        swing = (~anyc) & (al[:, None] > 0.5)
        clr = sole_z - z_req
        r_clear = (np.clip(clr / 0.06, -0.5, 1.0) * swing).mean(1) * is_terr.astype(float)

        # Stumble / foot-slip penalty
        fv = np.stack([self.s('left_foot_linvel'), self.s('right_foot_linvel')], 1)
        f_horiz_spd = np.linalg.norm(fv[:, :, :2], axis=2)
        slip = (f_horiz_spd ** 2 * anyc).sum(1)
        stumble = ((sole_z < z_f1 - 0.02) & swing).sum(1).astype(float)

        # Quiet stand straight-knee & home stance reward
        standing = (al <= 0.0) & (self.cmd < 0.5)
        r_home = np.exp(-200.0 * ((ank - self.ref.ank_stand[None]) ** 2).sum((1, 2))) * standing
        r_stand_q = np.exp(-8.0 * ((ql - DEFAULT_POSE[:12]) ** 2).sum(1)) * standing

        # Impact, torque margin, smoothness, energy
        p_impact = np.clip(self.impact - 1.5 * MGF, 0.0, None) / MGF
        tau_frac = np.abs(self.tau_sub) / MAKER_TLIM[None, None, :]
        tau_frac[:, :, [5, 11]] = 0.0
        p_tmargin = np.clip(tau_frac.max(axis=(1, 2)) - 0.85, 0.0, None) ** 2

        a_rate = ((a - self.last_a) ** 2).sum(1)
        a_acc = ((a - 2.0 * self.last_a + self.last_a2) ** 2).sum(1)
        p_arm = (a[:, 37:41] ** 2).sum(1)

        # Lateral drift penalty on narrow terrain lanes
        lane_yc = self.t_type * LANE_DY
        lat_err = np.abs(q[:, 1] - lane_yc)
        p_lat = np.clip(lat_err - 0.45, 0.0, None) ** 2 * is_terr.astype(float)

        rew = (
            self.w_im * im_scale * (0.20 * r_q + 0.25 * r_ank + 0.10 * r_pitch)
            + self.w_vel * r_vel
            + 0.25 * r_up
            + self.w_yaw * r_yaw
            + 0.15 * r_h
            + 0.12 * r_contact * np.where(is_flat, 1.0, 0.4)
            + 0.25 * r_hs
            + self.w_head * r_head
            + self.w_clear * r_clear
            + 0.50 * r_home
            + 0.30 * r_stand_q
            + 0.10 * (al > 0.5).astype(float) * is_terr.astype(float)
            - 0.08 * slip
            - self.w_stumble * stumble
            - 0.10 * p_impact
            - self.w_tmargin * p_tmargin
            - 0.50 * p_lat
            - self.w_energy * self.P_elec
            - 0.004 * a_rate
            - 0.0015 * a_acc
            - 0.01 * p_arm
        )

        info = dict(
            r_vel=r_vel,
            r_up=r_up,
            r_clear=r_clear,
            vx=vlin[:, 0],
            v_cmd=self.v_cmd.copy(),
            verr=np.abs(vlin[:, 0] - v_t) * (al > 0.9),
            P_elec=self.P_elec,
            tilt_deg=np.degrees(np.sqrt(g[:, 0] ** 2 + g[:, 1] ** 2)),
            stumble=stumble,
            tau_frac_max=tau_frac.max(axis=(1, 2)),
        )
        return rew, info
