"""Stage 2 Omniverse-style Height + Safe-Landing-Area (Footprint) Terrain Environment for ROBOTIS AI Sapiens K1.

Addresses both user feedbacks from Stage 1:
  (1) Natural gait recovery: restores F1 level-pelvis, upright-torso, roll/pitch-rate, arm-roll,
      action smoothness, and terrain-adaptive swing clearance (no unnecessary high-stepping).
  (2) Footprint / tread-area awareness: higher-resolution 17x7 (dx=6 cm, dy=10 cm) scan with TWO
      channels — relative height (119) + safe-landing-area / unsafe_edge map (119) — plus explicit
      stance foothold tread-containment reward & edge-overhang penalty using K1's exact 18.8x9.2 cm sole.

Physical invariants strictly preserved (no K1 XML modified):
  - Ankle roll passive spring K=20 Nm/rad, D=0.3 Nms/rad, motor torque = 0 Nm
  - Ankle pitch +-45 deg; MP toe passive spring stiffness 2.63
  - Maker torque limits: QC080 <= 72.6 Nm, QC060 <= 30.0 Nm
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
from terrain_gen_s2 import (
    TerrainWorldS2, FOOT_PTS_XY, footprint_overhang_metric,
    TERRAIN_NAMES, N_TYPES, N_LEVELS,
    PATCH_DX, LANE_DY, LANE_W, PATCH_L, START_L,
)

# High-res scan grid: 17 x 7 = 119 points (dx = 6 cm -> 5 pts per 30 cm tread; dy = 10 cm, symmetric)
HS2_NX = 17
HS2_NY = 7
HS2_X = np.linspace(-0.18, 0.78, HS2_NX)
HS2_Y = np.linspace(-0.30, 0.30, HS2_NY)
_GX, _GY = np.meshgrid(HS2_X, HS2_Y, indexing='ij')
HS2_LX = _GX.ravel().astype(np.float64)    # (119,)
HS2_LY = _GY.ravel().astype(np.float64)    # (119,)
N_HS2_PTS = HS2_NX * HS2_NY                # 119
N_HS2 = 2 * N_HS2_PTS                      # 238 = 119 height + 119 unsafe_edge
ANK_TO_SOLE = 0.0655

# Exact mirror permutation for 238-dim (height + unsafe_edge) scan: flip Y index in each channel, sign +1
_PERM_1CH = np.array([ix * HS2_NY + (HS2_NY - 1 - iy) for ix in range(HS2_NX) for iy in range(HS2_NY)], dtype=np.int64)
HS2_MIRROR_PERM = np.r_[_PERM_1CH, N_HS2_PTS + _PERM_1CH]
HS2_MIRROR_SIGN = np.ones(N_HS2, dtype=np.float64)

# Default Stage 2 terrain sampling weights (keeps 18% flat for crisp natural gait + strong stairs_down/up)
# 0:flat, 1:rough, 2:slope_up, 3:slope_down, 4:stairs_up, 5:stairs_down, 6:discrete
_tp_env = os.environ.get('TERRAIN_PROBS', '')
TYPE_PROBS = (np.array([float(x) for x in _tp_env.split(',')], dtype=np.float64)
              if _tp_env else np.array([0.18, 0.10, 0.07, 0.07, 0.22, 0.24, 0.12], dtype=np.float64))
TYPE_PROBS = TYPE_PROBS / TYPE_PROBS.sum()


def build_terrain_spec_s2(tw, dt=0.005, friction=1.0, mass_scale=1.0):
    spec = build_eco_spec(dt=dt, friction=friction, mass_scale=mass_scale)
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


class K1TerrainS2Batch(K1Walk4Batch):
    """Stage 2 vectorized MuJoCo terrain env with 17x7 (height + safe-landing-area) scan & natural gait rewards."""

    def __init__(
        self,
        n,
        stage=2,
        nthread=4,
        seed=0,
        randomize=True,
        ep_len=600,
        w_energy=0.002,
        curriculum=True,
        hs_noise=0.005,
        eval_mode=False,
        terrain_seed=42,
    ):
        self.tw = TerrainWorldS2(seed=terrain_seed)
        self.curriculum = curriculum
        self.hs_noise = hs_noise
        self.eval_mode = eval_mode
        self._terrain_ready = False

        dt = 0.005
        super().__init__(
            n, stage=stage, nthread=nthread, seed=seed, dt=dt,
            randomize=False, ep_len=ep_len, w_energy=w_energy,
        )
        rng_m = np.random.default_rng(seed + 101)
        self.base_model = build_terrain_spec_s2(self.tw, dt=dt, friction=1.0, mass_scale=1.0).compile()
        self.m = self.base_model
        if randomize:
            n_var = 8
            var = [
                build_terrain_spec_s2(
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

        # Indices for shoulder roll joints (left=14, right=19 in qadr[:23])
        self._arm_roll_idx = [ACT_JOINTS.index('left_shoulder_roll_joint'),
                              ACT_JOINTS.index('right_shoulder_roll_joint')]
        self._arm_roll_def = np.array([DEFAULT_POSE[i] for i in self._arm_roll_idx], dtype=np.float64)

        self.z_nom = float(self.ref.z_stand)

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
        self._hs_h_clean = np.zeros((n, N_HS2_PTS), dtype=np.float32)
        self._hs_e_clean = np.zeros((n, N_HS2_PTS), dtype=np.float32)
        self._last_in_tread = np.ones((n, 2), dtype=bool)
        self._last_overhang = np.zeros((n, 2), dtype=np.float64)

        # Stage 2 tunable reward weights
        self.w_vel = float(os.environ.get('TW_VEL', '1.8'))
        self.w_clear = float(os.environ.get('TW_CLEAR', '0.40'))
        self.w_stumble = float(os.environ.get('TW_STUMBLE', '0.35'))
        self.w_tmargin = float(os.environ.get('TW_TMARGIN', '0.30'))
        self.w_level = float(os.environ.get('TW_LEVEL', '0.80'))
        self.w_upright = float(os.environ.get('TW_UPRIGHT', '0.35'))
        self.w_rollrate = float(os.environ.get('TW_ROLLRATE', '0.50'))
        self.w_pitchrate = float(os.environ.get('TW_PITCHRATE', '0.15'))
        self.w_armroll = float(os.environ.get('TW_ARMROLL', '2.0'))
        self.w_foothold = float(os.environ.get('TW_FOOTHOLD', '0.55'))
        self.w_overhang = float(os.environ.get('TW_OVERHANG', '0.45'))
        self.w_overspd = float(os.environ.get('TW_OVERSPD', '4.0'))
        self.w_highlift = float(os.environ.get('TW_HIGHLIFT', '0.80'))

        self.pushes = False
        self._terrain_ready = True
        self.reset(np.arange(n))

    def set_eval_config(self, t_types, levels, v_cmds, cmds=None):
        self.eval_mode = True
        self.curriculum = False
        self.t_type = np.asarray(t_types, dtype=np.int64)
        self.level = np.asarray(levels, dtype=np.int64)
        self._eval_v_cmd = np.asarray(v_cmds, dtype=np.float64)
        self._eval_cmd = np.ones(self.n, dtype=np.float64) if cmds is None else np.asarray(cmds, dtype=np.float64)
        self.reset(np.arange(self.n))

    def _compute_height_and_area_scan(self):
        """Compute O(1) 17x7 relative height and unsafe_edge (footprint area) maps in base yaw frame."""
        q = self.qpos()
        px, py, pz = q[:, 0], q[:, 1], q[:, 2]
        psi = self.yaw()
        c = np.cos(psi)[:, None]
        s = np.sin(psi)[:, None]
        wx = px[:, None] + c * HS2_LX[None, :] - s * HS2_LY[None, :]
        wy = py[:, None] + s * HS2_LX[None, :] + c * HS2_LY[None, :]
        z_scan = self.tw.height(wx, wy)
        z_g = self.tw.height(px, py)
        h_rel = np.clip(z_scan - (pz[:, None] - self.z_nom), -1.0, 1.0).astype(np.float32)
        e_map = self.tw.unsafe_edge(wx, wy)  # (n, 119) float32 in [0, 1]
        return h_rel, e_map, z_g

    def update_curriculum(self, done_ids, term_mask):
        if not self.curriculum or len(done_ids) == 0:
            return
        for i in done_ids:
            if self.t_type[i] == 0:
                continue
            dx = self.dist_x[i]
            avg_v = max(self.ep_v_sum[i] / max(self.t[i], 1), 0.35)
            expected = avg_v * (self.ep_len / self.CTRL_HZ)
            survived = not term_mask[i]
            if survived and (dx >= 0.62 * expected or dx >= 7.0):
                if self.level[i] < self.max_level:
                    self.level[i] += 1
                else:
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
            self.state[i, 1] = sx
            self.state[i, 2] = sy
            self.state[i, 3] = sz + self.z_nom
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
                self.alpha[i] = 0.0
                self.v_ref[i] = 0.0
                if self.cmd[i] < 0.5:
                    self.state[i, 1 + self.qadr[:23]] = DEFAULT_POSE[:23]
                self.next_evt[i] = self.ep_len + 100
            else:
                if t == 0:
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
                    self.cmd[i] = 1.0
                    v_hi = (0.68 if lv >= 4 else 0.80) if t in (4, 5) else 0.90
                    v_lo = 0.35 if t in (4, 5) else 0.40
                    self.v_cmd[i] = float(self.rng.uniform(v_lo, v_hi))
                    self.alpha[i] = 0.0
                    self.v_ref[i] = 0.0
                    self.next_evt[i] = int(self.rng.integers(250, 500))

        d0 = self.datas[0]
        for i in ids:
            mujoco.mj_setState(self.m, d0, self.state[i], mujoco.mjtState.mjSTATE_FULLPHYSICS)
            mujoco.mj_forward(self.m, d0)
            self.sdata[i] = d0.sensordata
        self._hs_h_clean, self._hs_e_clean, self._z_ground = self._compute_height_and_area_scan()

    def _schedule(self):
        if self.eval_mode:
            return
        due = np.where(self.t >= self.next_evt)[0]
        for i in due:
            t = int(self.t_type[i])
            if t == 0:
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
                if self.rng.random() < 0.10:
                    self.cmd[i] = 0.0
                    self.v_cmd[i] = 0.0
                    self.next_evt[i] = self.t[i] + int(self.rng.integers(80, 150))
                else:
                    self.cmd[i] = 1.0
                    v_hi = (0.68 if self.level[i] >= 4 else 0.80) if t in (4, 5) else 0.90
                    v_lo = 0.35 if t in (4, 5) else 0.40
                    self.v_cmd[i] = float(self.rng.uniform(v_lo, v_hi))
                    self.next_evt[i] = self.t[i] + int(self.rng.integers(200, 400))
                self.w_cmd[i] = 0.0
                self.yaw_t[i] = 0.0

    def obs(self):
        oa, oc = super().obs()
        if not self._terrain_ready:
            return oa, oc
        h_clean, e_clean, z_g = self._compute_height_and_area_scan()
        self._hs_h_clean = h_clean
        self._hs_e_clean = e_clean
        self._z_ground = z_g

        na = oa.shape[1]
        oc = oc.copy()
        oc[:, na + 3] = (self.qpos()[:, 2] - z_g).astype(np.float32)

        if self.hs_noise > 0 and not self.eval_mode:
            nh = self.rng.normal(0.0, self.hs_noise * 0.6, h_clean.shape).astype(np.float32)
            nh = np.clip(nh, -self.hs_noise, self.hs_noise)
            h_actor = np.clip(h_clean + nh, -1.0, 1.0)
            ne = self.rng.normal(0.0, 0.03, e_clean.shape).astype(np.float32)
            e_actor = np.clip(e_clean + ne, 0.0, 1.0) * (e_clean > 0.001).astype(np.float32)
        else:
            h_actor = h_clean
            e_actor = e_clean

        oa_out = np.concatenate([oa, h_actor, e_actor], axis=1).astype(np.float32)
        oc_out = np.concatenate([oc[:, :na], h_clean, e_clean, oc[:, na:]], axis=1).astype(np.float32)
        return oa_out, oc_out

    def step(self, a):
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

        m = self.m
        n = self.n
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
        tau_raw = kp[:, None] * (tgt[:, None, :12] - q_sub) - kd[:, None] * qd_sub
        self.tau_sub = np.clip(tau_raw, -MAKER_TLIM, MAKER_TLIM)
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

        # Update terrain-relative height & progress
        q = self.qpos()
        px, py = q[:, 0], q[:, 1]
        self._z_ground = self.tw.height(px, py)
        z_rel = q[:, 2] - self._z_ground
        self.dist_x = px - self.spawn_x
        self.ep_v_sum += self.alpha * self.v_ref

        rew, info = self.reward_terrain_s2(a, r, qbase, touch)

        _, g = self.base_frame()
        lane_yc = self.t_type * LANE_DY
        off_lane = (self.t_type > 0) & (np.abs(py - lane_yc) > 0.5 * LANE_W - 0.15)
        fell = (z_rel < 0.42) | (np.linalg.norm(g[:, :2], axis=1) > 0.78) | off_lane
        bad = ~np.isfinite(self.state).all(1)
        term = fell | bad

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

    def reward_terrain_s2(self, a, r, qbase, touch):
        q = self.qpos()
        qv = self.qvel()
        al = self.alpha
        ql = q[:, self.qadr[:12]]
        is_flat = (self.t_type == 0)
        is_stair = (self.t_type == 4) | (self.t_type == 5)
        is_down = (self.t_type == 3) | (self.t_type == 5)
        is_step_like = is_stair | (self.t_type == 6)
        is_terr = ~is_flat

        # Keep natural imitation stronger than Stage 1 (especially on flat/rough/slope)
        im_scale = np.where(is_flat, 1.0, np.where(is_stair, 0.18, np.where(self.t_type == 6, 0.25, 0.45)))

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

        # Velocity tracking (high priority, never sacrificed)
        v_t = al * self.v_ref
        kv = np.where(al < 0.05, 20.0, 8.0 / np.maximum(v_t, 0.35) ** 2)
        kv = np.clip(kv, 4.0, 25.0)
        r_vel = np.exp(-kv * ((vlin[:, 0] - v_t) ** 2 + 1.5 * vlin[:, 1] ** 2))

        # Downhill overspeed penalty (stabilizes stairs_down L5..L9)
        overspd = np.clip(vlin[:, 0] - (v_t + 0.06), 0.0, None) * (al > 0.7) * is_down.astype(float)
        p_overspd = overspd ** 2

        # ---- (1) NATURAL GAIT: F1-style level pelvis, upright torso, roll/pitch rate, arm roll ----
        roll_err = g[:, 1] - np.sin(self.phi)
        r_level = np.exp(-60.0 * roll_err ** 2)
        r_upright = np.exp(-60.0 * (g[:, 0] ** 2 + roll_err ** 2))
        r_yaw = np.exp(-12.0 * (qv[:, 5] - al * self.w_ref) ** 2)
        p_rollrate = qv[:, 3] ** 2
        p_pitchrate = qv[:, 4] ** 2
        q_armroll = q[:, [self.qadr[i] for i in self._arm_roll_idx]]
        p_armroll = ((q_armroll - self._arm_roll_def[None, :]) ** 2).sum(1)

        # Terrain-relative base height
        z_rel = q[:, 2] - self._z_ground
        z_t = (1.0 - al) * self.ref.z_stand + al * r['z']
        kh = np.where(is_flat, 200.0, 35.0)
        r_h = np.exp(-kh * (z_rel - z_t) ** 2)

        # Foot contact & heel-strike (flat)
        heel = touch[:, [0, 3]] > 5.0
        fore = (touch[:, [1, 4]] > 5.0) | (touch[:, [2, 5]] > 5.0)
        anyc = heel | fore
        hc = r['contact'][:, :, 0] > 0.5
        fc = r['contact'][:, :, 1] > 0.5
        match = 0.5 * ((heel == hc).astype(float) + (fore == fc).astype(float)).mean(1)
        flat_c = 0.5 * (heel.astype(float) + fore.astype(float)).mean(1)
        r_contact = np.where(al > 0.9, match, np.where(al < 0.05, flat_c, 0.5))

        touchdown = self.air & anyc
        hs_good = (touchdown & heel & ~fore).sum(1) + 0.5 * (touchdown & heel & fore).sum(1)
        hs_bad = (touchdown & ~heel & fore).sum(1)
        r_hs = (hs_good - hs_bad) * (al > 0.5) * (self.v_ref > 0.2) * is_flat.astype(float)

        self.air_time = np.where(anyc, 0.0, self.air_time + 1.0 / self.CTRL_HZ)
        self.air = ((~anyc) & (self.air_time > 0.06)) | (self.air & ~anyc)

        # ---- (1) TERRAIN-ADAPTIVE SWING CLEARANCE (no unnecessary high-stepping!) ----
        fpos = np.stack([self.s('left_foot_pos'), self.s('right_foot_pos')], 1)  # (n, 2, 3)
        psi = self.yaw()
        cp, sp = np.cos(psi)[:, None], np.sin(psi)[:, None]
        fx_w, fy_w, fz_w = fpos[:, :, 0], fpos[:, :, 1], fpos[:, :, 2]
        z_f0 = self.tw.height(fx_w, fy_w)
        z_f1 = self.tw.height(fx_w + 0.14 * cp, fy_w + 0.14 * sp)
        z_f2 = self.tw.height(fx_w + 0.26 * cp, fy_w + 0.26 * sp)
        z_req = np.maximum(np.maximum(z_f0, z_f1), z_f2)
        dh_ahead = np.clip(z_req - z_f0, 0.0, 0.20)
        sole_z = fz_w - ANK_TO_SOLE
        swing = (~anyc) & (al[:, None] > 0.5)
        clr = sole_z - z_req
        # Adaptive target clearance: 4.5 cm on gentle ground, up to 7.5 cm right before a 17.5 cm riser
        clr_target = 0.045 + 0.15 * dh_ahead
        r_clear = (np.clip(clr / clr_target, -0.5, 1.0) * swing).mean(1) * is_terr.astype(float)
        # Penalize excessive over-lifting (> clr_target + 0.07 m) on ALL terrains including flat!
        over_lift = np.clip((sole_z - z_req) - (clr_target + 0.07), 0.0, None)
        p_highlift = (over_lift * swing).sum(1)

        # ---- (2) FOOTHOLD TREAD-CONTAINMENT REWARD & EDGE-OVERHANG PENALTY ----
        # Evaluate K1's exact 10-point sole footprint rotated by each foot's actual yaw
        fyaw = np.arctan2(fx[:, :, 1], fx[:, :, 0])  # (n, 2)
        cf = np.cos(fyaw)[:, :, None]
        sf = np.sin(fyaw)[:, :, None]
        wx_fp = fx_w[:, :, None] + cf * FOOT_PTS_XY[None, None, :, 0] - sf * FOOT_PTS_XY[None, None, :, 1]
        wy_fp = fy_w[:, :, None] + sf * FOOT_PTS_XY[None, None, :, 0] + cf * FOOT_PTS_XY[None, None, :, 1]
        zh_fp = self.tw.height(wx_fp, wy_fp)  # (n, 2, 10)
        _, _, ov_err = footprint_overhang_metric(zh_fp)  # (n, 2)
        in_tread = (ov_err <= 0.010)
        self._last_in_tread = in_tread
        self._last_overhang = ov_err

        step_mask = is_step_like.astype(float) * (al > 0.3).astype(float)
        # Continuous stance reward for keeping entire sole inside one flat tread/block
        r_fh_stance = (np.exp(-((ov_err / 0.012) ** 2)) * anyc).sum(1) / np.maximum(anyc.sum(1), 1.0)
        # Extra crisp signal at touchdown moment
        r_fh_td = (np.exp(-((ov_err / 0.012) ** 2)) * touchdown).sum(1)
        r_foothold = (r_fh_stance + 0.5 * r_fh_td) * step_mask
        p_overhang = (np.clip(ov_err - 0.005, 0.0, 0.10) / 0.03 * anyc).sum(1) * step_mask

        # Stumble & foot-slip penalty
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
        p_tmargin = np.clip(tau_frac.max(axis=(1, 2)) - 0.82, 0.0, None) ** 2

        a_rate = ((a - self.last_a) ** 2).sum(1)
        a_acc = ((a - 2.0 * self.last_a + self.last_a2) ** 2).sum(1)
        p_arm = (a[:, 37:41] ** 2).sum(1)

        lane_yc = self.t_type * LANE_DY
        lat_err = np.abs(q[:, 1] - lane_yc)
        p_lat = np.clip(lat_err - 0.45, 0.0, None) ** 2 * is_terr.astype(float)

        rew = (
            self.w_im * im_scale * (0.20 * r_q + 0.25 * r_ank + 0.10 * r_pitch)
            + self.w_vel * r_vel
            + self.w_level * r_level
            + self.w_upright * r_upright
            + self.w_yaw * r_yaw
            + 0.15 * r_h
            + 0.12 * r_contact * np.where(is_flat, 1.0, 0.4)
            + 0.25 * r_hs
            + self.w_head * r_head
            + self.w_clear * r_clear
            + self.w_foothold * r_foothold
            + 0.50 * r_home
            + 0.30 * r_stand_q
            + 0.10 * (al > 0.5).astype(float) * is_terr.astype(float)
            - self.w_overhang * p_overhang
            - self.w_overspd * p_overspd
            - self.w_highlift * p_highlift
            - self.w_rollrate * p_rollrate
            - self.w_pitchrate * p_pitchrate
            - self.w_armroll * p_armroll
            - 0.08 * slip
            - self.w_stumble * stumble
            - 0.10 * p_impact
            - self.w_tmargin * p_tmargin
            - 0.50 * p_lat
            - self.w_energy * self.P_elec
            - 0.008 * a_rate
            - 0.003 * a_acc
            - 0.01 * p_arm
        )

        # Track in-tread ratio on step-like terrains for live logging
        step_c = anyc & is_step_like[:, None]
        n_sc = step_c.sum()
        in_tr_ratio = float((in_tread & step_c).sum() / max(n_sc, 1)) if n_sc > 0 else 1.0

        info = dict(
            r_vel=r_vel,
            r_level=r_level,
            r_clear=r_clear,
            r_foothold=r_foothold,
            in_tread=np.full(self.n, in_tr_ratio),
            vx=vlin[:, 0],
            v_cmd=self.v_cmd.copy(),
            verr=np.abs(vlin[:, 0] - v_t) * (al > 0.9),
            P_elec=self.P_elec,
            roll_deg=np.degrees(np.abs(np.arctan2(g[:, 1], -g[:, 2]))),
            stumble=stumble,
            tau_frac_max=tau_frac.max(axis=(1, 2)),
        )
        return rew, info

