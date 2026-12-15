"""Stage 1c: the POLICY decides when to step (user t64u: no constant stepping in place, no external trigger rule).

F1LearnBatch = f1base.F1BalBatch with one extra action a[41] = step gate:
  gate > 0  -> F1 gait on (cmd = 1, v_cmd from the CoM target: clip(v*_fwd + K_E e_fwd, 0, 1.65));
  gate <= 0 -> F1's own stop (finishes the step, closes the legs, stands still). Minimum on-time MIN_ON s (no chatter).
The theory quantities (ICP outside the support, CoM target far / moving) are only observations and reward shaping:
  r_quiet  : standing still (gait off, feet not moving) while no step is needed   (BW_QUIET)
  p_ustep  : every touchdown while no step is needed (ICP inside support, target near & still)   (BW_USTEP)
  p_gate   : gate switching (BW_GATE)
  + all f1base rewards (CoM tracking, ICP foothold when recovering, moment arm, falls) and F1's own rewards.
"""
import os, sys
sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/f1base')
import numpy as np
import f1bal_env as FB
from f1bal_env import F1BalBatch, stand_all as _stand_all, NADD, ADD_SIGN

W_QUIET = float(os.environ.get('BW_QUIET', '0.3'))
W_USTEP = float(os.environ.get('BW_USTEP', '0.5'))
W_GATE = float(os.environ.get('BW_GATE', '0.05'))
MIN_ON = float(os.environ.get('BAL_MINON', '0.4'))
NEEDR = int(os.environ.get('BAL_NEEDR', '0'))      # 1: reward-side 'need' = target far/moving, <1.5 s after a push, or ICP out while standing
F1R = int(os.environ.get('BAL_F1R', '1'))          # 0: drop F1's own walking reward terms (keep the balance/CoM terms) — gate-only training
GLP = float(os.environ.get('BAL_GLP', '0.8'))      # low-pass on the gate action (exploration noise must not latch the gait)
CANCEL_RS = int(os.environ.get('BAL_CANCELRS', '1'))
W_CPF = float(os.environ.get('BW_CPF', '0.5'))      # broad CoM-target reward exp(-|e|/0.25) (gradient also when far)
W_MISS = float(os.environ.get('BW_MISS', '0.0'))    # counterpart of BW_USTEP: step needed (theory) but the gait is off and the gate closed
W_STP = float(os.environ.get('BW_STP', '0.3'))      # precise standing exp(-|e|^2/0.0025) while the gait is off


class F1LearnBatch(F1BalBatch):
    nact = 41          # env internals (last_a etc.)
    nact_pol = 42      # policy outputs: 41 F1 actions + step gate

    def __init__(self, n, **kw):
        self.gate = np.full(n, -1.0); self.gf = np.full(n, -1.0); self.on = np.zeros(n, bool); self.on_t = np.zeros(n); self.prev_on = np.zeros(n, bool)
        super().__init__(n, **kw)

    def reset(self, ids):
        super().reset(ids)
        if getattr(self, '_bal', False) and len(ids):
            ids = np.asarray(ids)
            walk = self.alpha[ids] > 0.5
            self.on[ids] = walk; self.on_t[ids] = 0; self.gate[ids] = np.where(walk, 1.0, -1.0); self.gf[ids] = self.gate[ids]; self.prev_on[ids] = walk

    def _schedule(self):
        if not getattr(self, '_bal', False):
            return
        ts = self.t / self.CTRL_HZ
        if self.cmd_fixed is not None:
            vf, vl = self.cmd_fixed(ts[0])
            hv = np.stack([np.cos(self.hd), np.sin(self.hd)], 1); lv = np.stack([-hv[:, 1], hv[:, 0]], 1)
            self.v_tgt = hv * vf + lv * vl
        else:
            for i in np.where(ts >= self.seg_end)[0]:
                self._new_seg(i)
        self.p_tgt += self.v_tgt / self.CTRL_HZ
        d = self.p_tgt - self.c[:, :2]; dn = np.linalg.norm(d, axis=1)
        k = dn > 0.4
        self.p_tgt[k] = self.c[k, :2] + d[k] / dn[k, None] * 0.4
        e = self._rot(self.p_tgt - self.c[:, :2], self.hd)
        vh = self._rot(self.v_tgt, self.hd)
        _, out = self._support()
        self.icp_out = out
        self.rec_t = np.where(out, 1.0, np.maximum(self.rec_t - 1.0 / self.CTRL_HZ, 0))
        # theory 'need' (observation + reward shaping only; it does NOT switch the gait)
        self.need = (np.linalg.norm(self.v_tgt, axis=1) > 0.05) | (e[:, 0] > 0.06) | ((np.abs(e[:, 1]) > 0.04) & (e[:, 0] > -0.08)) | out
        self.hold = np.where(self.need, FB.HOLD, np.maximum(self.hold - 1.0 / self.CTRL_HZ, 0))   # (ICP-FF keep flag)
        # gait switch from the policy's gate action
        self.gf = GLP * self.gf + (1 - GLP) * self.gate
        want = self.gf > 0
        self.prev_on = self.on.copy()
        self.on = np.where(self.on & (self.on_t < MIN_ON), True, want)
        self.on_t = np.where(self.on & self.prev_on, self.on_t + 1.0 / self.CTRL_HZ, 0.0)
        go = self.on.copy()
        if self.RESTANCE:
            if CANCEL_RS:                                   # the policy wants to step: an ongoing re-stance hands over to the gait
                cx = np.where(go & (self.rs > 0))[0]
                if len(cx): self.restance_cancel(cx)
                busy = self.restance_update(~go)
            else:
                busy = self.restance_update(~go | (self.rs > 0))
            go = go & ~busy
        self.cmd = np.where(go, 1.0, np.where(self.rs > 0, self.cmd, 0.0))
        self.v_cmd = np.where(go, np.clip(vh[:, 0] + FB.K_E * e[:, 0], 0.0, 1.65), np.where(self.rs > 0, self.v_cmd, 0.0))
        self.w_cmd[:] = 0.0; self.yaw_t = np.where(go, self.hd, self.yaw_t)
        self.brake[:] = 0.0

    def obs(self):
        oa, oc = super().obs()
        if getattr(self, '_bal', False):            # last input (was the trigger hold timer) = gait-on state of the gate
            na = oa.shape[1]
            oa[:, -1] = self.on; oc[:, na - 1] = self.on
        return oa, oc

    def step(self, a):
        self.gate = np.clip(a[:, 41], -4, 4)
        nst0 = self.nstep.copy()
        rew, term, trunc, info = super().step(a[:, :41])
        if NEEDR:
            ts = self.t / self.CTRL_HZ
            e = self._rot(self.p_tgt - self.c[:, :2], self.hd)
            tneed = (np.linalg.norm(self.v_tgt, axis=1) > 0.05) | (e[:, 0] > 0.06) | ((np.abs(e[:, 1]) > 0.04) & (e[:, 0] > -0.08))
            if int(os.environ.get('BAL_NEEDBACK', '0')):
                tneed = tneed | (e[:, 0] < -0.06) | (np.abs(e[:, 1]) > 0.04)
            need = tneed | ((self.n_push > 0) & (ts - self.pushed < 1.5)) | (self.icp_out & (self.alpha <= 0.05))
        else:
            need = self.need | (self.rec_t > 0)
        td = self.nstep - nst0
        quiet = (~need) & (self.alpha <= 0) & (np.linalg.norm(self.vc[:, :2], axis=1) < 0.05)
        en = np.linalg.norm(self.p_tgt - self.c[:, :2], axis=1)
        ex = W_CPF * np.exp(-en / 0.25) + W_STP * np.exp(-en ** 2 / 0.0025) * (self.alpha <= 0) + W_QUIET * quiet - W_USTEP * td * (~need) - W_GATE * (self.on != self.prev_on) - W_MISS * (need & ~self.on)
        info.update(quiet=quiet.astype(float), ustep=(td * (~need)).astype(float), gate_on=self.on.astype(float),
                    idle_on=(self.on & ~need).astype(float))
        if not F1R:
            rew = (FB.W_CP * info['r_cp'] + FB.W_CV * info['r_cv'] + FB.W_ST * info['r_st'] - FB.W_ARM * np.clip(self.arm / 0.05, 0, 4)
                   - FB.W_FALL * term).astype(np.float32)
        return rew + ex.astype(np.float32), term, trunc, info


def stand_all(env):
    _stand_all(env)
    env.on[:] = False; env.on_t[:] = 0; env.gate[:] = -1; env.gf[:] = -1; env.prev_on[:] = False
