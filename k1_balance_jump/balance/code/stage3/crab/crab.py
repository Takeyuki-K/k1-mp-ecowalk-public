"""crab.py : crab-walk (sideways, no crossover) reference + training patches for the omni skill (runtime patch only).
CRAB=1:
  * omni IK grid extended to |vy| <= CRAB_VYG (0.45) and changed for sideways speed:
      - cadence: omni step cycle TC(vy) = TC_OM * max(CRAB_TCR, 1 - CRAB_TCK |vy|)  (faster small side steps)
      - stance width: both feet moved outward by w(vy) = max(0, (CRAB_SMIN + |vy| Tst(vy) - sep_ip)/2), so the trail foot
        never comes closer than CRAB_SMIN (ankle centres) to the lead foot: lead leg out, trail leg follows, no crossing.
  * gait clock rate in omni mode follows TC(vyr).
  * training (OmniBatch): lateral commands up to CRAB_VY (0.4); penalty W_SEP * clip(SMIN - sep, 0, .1)/.05 on the
    measured lateral ankle separation (heading frame), crossing (sep < 0.05) counted in info.
Cached grid: stage3/crab/crab_grid_<tag>.npz."""
import os, numpy as np
ON = int(os.environ.get('CRAB', '0'))
VYG = float(os.environ.get('CRAB_VYG', '0.45')); TCR = float(os.environ.get('CRAB_TCR', '0.7')); TCK = float(os.environ.get('CRAB_TCK', '1.0'))
SMIN = float(os.environ.get('CRAB_SMIN', '0.13')); VYC = float(os.environ.get('CRAB_VY', '0.4')); W_SEP = float(os.environ.get('W_SEP', '1.0'))
PLAT = float(os.environ.get('CRAB_PLAT', '0.5'))
HERE = os.path.dirname(os.path.abspath(__file__))

def tc_ratio(vy):
    return np.maximum(TCR, 1.0 - TCK * np.abs(vy))

def install():
    if not ON: return
    import omni_env as OE
    if getattr(OE, '_crab', False): return
    OE._crab = True
    OE.VY_G = np.round(np.arange(-VYG, VYG + 1e-6, 0.05), 3)
    from legkin import LegFK
    def build_grid(base, m, path):
        tag = f'T{OE.TC_OM:.2f}_vy{VYG:.2f}_r{TCR:.2f}_k{TCK:.2f}_s{SMIN:.3f}'
        p = os.path.join(HERE, f'crab_grid_{tag}.npz')
        if os.path.exists(p):
            L = np.load(p); return L['dq'], L['dp']
        fk = LegFK(m)
        q0 = base.q[0][:, :12].astype(float); c0 = base.contact[0]; M = q0.shape[0]
        st = (c0 > 0.5).any(2); s = np.zeros((M, 2))
        for k in range(2):
            on = st[:, k]; td = [i for i in range(M) if on[i] and not on[i - 1]][0]
            idx = [(td + j) % M for j in range(M)]; Ns = int(on.sum()); Nw = M - Ns
            for j, i in enumerate(idx):
                s[i, k] = 0.5 - j / Ns if j < Ns else -0.5 + (1 - np.cos(np.pi * (j - Ns + 1) / Nw)) / 2
        fst = st.mean(0)
        pl, _ = fk.fk('left', q0[:, :6]); pr, _ = fk.fk('right', q0[:, 6:]); sep_ip = float(np.mean(pl[:, 1] - pr[:, 1]))
        VX, VY = OE.VX_G, OE.VY_G
        dq = np.zeros((len(VX), len(VY), M, 12)); dp = np.zeros((len(VX), len(VY), M, 2, 3)); W = np.zeros(len(VY))
        for b, vy in enumerate(VY):
            Tst = fst * OE.TC_OM * tc_ratio(vy)
            w = max(0.0, (SMIN + abs(vy) * Tst.max() - sep_ip) / 2); W[b] = w
            for a, vx in enumerate(VX):
                for k, side in enumerate(('left', 'right')):
                    d = np.zeros((M, 3)); d[:, 0] = s[:, k] * vx * Tst[k]; d[:, 1] = s[:, k] * vy * Tst[k] + (w if side == 'left' else -w)
                    q, _ = fk.ik_shift(side, q0[:, 6 * k:6 * k + 6], d, np.zeros(M), iters=4)
                    dq[a, b, :, 6 * k:6 * k + 6] = q; dp[a, b, :, k] = d
        np.savez(p, dq=dq, dp=dp, s=s, W=W, sep_ip=sep_ip)
        print('crab grid', p, 'sep_ip', round(sep_ip, 3), 'width', np.round(W, 3), flush=True)
        return dq, dp
    OE.build_grid = build_grid
    try:
        import f1omni_env as FO; FO.build_grid = build_grid
        orm = FO.F1OmniBatch._rate_mult
        def _rate_mult_f(self, Tv):
            r = orm(self, Tv)
            if getattr(self, '_om', False): r = r * np.where(self.om_on > 0, 1.0 / tc_ratio(self.vyr), 1.0)
            return r
        FO.F1OmniBatch._rate_mult = _rate_mult_f
    except ImportError:
        pass
    orm2 = OE.OmniBatch._rate_mult
    def _rate_mult(self, Tv):
        r = orm2(self, Tv)
        if getattr(self, '_om', False): r = r * (1.0 / tc_ratio(self.vyr)) ** self.om_on
        return r
    OE.OmniBatch._rate_mult = _rate_mult
    def _new_cmd(self, i):
        u = self.rng.random(); sg = self.rng.choice([-1.0, 1.0])
        if u < 0.20:   vx, vy = self.rng.uniform(-0.35, -0.05), 0.0
        elif u < 0.20 + PLAT: vx, vy = 0.0, sg * self.rng.uniform(0.05, VYC)
        elif u < 0.90: vx, vy = self.rng.uniform(-0.3, 0.2), sg * self.rng.uniform(0.05, VYC * 0.7)
        else:          vx, vy = 0.0, 0.0
        self.vx_c[i] = vx; self.vy_c[i] = vy
    OE.OmniBatch._new_cmd = _new_cmd
    ost = OE.OmniBatch.step
    def step(self, a):
        rew, term, trunc, info = ost(self, a)
        _, sep, _ = self.legfk.foot_offsets(self.qpos()[:, self.qadr[:12]])
        pen = np.clip(SMIN - sep, 0, 0.1) / 0.05
        rew = rew - (W_SEP * pen).astype(np.float32)
        info.update(sep=sep, cross=(sep < 0.05).astype(float))
        return rew, term, trunc, info
    OE.OmniBatch.step = step
