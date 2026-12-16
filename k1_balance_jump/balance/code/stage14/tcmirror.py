"""tcmirror.py (stage 5, T5_MIR=1): left/right mirroring of the side catch skill (catch2 cside).
The RL side catch (ppo_tc) learned the right-push catch (fast weight shift to the trail leg, catch leg out ~0.3 m) but not the left one.
For catches with the catch leg = LEFT (cf[:,3] = +1) the side skill is evaluated on the mirrored input and its action is mirrored back:
  a = M_a( net( M_o(x85), M_c(cf) ) )   (mirror maps: k1 mirror.build, the same maps used by the mirror-symmetry losses in ppo_cat / ppo_f1omni).
x85 = obs[0:81] ++ obs[98:102]; catch feats cf = [D/0.3 (x,y), u, leg(+-1), p_fall, post, ic/0.3 (x,y)].
T5_MIR=2: use the mirror for RIGHT catches instead (i.e. reuse a left-trained skill).
Stage 6 (step 4): T6_SBIG=ckpt : second side skill for BIG side pushes; a side catch uses it when |DCM - CoM| at the trigger > T6_SBIG_R
(default 0.235 m; 1.0 m/s pushes trigger at 0.21, 1.2 m/s at 0.255). Latched per catch in tcatch (env.t6_big). Both skills are mirrored for left catches."""
import os, numpy as np, torch, torch.nn as nn
MODE = int(os.environ.get('T5_MIR', '0')); SBIG = os.environ.get('T6_SBIG'); SFRONT = os.environ.get('T7_SFRONT'); SBXL = os.environ.get('T7_SBXL'); FMIR = int(os.environ.get('T7_FMIR', '0'))


class MirrorSide(nn.Module):
    def __init__(self, net, m, use_brake=True):
        super().__init__(); self.net = net
        import mirror
        (om, osg), (am, asg) = mirror.build(m, nact=41, use_brake=use_brake)
        assert len(om) == 81
        op = np.r_[om, 81 + np.arange(4)]; os_ = np.r_[osg, [1, -1, 1, -1]]
        self.op, self.os = torch.from_numpy(op), torch.from_numpy(os_).float()
        self.ap, self.as_ = torch.from_numpy(am[:41]), torch.from_numpy(asg[:41]).float()
        self.cs = torch.tensor([1, -1, 1, -1, 1, 1, 1, -1], dtype=torch.float32)

    def mean(self, x85, cf):
        mu = self.net.mean(x85, cf)
        sel = (cf[:, 3] > 0) if MODE == 1 else (cf[:, 3] < 0)
        if sel.any():
            xm = x85[sel][:, self.op] * self.os; cm = cf[sel] * self.cs
            mm = self.net.mean(xm, cm)
            mu = mu.clone(); mu[sel] = mm[:, self.ap] * self.as_
        return mu

    def eval(self):
        self.net.eval(); return super().eval()


class NativeAlt(nn.Module):
    # stage 10: the NATIVE (non-mirrored, = RIGHT when T5_MIR=1) rows of the big-side skill use a separate right-tuned net
    def __init__(self, base, alt):
        super().__init__(); self.base, self.alt = base, alt
    def mean(self, x85, cf):
        mu = self.base.mean(x85, cf); sel = (cf[:, 3] < 0) if MODE == 1 else (cf[:, 3] > 0)
        if sel.any(): mu = mu.clone(); mu[sel] = self.alt.mean(x85[sel], cf[sel])
        return mu
    def eval(self):
        self.base.eval(); self.alt.eval(); return super().eval()


class SideSwitch(nn.Module):
    def __init__(self, small, big, env):
        super().__init__(); self.small, self.big = small, big; self._env = [env]

    def mean(self, x85, cf):
        import catchskill as CS
        env = self._env[0]; rows = np.where(CS.active(env) & env.cat_side)[0]
        mu = self.small.mean(x85, cf)
        if not hasattr(env, 't13_route') or env.t13_route.shape[0] != env.n: env.t13_route = np.zeros(env.n, np.int8)
        env.t13_route[rows] = 1 if len(rows) == x85.shape[0] else 3   # stage-13 debug: 1 small, 2 big, 3 size mismatch (big net skipped)
        if len(rows) == x85.shape[0] and hasattr(env, 't6_big'):
            b = torch.from_numpy(env.t6_big[rows]); env.t13_route[rows[env.t6_big[rows]]] = 2
            if b.any():
                mu = mu.clone(); mu[b] = self.big.mean(x85[b], cf[b])
        return mu

    def eval(self):
        self.small.eval(); self.big.eval(); return super().eval()


class FlagSwitch(nn.Module):
    """stage 7: rows of the wrapped skill whose env flag (t7_front / t7_bxl) is set use `alt` instead of `base`.
    rows = active catch robots of the mask catch2 uses for this skill (side: c & cat_side ; big back: c & cat_big & ~cat_side)."""
    def __init__(self, base, alt, env, flag, kind):
        super().__init__(); self.base, self.alt = base, alt; self._env = [env]; self.flag = flag; self.kind = kind

    def mean(self, x85, cf):
        import catchskill as CS
        env = self._env[0]; c = CS.active(env)
        m = (c & env.cat_side) if self.kind == 'side' else (c & env.cat_big & ~env.cat_side)
        rows = np.where(m)[0]
        mu = self.base.mean(x85, cf)
        if len(rows) == x85.shape[0] and hasattr(env, self.flag):
            b = torch.from_numpy(getattr(env, self.flag)[rows])
            if b.any():
                mu = mu.clone(); mu[b] = self.alt.mean(x85[b], cf[b])
        return mu

    def eval(self):
        self.base.eval(); self.alt.eval(); return super().eval()


def _load(path, om):
    import catchskill as CS
    n = CS.CatchNet(om); n.load_state_dict(torch.load(path, map_location='cpu')['cnet']); n.eval(); return n


def install():
    if not MODE and not SBIG and not SFRONT and not SBXL: return
    import omni_stack
    prev = omni_stack.load_stack
    def load_stack(m1, om, env):
        s2 = prev(m1, om, env)
        if getattr(s2, 'cside', None) is not None:
            ub = getattr(env, 'use_brake', True); small = s2.cside
            if MODE: small = MirrorSide(small, env.m, ub); print('tcmirror: side skill mirrored for', 'LEFT' if MODE == 1 else 'RIGHT', 'catches', flush=True)
            SSR = os.environ.get('T13_SSIDE_R')
            if SSR: small = NativeAlt(small, _load(SSR, s2.stack.om)); print('tcmirror: RIGHT small-side skill', SSR, flush=True)
            if SBIG:
                import catchskill as CS
                bg = CS.CatchNet(s2.stack.om); bg.load_state_dict(torch.load(SBIG, map_location='cpu')['cnet']); bg.eval()
                if MODE: bg = MirrorSide(bg, env.m, ub)
                SR = os.environ.get('T10_SBIG_R')
                if SR: bg = NativeAlt(bg, _load(SR, s2.stack.om)); print('tcmirror: RIGHT big-side skill', SR, flush=True)
                small = SideSwitch(small, bg, env); print('tcmirror: big-side skill', SBIG, flush=True)
            if SFRONT:
                fn = _load(SFRONT, s2.stack.om)
                if FMIR: fn = MirrorSide(fn, env.m, ub)
                small = FlagSwitch(small, fn, env, 't7_front', 'side'); print('tcmirror: front skill', SFRONT, flush=True)
            s2.cside = small
        if SBXL and getattr(s2, 'cbig', None) is not None:
            s2.cbig = FlagSwitch(s2.cbig, _load(SBXL, s2.stack.om), env, 't7_bxl', 'big'); print('tcmirror: XL back skill', SBXL, flush=True)
        return s2
    omni_stack.load_stack = load_stack
