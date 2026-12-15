"""catch2.py : eval with two dedicated catch skills: back (CAT_SKILL) and sideways (CAT_SKILL_SIDE, crab-based).
Direction latched when the catch starts: back if ICP-rel-support r_x < -0.06 and -r_x > 0.7 |r_y|, else side."""
import os, numpy as np, torch, catchskill as CS

def install():
    pb, ps = os.environ['CAT_SKILL'], os.environ.get('CAT_SKILL_SIDE', 'none')
    pg = os.environ.get('CAT_SKILL_BIG'); RB = float(os.environ.get('CAT_BIG_R', '0.24'))
    import omni_stack
    o_load = omni_stack.load_stack
    class Stack2(CS.StackWithCatch):
        def __init__(self, st, cb, cs, env):
            super().__init__(st, cb, env); self.cside = cs; self.cbig = None
        def dist(self, oa):
            mu = self.stack.means(oa).clone(); env = self._env[0]
            if not hasattr(env, 'cat_side'): env.cat_side = np.zeros(env.n, bool); env._cat_prev = np.zeros(env.n, bool); env.cat_big = np.zeros(env.n, bool)
            new = env.cat_on & ~env._cat_prev; env._cat_prev = env.cat_on.copy()
            if new.any():
                r, _ = env._support(); bk = (r[:, 0] < -0.06) & (-r[:, 0] > 0.7 * np.abs(r[:, 1]))
                env.cat_side = np.where(new, ~bk, env.cat_side)
                if hasattr(env, 'xc_side'): env.cat_side = np.where(new, env.xc_side, env.cat_side)
                icn = np.linalg.norm(env.icp() - env.c[:, :2], axis=1); env.cat_big = np.where(new, bk & (icn > RB), env.cat_big)
            c = CS.active(env)
            if c.any() and oa.shape[0] == env.n:
                cf = torch.from_numpy(CS.cfeat(env))
                with torch.no_grad():
                    for net, m in ((self.cnet, c & ~env.cat_side & ~env.cat_big), (self.cside, c & env.cat_side), (self.cbig, c & env.cat_big & ~env.cat_side)):
                        if net is not None and m.any():
                            ci = torch.from_numpy(np.where(m)[0]); mu[ci, :41] = net.mean(self.stack.om_in(oa[ci]), cf[ci])
            return torch.distributions.Normal(mu, self.stack.log_std.exp().expand_as(mu))
        def eval(self):
            super().eval()
            if self.cside is not None: self.cside.eval()
            if self.cbig is not None: self.cbig.eval()
            return self
    def load_stack(m1, om, env):
        st = o_load(m1, om, env)
        cb = CS.CatchNet(st.om); cb.load_state_dict(torch.load(pb, map_location='cpu')['cnet'])
        cs = None
        if ps != 'none': cs = CS.CatchNet(st.om); cs.load_state_dict(torch.load(ps, map_location='cpu')['cnet'])
        s2 = Stack2(st, cb, cs, env)
        if pg: s2.cbig = CS.CatchNet(st.om); s2.cbig.load_state_dict(torch.load(pg, map_location='cpu')['cnet']); s2.cbig.eval()
        return s2
    omni_stack.load_stack = load_stack
