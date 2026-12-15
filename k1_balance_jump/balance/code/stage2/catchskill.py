"""Dedicated catch skill: actor used only while the catch (or its post window) is active.
mu = om.actor(om_in)  [init = FIN omni actor]  + delta(om_in, catch feats)  [zero-init last layer].
Catch features (8): D/0.3, catch phase u, leg sign, p_fall, post flag, ICP - stance foot (heading, /0.3)."""
import os, copy, numpy as np, torch, torch.nn as nn

NCF = 8


def cfeat(env):
    n = env.n; yaw = env.yaw()
    f = env.feet()[:, :, :2]; st = f[np.arange(n), 1 - env.cat_leg]
    ic = env._rot(env.icp() - st, yaw)
    post = ((env.cat_post > 0) & ~env.cat_on).astype(float)
    return np.concatenate([env.cat_D / 0.3, env.cat_u[:, None], np.where(env.cat_leg == 0, 1.0, -1.0)[:, None],
                           env.p_fall[:, None], post[:, None], ic / 0.3], 1).astype(np.float32)


def active(env):
    return env.cat_on | ((env.cat_post > 0) & (env.alpha > 0))


class CatchNet(nn.Module):
    def __init__(self, om, nin=85):
        super().__init__()
        self.base = copy.deepcopy(om)          # ACEco: na_norm + actor
        self.delta = nn.Sequential(nn.Linear(nin + NCF, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 41))
        with torch.no_grad():
            self.delta[-1].weight.mul_(0.01); self.delta[-1].bias.zero_()
        self.log_std = nn.Parameter(torch.full((41,), float(np.log(0.3))))
        self.critic = nn.Sequential(nn.Linear(nin + NCF, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1))

    def mean(self, x85, cf):
        xn = self.base.na_norm(x85)
        return self.base.actor(xn)[:, :41] + self.delta(torch.cat([xn, cf], 1))

    def dist(self, x85, cf):
        mu = self.mean(x85, cf)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, x85, cf):
        return self.critic(torch.cat([self.base.na_norm(x85), cf], 1)).squeeze(-1)


class StackWithCatch(nn.Module):
    """eval wrapper: FIN stack everywhere, catch skill mean on catch-active robots (needs the env)"""
    def __init__(self, stack, cnet, env):
        super().__init__(); self.stack = stack; self.cnet = cnet; self._env = [env]

    def load_state_dict(self, sd, strict=True):
        return self.stack.load_state_dict(sd, strict)

    def dist(self, oa):
        mu = self.stack.means(oa).clone(); env = self._env[0]
        c = active(env)
        if c.any() and oa.shape[0] == env.n:
            ci = torch.from_numpy(np.where(c)[0])
            with torch.no_grad():
                mu[ci, :41] = self.cnet.mean(self.stack.om_in(oa[ci]), torch.from_numpy(cfeat(env)[c]))
        return torch.distributions.Normal(mu, self.stack.log_std.exp().expand_as(mu))

    def eval(self):
        self.stack.eval(); self.cnet.eval(); return self


def install_eval(path):
    import omni_stack
    o_load = omni_stack.load_stack
    def load_stack(m1, om, env):
        st = o_load(m1, om, env); cn = CatchNet(st.om); cn.load_state_dict(torch.load(path, map_location='cpu')['cnet']); cn.eval()
        return StackWithCatch(st, cn, env)
    omni_stack.load_stack = load_stack
