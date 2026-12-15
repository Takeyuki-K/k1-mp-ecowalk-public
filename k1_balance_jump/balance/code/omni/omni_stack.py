"""Stage 1e policy stack: M1_200 (C2 locomotion actor + learned step gate, f1learn.GateAC) + omni skill (ACEco)
+ skill selector (small MLP, action 42) + critic.  Raw obs layout (F1OmniBatch): [0:98] = F1Learn obs (M1 input),
[98:102] = omni command inputs, [102] = omni-active flag.  Omni skill input = obs[0:81] + obs[98:102].
Action mean: loco (0..40) = omni actor if flag else C2 actor; 41 = M1 gate; 42 = selector."""
import os, sys
sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/f1learn'); sys.path.insert(0, '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/code/f1base')
import numpy as np, torch, torch.nn as nn
from ppo_run4 import ACEco, mlp

M1 = '/workspace/k1-mp-ecowalk-public/k1_balance_jump/balance/policies/walk_base_M1.pt'


class OmniStack(nn.Module):
    def __init__(self, m1, om, nc_total):
        super().__init__()
        self.m1 = m1; self.om = om
        self.sel = mlp(103, 1, (64, 64))
        with torch.no_grad():
            self.sel[-1].weight.zero_(); self.sel[-1].bias.fill_(0.0)
        self.log_std = nn.Parameter(torch.cat([m1.log_std.detach()[:42].clone(), torch.tensor([np.log(0.5)], dtype=m1.log_std.dtype)]))
        self.sel_rule = True        # eval / rule mode: the env ignores a[42] anyway

    def om_in(self, oa):
        return torch.cat([oa[:, :81], oa[:, 98:102]], 1)

    def means(self, oa):
        x98 = oa[:, :98]
        x = self.m1.na_norm(x98)
        mc = self.m1.actor(x)[:, :41]; g = self.m1.gate(x)
        mo = self.om.actor(self.om.na_norm(self.om_in(oa)))[:, :41]
        f = (oa[:, 102:103] > 0.5).float()
        g0 = getattr(self, '_g0', None)
        if g0:      # hybrid (OM_HYB=1): original M1_200 gate while not in omni mode, trained/BC gate in omni mode
            g = g0[0](x) + f * (g - g0[0](x))
        s = self.sel(torch.cat([x, oa[:, 98:]], 1))
        return torch.cat([mc + f * (mo - mc), g, s], 1)

    def dist(self, oa):
        mu = self.means(oa)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, oc):
        return self.m1.value(oc[:, :self.m1_nc]) if self.critic is None else self.critic(self.nc_norm(oc)).squeeze(-1)


def load_stack(m1_path, om_path, env):
    import ppo_f1learn as PL
    from ppo_run4 import ACEco
    from ppo_walk4 import transfer_insert_obs
    oa, oc = env.obs()
    # M1 GateAC on a 98-input view
    class View:      # minimal env view for PL.load_net
        nact = 41; nact_pol = 42
        def obs(self_):
            return oa[:, :98], np.concatenate([oc[:, :98], oc[:, 103:]], 1)
    m1 = PL.load_net(m1_path, View())
    ck = torch.load(om_path, map_location='cpu'); sd = ck['model']
    om = ACEco(85, sd['critic.0.weight'].shape[1], 41); om.load_state_dict(sd)
    net = OmniStack(m1, om, oc.shape[1])
    if os.environ.get('OM_HYB', '0') == '1':
        import copy
        net._g0 = [copy.deepcopy(m1.gate).eval()]      # plain list: frozen, not in state_dict
    # critic: M1's critic with 5 zero-weight inputs inserted after the 98 actor inputs
    cr = ACEco(oa.shape[1], oc.shape[1], 41)
    src = m1.state_dict(); dst = cr.state_dict()
    with torch.no_grad():
        dst['critic.0.weight'] = torch.cat([src['critic.0.weight'][:, :98], torch.zeros(src['critic.0.weight'].shape[0], 5), src['critic.0.weight'][:, 98:]], 1)
        for k in dst:
            if k.startswith('critic.') and k != 'critic.0.weight':
                dst[k] = src[k].clone()
        for nm in ('mean', 'var'):
            s = src[f'nc_norm.{nm}']
            dst[f'nc_norm.{nm}'] = torch.cat([s[:98], torch.zeros(5) if nm == 'mean' else torch.ones(5), s[98:]])
        if 'nc_norm.count' in src: dst['nc_norm.count'] = src['nc_norm.count']
    cr.load_state_dict(dst)
    net.critic = cr.critic; net.nc_norm = cr.nc_norm; net.m1_nc = None
    net.eval()
    return net
