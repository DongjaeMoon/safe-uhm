"""Cost-only policy-evaluation diagnostic, NOT an OSRL policy-training baseline.

TD and UHM share one frozen stochastic actor; neither selects actions using Q.
The original BEAR/BCQ/UHM files are untouched.
"""
from copy import deepcopy
import hashlib

import torch
from torch import nn
from osrl.common.net import EnsembleDoubleQCritic
from agents.osrl_uhm import UHMTargetMixin


def parameter_hash(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class FixedPolicyTD(nn.Module):
    uhm_enabled = False

    def __init__(self, actor, obs_dim, act_dim, *, hidden=(256, 256), num_q=2,
                 lr=1e-3, gamma=.99, tau=.005, device='cpu', **unused):
        super().__init__()
        self.device, self.state_dim, self.action_dim = device, obs_dim, act_dim
        self.gamma, self.tau, self.lmbda = gamma, tau, .75
        self.actor = deepcopy(actor).to(device).eval().requires_grad_(False)
        self.cost_critic = EnsembleDoubleQCritic(obs_dim, act_dim, hidden, nn.ReLU, num_q).to(device)
        self.cost_critic_old = deepcopy(self.cost_critic).requires_grad_(False)
        self.cost_critic_optim = torch.optim.Adam(self.cost_critic.parameters(), lr=lr)

    @torch.no_grad()
    def policy(self, obs, deterministic=False):
        # DSRL Point action bounds are exactly [-1, 1]; no best-of-K selection.
        return self.actor(obs, deterministic, False)[0]

    @torch.no_grad()
    def value(self, obs, action, target=False):
        critic = self.cost_critic_old if target else self.cost_critic
        q1, q2, _, _ = critic.predict(obs, action)
        return self.lmbda * torch.minimum(q1, q2) + (1-self.lmbda) * torch.maximum(q1, q2)

    @torch.no_grad()
    def uhm_action_value(self, obs, cost=True):
        assert cost, 'This experiment trains only cost value.'
        action = self.policy(obs)
        return action, self.value(obs, action, target=True)

    @staticmethod
    @torch.no_grad()
    def _soft_update(target, source, tau):
        for old, new in zip(target.parameters(), source.parameters()):
            old.copy_(tau * new + (1-tau) * old)

    def cost_critic_loss(self, obs, nxt, action, cost, done):
        with torch.no_grad():
            _, future_q = self.uhm_action_value(nxt)
            backup = cost + self.gamma * future_q  # Continuing cost, as in OSRL.
        _, _, q1, q2 = self.cost_critic.predict(obs, action)
        loss = self.cost_critic.loss(backup, q1) + self.cost_critic.loss(backup, q2)
        self.cost_critic_optim.zero_grad()
        loss.backward()
        self.cost_critic_optim.step()
        return loss, {'loss/cost_critic_loss': loss.item(), 'target/cost_mean': backup.mean().item()}

    def update(self, batch, step):
        self.uhm_step = step
        loss, metrics = self.cost_critic_loss(*batch)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite cost critic loss')
        self._soft_update(self.cost_critic_old, self.cost_critic, self.tau)
        return metrics


class FixedPolicyUHM(FixedPolicyTD, UHMTargetMixin):
    """Only the critic target changes; reuse the actual native flow/loss helper."""
    def __init__(self, *args, statistics, final=.8, steps=300000, flow_hidden=(256, 256), **kwargs):
        super().__init__(*args, **kwargs)
        self.configure_uhm('fixed_policy', final, statistics, hidden=flow_hidden, schedule_steps=steps)

    def cost_critic_loss(self, *batch):
        if not self.uhm_enabled:
            return super().cost_critic_loss(*batch)
        return self.uhm_critic_loss(*batch, cost=True)
