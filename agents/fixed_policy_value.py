"""Scalar Q^pi diagnostic: frozen policy; true terminals absorb, timeouts bootstrap.

Train one instance for reward and another for cost. Original OSRL/UHM files stay
unchanged. This is policy evaluation, NOT a new actor-training algorithm.
"""
from agents.fixed_policy_cost import FixedPolicyTD
from agents.osrl_uhm import UHMTargetMixin
import torch


class PolicyValueTD(FixedPolicyTD):
    # The historical generic UHM reward branch has the needed terminal mask.
    @property
    def critic(self):
        return self.cost_critic

    @property
    def critic_old(self):
        return self.cost_critic_old

    @property
    def critic_optim(self):
        return self.cost_critic_optim

    @torch.no_grad()
    def uhm_action_value(self, obs, cost=False):
        action = self.policy(obs)
        return action, self.value(obs, action, target=True)

    def cost_critic_loss(self, obs, nxt, action, signal, terminal):
        with torch.no_grad():
            _, q = self.uhm_action_value(nxt)
            target = signal + self.gamma * (1 - terminal) * q
        _, _, q1, q2 = self.critic.predict(obs, action)
        loss = self.critic.loss(target, q1) + self.critic.loss(target, q2)
        self.critic_optim.zero_grad()
        loss.backward()
        self.critic_optim.step()
        return loss, {'critic_loss': loss.item(), 'target_mean': target.mean().item()}


class PolicyValueUHM(PolicyValueTD, UHMTargetMixin):
    """Reuse native flow, signal model, solver, schedule and target coefficients."""
    def __init__(self, *args, statistics, final=.8, steps=300000, **kwargs):
        super().__init__(*args, **kwargs)
        self.configure_uhm('fixed_policy', final, statistics, schedule_steps=steps)

    def cost_critic_loss(self, *batch):
        if not self.uhm_enabled:
            return super().cost_critic_loss(*batch)
        return self.uhm_critic_loss(*batch, cost=False)
