"""Frozen-policy UHM with one endpoint-composition correction.

Compare uhm_critic_loss with agents/osrl_uhm.py. The sole algorithm change adds
mu/sigma to the standardized remaining displacement before composing it with
the first transition. Original files, clipping, masks and optimizers are retained.
"""
import math
import torch
from agents.fixed_policy_value import PolicyValueUHM
from agents.osrl_uhm import horizon_parameters, backup_coefficients


class PolicyValueConsistent(PolicyValueUHM):
    def uhm_critic_loss(self, obs, next_obs, actions, signal, done, cost=False):
        channel = int(cost)
        flow, target_flow = self.uhm_flows[channel], self.uhm_targets[channel]
        signal_model = self.uhm_signals[channel]
        delta, cap = horizon_parameters(self.uhm_final, self.uhm_step / self.uhm_schedule_steps,
                                        self.gamma, self.uhm_winsor)
        mask = torch.ones_like(done) if cost else 1 - done
        with torch.no_grad():
            shape = (len(obs), 1)
            if delta == 0:
                n = torch.ones(shape, device=obs.device)
            else:
                # Geometric support starts at one, winsorized exactly as UHM.
                u = torch.rand(shape, device=obs.device).clamp_min(1e-12)
                n = (torch.floor(torch.log(u) / math.log(delta)) + 1).clamp(1, cap)
            noise = torch.randn(len(obs), self.state_dim + 1, device=obs.device)
            next_action, _ = self.uhm_action_value(next_obs, cost)
            future = target_flow.sample(noise, next_obs, next_action,
                                       self.uhm_final ** (n - 1), self.uhm_flow_steps)
            use_future = (n[:, 0] > 1).float() * mask
            # Undo the remaining displacement's centering before addition.
            future[:, :-1] += self.uhm_delta_observation_mean / self.uhm_delta_observation_std
            future[:, :-1] = future[:, :-1] * use_future[:, None] + (
                next_obs - obs - self.uhm_delta_observation_mean) / self.uhm_delta_observation_std
            alive = torch.where(n[:, 0] <= 1, mask,
                                ((future[:, -1] + 1).abs() > .05).float() * mask)
            # OSRL cost backup is continuing, so cost flow never absorbs.
            if cost:
                alive = torch.ones_like(alive)
            future[:, -1] = torch.where(alive == 0, -torch.ones_like(alive), alive)
            endpoint = obs + self.uhm_delta_observation_mean + self.uhm_delta_observation_std * future[:, :-1]
            clipping_fraction = ((endpoint < self.uhm_observation_min) | (endpoint > self.uhm_observation_max)).float().mean()
            endpoint = torch.maximum(torch.minimum(endpoint, self.uhm_observation_max), self.uhm_observation_min)
            # No UHM Q clipping: preserve the original OSRL bootstrap operator.
            endpoint_action, endpoint_q = self.uhm_action_value(endpoint, cost)
            endpoint_signal = signal_model(torch.cat((endpoint, endpoint_action), dim=-1)).squeeze(-1)
            a, b = backup_coefficients(n[:, 0], delta, self.gamma, cap)
            backup = signal + alive * (a * endpoint_signal + b * endpoint_q)
        time = torch.rand(len(obs), 1, device=obs.device)
        pred = flow(time * future + (1 - time) * noise, time, obs, actions, self.uhm_final ** n)
        flow_loss = (pred - (future - noise)).square().mean()
        signal_loss = (signal_model(torch.cat((obs, actions), dim=-1)).squeeze(-1) - signal).square().mean()
        optim = self.uhm_optims[channel]
        optim.zero_grad()
        (flow_loss + signal_loss).backward()
        optim.step()
        self._soft_update(target_flow, flow, self.tau)
        critic = self.cost_critic if cost else self.critic
        critic_optim = self.cost_critic_optim if cost else self.critic_optim
        _, _, q1, q2 = critic.predict(obs, actions)
        loss = critic.loss(backup, q1) + critic.loss(backup, q2)
        critic_optim.zero_grad()
        loss.backward()
        critic_optim.step()
        key = 'cost_critic' if cost else 'critic'
        return loss, {f'loss/{key}_loss': loss.item(), f'uhm/{key}_flow': flow_loss.item(),
                      f'uhm/{key}_signal': signal_loss.item(), f'uhm/{key}_target': backup.mean().item(),
                      f'uhm/{key}_N_mean': n.float().mean().item(),
                      f'uhm/{key}_survival': alive.mean().item(),
                      f'uhm/{key}_clipping_fraction': clipping_fraction.item(),
                      'uhm/horizon_cap': cap, 'uhm/lambda': delta / self.gamma}
