"""UHM targets for the otherwise unchanged OSRL BCQ-Lag / BEAR-Lag.

Two flows are intentional: OSRL maximizes reward and cost backups over
different action candidates. Each flow follows its own backup-greedy action
selection, not necessarily the policy used at evaluation. No behavior mixing.
Lambda=0 never enters this module's loss path: the original OSRL methods run.
"""
import copy
import math

import torch
from torch import nn


def horizon_parameters(final, progress, gamma, winsor=.2):
    if not 0 <= final < 1 or not 0 < winsor < 1:
        raise ValueError('lambda must be in [0,1), winsor in (0,1)')
    h = 1 + min(max(progress, 0.), 1.) * (1 / (1 - final) - 1)
    lam = 1 - 1 / h
    # At lambda=0 the geometric distribution is a point mass at one.
    cap = 1 if lam == 0 else max(1, math.ceil(math.log(winsor) / math.log(lam)))
    return gamma * lam, cap


def backup_coefficients(n, delta, gamma, cap):
    interior = n < cap
    a = interior.to(torch.float32) * (delta / (1 - delta))
    b = torch.where(interior, (gamma - delta) / (1 - delta), gamma)
    return a, b


def mlp(input_dim, output_dim, hidden):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(input_dim, width), nn.GELU(), nn.LayerNorm(width)))
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class HorizonFlow(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = mlp(2 * obs_dim + act_dim + 3, obs_dim + 1, hidden)

    def forward(self, z, time, obs, action, horizon):
        return self.net(torch.cat((z, time, obs, action, horizon), dim=-1))

    @torch.no_grad()
    def sample(self, z, obs, action, horizon, steps):
        dt = 1. / steps
        for i in range(steps):
            time = torch.full_like(horizon, i * dt)
            v = self(z, time, obs, action, horizon)
            midpoint = z + .5 * dt * v
            z = z + dt * self(midpoint, time + .5 * dt, obs, action, horizon)
        return z


class UHMTargetMixin:
    uhm_enabled = False

    def configure_uhm(self, kind, final, statistics, hidden=(256, 256), lr=3e-4,
                      flow_steps=5, winsor=.2, schedule_steps=100000):
        horizon_parameters(final, 0, self.gamma, winsor)
        self.uhm_enabled = final > 0
        self.uhm_kind, self.uhm_final = kind, final
        self.uhm_step = 0
        self.uhm_schedule_steps = schedule_steps
        self.uhm_flow_steps, self.uhm_winsor = flow_steps, winsor
        if not self.uhm_enabled:
            return
        # Preserve baseline actor/critic initialization and random stream.
        devices = [] if str(self.device) == 'cpu' else [torch.device(self.device).index or 0]
        with torch.random.fork_rng(devices=devices):
            self.uhm_flows = nn.ModuleList([
                HorizonFlow(self.state_dim, self.action_dim, hidden) for _ in range(2)
            ]).to(self.device)
            self.uhm_targets = copy.deepcopy(self.uhm_flows)
            self.uhm_targets.requires_grad_(False)
            self.uhm_signals = nn.ModuleList([
                mlp(self.state_dim + self.action_dim, 1, hidden) for _ in range(2)
            ]).to(self.device)
        self.uhm_optims = [torch.optim.Adam(
            list(self.uhm_flows[i].parameters()) + list(self.uhm_signals[i].parameters()), lr=lr)
            for i in range(2)]
        for name in ('delta_observation_mean', 'delta_observation_std', 'observation_min', 'observation_max'):
            self.register_buffer('uhm_' + name, torch.as_tensor(statistics[name], dtype=torch.float32,
                                                              device=self.device))

    @torch.no_grad()
    def uhm_action_value(self, obs, cost):
        """Exactly the original mixed-twin, best-of-K target rule, plus argmax action."""
        repeated = torch.repeat_interleave(obs, self.sample_action_num, 0)
        if self.uhm_kind == 'bcq_lag':
            actions = self.actor_old(repeated, self.vae.decode(repeated))
        else:
            actions, _ = self.actor_old(repeated, False, True, False)
        critic = self.cost_critic_old if cost else self.critic_old
        q1, q2, _, _ = critic.predict(repeated, actions)
        values = self.lmbda * torch.minimum(q1, q2) + (1 - self.lmbda) * torch.maximum(q1, q2)
        values = values.reshape(len(obs), self.sample_action_num)
        value, index = values.max(dim=1)
        actions = actions.reshape(len(obs), self.sample_action_num, self.action_dim)
        return actions[torch.arange(len(obs), device=obs.device), index], value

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
