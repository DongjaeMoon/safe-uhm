"""Minimal safety-cost extension of the original reward-only UHM agent."""

import copy
from functools import partial

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from agents.uhm import UHMAgent, get_config as get_uhm_config
from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState
from utils.networks import Actor, Value, VectorField


def cost_uhm_target(immediate_costs, masks, model_coefficient,
                    future_costs, q_coefficient, future_cost_q):
    """UHM-native target with an explicit final cost-channel dimension."""
    return immediate_costs + masks[:, None] * (
        model_coefficient[:, None] * future_costs
        + q_coefficient[:, None] * future_cost_q)


def lagrange_multipliers(unconstrained_parameters):
    """Map unconstrained dual parameters to nonnegative multipliers."""
    return jax.nn.softplus(unconstrained_parameters)


def normalized_constraint(cost_q, thresholds):
    """Dimensionless ReLU constraint used by the Safe-UHM actor."""
    thresholds = jnp.asarray(thresholds)
    return jax.nn.relu(cost_q - thresholds) / jnp.maximum(thresholds, 1e-8)


def dual_loss(unconstrained_parameters, signed_normalized_violation):
    """Negative dual objective; minimizing it performs multiplier ascent."""
    multipliers = lagrange_multipliers(unconstrained_parameters)
    violation = jax.lax.stop_gradient(signed_normalized_violation)
    return -jnp.sum(multipliers * violation)


class SafeUHMAgent(UHMAgent):
    """Original UHM plus an immediate-cost model and twin cost critic."""

    cost_min: jnp.ndarray
    cost_max: jnp.ndarray
    unconstrained_lagrange: jnp.ndarray
    lagrange_opt_state: object

    # Cost model
    def cost_model_loss(self, batch, grad_params):
        predictions = self.network.select('cost_model')(
            batch['observations'], batch['actions'], params=grad_params)
        loss = jnp.square(predictions - batch['costs']).mean()
        return loss, {'cost_model_loss': loss}

    def critic_flow_loss(self, batch, progress, grad_params, rng):
        """Original UHM reward path with a parallel UHM-native cost target."""
        batch_size = batch['observations'].shape[0]
        obs_size = batch['observations'].shape[1]
        observations = batch['observations']
        actions = batch['actions']
        next_observations = batch['next_observations']
        rewards = batch['rewards']

        h_init = 1 / (1 - self.config['tdlambda_init'])
        h_final = 1 / (1 - self.config['tdlambda_final'])
        h = h_init + progress * (h_final - h_init)
        winsor_limit = jnp.ceil(
            jnp.log(self.config['winsor'])
            / jnp.log(1 - 1 / h + 1e-8)).astype(jnp.int32)
        discount_model = self.config['discount'] * (1 - 1 / h)
        discount_mve = self.config['discount']

        if self.config['encoder'] is not None:
            target_observations = self.network.select(
                'target_critic_vf_encoder')(observations)
            observations = self.network.select('critic_vf_encoder')(
                observations, params=grad_params)
            next_observations = self.network.select(
                'target_critic_vf_encoder')(next_observations)
        else:
            target_observations = observations

        rng, time_rng, future_noise_rng, action_rng, mdp_time_rng, bm_rng = (
            jax.random.split(rng, 6))
        times = jax.random.uniform(
            time_rng, shape=(batch_size,), dtype=observations.dtype)
        future_noises = jax.random.normal(
            future_noise_rng, shape=(batch_size, obs_size + 1),
            dtype=observations.dtype)
        next_actions_pi = self.sample_actions(
            next_observations, seed=action_rng, use_target_network=True,
            encoded=True)
        bm_mask = jax.random.bernoulli(
            bm_rng, p=self.config['bm_ratio'], shape=(batch_size, 1))
        next_actions = jnp.where(
            bm_mask, batch['next_actions'], next_actions_pi)
        mdp_n = jax.random.geometric(
            mdp_time_rng, 1 - discount_model, shape=(batch_size, 1))
        mdp_n = jnp.clip(mdp_n, 1, winsor_limit)
        n1th_power = self.config['tdlambda_final'] ** (mdp_n - 1)
        nth_power = self.config['tdlambda_final'] ** mdp_n
        future_target = self.compute_fwd_delta_obs(
            future_noises, next_observations, next_actions,
            mdp_times=n1th_power, use_target_network=True)
        target_masks = jnp.where(
            mdp_n[:, 0] <= 1, 0.0, batch['masks'])
        future_target = future_target.at[:, :-1].set(
            future_target[:, :-1] * target_masks[:, None]
            + (next_observations - target_observations
               - self.delta_observation_mean) / self.delta_observation_std)
        masks = jnp.where(
            mdp_n[:, 0] <= 1,
            batch['masks'],
            (jnp.abs(future_target[:, -1] + 1.0) > 0.05)
            * batch['masks'])
        future_target = future_target.at[:, -1].set(
            jnp.where(masks == 0.0, -1.0, masks))
        future_vf_pred = self.network.select('critic_vf')(
            times[..., None] * future_target
            + (1 - times[..., None]) * future_noises,
            times, observations, actions, mdp_times=nth_power,
            params=grad_params)
        future_flow_matching_loss = jnp.square(
            (future_target - future_noises) - future_vf_pred).mean(axis=-1)
        flow_matching_loss = future_flow_matching_loss.mean()
        flow_goals = target_observations + (
            self.delta_observation_mean
            + self.delta_observation_std * future_target[:, :-1])
        if self.config['clip_flow_goals']:
            flow_goals = jnp.clip(
                flow_goals, self.observation_min, self.observation_max)

        flow_matching_info = {
            'flow_matching_loss': flow_matching_loss,
            'flow_future_obs_max': flow_goals.max(),
            'flow_future_obs_min': flow_goals.min(),
            'future_flow_matching_loss': future_flow_matching_loss.mean(),
        }

        # Original reward UHM target: twin-min remains unchanged.
        future_rewards = self.network.select('reward')(flow_goals)
        flow_actions = self.sample_actions(
            flow_goals, seed=action_rng, use_target_network=True,
            encoded=True)
        future_qs = self.network.select('target_critic')(
            flow_goals, flow_actions)
        future_qs = jnp.clip(
            future_qs,
            self.reward_min / (1 - self.config['discount']),
            self.reward_max / (1 - self.config['discount']))
        if self.config['agg'] == 'none':
            future_q = future_qs
        elif self.config['agg'] == 'min':
            future_q = future_qs.min(axis=0)
        elif self.config['agg'] == 'mean':
            future_q = future_qs.mean(axis=0)
        else:
            raise NotImplementedError
        model_coefficient = jnp.where(
            mdp_n[:, 0] < winsor_limit,
            discount_model / (1 - discount_model), 0)
        q_coefficient = jnp.where(
            mdp_n[:, 0] < winsor_limit,
            (discount_mve - discount_model) / (1 - discount_model),
            discount_mve)
        target_q = rewards + masks * (
            model_coefficient * future_rewards + q_coefficient * future_q)
        qs = self.network.select('critic')(
            observations, actions, params=grad_params)
        critic_loss = jnp.square(target_q - qs).mean()

        # UHM-native cost critic target
        # Same future state, action, mask, and coefficients as reward UHM.
        future_costs = self.network.select('cost_model')(
            flow_goals, flow_actions)
        future_cost_qs = self.network.select('target_cost_critic')(
            flow_goals, flow_actions)
        future_cost_qs = jnp.clip(
            future_cost_qs,
            self.cost_min / (1 - self.config['discount']),
            self.cost_max / (1 - self.config['discount']))
        future_cost_q = future_cost_qs.max(axis=0)
        target_cost_q = cost_uhm_target(
            batch['costs'], masks, model_coefficient, future_costs,
            q_coefficient, future_cost_q)
        cost_qs = self.network.select('cost_critic')(
            observations, actions, params=grad_params)
        cost_critic_loss = jnp.square(target_cost_q - cost_qs).mean()

        q = jnp.min(qs, axis=0)
        critic_info = {
            'critic_loss': critic_loss,
            'cost_critic_loss': cost_critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
            'future_reward_mean': future_rewards.mean(),
            'future_v_mean': future_qs.mean(),
            'future_cost_mean': future_costs.mean(),
            'future_cost_v_mean': future_cost_qs.mean(),
            'lambda': discount_model / discount_mve,
            'winsor_limit': winsor_limit,
        }
        return (flow_matching_loss + critic_loss + cost_critic_loss,
                critic_info, flow_matching_info)

    # Constrained actor
    def actor_loss(self, batch, grad_params, rng):
        """Original reward/BC objective plus the normalized safety constraint."""
        del rng
        observations = batch['observations']
        if self.config['encoder'] is not None:
            observations = self.network.select('critic_vf_encoder')(
                observations)
        distribution = self.network.select('actor')(
            observations, params=grad_params)
        actions = distribution.mode()

        reward_qs = self.network.select('critic')(
            observations, actions=actions)
        reward_q = reward_qs.min(axis=0)
        reward_scale = jax.lax.stop_gradient(
            1 / jnp.maximum(jnp.abs(reward_q).mean(), 1e-8))
        reward_loss = -(reward_scale * reward_q).mean()
        behavior_mse = jnp.square(actions - batch['actions']).sum(axis=-1)
        bc_loss = (self.config['alpha_actor'] * behavior_mse).mean()

        cost_qs = self.network.select('cost_critic')(
            observations, actions=actions)
        cost_q = cost_qs.max(axis=0)
        constraint = normalized_constraint(
            cost_q, self.config['cost_thresholds'])
        multipliers = jax.lax.stop_gradient(
            lagrange_multipliers(self.unconstrained_lagrange))
        safety_loss = jnp.sum(
            constraint * multipliers[None, :], axis=-1).mean()
        total_loss = reward_loss + bc_loss + safety_loss

        if self.config['tanh_squash']:
            action_std = distribution._distribution.stddev()
        else:
            action_std = distribution.stddev()
        return total_loss, {
            'total_loss': total_loss,
            'actor_loss': reward_loss,
            'bc_loss': bc_loss,
            'cost_constraint_term': safety_loss,
            'predicted_cost': cost_q.mean(axis=0),
            'lagrange_multiplier': multipliers,
            'std': action_std.mean(),
            'mse': behavior_mse.mean(),
        }

    # Lagrange multiplier update
    def lagrange_update(self, batch):
        """Update lambda from signed violations while holding the critic fixed."""
        observations = batch['observations']
        if self.config['encoder'] is not None:
            observations = self.network.select('critic_vf_encoder')(
                observations)
        actions = self.network.select('actor')(
            observations).mode()
        cost_q = self.network.select('cost_critic')(
            observations, actions).max(axis=0)
        thresholds = jnp.asarray(self.config['cost_thresholds'])
        signed_violation = jax.lax.stop_gradient(
            ((cost_q - thresholds) / jnp.maximum(thresholds, 1e-8))
            .mean(axis=0))
        gradients = jax.grad(dual_loss)(
            self.unconstrained_lagrange, signed_violation)
        optimizer = optax.adam(self.config['lagrange_lr'])
        updates, opt_state = optimizer.update(
            gradients, self.lagrange_opt_state,
            self.unconstrained_lagrange)
        parameters = optax.apply_updates(
            self.unconstrained_lagrange, updates)
        return parameters, opt_state, {
            'lagrange/signed_normalized_violation': signed_violation,
            'lagrange/multiplier': lagrange_multipliers(parameters),
        }

    @partial(jax.jit, static_argnames=('full_update',))
    def total_loss(self, batch, grad_params, full_update=True, progress=1.0,
                   rng=None):
        info = {}
        rng = rng if rng is not None else self.rng
        _, _, flow_rng, actor_rng = jax.random.split(rng, 4)

        reward_loss, reward_info = self.reward_loss(batch, grad_params)
        info.update({'reward/' + k: v for k, v in reward_info.items()})
        cost_model_loss, cost_model_info = self.cost_model_loss(
            batch, grad_params)
        info.update({'cost_model/' + k: v
                     for k, v in cost_model_info.items()})
        critic_flow_loss, critic_info, flow_info = self.critic_flow_loss(
            batch, progress, grad_params, flow_rng)
        info.update({'critic/' + k: v for k, v in critic_info.items()})
        info.update({'flow_occupancy/' + k: v for k, v in flow_info.items()})
        if full_update:
            actor_loss, actor_info = self.actor_loss(
                batch, grad_params, actor_rng)
            info.update({'actor/' + k: v for k, v in actor_info.items()})
        else:
            actor_loss = 0.0
        return (reward_loss + cost_model_loss + critic_flow_loss + actor_loss,
                info)

    @partial(jax.jit, static_argnames=('full_update',))
    def update(self, batch, full_update=True, progress=1.0):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(
                batch, grad_params, full_update, progress, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        if full_update:
            if self.config['encoder'] is not None:
                self.target_update(new_network, 'critic_vf_encoder')
            for module_name in (
                    'critic', 'critic_vf', 'actor', 'cost_critic'):
                self.target_update(new_network, module_name)
        agent = self.replace(network=new_network, rng=new_rng)
        if full_update:
            parameters, opt_state, dual_info = agent.lagrange_update(batch)
            agent = agent.replace(
                unconstrained_lagrange=parameters,
                lagrange_opt_state=opt_state)
            info.update(dual_info)
        return agent, info

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config, dataset):
        cost_dim = int(config['cost_dim'])
        if dataset['costs'].ndim != 2 or dataset['costs'].shape[-1] != cost_dim:
            raise ValueError('costs must have shape [batch, cost_dim]')
        if len(config['cost_thresholds']) != cost_dim:
            raise ValueError('cost_thresholds must match cost_dim')
        rng = jax.random.PRNGKey(seed)
        rng, init_rng, _ = jax.random.split(rng, 3)
        ex_orig_observations = ex_observations
        ex_times = ex_actions[..., 0]
        ex_mdp_times = ex_actions[..., :1]
        obs_dim = ex_observations.shape[-1]
        action_dim = ex_actions.shape[-1]

        encoders = {}
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            if 'mlp_hidden_dims' in encoder_module.keywords:
                obs_dim = encoder_module.keywords['mlp_hidden_dims'][-1]
            else:
                obs_dim = encoder_modules['impala'].mlp_hidden_dims[-1]
            rng, obs_rng = jax.random.split(rng)
            ex_observations = jax.random.normal(
                obs_rng, (ex_observations.shape[0], obs_dim),
                dtype=ex_actions.dtype)
            encoders['critic_vf'] = encoder_module()

        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'], num_ensembles=2)
        critic_vf_def = VectorField(
            vector_dim=obs_dim + 1, hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'])
        actor_def = Actor(
            hidden_dims=config['actor_hidden_dims'], action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            tanh_squash=config['tanh_squash'], state_dependent_std=False,
            const_std=True, final_fc_init_scale=config['actor_fc_scale'])
        reward_def = Value(
            hidden_dims=config['reward_hidden_dims'],
            layer_norm=config['reward_layer_norm'], num_ensembles=1)
        cost_critic_def = Value(
            hidden_dims=config['cost_hidden_dims'], value_dim=cost_dim,
            preserve_value_dim=True, layer_norm=config['cost_layer_norm'],
            num_ensembles=2)
        cost_model_def = Value(
            hidden_dims=config['cost_hidden_dims'], value_dim=cost_dim,
            preserve_value_dim=True, layer_norm=config['cost_layer_norm'],
            num_ensembles=1)

        padded = jnp.pad(
            ex_observations, ((0, 0), (0, 1)), constant_values=1)
        network_info = {
            'critic': (critic_def, (ex_observations, ex_actions)),
            'target_critic': (
                copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            'critic_vf': (critic_vf_def, (
                padded, ex_times, ex_observations, ex_actions, ex_mdp_times)),
            'target_critic_vf': (copy.deepcopy(critic_vf_def), (
                padded, ex_times, ex_observations, ex_actions, ex_mdp_times)),
            'actor': (actor_def, (ex_observations,)),
            'target_actor': (copy.deepcopy(actor_def), (ex_observations,)),
            'reward': (reward_def, (ex_observations,)),
            'cost_critic': (
                cost_critic_def, (ex_observations, ex_actions)),
            'target_cost_critic': (
                copy.deepcopy(cost_critic_def),
                (ex_observations, ex_actions)),
            'cost_model': (
                cost_model_def, (ex_observations, ex_actions)),
        }
        if config['encoder'] is not None:
            network_info['critic_vf_encoder'] = (
                encoders['critic_vf'], (ex_orig_observations,))
            network_info['target_critic_vf_encoder'] = (
                copy.deepcopy(encoders['critic_vf']),
                (ex_orig_observations,))

        network_def = ModuleDict({k: v[0] for k, v in network_info.items()})
        network_params = network_def.init(
            init_rng, **{k: v[1] for k, v in network_info.items()})['params']
        network = TrainState.create(
            network_def, network_params, tx=optax.adam(config['lr']))
        params = network.params
        if config['encoder'] is not None:
            params['modules_target_critic_vf_encoder'] = (
                params['modules_critic_vf_encoder'])
        for name in ('critic', 'critic_vf', 'actor', 'cost_critic'):
            params['modules_target_' + name] = params['modules_' + name]

        if config['encoder'] is not None:
            observation_min = -jnp.inf * jnp.ones_like(ex_observations)
            observation_max = jnp.inf * jnp.ones_like(ex_observations)
            delta_mean = jnp.zeros_like(ex_observations)
            delta_std = jnp.ones_like(ex_observations)
        else:
            observation_min = dataset['observations'].min(axis=0)
            observation_max = dataset['observations'].max(axis=0)
            deltas = dataset['next_observations'] - dataset['observations']
            delta_mean = deltas.mean(axis=0)
            delta_std = deltas.std(axis=0)

        initial_multiplier = jnp.asarray(
            config['initial_lagrange_multiplier'], dtype=jnp.float32)
        initial_parameter = jnp.log(jnp.expm1(initial_multiplier))
        unconstrained_lagrange = jnp.full(
            (cost_dim,), initial_parameter, dtype=jnp.float32)
        lagrange_opt_state = optax.adam(
            config['lagrange_lr']).init(unconstrained_lagrange)

        return cls(
            rng=rng, network=network,
            config=flax.core.FrozenDict(**config),
            delta_observation_std=delta_std,
            delta_observation_mean=delta_mean,
            observation_min=observation_min,
            observation_max=observation_max,
            reward_min=dataset['rewards'].min(axis=0),
            reward_max=dataset['rewards'].max(axis=0),
            cost_min=dataset['costs'].min(axis=0),
            cost_max=dataset['costs'].max(axis=0),
            unconstrained_lagrange=unconstrained_lagrange,
            lagrange_opt_state=lagrange_opt_state)


def get_config():
    """Original UHM configuration plus cost-network dimensions."""
    original = get_uhm_config().to_dict()
    original.update({
        'agent_name': 'safe_uhm',
        'cost_dim': 1,
        'cost_hidden_dims': original['value_hidden_dims'],
        'cost_layer_norm': original['value_layer_norm'],
        'cost_thresholds': (1.0,),
        'lagrange_lr': 1e-4,
        'initial_lagrange_multiplier': 1e-2,
    })
    return ml_collections.ConfigDict(original)
