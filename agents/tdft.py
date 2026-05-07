import copy
from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import Actor, Value, VectorField


class TDFTAgent(flax.struct.PyTreeNode):
    """TDF agent based on ReBRAC.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()
    delta_observation_std: jnp.ndarray
    delta_observation_mean: jnp.ndarray
    observation_min: jnp.ndarray
    observation_max: jnp.ndarray
    reward_min: jnp.ndarray
    reward_max: jnp.ndarray

    def reward_loss(self, batch, grad_params):
        observations = batch['observations']
        rewards = batch['rewards']

        if self.config['encoder'] is not None:
            observations = self.network.select('critic_vf_encoder')(observations)

        reward_preds = self.network.select('reward')(
            observations, params=grad_params,
        )

        reward_loss = jnp.square(reward_preds - rewards).mean()

        return reward_loss, {
            'reward_loss': reward_loss
        }

    def critic_flow_loss(self, batch, progress, grad_params, rng):
        """Compute the flow occupancy loss."""

        batch_size = batch['observations'].shape[0]
        obs_size = batch['observations'].shape[1]
        observations = batch['observations']
        actions = batch['actions']
        next_observations = batch['next_observations']
        rewards = batch['rewards']

        h_init = 1 / (1 - self.config['tdlambda_init'] * self.config['discount'])
        h_final = 1 / (1 - self.config['tdlambda_final'] * self.config['discount'])
        h = h_init + progress * (h_final - h_init)
        discount_model = 1 - 1 / h
        discount_mve = self.config['discount']

        if self.config['encoder'] is not None:
            target_observations = self.network.select('target_critic_vf_encoder')(observations)
            observations = self.network.select('critic_vf_encoder')(observations, params=grad_params)
            next_observations = self.network.select('target_critic_vf_encoder')(next_observations)
        else:
            target_observations = observations

        # TD^2 flow matching for occupancy models
        rng, time_rng, current_noise_rng, future_noise_rng, action_rng, bm_rng = jax.random.split(rng, 6)
        times = jax.random.uniform(time_rng, shape=(batch_size,), dtype=observations.dtype)
        current_noises = jax.random.normal(current_noise_rng, shape=(batch_size, obs_size+1), dtype=observations.dtype)
        current_target = (jnp.zeros_like(target_observations) - self.delta_observation_mean) / self.delta_observation_std
        current_target = jnp.pad(current_target, ((0, 0), (0, 1)), mode='constant', constant_values=1) # mask padding
        current_vf_pred = self.network.select('critic_vf')(
            times[..., None] * current_target + (1 - times[..., None]) * current_noises,
            times,
            observations, actions, latents=None,
            params=grad_params,
        )
        # stop gradient for the image encoder
        current_flow_matching_loss = jnp.square(
           (current_target - current_noises) - current_vf_pred).mean(axis=-1)

        future_noises = jax.random.normal(future_noise_rng, shape=(batch_size, obs_size+1), dtype=observations.dtype)
        next_actions_pi = self.sample_actions(next_observations, seed=action_rng, use_target_network=True, encoded=True)
        bm_mask = jax.random.bernoulli(bm_rng, p=self.config['bm_ratio'], shape=(batch_size, 1))
        next_actions = jnp.where(bm_mask, batch['next_actions'], next_actions_pi)
        future_target = self.compute_fwd_delta_obs(
            future_noises, next_observations, next_actions, latents=None, use_target_network=True,
        )
        future_target = future_target.at[:, :-1].set(
            future_target[:, :-1] * batch['masks'][:, None] + (next_observations - target_observations - self.delta_observation_mean) / self.delta_observation_std
        )
        masks = (jnp.abs(future_target[:, -1] + 1.0) > 0.05) * batch['masks']
        future_target = future_target.at[:, -1].set(jnp.where(masks==0.0, -1.0, masks)) 
        future_vf_pred = self.network.select('critic_vf')(
            times[..., None] * future_target + (1 - times[..., None]) * future_noises,
            times,
            observations, actions, latents=None,
            params=grad_params,
        )
        future_flow_matching_loss = jnp.square((future_target - future_noises) - future_vf_pred).mean(axis=-1)

        flow_matching_loss = ((1 - discount_model) * current_flow_matching_loss
                              + discount_model * future_flow_matching_loss).mean()
        flow_goals = target_observations + (self.delta_observation_mean + self.delta_observation_std * future_target[:, :-1])
        if self.config['clip_flow_goals']:
            flow_goals = jnp.clip(flow_goals, self.observation_min, self.observation_max)


        flow_matching_info = {
            'flow_matching_loss': flow_matching_loss,
            'flow_future_obs_max': flow_goals.max(),
            'flow_future_obs_min': flow_goals.min(),
            'flow_future_obs_max': flow_goals.max(),
            'flow_future_obs_min': flow_goals.min(),
            'current_flow_matching_loss': current_flow_matching_loss.mean(),
            'future_flow_matching_loss': future_flow_matching_loss.mean(),
            'discount_model': discount_model,
        }

        ### q learning
        future_rewards = self.network.select('reward')(flow_goals)
        flow_actions = self.sample_actions(flow_goals, seed=action_rng, use_target_network=True, encoded=True)
        future_qs = self.network.select('target_critic')(flow_goals, flow_actions)
        future_qs = jnp.clip(
            future_qs, 
            self.reward_min/(1-self.config['discount']),
            self.reward_max/(1-self.config['discount'])
        )
        if self.config['agg'] == 'none':
            future_q = future_qs
        elif self.config['agg'] == 'min':
            future_q = future_qs.min(axis=0)
        elif self.config['agg'] == 'mean':
            future_q = future_qs.mean(axis=0)
        else:
            raise NotImplementedError
        target_q = rewards + masks * (
            (1 / (1 - discount_model))
            * discount_model * future_rewards
            + ((discount_mve - discount_model) / (1 - discount_model))
            * future_q
        )
        qs = self.network.select('critic')(observations, actions, params=grad_params)
        critic_loss = jnp.square(target_q - qs).mean()

        # For logging
        q = jnp.min(qs, axis=0)

        critic_info = {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
            'future_reward_mean': future_rewards.mean(),
            'future_v_mean': future_qs.mean(),
        }

        return flow_matching_loss + critic_loss, critic_info, flow_matching_info

    def actor_loss(self, batch, grad_params, rng):
        """Compute the ReBRAC actor loss."""
        observations = batch['observations']

        if self.config['encoder'] is not None:
            observations = self.network.select('critic_vf_encoder')(observations)

        dist = self.network.select('actor')(observations, params=grad_params)
        actions = dist.mode()

        # Q loss.
        qs = self.network.select('critic')(observations, actions=actions)
        q = jnp.min(qs, axis=0)

        # BC loss.
        mse = jnp.square(actions - batch['actions']).sum(axis=-1)

        # Normalize Q values by the absolute mean to make the loss scale invariant.
        lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
        actor_loss = -(lam * q).mean()
        bc_loss = (self.config['alpha_actor'] * mse).mean()

        total_loss = actor_loss + bc_loss

        if self.config['tanh_squash']:
            action_std = dist._distribution.stddev()
        else:
            action_std = dist.stddev().mean()

        return total_loss, {
            'total_loss': total_loss,
            'actor_loss': actor_loss,
            'bc_loss': bc_loss,
            'std': action_std.mean(),
            'mse': mse.mean(),
        }

    def compute_fwd_delta_obs(self, noises, observations, actions, latents,
                               init_times=None, end_times=None,
                               use_target_network=False):
        if use_target_network:
            module_name = 'target_critic_vf'
        else:
            module_name = 'critic_vf'

        noisy_goals = noises
        if init_times is None:
            init_times = jnp.zeros(noisy_goals.shape[:-1], dtype=noisy_goals.dtype)
        if end_times is None:
            end_times = jnp.ones(noisy_goals.shape[:-1], dtype=noisy_goals.dtype)
        step_size = (end_times - init_times) / self.config['num_flow_steps']

        def body_fn(carry, i):
            """
            carry: (noisy_goals, )
            i: current step index
            """
            (noisy_goals, ) = carry

            times = i * step_size + init_times
            vf = self.network.select(module_name)(
                noisy_goals, times, observations, actions, latents)
            if self.config['solver'] == 'euler':
                new_noisy_goals = noisy_goals + vf * jnp.expand_dims(step_size, axis=-1)
            elif self.config['solver'] == 'midpoint':
                mid_goals = noisy_goals + 0.5 * vf * jnp.expand_dims(step_size, axis=-1)
                vf_mid = self.network.select(module_name)(
                    mid_goals, times + 0.5 * step_size, observations, actions, latents)
                new_noisy_goals = noisy_goals + vf_mid * jnp.expand_dims(step_size, axis=-1)
            else:
                raise NotImplementedError

            return (new_noisy_goals,), None

        # Use lax.scan to iterate over num_flow_steps
        (noisy_goals,), _ = jax.lax.scan(
            body_fn, (noisy_goals,), jnp.arange(self.config['num_flow_steps']))

        return noisy_goals

    @partial(jax.jit, static_argnames=('full_update',))
    def total_loss(self, batch, grad_params, full_update=True, progress=1.0, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, critic_rng, flow_occupancy_rng, actor_rng = jax.random.split(
            rng, 4)

        reward_loss, reward_info = self.reward_loss(batch, grad_params)
        for k, v in reward_info.items():
            info[f'reward/{k}'] = v

        # critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        # for k, v in critic_info.items():
        #     info[f'critic/{k}'] = v

        critic_flow_loss, critic_info, flow_occupancy_info = self.critic_flow_loss(
            batch, progress, grad_params, flow_occupancy_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v
        for k, v in flow_occupancy_info.items():
            info[f'flow_occupancy/{k}'] = v

        if full_update:
            # Update the actor.
            actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
            for k, v in actor_info.items():
                info[f'actor/{k}'] = v
        else:
            # Skip actor update.
            actor_loss = 0.0

        loss = reward_loss + critic_flow_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @partial(jax.jit, static_argnames=('full_update'))
    def update(self, batch, full_update=True, progress=1.0):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, full_update, progress, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        if full_update:
            # Update the target networks only when `full_update` is True.
            if self.config['encoder'] is not None:
                self.target_update(new_network, 'critic_vf_encoder')
            self.target_update(new_network, 'critic')
            self.target_update(new_network, 'critic_vf')
            self.target_update(new_network, 'actor')

        return self.replace(network=new_network, rng=new_rng), info
    
    @partial(jax.jit, static_argnames=('use_target_network','encoded'))
    def sample_actions(
        self,
        observations,
        seed=None,
        temperature=1.0,
        use_target_network=False,
        encoded=False,
    ):
        """Sample actions from the actor."""
        if use_target_network:
            module_name = 'target_actor'
        else:
            module_name = 'actor'
        if not encoded and self.config['encoder'] is not None:
            observations = self.network.select('critic_vf_encoder')(observations)
        dist = self.network.select(module_name)(observations, temperature=temperature)
        actions = dist.mode()
        noise = jnp.clip(
            (jax.random.normal(seed, actions.shape) * self.config['actor_noise'] * temperature),
            -self.config['actor_noise_clip'],
            self.config['actor_noise_clip'],
        )
        actions = jnp.clip(actions + noise, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
        dataset,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng, time_rng = jax.random.split(rng, 3)


        ex_orig_observations = ex_observations
        ex_times = ex_actions[..., 0]
        ex_latents = None
        obs_dim = ex_observations.shape[-1]
        action_dim = ex_actions.shape[-1]
        action_dtype = ex_actions.dtype

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            if 'mlp_hidden_dims' in encoder_module.keywords:
                obs_dim = encoder_module.keywords['mlp_hidden_dims'][-1]
            else:
                obs_dim = encoder_modules['impala'].mlp_hidden_dims[-1]
            rng, obs_rng = jax.random.split(rng, 2)
            ex_observations = jax.random.normal(
                obs_rng, shape=(ex_observations.shape[0], obs_dim), dtype=action_dtype)

            # encoders['critic'] = encoder_module()
            encoders['critic_vf'] = encoder_module()
            # encoders['actor'] = encoder_module()

        # Define value and actor networks.
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
            num_ensembles=2,
            # encoder=encoders.get('critic'),
        )
        critic_vf_def = VectorField(
            vector_dim=obs_dim + 1,
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
        )

        actor_def = Actor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            tanh_squash=config['tanh_squash'],
            state_dependent_std=False,
            const_std=True,
            final_fc_init_scale=config['actor_fc_scale'],
            # encoder=encoders.get('actor'),
        )
        reward_def = Value(
            hidden_dims=config['reward_hidden_dims'],
            layer_norm=config['reward_layer_norm'],
            num_ensembles=1,
        )

        network_info = dict(
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            critic_vf=(critic_vf_def, (
                jnp.pad(ex_observations, ((0, 0), (0, 1)), mode='constant', constant_values=1), 
                ex_times, ex_observations, ex_actions, ex_latents)),
            target_critic_vf=(copy.deepcopy(critic_vf_def), (
                jnp.pad(ex_observations, ((0, 0), (0, 1)), mode='constant', constant_values=1), 
                ex_times, ex_observations, ex_actions, ex_latents)),
            actor=(actor_def, (ex_observations,)),
            target_actor=(copy.deepcopy(actor_def), (ex_observations,)),
            reward=(reward_def, (ex_observations,)),
        )
        if config['encoder'] is not None:
            network_info['critic_vf_encoder'] = (
                encoders.get('critic_vf'), (ex_orig_observations,))
            network_info['target_critic_vf_encoder'] = (
                copy.deepcopy(encoders.get('critic_vf')), (ex_orig_observations,))

        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        if config['encoder'] is not None:
            params['modules_target_critic_vf_encoder'] = params['modules_critic_vf_encoder']
        params['modules_target_critic'] = params['modules_critic']
        params['modules_target_critic_vf'] = params['modules_critic_vf']
        params['modules_target_actor'] = params['modules_actor']

        # Initialize observation and reward statistics.
        if config['encoder'] is not None:
            # observation_var = jnp.ones_like(ex_observations)
            # observation_mean = jnp.zeros_like(ex_observations)
            observation_min = -jnp.inf * jnp.ones_like(ex_observations)
            observation_max = jnp.inf * jnp.ones_like(ex_observations)
            delta_observation_mean = jnp.zeros_like(ex_observations)
            delta_observation_std = jnp.ones_like(ex_observations)
        else:
            # observation_var = dataset['observations'].var(axis=0)
            # observation_mean = dataset['observations'].mean(axis=0)
            observation_min = dataset['observations'].min(axis=0)
            observation_max = dataset['observations'].max(axis=0)
            delta_observation_mean = (dataset['next_observations'] - dataset['observations']).mean(axis=0)
            delta_observation_std = (dataset['next_observations'] - dataset['observations']).std(axis=0)
        reward_min = dataset['rewards'].min(axis=0)
        reward_max = dataset['rewards'].max(axis=0)

        return cls(rng, network=network, config=flax.core.FrozenDict(**config),
                   delta_observation_std=delta_observation_std,
                   delta_observation_mean=delta_observation_mean,
                   observation_min=observation_min,
                   observation_max=observation_max,
                   reward_min=reward_min,
                   reward_max=reward_max)


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='tdft',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=256,  # Batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Value network hidden dimensions.
            reward_hidden_dims=(512, 512, 512, 512),  # Reward network hidden dimensions.
            value_layer_norm=True,  # Whether to use layer normalization for the critic.
            actor_layer_norm=False,  # Whether to use layer normalization for the actor.
            reward_layer_norm=True,  # Whether to use layer normalization for the reward.
            discount=0.99,  # Discount factor for value.
            tau=0.005,  # Target network update rate.
            clip_flow_goals=True,  # Whether to clip the flow goals.
            num_flow_steps=5,  # Number of flow integration steps.
            solver='midpoint',  # ODE solver for flow integration ('euler' or 'midpoint').
            model='coupled', # TD flow type ('coupled', 'square')
            agg='min', # Aggregation method for ensembled critic ('none', 'min', 'mean')
            tdlambda_init=0.0,   # lambda for TD(lambda). Discount factor for model is tdlambda * discount.
            tdlambda_final=0.8,   # lambda for TD(lambda). Discount factor for model is tdlambda * discount.
            tanh_squash=True,  # Whether to squash actions with tanh.
            actor_fc_scale=0.01,  # Final layer initialization scale for actor.
            alpha_actor=0.0,  # Actor BC coefficient.
            actor_freq=2,  # Actor update frequency.
            actor_noise=0.2,  # Actor noise scale.
            actor_noise_clip=0.5,  # Actor noise clipping threshold.
            bm_ratio=0.0, # Behavior mixing ratio
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
        )
    )
    return config