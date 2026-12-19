# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from .him_estimator import HIMEstimator, get_activation


class LidarTargetEncoder(nn.Module):
    """仅对地图卷积，固定桩顶坐标与单步落点直接传给策略。"""

    def __init__(self, channels, shape, latent, plan):
        super().__init__()
        self.plan = plan
        self.cnn = nn.Sequential(
            nn.Unflatten(1, (channels, *shape)),
            nn.Conv2d(channels, 16, 3, 2, 1), nn.ELU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(),
            nn.Flatten(), nn.Linear(64 * (shape[0] // 8) * (shape[1] // 8), latent - plan),
            nn.LayerNorm(latent - plan), nn.ELU(),
        )

    def forward(self, x):
        return torch.cat((self.cnn(x[:, :-self.plan]), x[:, -self.plan:]), dim=1)


class HIMActorCritic(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_one_step_obs: int,
        num_actions: int,
        actor_hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
        critic_hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
        estimator_encoder_hidden_dims: list[int] | tuple[int, ...] = (128, 64, 16),
        estimator_target_hidden_dims: list[int] | tuple[int, ...] = (128, 64),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        estimator_learning_rate: float = 1e-3,
        estimator_max_grad_norm: float = 10.0,
        estimator_num_prototypes: int = 32,
        estimator_temperature: float = 3.0,
        estimator_vel_slice: tuple[int, int] | None = None,
        estimator_target_slices: tuple[tuple[int, int], ...] | None = None,
        actor_current_frame: str = "first",
        terrain_scan_slice: tuple[int, int] | None = None,
        terrain_centers_slice: tuple[int, int] | None = None,
        terrain_plan_slice: tuple[int, int] | None = None,
        terrain_latent_dim: int = 32,
        terrain_map_shape: tuple[int, int] = (32, 20),
        terrain_center_count: int = 6,
        terrain_plan_dim: int = 12,
        terrain_channels: int = 1,
        **_: object,
    ):
        super().__init__()

        if num_actor_obs % num_one_step_obs != 0:
            raise ValueError(
                f"Actor observation dim {num_actor_obs} is not divisible by one-step dim {num_one_step_obs}."
            )

        self.history_size = num_actor_obs // num_one_step_obs
        self.num_actor_obs = num_actor_obs
        self.num_actions = num_actions
        self.num_one_step_obs = num_one_step_obs
        if actor_current_frame not in {"first", "last"}:
            raise ValueError(f"Unsupported actor_current_frame={actor_current_frame!r}.")
        self.actor_current_frame = actor_current_frame
        if estimator_vel_slice is None or estimator_target_slices is None:
            raise ValueError(
                "HIMActorCritic requires runner-injected estimator_vel_slice and "
                "estimator_target_slices derived from the live observation layout."
            )
        self.vel_slice = tuple(estimator_vel_slice)
        self.target_slices = tuple(tuple(part) for part in estimator_target_slices)
        for name, obs_slice, upper in (
            ("estimator_vel_slice", self.vel_slice, num_critic_obs),
            *(("estimator_target_slices", part, num_critic_obs) for part in self.target_slices),
        ):
            if len(obs_slice) != 2 or not (0 <= obs_slice[0] < obs_slice[1] <= upper):
                raise ValueError(f"Invalid {name}={obs_slice} for critic observation dim {upper}.")
        self.num_velocity_features = self.vel_slice[1] - self.vel_slice[0]
        self.num_latent = int(estimator_encoder_hidden_dims[-1])
        activation_layer = get_activation(activation)
        self.terrain_scan_slice = None if terrain_scan_slice is None else tuple(terrain_scan_slice)
        self.terrain_centers_slice = None if terrain_centers_slice is None else tuple(terrain_centers_slice)
        self.terrain_plan_slice = None if terrain_plan_slice is None else tuple(terrain_plan_slice)
        self.terrain_latent_dim = int(terrain_latent_dim) if self.terrain_scan_slice is not None else 0
        self.terrain_plan_dim = int(terrain_plan_dim) if self.terrain_scan_slice is not None else 0
        if self.terrain_scan_slice is not None:
            start, stop = self.terrain_scan_slice
            if (not (0 <= start < stop <= num_critic_obs)
                    or self.terrain_centers_slice is None or self.terrain_plan_slice is None):
                raise ValueError(f"Invalid terrain_scan_slice={self.terrain_scan_slice} for critic dim {num_critic_obs}.")
            self.terrain_map_shape = tuple(terrain_map_shape)
            self.terrain_center_count = terrain_center_count
            scan_dim = stop - start
            center_start, center_stop = self.terrain_centers_slice
            plan_start, plan_stop = self.terrain_plan_slice
            if (scan_dim != terrain_channels * self.terrain_map_shape[0] * self.terrain_map_shape[1]
                    or center_stop - center_start != terrain_center_count * 3
                    or plan_stop - plan_start != self.terrain_plan_dim):
                raise ValueError("教师观测宽度必须符合局部高程、桩中心和足端计划的配置。")
            self.terrain_channels = terrain_channels
            self.terrain_encoder = LidarTargetEncoder(
                terrain_channels, self.terrain_map_shape, self.terrain_latent_dim, 3 * terrain_center_count + self.terrain_plan_dim
            ) if terrain_channels > 1 else nn.Sequential(
                nn.Linear(scan_dim + terrain_center_count * 3 + self.terrain_plan_dim, 128), activation_layer,
                nn.Linear(128, self.terrain_latent_dim), activation_layer,
            )
        else:
            self.terrain_encoder = None

        self.estimator = HIMEstimator(
            temporal_steps=self.history_size,
            num_one_step_obs=num_one_step_obs,
            vel_slice=self.vel_slice,
            target_slices=self.target_slices,
            enc_hidden_dims=estimator_encoder_hidden_dims,
            tar_hidden_dims=estimator_target_hidden_dims,
            activation=activation,
            learning_rate=estimator_learning_rate,
            max_grad_norm=estimator_max_grad_norm,
            num_prototypes=estimator_num_prototypes,
            temperature=estimator_temperature,
        )

        actor_layers: list[nn.Module] = []
        actor_input_dim = num_one_step_obs + self.num_velocity_features + self.num_latent + self.terrain_latent_dim
        actor_layers.extend([nn.Linear(actor_input_dim, actor_hidden_dims[0]), activation_layer])
        for idx, hidden_dim in enumerate(actor_hidden_dims):
            if idx == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(hidden_dim, num_actions))
            else:
                actor_layers.extend([nn.Linear(hidden_dim, actor_hidden_dims[idx + 1]), activation_layer])
        self.actor = nn.Sequential(*actor_layers)

        self.compact_terrain = terrain_channels > 1
        if self.compact_terrain:
            if stop != center_start or center_stop != plan_start or plan_stop != num_critic_obs:
                raise ValueError("雷达图、桩顶坐标和单步目标必须连续排列在本体观测后")
            num_critic_obs = start + self.terrain_latent_dim
        critic_layers: list[nn.Module] = []
        critic_layers.extend([nn.Linear(num_critic_obs, critic_hidden_dims[0]), activation_layer])
        for idx, hidden_dim in enumerate(critic_hidden_dims):
            if idx == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(hidden_dim, 1))
            else:
                critic_layers.extend([nn.Linear(hidden_dim, critic_hidden_dims[idx + 1]), activation_layer])
        self.critic = nn.Sequential(*critic_layers)
        self.register_buffer("value_mean", torch.zeros(1))
        self.register_buffer("value_var", torch.ones(1))
        self.register_buffer("value_count", torch.tensor(1.0e-4))

        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution: Normal | None = None
        Normal.set_default_validate_args = False

    @property
    def action_mean(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("Action distribution is not initialized.")
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("Action distribution is not initialized.")
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("Action distribution is not initialized.")
        return self.distribution.entropy().sum(dim=-1)

    def reset(self, dones: torch.Tensor | None = None):
        del dones

    def update_distribution(self, obs_history: torch.Tensor, critic_observations: torch.Tensor | None = None):
        with torch.no_grad():
            pred_vel, latent = self.estimator(obs_history)
        actor_input = self._actor_input(obs_history, pred_vel, latent, critic_observations)
        mean = self.actor(actor_input)
        sigma = mean * 0.0 + self.std
        self.distribution = Normal(mean, sigma)

    def act(self, obs_history: torch.Tensor | None = None,
            critic_observations: torch.Tensor | None = None, **_: object) -> torch.Tensor:
        if obs_history is None:
            raise ValueError("HIM actor requires observation history.")
        self.update_distribution(obs_history, critic_observations)
        return self.distribution.sample()

    def act_inference(self, obs_history: torch.Tensor, observations: torch.Tensor | None = None) -> torch.Tensor:
        pred_vel, latent = self.estimator(obs_history)
        return self.actor(self._actor_input(obs_history, pred_vel, latent, observations))

    def _actor_input(self, obs_history, pred_vel, latent, critic_observations):
        inputs = [self._current_frame(obs_history), pred_vel, latent]
        if self.terrain_encoder is not None:
            if critic_observations is None:
                raise ValueError("Terrain-aware HIM actor requires critic observations with the teacher scan.")
            start, stop = self.terrain_scan_slice
            center_start, center_stop = self.terrain_centers_slice
            plan_start, plan_stop = self.terrain_plan_slice
            terrain = torch.cat((critic_observations[:, start:stop],
                                 critic_observations[:, center_start:center_stop],
                                 critic_observations[:, plan_start:plan_stop]), dim=-1)
            inputs.append(self.terrain_encoder(terrain))
        return torch.cat(inputs, dim=-1)

    def _current_frame(self, obs_history: torch.Tensor) -> torch.Tensor:
        if self.actor_current_frame == "last":
            return obs_history[:, -self.num_one_step_obs :]
        return obs_history[:, : self.num_one_step_obs]

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("Action distribution is not initialized.")
        return self.distribution.log_prob(actions).sum(dim=-1)

    def evaluate(self, critic_observations: torch.Tensor, **_: object) -> torch.Tensor:
        return self.unnormalize_value(self.evaluate_normalized(critic_observations))

    def evaluate_normalized(self, critic_observations: torch.Tensor) -> torch.Tensor:
        if self.compact_terrain:
            start = self.terrain_scan_slice[0]
            features = self.terrain_encoder(critic_observations[:, start:]).detach()
            critic_observations = torch.cat((critic_observations[:, :start], features), 1)
        return self.critic(critic_observations)

    def normalize_value(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.value_mean) * torch.rsqrt(self.value_var + 1.0e-8)

    def unnormalize_value(self, values: torch.Tensor) -> torch.Tensor:
        return values * torch.sqrt(self.value_var + 1.0e-8) + self.value_mean

    @torch.no_grad()
    def update_value_normalizer(self, returns: torch.Tensor):
        batch = returns.reshape(-1).float()
        batch_count = torch.tensor(float(batch.numel()), device=batch.device)
        batch_mean = batch.mean()
        batch_var = batch.var(unbiased=False)
        delta = batch_mean - self.value_mean
        total = self.value_count + batch_count
        new_mean = self.value_mean + delta * batch_count / total
        m_a = self.value_var * self.value_count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + delta.square() * self.value_count * batch_count / total
        self.value_mean.copy_(new_mean)
        self.value_var.copy_((m_2 / total).clamp_min(1.0e-6))
        self.value_count.copy_(total)

    def policy_parameters(self):
        params = list(self.actor.parameters()) + list(self.critic.parameters()) + [self.std]
        if self.terrain_encoder is not None:
            params += list(self.terrain_encoder.parameters())
        return params

    def actor_parameters(self):
        params = list(self.actor.parameters()) + [self.std]
        if self.terrain_encoder is not None:
            params.extend(self.terrain_encoder.parameters())
        return params

    def critic_parameters(self):
        return list(self.critic.parameters())
