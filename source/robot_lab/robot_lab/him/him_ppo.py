# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from .him_actor_critic import HIMActorCritic
from .him_rollout_storage import HIMRolloutStorage


class HIMPPO:
    actor_critic: HIMActorCritic

    def __init__(
        self,
        actor_critic: HIMActorCritic,
        num_learning_epochs: int = 1,
        num_mini_batches: int = 1,
        clip_param: float = 0.2,
        gamma: float = 0.998,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.0,
        learning_rate: float = 1e-3,
        min_learning_rate: float = 1e-5,
        max_learning_rate: float = 2e-3,
        estimator_learning_rate: float | None = None,
        estimator_velocity_loss_coef: float = 1.0,
        estimator_swap_loss_coef: float = 1.0,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "fixed",
        desired_kl: float = 0.01,
        device: str = "cpu",
        update_value_stats: bool = True,
        joint_grad_clip: bool = False,
        **_: object,
    ):
        self.device = device
        self.update_value_stats = update_value_stats
        self.joint_grad_clip = joint_grad_clip
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.min_learning_rate = min_learning_rate
        self.max_learning_rate = max_learning_rate
        self.estimator_learning_rate = estimator_learning_rate
        self.estimator_velocity_loss_coef = estimator_velocity_loss_coef
        self.estimator_swap_loss_coef = estimator_swap_loss_coef
        self.actor_critic = actor_critic.to(self.device)
        self.policy = self.actor_critic
        self.storage = None
        self.optimizer = optim.Adam(self.actor_critic.policy_parameters(), lr=learning_rate)
        self.transition = HIMRolloutStorage.Transition()

        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

    def init_storage(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape: list[int],
        critic_obs_shape: list[int],
        action_shape: list[int],
    ):
        self.storage = HIMRolloutStorage(
            num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device
        )

    def act(self, obs: torch.Tensor, critic_obs: torch.Tensor) -> torch.Tensor:
        self.transition.actions = self.actor_critic.act(obs, critic_observations=critic_obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions

    def process_env_step(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        infos: dict,
        next_critic_obs: torch.Tensor,
        estimator_valid: torch.Tensor,
    ):
        # The wrapper owns this buffer and the rollout storage copies it immediately.
        self.transition.next_critic_observations = next_critic_obs
        self.transition.estimator_valid = estimator_valid
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if isinstance(infos, dict) and "time_outs" in infos:
            time_outs = infos["time_outs"].reshape(-1).to(device=self.device, dtype=torch.bool)
            self.transition.rewards += self.gamma * self.transition.values.squeeze(1).masked_fill(~time_outs, 0.0)
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)

    def compute_returns(self, last_critic_obs: torch.Tensor):
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.last_values = last_values
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self) -> tuple[float, float, float, float, float]:
        loss_totals = torch.zeros(5, device=self.device, dtype=torch.float64)
        # 在任何参数更新前拦截非有限的 GAE，避免污染策略和优化器状态。
        if not (torch.isfinite(self.storage.returns).all() & torch.isfinite(self.storage.advantages).all()):
            storage = self.storage
            details = []
            for name, data in (
                ("奖励（含超时补偿）", storage.rewards),
                ("Critic 观测", storage.privileged_observations),
                ("Critic 估值", storage.values),
                ("末步引导值", self.last_values.masked_fill(storage.dones[-1].bool(), 0.0).unsqueeze(0)),
                ("回报", storage.returns),
                ("归一化前优势", storage.returns - storage.values),
            ):
                invalid = (~torch.isfinite(data)).nonzero()
                if invalid.numel():
                    step, env, dim = invalid[0].tolist()
                    if name == "末步引导值":
                        step = storage.num_transitions_per_env
                    details.append(f"{name} step={step} env={env} dim={dim} count={len(invalid)}")
            reason = "，".join(details) or "优势归一化溢出，原始优势绝对值最大为 " + str(
                (storage.returns - storage.values).abs().max().item()
            )
            raise FloatingPointError(f"HIM 回报或优势非有限，{reason}")
        if self.update_value_stats:
            self.actor_critic.update_value_normalizer(self.storage.returns)

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            next_critic_obs_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            estimator_valid_batch,
        ) in generator:
            self.actor_critic.act(obs_batch, critic_observations=critic_obs_batch)
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
            value_batch = self.actor_critic.evaluate_normalized(critic_obs_batch)
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(self.min_learning_rate, self.learning_rate / 1.5)
                    elif 0.0 < kl_mean < self.desired_kl / 2.0:
                        self.learning_rate = min(self.max_learning_rate, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            estimation_loss, swap_loss = self.actor_critic.estimator.update(
                obs_batch,
                next_critic_obs_batch,
                valid_mask=estimator_valid_batch,
                lr=self.estimator_learning_rate,
                velocity_loss_coef=self.estimator_velocity_loss_coef,
                swap_loss_coef=self.estimator_swap_loss_coef,
                return_tensors=True,
            )

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            normalized_returns = self.actor_critic.normalize_value(returns_batch)
            normalized_target_values = self.actor_critic.normalize_value(target_values_batch)
            if self.use_clipped_value_loss:
                value_clipped = normalized_target_values + (value_batch - normalized_target_values).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - normalized_returns).pow(2)
                value_losses_clipped = (value_clipped - normalized_returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (normalized_returns - value_batch).pow(2).mean()

            entropy_loss = entropy_batch.mean()
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_loss
            self.optimizer.zero_grad()
            loss.backward()
            if self.joint_grad_clip:
                nn.utils.clip_grad_norm_(self.actor_critic.policy_parameters(), self.max_grad_norm)
            else:
                nn.utils.clip_grad_norm_(self.actor_critic.actor_parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.actor_critic.critic_parameters(), self.max_grad_norm)
            self.optimizer.step()

            loss_totals += torch.stack((
                value_loss.detach(), surrogate_loss.detach(), estimation_loss, swap_loss, entropy_loss.detach(),
            )).to(dtype=loss_totals.dtype)

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_losses = (loss_totals / num_updates).cpu().tolist()
        self.storage.clear()

        return tuple(mean_losses)
