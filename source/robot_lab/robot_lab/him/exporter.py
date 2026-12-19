# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import inspect
import json
import os
import shutil

import torch
import torch.nn.functional as F

_AT_ROBOT_LAB_TERM_NAME_MAP = {
    "phase": "phase",
    "base_ang_vel": "ang_vel",
    "projected_gravity": "gravity_vec",
    "velocity_commands": "commands",
    "joint_pos": "dof_pos",
    "joint_vel": "dof_vel",
    "actions": "actions",
}


class _HIMPolicyExporter(torch.nn.Module):
    def __init__(self, actor_critic, normalizer=None):
        super().__init__()
        self.actor = copy.deepcopy(actor_critic.actor)
        self.estimator = copy.deepcopy(actor_critic.estimator.encoder)
        self.num_one_step_obs = int(actor_critic.num_one_step_obs)
        self.num_velocity_features = int(actor_critic.num_velocity_features)
        self.actor_current_frame = getattr(actor_critic, "actor_current_frame", "first")
        self.normalizer = copy.deepcopy(normalizer) if normalizer is not None else None

    def proprio_features(self, obs_history: torch.Tensor):
        if self.normalizer is not None:
            obs_history = self.normalizer(obs_history)
        parts = self.estimator(obs_history)
        pred_vel = parts[..., : self.num_velocity_features]
        latent = F.normalize(parts[..., self.num_velocity_features :], dim=-1, p=2.0)
        if self.actor_current_frame == "last":
            current_frame = obs_history[:, -self.num_one_step_obs :]
        else:
            current_frame = obs_history[:, : self.num_one_step_obs]
        return torch.cat((current_frame, pred_vel, latent), dim=-1)

    def forward(self, obs_history: torch.Tensor):
        return self.actor(self.proprio_features(obs_history))


class _HIMTerrainExporter(_HIMPolicyExporter):
    def __init__(self, actor_critic, normalizer=None):
        super().__init__(actor_critic, normalizer)
        self.terrain_encoder = copy.deepcopy(actor_critic.terrain_encoder)

    def forward(self, obs_history: torch.Tensor, local_elevation: torch.Tensor,
                stone_centers: torch.Tensor, foot_plan: torch.Tensor):
        features = torch.cat((local_elevation.flatten(1), stone_centers.flatten(1), foot_plan.flatten(1)), dim=1)
        terrain = self.terrain_encoder(features)
        return self.actor(torch.cat((self.proprio_features(obs_history), terrain), dim=-1))


class _HIMLidarExporter(_HIMTerrainExporter):
    def forward(self, obs_history: torch.Tensor, lidar: torch.Tensor, single_target: torch.Tensor):
        features = self.terrain_encoder(torch.cat((lidar.flatten(1), single_target), 1))
        return self.actor(torch.cat((self.proprio_features(obs_history), features), 1))


class _HIMLocalMapExporter(_HIMTerrainExporter):
    def forward(self, obs_history: torch.Tensor, local_elevation: torch.Tensor):
        terrain = self.terrain_encoder(local_elevation.flatten(1))
        return self.actor(torch.cat((self.proprio_features(obs_history), terrain), dim=-1))


def _policy_exporter(actor_critic, normalizer):
    cls = _HIMTerrainExporter if getattr(actor_critic, "terrain_encoder", None) is not None else _HIMPolicyExporter
    if cls is _HIMTerrainExporter and not actor_critic.terrain_center_count and not actor_critic.terrain_plan_dim:
        cls = _HIMLocalMapExporter
    if getattr(actor_critic, "compact_terrain", False) and not actor_critic.terrain_center_count:
        cls = _HIMLidarExporter
    return cls(actor_critic, normalizer).cpu().eval()


def export_him_policy_as_jit(actor_critic, path: str, filename: str = "policy.pt", normalizer=None):
    os.makedirs(path, exist_ok=True)
    exporter = _policy_exporter(actor_critic, normalizer)
    scripted = torch.jit.script(exporter)
    scripted.save(os.path.join(path, filename))


def export_him_policy_as_onnx(actor_critic, path: str, filename: str = "policy.onnx", normalizer=None):
    os.makedirs(path, exist_ok=True)
    exporter = _policy_exporter(actor_critic, normalizer)
    exporter.eval()
    dummy = torch.zeros(1, actor_critic.num_actor_obs, dtype=torch.float32)
    inputs = dummy
    input_names = ["obs_history"]
    if isinstance(exporter, _HIMLocalMapExporter):
        inputs = (dummy, torch.zeros(1, *actor_critic.terrain_map_shape))
        input_names.append("local_elevation")
    elif isinstance(exporter, _HIMLidarExporter):
        inputs = (dummy, torch.zeros(1, actor_critic.terrain_channels, *actor_critic.terrain_map_shape),
                  torch.zeros(1, actor_critic.terrain_plan_dim))
        input_names.extend(["lidar", "single_target"])
    elif isinstance(exporter, _HIMTerrainExporter):
        shape = actor_critic.terrain_map_shape
        if actor_critic.compact_terrain:
            shape = (actor_critic.terrain_channels, *shape)
        inputs = (dummy, torch.zeros(1, *shape),
                  torch.zeros(1, actor_critic.terrain_center_count, 3),
                  torch.zeros(1, actor_critic.terrain_plan_dim))
        input_names.extend(["local_elevation", "stone_centers", "foot_plan"])
    torch.onnx.export(
        exporter, inputs, os.path.join(path, filename), input_names=input_names,
        output_names=["actions"], opset_version=17,
    )


def _build_him_deployment_metadata(actor_critic, env) -> dict[str, object]:
    metadata = {
        "num_actor_obs": int(actor_critic.num_actor_obs),
        "num_one_step_obs": int(actor_critic.num_one_step_obs),
        "history_length": int(actor_critic.history_size),
        "num_actions": int(actor_critic.num_actions),
        "estimator_vel_slice": list(actor_critic.vel_slice),
        "estimator_target_slices": [list(part) for part in actor_critic.target_slices],
        "actor_current_frame": getattr(actor_critic, "actor_current_frame", "first"),
        "history_layout": (
            "time_major_oldest_to_current" if getattr(actor_critic, "actor_current_frame", "first") == "last"
            else "time_major_current_to_oldest"
        ),
    }
    if getattr(actor_critic, "terrain_encoder", None) is not None:
        metadata["terrain_scan"] = {
            "source": "critic_observations",
            "slice": list(actor_critic.terrain_scan_slice),
            "latent_dim": int(actor_critic.terrain_latent_dim),
            "local_elevation_shape": list(actor_critic.terrain_map_shape),
            "stone_centers_shape": [actor_critic.terrain_center_count, 3],
            "foot_plan_dim": int(actor_critic.terrain_plan_dim),
            "exported_inputs": ["obs_history", "local_elevation", "stone_centers", "foot_plan"],
        }
    if getattr(actor_critic, "compact_terrain", False):
        terrain = metadata["terrain_scan"]
        terrain["local_elevation_shape"].insert(0, actor_critic.terrain_channels)
        if not actor_critic.terrain_center_count:
            terrain.pop("stone_centers_shape")
            terrain["exported_inputs"] = ["obs_history", "lidar", "single_target"]
    if "terrain_scan" in metadata and not actor_critic.terrain_center_count and not actor_critic.terrain_plan_dim:
        metadata["terrain_scan"]["exported_inputs"] = ["obs_history", "local_elevation"]
    if env is None or not hasattr(env, "get_him_deployment_metadata"):
        return metadata

    env_metadata = env.get_him_deployment_metadata()
    metadata.update(env_metadata)
    if "terrain_scan" in metadata:
        metadata["elevation_contract"] = env.unwrapped.cfg.stones_elevation_contract

    expected_actor_obs_dim = int(actor_critic.num_one_step_obs) * int(actor_critic.history_size)
    if int(actor_critic.num_actor_obs) != expected_actor_obs_dim:
        raise ValueError(
            "HIM actor input dimension does not match its frame history: "
            f"actor={actor_critic.num_actor_obs}, "
            f"frame={actor_critic.num_one_step_obs}, history={actor_critic.history_size}."
        )
    if int(env_metadata.get("one_step_obs_dim", -1)) != int(actor_critic.num_one_step_obs):
        raise ValueError(
            "HIM environment frame dimension does not match the actor: "
            f"environment={env_metadata.get('one_step_obs_dim')}, "
            f"actor={actor_critic.num_one_step_obs}."
        )
    if int(env_metadata.get("actor_obs_dim", -1)) != int(actor_critic.num_actor_obs):
        raise ValueError(
            "HIM environment history dimension does not match the actor: "
            f"environment={env_metadata.get('actor_obs_dim')}, "
            f"actor={actor_critic.num_actor_obs}."
        )

    policy_terms = env_metadata.get("policy_term_names", [])
    mapped_terms = []
    unsupported_terms = []
    for term_name in policy_terms:
        mapped_term = _AT_ROBOT_LAB_TERM_NAME_MAP.get(term_name)
        if mapped_term is None:
            unsupported_terms.append(term_name)
        else:
            mapped_terms.append(mapped_term)
    if policy_terms:
        metadata["at_robot_lab_term_mapping"] = {
            term_name: _AT_ROBOT_LAB_TERM_NAME_MAP.get(term_name) for term_name in policy_terms
        }
    if unsupported_terms:
        metadata["at_robot_lab_unsupported_terms"] = unsupported_terms
    if mapped_terms and not unsupported_terms and "terrain_scan" not in metadata:
        metadata["recommended_at_robot_lab_history"] = {
            "num_observations": int(env_metadata["one_step_obs_dim"]),
            "policy_input_dim": int(env_metadata["actor_obs_dim"]),
            "observations": mapped_terms,
            "observations_history": (
                list(range(int(env_metadata["history_length"]) - 1, -1, -1))
                if env_metadata.get("history_order") == "oldest_to_latest"
                else list(range(int(env_metadata["history_length"])))
            ),
            "observations_history_priority": "time",
            "history_layout": env_metadata["history_layout"],
        }
        if "gait_cycle_time" in env_metadata:
            metadata["recommended_at_robot_lab_history"]["cycle_time"] = env_metadata["gait_cycle_time"]
        if "gait_clock" in env_metadata:
            metadata["recommended_at_robot_lab_history"]["gait_clock"] = env_metadata["gait_clock"]
    return metadata


def export_him_deployment_metadata(
    actor_critic,
    env,
    path: str,
    metadata_filename: str = "policy_metadata.json",
    at_robot_lab_filename: str = "at_robot_lab_history.yaml",
) -> dict[str, str | None]:
    os.makedirs(path, exist_ok=True)

    metadata = _build_him_deployment_metadata(actor_critic, env)
    gait_clock_path = None
    if "gait_clock" in metadata:
        from robot_lab.gait import TrotClock

        gait_clock_path = os.path.join(path, "gait_clock.py")
        shutil.copyfile(inspect.getfile(TrotClock), gait_clock_path)
        metadata["gait_clock"]["implementation_file"] = "gait_clock.py"
    metadata_path = os.path.join(path, metadata_filename)
    with open(metadata_path, "w", encoding="ascii") as file:
        json.dump(metadata, file, indent=2, sort_keys=False)
        file.write("\n")

    at_robot_lab_path = None
    recommended = metadata.get("recommended_at_robot_lab_history")
    if isinstance(recommended, dict):
        at_robot_lab_path = os.path.join(path, at_robot_lab_filename)
        lines = [
            "# Copy these fields into an AT_robot-lab policy config section.",
            f"num_observations: {recommended['num_observations']}",
            f"observations: {json.dumps(recommended['observations'])}",
            f"expected_observations: {json.dumps(recommended['observations'])}",
            f"observations_history: {json.dumps(recommended['observations_history'])}",
            f'observations_history_priority: "{recommended["observations_history_priority"]}"',
            f"expected_policy_input_dim: {recommended['policy_input_dim']}",
            f'expected_history_layout: "{recommended["history_layout"]}"',
        ]
        if "cycle_time" in recommended:
            lines.append(f"cycle_time: {recommended['cycle_time']}")
        if "gait_clock" in recommended:
            lines.append("# Use gait_clock.py:TrotClock with these parameters; an episode-time sine is incompatible.")
            lines.append(f"gait_clock: {json.dumps(recommended['gait_clock'])}")
        with open(at_robot_lab_path, "w", encoding="ascii") as file:
            file.write("\n".join(lines) + "\n")

    return {
        "metadata_path": metadata_path,
        "at_robot_lab_path": at_robot_lab_path,
        "gait_clock_path": gait_clock_path,
    }
