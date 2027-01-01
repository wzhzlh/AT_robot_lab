"""固定场地逐轮越沟，静态地图、定位和单步目标驱动残差策略。"""
import math
from types import SimpleNamespace

import torch
import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from .actions import DogW1PlannedJointPositionAction
from .commands import DogW1FlatVelocityCommand
from .flat_env_cfg import ATDogDogW1FlatEnvCfg
from .gap_layout import BOXES, CELL, CENTER, FAR, HEIGHT, NEAR, PATH, SHAPE, SWINGS, elevation
from .stones_fixed import map_pose
from .stones_ppo import WHEELS, command, single_target, wheel_positions


def spawn_gap_robot(prim_path, cfg, **kwargs):
    """沿用部署模型的机身与大腿过滤，避免凸包把髋部装配间隙填满。"""
    from pxr import UsdPhysics

    robot = sim.spawn_from_urdf(prim_path, cfg, **kwargs)
    pairs = UsdPhysics.FilteredPairsAPI.Apply(robot.GetChild("base")).CreateFilteredPairsRel()
    for leg in ("FL", "FR", "RL", "RR"):
        pairs.AddTarget(robot.GetChild(leg + "_thigh").GetPath())
    return robot


class GapCommand(DogW1FlatVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, device = self.num_envs, self.device
        self.rows = torch.arange(n, device=device)
        self.flat = self.rows >= round(.65*n)
        self.feet = self.robot.find_bodies(WHEELS, preserve_order=True)[0]
        self.full_elevation = elevation(device)
        self.plan = SimpleNamespace(points=torch.tensor([[NEAR, 0., HEIGHT], [FAR, 0., HEIGHT]], device=device))
        self.tick = torch.zeros_like(self.rows)
        self.hold = self.tick.clone()
        self.park = torch.zeros_like(self.flat)
        self.wheel_velocity = torch.zeros(n, 4, device=device)
        self.target = torch.zeros(n, 8, device=device)
        self.side = self.target.new_tensor([1., -1., 1., -1.])
        self.impedance = self.target.new_tensor([1000., 1000., 1300.])
        self.contact_k, self.contact_d, self.joint_damping = 1000., 20., .38
        # 按物理步预计算圆滑起落和滚动速度，不在控制循环里做路径搜索。
        dt = env.physics_dt
        path = self.target.new_tensor(PATH)
        t = torch.arange(round(PATH[-1][0]/dt)+2, device=device) * dt
        i = torch.searchsorted(path[:, 0].contiguous(), t, right=True).clamp(1, len(PATH)-1)
        a, b = path[i-1], path[i]
        u = ((t-a[:, 0])/(b[:, 0]-a[:, 0])).clamp(0., 1.)[:, None]
        self.ref = a[:, 1:] + (b[:, 1:] - a[:, 1:]) * u.square()*(3.-2.*u)
        self.vx = torch.diff(self.ref[:, 1:], dim=0, append=self.ref[-1:, 1:])/dt
        starts = path[list(SWINGS), 0]
        phase = ((t[:, None]-starts)/.50).clamp(0., 1.)
        self.lift = 4*phase*(1-phase)
        self.request = ((t[:, None] >= starts-.15) & (t[:, None] < starts+.62)).float()
        self.shift = (1 - ((t[:, None]-starts-.25)/.55).abs()).clamp_min(0.)
        self.land = path[[j+1 for j in SWINGS], 2:].diagonal()
        self.shift_x_table = self.shift @ self.side.new_tensor([env.cfg.entry_shift, -.02, .04, env.cfg.exit_shift])[:, None]
        self.shift_y_table = (self.shift @ self.side[:, None]) * env.cfg.lateral_shift
        self.shift_y_table += (env.cfg.entry_lateral_shift - env.cfg.lateral_shift)*self.shift[:, :1]
        # 首步适度抬高机身，给右后大腿留出空间。
        self.shift_z_table = env.cfg.entry_raise*self.shift[:, :1]
        self.best = torch.zeros(n, device=device)


    def reset(self, env_ids=None):
        ids = self.rows if env_ids is None else env_ids
        stats = super().reset(ids)
        self.tick[ids] = self.hold[ids] = 0
        self.best[ids] = 0.
        self.park[ids] = False
        self.target[ids] = 0.
        origins = self._env.scene.env_origins[ids]
        for j in range(len(BOXES)):
            obj = self._env.scene[f"gap_platform_{j}"]
            pose = obj.data.default_root_state[ids, :7].clone()
            pose[:, :3] += origins
            pose[self.flat[ids], 2] -= 2.
            obj.write_root_pose_to_sim(pose, env_ids=ids)
        selected = ids[~self.flat[ids]]
        pose = self.robot.data.root_state_w[selected, :7].clone()
        pose[:, :3] = self._env.scene.env_origins[selected] + pose.new_tensor([0., 0., HEIGHT+.35])
        pose[:, 3:] = pose.new_tensor([1., 0., 0., 0.])
        if self._env.cfg.start_jitter:
            noise = torch.rand(len(selected), 3, device=self.device)*2.-1.
            pose[:, :2] += noise[:, :2]*.02
            angle = noise[:, 2]*math.radians(1.5)
            pose[:, 3], pose[:, 6] = angle.cos(), angle.sin()
        if len(selected):
            self.robot.write_root_pose_to_sim(pose, env_ids=selected)
        return stats

    def _update_command(self):
        super()._update_command()
        pose = map_pose(self._env)
        mask = self.request[self.tick] * (~self.flat[:, None])
        x = mask @ self.land - pose[:, 0]
        y = mask @ self.side * .202 - pose[:, 1]
        self.target[:, :4] = mask
        self.target[:, 4:] = torch.stack((x*pose[:, 3]+y*pose[:, 4], y*pose[:, 3]-x*pose[:, 4],
                                           HEIGHT-pose[:, 2], torch.ones_like(x)), 1) * mask.sum(1, keepdim=True)
        self.vel_command_b[~self.flat] = 0.
        self.vel_command_b[~self.flat & (self.tick < len(self.ref)-1), 0] = .20


class GapAction(DogW1PlannedJointPositionAction):
    def apply_actions(self):
        cmd = command(self._env)
        k = cmd.tick
        ref, lift = cmd.ref[k], cmd.lift[k]
        cmd.shift_x, cmd.shift_y = cmd.shift_x_table[k], cmd.shift_y_table[k]
        cmd.shift_z = cmd.shift_z_table[k]
        error = wheel_positions(self._env)[:, :, 2] - HEIGHT - .0765
        target = self.track_wheels(ref[:, 0], ref[:, 1:], lift, cmd.vx[k], self._env.scene.env_origins,
                                   cmd.side, ~cmd.flat, k >= len(cmd.ref)-1, cmd.flat, error, cmd.impedance,
                                   (cmd.target[:, 7] > 0) & (lift.amax(1) == 0.))
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)
        cmd.tick = (k+1).clamp_max(len(cmd.ref)-1)


def gap_failed(env):
    cmd = command(env)
    pos = cmd.robot.data.root_pos_w - env.scene.env_origins
    feet = wheel_positions(env)
    separation = (feet[:, :2]-feet[:, 2:]).norm(dim=2).amin(1)
    return ~cmd.flat & ((separation < .16) | (feet[:, :, 2].amin(1) < HEIGHT+.046) | (feet[:, :, 1].abs().amax(1) > .39)
                        | (pos[:, 2] < HEIGHT+.16) | (pos[:, 0] > CENTER+.15))


def gap_goal(env):
    cmd = command(env)
    data = cmd.robot.data
    feet = wheel_positions(env)
    x, y, z = feet.unbind(2)
    inside = (x > FAR+.04) & (x < CENTER+.36) & (y.abs() < .36) & ((z-HEIGHT-.0765).abs() < .009)
    stable = inside.all(1) & (data.projected_gravity_b[:, 2] < -.985) & ~cmd.flat
    stable &= (data.root_lin_vel_w.norm(dim=1) < .09) & (data.root_ang_vel_b.norm(dim=1) < .25)
    cmd.hold = torch.where(stable & cmd.park, cmd.hold+1, 0)
    return cmd.hold >= round(.5/env.step_dt)


def gap_reward(env):
    cmd = command(env)
    data = cmd.robot.data
    pos = data.root_pos_w - env.scene.env_origins
    feet = wheel_positions(env)
    ref = cmd.ref[cmd.tick]
    progress = (pos[:, 0].clamp_max(CENTER)-cmd.best).clamp(0., .015)
    cmd.best += progress
    tilt = data.projected_gravity_b[:, :2].square().sum(1)
    z = feet[:, :, 2]-HEIGHT-.0765
    err = (feet[:, :, 0]-ref[:, 1:]).square() + (z-.075*cmd.lift[cmd.tick]).square()
    score = 12*progress + .04*torch.exp(-150*err.mean(1)) - 1.2*tilt - 3*pos[:, 1].square()
    score -= .25*(pos[:, 0]-ref[:, 0]).abs() + .002*data.root_ang_vel_b.square().sum(1)
    goal = env.termination_manager.get_term("gap_goal")
    score += 30*goal.float() - 10*(env.termination_manager.get_term("gap_failed") |
                                   env.termination_manager.get_term("bad_orientation")).float()
    flat = (data.root_lin_vel_b[:, :2]-cmd.vel_command_b[:, :2]).square().sum(1)
    flat += (data.root_ang_vel_b[:, 2]-cmd.vel_command_b[:, 2]).square()
    return torch.where(cmd.flat, .04*torch.exp(-flat*4)-.1*tilt, score)


@configclass
class ATDogDogW1GapEnvCfg(ATDogDogW1FlatEnvCfg):
    start_jitter = False
    lateral_shift = .065
    entry_shift = .005
    entry_lateral_shift = .035
    entry_raise = .035
    exit_shift = .155
    body_tilt = .38
    support_preload = 24.
    front_swing_preload = 5.
    support_share = .85
    use_terrain_map = True
    phase_only_when_stepping = True
    stones_elevation_contract = {
        "cell_size_m": CELL, "full_shape_xy": list(SHAPE), "full_min_xy_m": [-.40, -.40],
        "frame": "start_platform_center_xy_floor_z_forward_left_up",
        "map_pose": ["base_x_m", "base_y_m", "base_z_m", "cos_yaw", "sin_yaw"],
        "gap_edges_m": [[NEAR, 0., HEIGHT], [FAR, 0., HEIGHT]],
        "target": ["FL", "FR", "RL", "RR", "x", "y", "z", "valid"],
    }

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 160
        self.scene.env_spacing = 7.
        self.episode_length_s = 8.
        self.viewer.eye, self.viewer.lookat = (1.6, -2.5, 1.8), (.58, 0., .35)
        self.scene.contact_forces = None
        self.scene.robot.spawn.activate_contact_sensors = False
        self.scene.robot.spawn.func = spawn_gap_robot
        self.scene.robot.spawn.articulation_props.enabled_self_collisions = True
        self.events.randomize_push_robot = self.events.randomize_apply_external_force_torque = None
        self.events.randomize_rigid_body_material.params.update(
            static_friction_range=(.8, 1.), dynamic_friction_range=(.7, .9), restitution_range=(0., .05))
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-.25, .25)
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (.9, 1.1)
        for j, (center, size, angle) in enumerate(BOXES):
            setattr(self.scene, f"gap_platform_{j}", RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/GapPlatform{j}",
                spawn=sim.CuboidCfg(size=size, rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=sim.CollisionPropertiesCfg(), mass_props=sim.MassPropertiesCfg(mass=100.),
                    physics_material=sim.RigidBodyMaterialCfg(static_friction=1., dynamic_friction=1.),
                    visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.95,.84,.03) if j == 0 else (.25,.65,.18))),
                init_state=RigidObjectCfg.InitialStateCfg(pos=center, rot=(math.cos(angle/2), math.sin(angle/2), 0., 0.))))
        self.commands.base_velocity.class_type = GapCommand
        self.commands.base_velocity.debug_vis = False
        self.actions.joint_pos.class_type = GapAction
        self.actions.joint_pos.planner_single_leg = True
        self.actions.joint_pos.planner_support_action_scale = .10
        self.actions.joint_pos.planner_tilt = self.body_tilt
        self.actions.joint_pos.planner_pitch_damping = 2.
        self.actions.joint_pos.planner_roll_feedback = -10.
        self.actions.joint_vel.stone_max_wheel_speed = 16.
        self.actions.joint_vel.stone_wheel_residual_scale = .04
        self.observations.critic.map_pose = ObservationTermCfg(func=map_pose)
        self.observations.critic.single_target = ObservationTermCfg(func=single_target)
        self.terminations.illegal_contact = None
        self.terminations.gap_failed = TerminationTermCfg(func=gap_failed)
        self.terminations.gap_goal = TerminationTermCfg(func=gap_goal)
        for name, term in vars(self.rewards).items():
            if isinstance(term, RewardTermCfg):
                setattr(self.rewards, name, None)
        self.rewards.crossing = RewardTermCfg(func=gap_reward, weight=1/(self.sim.dt*self.decimation))
