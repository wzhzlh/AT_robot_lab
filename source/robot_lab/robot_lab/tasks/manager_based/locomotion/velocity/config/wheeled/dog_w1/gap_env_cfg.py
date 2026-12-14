"""DogW1 双平台越沟，直接关节动作，教师仅额外读取动态局部图。"""
import torch
import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from .flat_env_cfg import ATDogDogW1FlatEnvCfg
from .stones_observations import grid_centers
from .stones_layout import elevation_contract, GAP_BOXES, GAP_DEPTH, GAP_SIZE, GAP_WIDTH, LOCAL_MIN, LOCAL_SHAPE

FAR = GAP_SIZE / 2 + GAP_WIDTH


class GapElevation(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.x, self.y = grid_centers(LOCAL_SHAPE, LOCAL_MIN, env.device).reshape(-1, 2).T

    def __call__(self, env):
        data = env.scene["robot"].data
        pos = data.root_pos_w - env.scene.env_origins
        yaw = data.heading_w[:, None]
        c, s = yaw.cos(), yaw.sin()
        x = pos[:, :1] + c * self.x - s * self.y
        y = pos[:, 1:2] + s * self.x + c * self.y
        support = (x.abs() <= GAP_SIZE / 2) | ((x >= FAR) & (x <= FAR + GAP_SIZE))
        return (support & (y.abs() <= GAP_SIZE / 2)).float() * GAP_DEPTH - pos[:, 2:3]


def gap_failed(env):
    robot = env.scene["robot"]
    pos = robot.data.root_pos_w - env.scene.env_origins
    ids, _ = robot.find_bodies(".*_foot")
    low = robot.data.body_pos_w[:, ids, 2].amin(1) - env.scene.env_origins[:, 2]
    return (low < GAP_DEPTH - .06) | (pos[:, 1].abs() > .8) | (pos[:, 0] > FAR + GAP_SIZE - .25)


class GapGoal(ManagerTermBase):
    """每个环境单独记录越沟腾空和连续落稳时间。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.feet, _ = env.scene["robot"].find_bodies(".*_foot")
        self.sensor = env.scene.sensors["contact_forces"]
        self.ids, _ = self.sensor.find_bodies(".*_foot")
        self.flew = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.hold = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        self.flew[env_ids] = False
        self.hold[env_ids] = 0

    def __call__(self, env):
        data = env.scene["robot"].data
        feet = data.body_pos_w[:, self.feet] - env.scene.env_origins[:, None]
        x = data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
        airborne = self.sensor.data.current_air_time[:, self.ids].amin(1) >= .04
        self.flew |= airborne & (x >= GAP_SIZE / 2) & (x <= FAR)
        landed = (self.sensor.data.current_contact_time[:, self.ids] > 0).all(1)
        inside = (feet[:, :, 0] > FAR + .05) & (feet[:, :, 0] < FAR + GAP_SIZE - .05)
        inside &= (feet[:, :, 1].abs() < .95) & ((feet[:, :, 2] - GAP_DEPTH - .0765).abs() < .05)
        stable = landed & inside.all(1) & (-data.projected_gravity_b[:, 2] > .9)
        self.hold = torch.where(self.flew & stable, self.hold + 1, 0)
        return (self.hold >= round(.10 / env.step_dt)) & ~gap_failed(env)


def gap_event(env, term):
    return env.termination_manager.get_term(term).float()


def gap_progress(env):
    data = env.scene["robot"].data
    x = data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    vx = data.root_lin_vel_w[:, 0].clamp(-2., 2.)
    approach = (x > GAP_SIZE / 2 - .40) & (x < GAP_SIZE / 2)
    launch = approach * data.root_lin_vel_w[:, 2].clamp(0., 1.5) * vx.clamp(0., 1.)
    return vx * (1. + ((x - FAR).abs() < .65).float()) + launch


@configclass
class ATDogDogW1GapEnvCfg(ATDogDogW1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.stones_elevation_contract = {k: v for k, v in elevation_contract().items()
                                          if k.startswith("local_") or k in ("cell_size_m", "frame", "cell_sampling", "student_tensor")}
        self.stones_elevation_contract.update(gap_width_m=GAP_WIDTH, gap_depth_m=GAP_DEPTH)
        self.scene.contact_forces.track_air_time = True
        self.scene.env_spacing = 8.
        self.scene.num_envs = 256
        self.episode_length_s = 4.
        self.scene.robot.init_state.pos = (0., 0., GAP_DEPTH + .35)
        self.events.randomize_reset_base.params["pose_range"].update(x=(-.35, .15), yaw=(-.04, .04))
        for i, (x, y, size, bottom, top) in enumerate(GAP_BOXES):
            setattr(self.scene, f"gap_platform_{i}", RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/GapPlatform{i}",
                spawn=sim.CuboidCfg(size=(size, size, top-bottom),
                    rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    collision_props=sim.CollisionPropertiesCfg(), mass_props=sim.MassPropertiesCfg(mass=100.)),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, (top+bottom)/2))))
        cmd = self.commands.base_velocity
        cmd.rel_standing_envs = cmd.rel_heading_envs = 0.
        cmd.heading_command = False
        cmd.ranges.lin_vel_x = (1.0, 1.5)
        cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0., 0.)
        cmd.resampling_time_range = (5., 5.)
        cmd.debug_vis = False
        self.observations.critic.local_elevation = ObservationTermCfg(func=GapElevation)
        self.rewards.base_height_l2.params["target_height"] = GAP_DEPTH + .34
        self.rewards.base_height_l2.weight = -60.
        self.rewards.lin_vel_z_l2.weight = -.3
        self.rewards.ang_vel_xy_l2.weight = -1.
        self.rewards.feet_contact.weight = self.rewards.wheel_vel_variance.weight = 0.
        self.rewards.is_terminated.weight = 0.
        self.rewards.gap_progress = RewardTermCfg(func=gap_progress, weight=100.)
        dt = self.sim.dt * self.decimation
        self.rewards.gap_success = RewardTermCfg(func=gap_event, params={"term": "gap_goal"}, weight=800./dt)
        self.rewards.gap_failure = RewardTermCfg(func=gap_event, params={"term": "gap_failed"}, weight=-150./dt)
        self.terminations.gap_goal = TerminationTermCfg(func=GapGoal)
        self.terminations.gap_failed = TerminationTermCfg(func=gap_failed)
        self.disable_zero_weight_rewards()
