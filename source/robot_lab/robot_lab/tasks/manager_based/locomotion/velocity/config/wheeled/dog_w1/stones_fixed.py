"""固定图纸六桩。碰撞体、静态地图与奖励共用图纸尺寸。"""

import torch
import omni.physx
import omni.usd
from pxr import PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdUtils
from isaaclab.envs.mdp.actions import JointPositionAction
from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from .actions import DogW1WheelVelocityAction
from .stones_layout import CELL, FULL_MIN, FULL_SHAPE, STONE_SIZE, PLATFORM_SIZE, START_X, END_X, HEIGHT
from .stones_observations import StonesMap
from .stones_perception import FIXED_TOPS, FixedTarget
from .stones_ppo import WHEELS, StonesCommand, StonesPPOEnvCfg, command


def map_pose(env):
    """仿真以机身位姿模拟雷达定位经外参补偿后的输出，地面为 z=0。"""
    cmd = command(env)
    data = cmd.robot.data
    if hasattr(cmd, "lidar_pose"):
        xyz, yaw = cmd.lidar_pose[:, :3], cmd.lidar_pose[:, 3:]
    else:
        xyz = data.root_pos_w - env.scene.env_origins
        yaw = data.heading_w[:, None]
    return torch.cat((xyz, yaw.cos(), yaw.sin()), 1).masked_fill(cmd.flat[:, None], 0.)


class RelayWheelAction(DogW1WheelVelocityAction):
    """后轮接替时限制支撑轮转速，保留策略输出方向和低速滚动。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        order = ("FL", "FR", "RL", "RR")
        self.leg_order = [order.index(self._asset.data.joint_names[j][:2]) for j in self._joint_ids]
        self.front_mask = torch.tensor([i < 2 for i in self.leg_order], device=env.device)

    def velocity_target(self):
        target = super().velocity_target()
        cmd = command(self._env)
        # 留出轮子沿桩顶滚动的速度范围。即将起摆的轮子在卸载前减速。
        active = ~cmd.flat & (cmd.plan.index < len(cmd.plan.order))
        swing = cmd.target[:, self.leg_order].bool()
        rolling = target.clamp(-5.1, 5.1)
        # 后轮接替时限制前轮反转，保留少量倒滚调姿。按真实电机方向换算。
        front_hold = (cmd.plan.active & (cmd.plan.leg >= 2))[:, None] & self.front_mask
        side = cmd.plan.side[self.leg_order]
        rolling = torch.where(front_hold, side*(side*rolling).clamp(-.35, 3.2), rolling)
        # 提前发布目标只用于移重，接近起摆里程才减速。
        step = cmd.plan.index.clamp_max(len(cmd.plan.order)-1)
        x = cmd.robot.data.root_pos_w[:, 0] - self._env.scene.env_origins[:, 0]
        near = x >= cmd.plan.knots[step, 0] - .065
        # 后轮从起台跟进时可能明显滞后，按与换步相同的编码器近似判断是否接近起摆点。
        data = cmd.robot.data
        error = cmd.plan.reach_error(data.root_pos_w - self._env.scene.env_origins,
                                     data.heading_w, data.joint_pos[:, cmd.thigh_ids],
                                     data.joint_pos[:, cmd.calf_ids])
        stride = cmd.plan.knots[step, 3] - cmd.plan.knots[step, 2]
        ready = (cmd.plan.leg < 2) | (error + stride >= -.045)
        braking = swing & (near & ready)[:, None]
        limited = torch.where(braking, target.clamp(-.8, .8), torch.where(swing, target, rolling))
        return torch.where(active[:, None], limited, target)


class FixedStonesCommand(StonesCommand):

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # URDF 导入器把碰撞属性挂在父 Xform 上。用独立的内存场景烘焙同一网格，
        # 仅读取四只轮子的局部凸包顶点，所有环境共用，不改仿真碰撞体。
        stage = omni.usd.get_context().get_stage()
        cooking = omni.physx.get_physx_cooking_interface()
        temp = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(temp, 1.)
        UsdGeom.SetStageUpAxis(temp, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(temp, "/physicsScene")
        cache = UsdUtils.StageCache.Get()
        stage_id = cache.Insert(temp)
        vertices = []
        try:
            for name in WHEELS:
                root = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/{name}")
                mesh, = [prim for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                         if prim.IsA(UsdGeom.Mesh) and "/collisions/" in str(prim.GetPath())]
                source = UsdGeom.Mesh(mesh)
                clone = UsdGeom.Mesh.Define(temp, f"/{name}")
                clone.CreatePointsAttr(source.GetPointsAttr().Get())
                clone.CreateFaceVertexCountsAttr(source.GetFaceVertexCountsAttr().Get())
                clone.CreateFaceVertexIndicesAttr(source.GetFaceVertexIndicesAttr().Get())
                UsdPhysics.CollisionAPI.Apply(clone.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(clone.GetPrim()).CreateApproximationAttr().Set("convexHull")
                hulls = []
                cooking.request_convex_collision_representation(
                    stage_id=stage_id.ToLongInt(), collision_prim_id=PhysicsSchemaTools.sdfPathToInt(str(clone.GetPath())),
                    run_asynchronously=False, on_result=lambda result, shapes: hulls.extend(shapes))
                if len(hulls) != 1:
                    raise RuntimeError(f"{name} 未生成单个轮胎碰撞凸包")
                transform, _ = UsdGeom.XformCache().ComputeRelativeTransform(mesh, root)
                vertices.append(torch.tensor([list(transform.Transform(tuple(v))) for v in hulls[0].vertices],
                                             dtype=torch.float32, device=self.device))
        finally:
            cache.Erase(stage_id)
        self.wheel_hulls = torch.nn.utils.rnn.pad_sequence(vertices, batch_first=True)
        self.world_up = self.best.new_tensor([0., 0., 1.])
        self.full_elevation = StonesMap(self.device).full
        self.plan = FixedTarget(self.num_envs, self.device)
        self.plan.enabled = ~self.flat
        self.centers = self.plan.points[:6].expand(self.num_envs, -1, -1).clone()
        self.centers[self.flat] = 0.
        self.curriculum_limit = self.level = 2
        self.end_hold_best = self.best.clone()
        self.focus_step = -1
        self.swing_best = self.best[:, None].repeat(1, len(self.plan.order))
        self.roll_best = torch.zeros_like(self.swing_best)
        self.touch_best = torch.zeros_like(self.swing_best)
        self.clear_best = torch.zeros_like(self.swing_best)
        # FL、FR、RL、RR 对应其余三只轮的逆时针索引。
        self.stance_ids = torch.tensor([[2,3,1], [0,2,3], [0,3,1], [0,2,1]], device=self.device)
        self.balance_best = torch.zeros_like(self.swing_best)
        self.steady_best = torch.zeros_like(self.swing_best)
        self.previous_top = self.supported[:, :, 8:14].clone()
        self.covered = self.previous_top.any(1)
        for key in ("rear_stones", "covered_count", "balance_cost", "landing_bonus", "full_course", "unsafe_swing_s"):
            self.metrics[key] = self.best.clone()

    def loaded(self):
        """仅供奖励、终止和回放使用的几何贴地估计，不参与换步和执行。"""
        data = self.robot.data
        feet = data.body_pos_w[:, self.feet] - self._env.scene.env_origins[:, None]
        vz = data.body_link_lin_vel_w[:, self.feet, 2]
        # 桩间空隙即使轮心恰好经过桩顶高度，也不能算支撑。
        delta = (feet[:, :, None, :2] - self.box[:, None, :, :2]).abs().amax(3)
        inside = (delta < self.box[:, None, :, 2] * .5) & (self.box[:, None, :, 4] > 0.)
        surface = HEIGHT * (~self.flat[:, None])
        # 把世界竖直方向转到每只轮的局部系，保留轮轴倾角和轮子自身转角。
        up = quat_apply_inverse(data.body_quat_w[:, self.feet], self.world_up.expand_as(feet))
        lowest = torch.einsum("nld,lvd->nlv", up, self.wheel_hulls).amin(2)
        height_error = feet[:, :, 2] + lowest - surface
        close = height_error.abs() <= self._env.cfg.support_height_tol
        slow = vz.abs() <= self._env.cfg.support_speed_tol
        return (self.flat[:, None] | inside.any(2)) & close & slow

    def _layout(self, ids):
        self.end_hold_best[ids] = 0.
        self.roll_best[ids] = 0.
        self.swing_best[ids] = self.touch_best[ids] = self.clear_best[ids] = 0.
        self.balance_best[ids] = self.steady_best[ids] = 0.
        self.previous_top[ids] = False
        self.covered[ids] = False
        origins = self._env.scene.env_origins[ids]
        stone = ~self.flat[ids]
        selected = ids[stone]
        pose = self.robot.data.root_state_w[selected, :7].clone()
        pose[:, :3] = origins[stone] + pose.new_tensor([START_X, 0., .55])
        pose[:, 3:] = pose.new_tensor([1., 0., 0., 0.])
        if hasattr(self, "lidar_pose"):
            # 只重置本批过桩环境，历史不能混入上个回合的终台位置。
            cfg = self._env.cfg
            offset = torch.empty_like(pose[:, :3]).uniform_(-1., 1.) * pose.new_tensor(cfg.start_xy_yaw)
            pose[:, :2] += offset[:, :2]
            half = offset[:, 2] * .5
            pose[:, 3], pose[:, 6] = half.cos(), half.sin()
            self.pose_bias[selected] = torch.empty_like(pose[:, :4]).uniform_(-1., 1.) * self.bias_limit
            self.pose_delay[selected] = torch.randint(cfg.lidar_delay_ticks + 1, (len(selected),), device=self.device)
            self.pose_drift[selected] = 0.
            initial = torch.cat((pose[:, :3] - origins[stone], offset[:, 2:]), 1) + self.pose_bias[selected]
            initial[:, :3] += torch.randn_like(offset) * self.pose_std
            self.pose_history[selected] = initial[:, None]
            self.lidar_pose[selected] = initial
        if len(selected):
            self.robot.write_root_pose_to_sim(pose, env_ids=selected)
        self.best[ids] = self.anchor[ids] = 0.
        self.box[ids, :, 3:] = -2.
        self.box[selected, :2, 3] = self.box[selected, 8:14, 3] = 0.
        self.box[selected, 0, 0] = START_X
        self.box[selected, 1, 0] = END_X
        self.box[selected, 8:14, :2] = self.centers[selected, :, :2]
        self.box[ids, :, 4] = self.box[ids, :, 3] + HEIGHT
        self.box[ids, :2, 2] = PLATFORM_SIZE
        self.box[ids, 8:14, 2] = STONE_SIZE
        if self.mid_envs and not self.evaluating:
            self._mid_start(ids)
        for i, logical in enumerate((0, 1, 8, 9, 10, 11, 12, 13)):
            obj = self._env.scene[f"support_{i}"]
            state = obj.data.default_root_state[ids, :7].clone()
            state[:, :3] = origins + self.box[ids, logical][:, [0, 1, 3]]
            state[:, 2] += HEIGHT/2
            obj.write_root_pose_to_sim(state, env_ids=ids)
        self.speed[selected] = self._env.cfg.stone_speed
        self.vel_command_b[selected] = 0.
        self.vel_command_b[selected, 0] = self.speed[selected]


@configclass
class FixedStonesEnvCfg(StonesPPOEnvCfg):
    stones_level = 2
    stone_speed: float = .39
    support_height_tol: float = .004
    support_speed_tol: float = .15
    support_sizes = (PLATFORM_SIZE,)*2 + (STONE_SIZE,)*6

    def __post_init__(self):
        super().__post_init__()
        # 固定图纸不用接触传感器。物理碰撞、摩擦与动力学仍然启用。
        self.scene.contact_forces = None
        self.scene.robot.spawn.activate_contact_sensors = False
        self.rewards.contact_forces = None
        self.rewards.undesired_contacts = None
        self.terminations.illegal_contact = None
        for term in (self.rewards.feet_contact, self.rewards.feet_contact_without_cmd, self.rewards.feet_slide):
            term.params["sensor_cfg"] = None
        self.commands.base_velocity.class_type = FixedStonesCommand
        self.actions.joint_pos.class_type = JointPositionAction
        self.actions.joint_vel.class_type = RelayWheelAction
        self.stones_elevation_contract = {
            "frame": "plum_piles_xy_floor_z_forward_left_up",
            "platform_centers_x_m": [START_X, END_X], "platform_size_m": PLATFORM_SIZE,
            "cell_size_m": CELL, "full_shape_xy": list(FULL_SHAPE), "full_min_xy_m": list(FULL_MIN),
            "fixed_tops_m": [list(p) for p in FIXED_TOPS],
            "map_pose": ["base_x_m", "base_y_m", "base_z_m", "cos_yaw", "sin_yaw"],
            "flat_pose": [0.] * 5, "target_frame": "base_yaw_forward_left_up",
            "target": self.stones_elevation_contract["target"],
        }
        critic = self.observations.critic
        target = critic.single_target
        del critic.single_target
        critic.map_pose = ObservationTermCfg(func=map_pose)
        critic.single_target = target
