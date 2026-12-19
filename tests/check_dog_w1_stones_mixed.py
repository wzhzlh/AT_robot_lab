"""检查教师任务中 65% 梅花桩组与 35% 隔离平地组的初始化和指令。"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import robot_lab.tasks
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.actions import DogW1PlannedJointPositionAction


def main():
    task = "RobotLab-Isaac-Velocity-StonesLegacy-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = 100
    cfg.sim.device = args.device
    cfg.commands.base_velocity.debug_vis = False
    print("创建混合任务环境", flush=True)
    env = gym.make(task, cfg=cfg)
    try:
        raw = env.unwrapped
        print("执行环境重置", flush=True)
        env.reset()
        print("环境重置完成", flush=True)
        print("获取命令项", flush=True)
        cmd = raw.command_manager.get_term("base_velocity")
        assert isinstance(raw.action_manager.get_term("joint_pos"), DogW1PlannedJointPositionAction)
        assert raw.action_manager.get_term("joint_pos").cfg.planner_single_leg
        print("命令项已获取", flush=True)
        robot = raw.scene["robot"]
        print("读取出生位姿", flush=True)
        local = robot.data.root_pos_w[:, :3] - raw.scene.env_origins
        print("位姿已读取", flush=True)
        flat = cmd.flat
        print("平地分组", int(flat.sum()), flush=True)
        stones = ~flat
        assert int(flat.sum()) == round(0.35 * raw.num_envs)
        print("stone xyz", local[stones][:3].tolist(), "flat xyz", local[flat][:3].tolist(), flush=True)
        assert ((local[stones, 0] >= 0.27) & (local[stones, 0] <= 0.32)).all()
        assert (local[stones, 1].abs() <= 0.03).all()
        assert torch.allclose(local[stones, 2], torch.full_like(local[stones, 2], 0.6065), atol=0.005)
        wheel_ids, _ = robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
        wheel_sensor_ids, _ = raw.scene.sensors["contact_forces"].find_bodies(
            ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
        )
        wheel_xy = robot.data.body_pos_w[:, wheel_ids, :2] - raw.scene.env_origins[:, None, :2]
        assert (wheel_xy[stones].abs() <= 0.60).all(), "梅花桩组所有轮端出生时必须仍在起点平台内"
        assert (local[flat, 0] < -3.2).all() and (local[flat, 1].abs() < 1.1).all()
        assert torch.allclose(local[flat, 2], torch.full_like(local[flat, 2], 0.35), atol=0.03)
        assert cmd.vel_command_b[stones, 0].min() >= 0.385
        assert cmd.vel_command_b[stones, 0].max() <= 0.395
        assert cfg.actions.joint_vel.stone_max_wheel_speed == 12.0
        assert cfg.events.randomize_apply_external_force_torque.params["force_range"] == (0.0, 0.0)
        assert cfg.events.randomize_apply_external_force_torque.params["torque_range"] == (0.0, 0.0)
        assert cfg.events.randomize_reset_base.params["pose_range"]["z"] == (0.0, 0.0)
        assert torch.allclose(cmd.vel_command_b[stones, 1:], torch.zeros_like(cmd.vel_command_b[stones, 1:]))
        cfg_ranges = (cmd.cfg.flat_velocity_ranges["lin_vel_x"],
                      cmd.cfg.flat_velocity_ranges["lin_vel_y"],
                      cmd.cfg.flat_velocity_ranges["ang_vel_z"])
        for dim, bounds in enumerate(cfg_ranges):
            value = cmd.vel_command_b[flat, dim]
            assert value.min() >= bounds[0] - 1e-5 and value.max() <= bounds[1] + 1e-5
        yaw = robot.data.heading_w
        assert yaw[stones].abs().max() < 1e-3
        assert cfg.rewards.feet_contact.weight == 3.75
        assert cfg.rewards.phase_swing_clearance.weight == -6.25
        assert cfg.rewards.rolling_progress.weight == 30.0
        assert cfg.rewards.rolling_progress.params["stone_ratio"] == 0.5
        assert cfg.rewards.rolling_progress.func.__name__ == "flat_rolling_progress"
        assert abs(cfg.rewards.stone_progress.params["total_distance"] - 3.1) < 1e-6
        assert abs(cfg.rewards.stone_progress.params["progress_limit"] - 3.1) < 1e-6
        assert cfg.rewards.stone_progress.weight == 800
        assert cfg.rewards.joint_acc_l2.weight == -2.5e-6
        assert cfg.rewards.foothold_approach.weight == 20.0
        assert cfg.rewards.stone_overspeed.weight == -150
        assert cfg.rewards.stone_backward_motion.weight == -100
        assert cfg.rewards.lane_keeping.weight == 45
        assert cfg.rewards.lane_keeping.params["lane_std"] == 0.18
        assert cfg.rewards.lane_keeping.params["heading_std"] == 0.25
        assert cfg.rewards.stone_lateral_motion.weight == -312.5
        assert cfg.rewards.stone_landing.weight == 20
        assert cfg.rewards.stone_milestone.weight == 10
        assert cfg.rewards.stone_support_loss.weight == -8.75
        assert cfg.rewards.floor_contact.weight == -15000.0
        assert cfg.rewards.stone_success.weight == 600.0
        assert cfg.rewards.base_height_l2.params["target_height"] == 0.3065
        assert cfg.terminations.floor_contact.params["grace_s"] == 0.12
        assert cfg.terminations.illegal_contact.func.__name__ == "base_contact_recovery"
        assert cfg.terminations.illegal_contact.params["threshold"] == 1.0
        assert cfg.terminations.illegal_contact.params["upright_threshold"] == 0.50
        assert cfg.terminations.illegal_contact.params["sensor_cfg"].body_names == ["base"]
        action = torch.zeros(raw.num_envs, raw.action_manager.total_action_dim, device=raw.device)
        for _ in range(8):
            _, reward, _, _, _ = env.step(action)
            assert torch.isfinite(reward).all()
        sensors = [s for name, s in raw.scene.sensors.items() if name.startswith("floor_contact_")]
        assert max(sensor.data.force_matrix_w[flat].norm(dim=-1).max().item() for sensor in sensors) < 1.0
        supported = raw.scene.sensors["contact_forces"].data.current_contact_time[:, wheel_sensor_ids] > 0.0
        assert (supported[stones].sum(dim=1) >= 2).all(), "梅花桩组出生后至少应有两轮支撑起点平台"
        print(
            f"混合场景检查通过：梅花桩 {int(stones.sum())}/{raw.num_envs}，"
            f"平地 {int(flat.sum())}/{raw.num_envs}，平地组位于桩间地面盒体外，"
            f"桩组速度 x={cmd.vel_command_b[stones, 0].min().item():.2f}.."
            f"{cmd.vel_command_b[stones, 0].max().item():.2f} m/s，平地 x/y/ω 命令均在配置范围内",
            flush=True,
        )
    finally:
        env.close()


try:
    main()
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
