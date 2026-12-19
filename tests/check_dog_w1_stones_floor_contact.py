"""在 Isaac Sim 中验证桩顶不会触发地面过滤，桩间地面接触会触发失败奖励。"""

import argparse
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=2)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import robot_lab.tasks  # noqa: F401


def main():
    task = "RobotLab-Isaac-Velocity-StonesLegacy-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.seed = 42
    cfg.sim.device = args.device
    cfg.scene.num_envs = args.num_envs
    cfg.commands.base_velocity.debug_vis = False
    env = gym.make(task, cfg=cfg)
    try:
        raw = env.unwrapped
        env.reset()
        cmd = raw.command_manager.get_term("base_velocity")
        stone_ids = torch.nonzero(~cmd.flat, as_tuple=False).flatten()
        assert stone_ids.numel() > 0
        test_env = int(stone_ids[0].item())
        initial_command = cmd.vel_command_b[stone_ids, 0]
        assert initial_command.min() >= 0.385 and initial_command.max() <= 0.395
        torch.testing.assert_close(cmd.speed[stone_ids], initial_command)
        wheels, _ = raw.scene["robot"].find_bodies(
            ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
        )
        wheel_sensor_ids, _ = raw.scene.sensors["contact_forces"].find_bodies(
            ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
        )
        sensors = [v for k, v in raw.scene.sensors.items() if k.startswith("floor_contact_")]
        assert len(sensors) == 17
        action = torch.zeros(raw.num_envs, raw.action_manager.total_action_dim, device=raw.device)
        for _ in range(15):
            env.step(action)
        supported = raw.scene.sensors["contact_forces"].data.current_contact_time[:, wheel_sensor_ids] > 0
        print(f"出生后各轮支撑数 {supported[stone_ids].sum(dim=1).tolist()}", flush=True)
        assert supported[stone_ids].sum(dim=1).min() >= 3, "轮底对准起点平台后应建立至少三点支撑"
        plan = raw._dog_w1_stone_foot_plan
        assert not plan["visited_stones"][stone_ids].any(), "起点支撑不能计为已落桩"
        assert raw.scene["contact_forces"].data.net_forces_w.norm(dim=-1).max() > 1
        peak = max(s.data.force_matrix_w.norm(dim=-1).max().item() for s in sensors)
        assert peak < 1, peak
        print(f"平台支撑，地面过滤力 {peak:.3f} N", flush=True)

        robot = raw.scene["robot"]
        ids = torch.tensor([test_env], device=raw.device)
        # 让规划器自然迈到 S1，验证未借助移动机身的真实落桩事件。
        swing_seen = False
        for _ in range(25):
            env.step(action)
            plan = raw._dog_w1_stone_foot_plan
            swing_seen |= plan["trajectory_error"][test_env].item() > 0
            if plan["landing"][test_env, 0] > 0:
                assert plan["index"][test_env, 0] == 1 and swing_seen
                assert plan["visited_stones"][test_env, 0]
                assert plan["stone_milestone"][test_env] > 0.0
                assert torch.isinf(plan["stone_complete_time"][test_env])
                assert not raw.termination_manager.get_term("floor_contact")[test_env]
                score = cfg.rewards.stone_landing.weight * plan["landing"][test_env, 0].item()
                print(f"左前轮落 S1，接触奖励 {score:.2f}，新增1/6桩里程碑，目标切换至 S3", flush=True)
                break
        else:
            raise AssertionError("未检测到左前轮首次落 S1")
        pose = robot.data.root_pose_w[ids].clone()
        pose[0, 0] = raw.scene.env_origins[test_env, 0] + 1.05
        pose[0, 1] = raw.scene.env_origins[test_env, 1] + 0.8
        pose[0, 2] = raw.scene.env_origins[test_env, 2] + 0.43
        robot.write_root_pose_to_sim(pose, env_ids=ids)
        velocity = torch.zeros(1, 6, device=raw.device)
        robot.write_root_velocity_to_sim(velocity, env_ids=ids)
        for _ in range(30):
            _, reward, terminated, _, _ = env.step(action)
            if raw.termination_manager.get_term("floor_contact")[test_env]:
                floor_terminated = raw.termination_manager.get_term("floor_contact")
                assert terminated[test_env] and floor_terminated.sum() == 1
                print(f"地面碰撞触发环境 {test_env} 真终止，总奖励 {reward[test_env].item():.2f}", flush=True)
                break
        else:
            raise AssertionError("指定地面接触未触发")

        env.reset()
        env.step(action)
        assert not raw.termination_manager.get_term("floor_contact").any()
        floor_state = raw._dog_w1_floor_contact
        assert not floor_state["failed"].any()
        assert torch.count_nonzero(floor_state["elapsed"]) == 0
        print("跌落环境 reset 后，接触计时与失败锁存均已清除", flush=True)
    finally:
        env.close()


try:
    main()
except BaseException:
    import traceback
    traceback.print_exc()
    raise
else:
    app.close()
