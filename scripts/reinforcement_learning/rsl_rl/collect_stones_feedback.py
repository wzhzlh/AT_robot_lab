"""按电机更新频率记录教师闭环样本，保留教师自身的残差历史。"""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--teacher", required=True)
parser.add_argument("--student", help="混合执行学生动作，在偏移状态记录教师纠正标签")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=384)
parser.add_argument("--seed", type=int, default=43)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.output.parent.mkdir(parents=True, exist_ok=True)
app = AppLauncher(args).app
import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import robot_lab.tasks
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_layout import lidar_contract
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_lidar import StonesLidar

task = "RobotLab-Isaac-Velocity-StonesLegacy-ATDog-DogW1-v0"
cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
cfg.seed = args.seed
cfg.scene.num_envs = args.num_envs
cfg.sim.device = args.device
cfg.commands.base_velocity.debug_vis = False
cfg.observations.policy.history_length = agent.policy.history_length
cfg.observations.policy.flatten_history_dim = True
align_him_critic_observations(cfg, agent)
env = HIMVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions,
    history_order=agent.policy.history_order, estimator_target_term_names=agent.policy.estimator_target_term_names)
try:
    runner = HIMOnPolicyRunner(env, agent.to_dict(), device=env.device)
    runner.load(args.teacher, inference=True)
    policy = runner.get_inference_policy()
    raw = env.unwrapped
    cmd = raw.command_manager.get_term("base_velocity")
    robot = raw.scene["robot"]
    data = robot.data
    legs = raw.action_manager.get_term("joint_pos")
    wheels = raw.action_manager.get_term("joint_vel")
    ids = legs._joint_ids + wheels._joint_ids
    lidar = StonesLidar(raw.num_envs, env.device, raw.step_dt, args.seed + 1000)
    states, maps, commands, resets = [], [], [], []
    apply = wheels.apply_actions

    if args.student:
        student = torch.jit.load(args.student, map_location=env.device).eval()
        if not getattr(student, "no_planner", False):
            raise ValueError("混合采集仅支持直接蒸馏学生")
        history = torch.zeros(raw.num_envs, 354, device=env.device)
        last = torch.zeros(raw.num_envs, 16, device=env.device)
        # 每个环境使用不同混合权重，保留部分纯教师轨迹。
        weight = torch.linspace(0., 1., raw.num_envs, device=env.device)[:,None]
        weight = ((weight - .20) * 1.25).clamp_min(0.)
        weight[cmd.flat] = 0.

    def record():
        apply()
        q = data.joint_pos[:, legs._joint_ids] - legs._offset
        a = (data.joint_pos_target[:, legs._joint_ids] - legs._offset) / legs._scale
        v = data.joint_vel_target[:, wheels._joint_ids] / wheels._scale
        xyz = data.root_pos_w - raw.scene.env_origins
        states.append(torch.cat((cmd.reference_x()[:, None], xyz, data.heading_w[:, None],
                       data.root_ang_vel_b, data.projected_gravity_b, q, data.joint_vel[:, ids], a, v,
                       cmd.physics_ticks[:, None], cmd.speed[:, None]), 1).cpu())

        if args.student:
            command = cmd.vel_command_b.clone()
            command[:,0] = torch.where(cmd.flat, command[:,0], cmd.speed)
            frame = torch.cat((last[:,:2]*0, data.root_ang_vel_b*.25, data.projected_gravity_b,
                               command, q, last[:,:4]*0, data.joint_vel[:,ids]*.05, last), 1)
            history.copy_(torch.cat((history[:,59:], frame), 1))
            last.copy_(torch.lerp(torch.cat((a,v),1), student(history,grid), weight))
            robot.set_joint_position_target(last[:,:12]*legs._scale+legs._offset, joint_ids=legs._joint_ids)
            robot.set_joint_velocity_target(last[:,12:]*wheels._scale, joint_ids=wheels._joint_ids)

    wheels.apply_actions = record
    obs = env.get_observations()
    done = torch.ones_like(cmd.flat)
    with torch.inference_mode():
        for i in range(480):
            commands.append(cmd.vel_command_b.cpu().clone())
            resets.append(done.bool().cpu().clone())
            grid = lidar.observe(raw, done)
            maps.append(grid.half().cpu())
            if args.student:
                history[done.bool()] = 0
                last[done.bool()] = 0
            obs, _, done, _ = env.step(policy(obs))
            if i % 100 == 0:
                print("采集", i, flush=True)
    torch.save(dict(commands=torch.stack(commands), resets=torch.stack(resets), flat=cmd.flat.cpu(), states=torch.stack(states), maps=torch.stack(maps), grid=lidar_contract(),
                    teacher=args.teacher, seed=args.seed, student=args.student), args.output)
    print(f"采集完成，已保存 {len(maps)} 帧地图和 {len(states)} 步电机状态到 {args.output}", flush=True)
finally:
    env.close()
    app.close()
