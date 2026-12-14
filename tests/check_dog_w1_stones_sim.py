"""按地形等级评估教师或热启动盲策略，每个并行环境统计首个完整回合。"""

import argparse
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--student", action="store_true", help="评估蒸馏导出的学生 TorchScript 策略")
parser.add_argument("--teacher", help="学生评估时可选的动作对照模型，不参与环境控制")
parser.add_argument("--blind", action="store_true", help="从旧 HIM 权重初始化，测量盲策略基线")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--check_inputs", action="store_true", help="固定本体历史，分别消融局部图和足端计划并检查动作变化")
parser.add_argument("--trace", action="store_true", help="打印环境 0 的足端序号与地面触发轨迹")
parser.add_argument("--planner_only", action="store_true", help="忽略 Teacher 输出，仅验证规划器与足端 IK 的执行能力")
parser.add_argument("--max_steps", type=int, default=None, help="诊断模式最多运行的控制步数")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations
import robot_lab.tasks  # noqa: F401


def evaluate():
    task = "RobotLab-Isaac-Velocity-Stones-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
    if args.student:
        student = torch.jit.load(args.checkpoint, map_location=args.device).eval()
        if getattr(student, "direct", False):
            if args.teacher or args.planner_only:
                raise ValueError("直接动作学生不能与教师残差直接比较，也不能开启规划器控制")
            cfg.actions.joint_pos.planner_single_leg = False
            cfg.actions.joint_pos.direct_stones = True
            cfg.actions.joint_vel.stone_max_wheel_speed = None
            print("Student 直接关节动作，已关闭规划逆解和轮速前馈", flush=True)
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.scene.num_envs = args.num_envs
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.curriculum.terrain_levels = None
    cfg.commands.base_velocity.debug_vis = False
    cfg.observations.policy.history_length = agent.policy.history_length
    cfg.observations.policy.flatten_history_dim = True
    align_him_critic_observations(cfg, agent)
    env = HIMVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions,
                           history_order=agent.policy.history_order,
                           estimator_target_term_names=agent.policy.estimator_target_term_names)
    try:
        runner = HIMOnPolicyRunner(env, agent.to_dict(), device=env.device)
        if not args.student and not args.planner_only:
            runner.load(args.checkpoint, inference=not args.blind, weights_only=args.blind)
        obs = env.get_observations()
        raw = env.unwrapped
        cmd = raw.command_manager.get_term("base_velocity")
        if args.trace:
            planner_action = raw.action_manager._terms["joint_pos"]
            print(f"planner_action={type(planner_action).__name__} enabled={planner_action.cfg.planner_single_leg}", flush=True)
        stones = ~cmd.flat
        # ManagerBasedRLEnv 会在 step() 返回前重置 done 环境；先在 reset hook
        # 中缓存终止项，再用缓存统计 terminal episode，避免 reset 清空标志。
        terminal_goal = torch.zeros(raw.num_envs, dtype=torch.bool, device=env.device)
        terminal_success_reward = torch.zeros(raw.num_envs, device=env.device)
        terminal_floor = torch.zeros_like(terminal_goal)
        terminal_illegal = torch.zeros_like(terminal_goal)
        terminal_timeout = torch.zeros_like(terminal_goal)
        terminal_plan_index = torch.zeros(raw.num_envs, 4, dtype=torch.long, device=env.device)
        terminal_visited_stones = torch.zeros(raw.num_envs, 6, dtype=torch.bool, device=env.device)
        terminal_stone_complete_time = torch.full(
            (raw.num_envs,), float("inf"), device=env.device
        )
        illegal_body_ids, illegal_body_names = raw.scene.sensors["contact_forces"].find_bodies(
            ["base", ".*_hip"], preserve_order=True
        )
        terminal_illegal_bodies = torch.zeros(
            raw.num_envs, len(illegal_body_ids), dtype=torch.bool, device=env.device
        )
        terminal_pose = torch.zeros(raw.num_envs, 3, device=env.device)
        terminal_speed = torch.zeros(raw.num_envs, device=env.device)
        terminal_upright = torch.zeros(raw.num_envs, device=env.device)
        terminal_base_force = torch.zeros(raw.num_envs, device=env.device)
        original_reset_idx = raw._reset_idx

        def capture_terminal_terms(env_ids):
            terminal_goal[env_ids] = raw.termination_manager.get_term("stones_goal")[env_ids]
            terminal_success_reward[env_ids] = raw.reward_manager._episode_sums["stone_success"][env_ids]
            terminal_floor[env_ids] = raw.termination_manager.get_term("floor_contact")[env_ids]
            terminal_illegal[env_ids] = raw.termination_manager.get_term("illegal_contact")[env_ids]
            terminal_timeout[env_ids] = raw.termination_manager.time_outs[env_ids]
            body_force = raw.scene.sensors["contact_forces"].data.net_forces_w[:, illegal_body_ids].norm(dim=-1)
            terminal_illegal_bodies[env_ids] = body_force[env_ids] > 1.0
            robot_data = raw.scene["robot"].data
            terminal_pose[env_ids] = robot_data.root_pos_w[env_ids] - raw.scene.env_origins[env_ids]
            terminal_speed[env_ids] = torch.linalg.vector_norm(robot_data.root_lin_vel_w[env_ids], dim=1)
            terminal_upright[env_ids] = -robot_data.projected_gravity_b[env_ids, 2]
            terminal_base_force[env_ids] = body_force[env_ids, illegal_body_names.index("base")]
            plan = getattr(raw, "_dog_w1_stone_foot_plan", None)
            if plan is not None:
                terminal_plan_index[env_ids] = plan["index"][env_ids]
                terminal_visited_stones[env_ids] = plan["visited_stones"][env_ids]
                terminal_stone_complete_time[env_ids] = plan["stone_complete_time"][env_ids]
            return original_reset_idx(env_ids)

        raw._reset_idx = capture_terminal_terms
        active = stones.clone()
        success = torch.zeros_like(stones)
        success_reward_recorded = torch.zeros_like(stones)
        falls = torch.zeros_like(stones)
        illegal_episodes = torch.zeros_like(stones)
        timeout_episodes = torch.zeros_like(stones)
        ended_plan_index = torch.zeros(raw.num_envs, 4, dtype=torch.long, device=env.device)
        ended_success_reward = torch.zeros(raw.num_envs, device=env.device)
        ended_visited_stones = torch.zeros_like(terminal_visited_stones)
        ended_stone_complete_time = torch.full_like(terminal_stone_complete_time, float("inf"))
        ended_illegal_bodies = torch.zeros_like(terminal_illegal_bodies)
        ended_pose = torch.zeros_like(terminal_pose)
        ended_speed = torch.zeros_like(terminal_speed)
        ended_upright = torch.zeros_like(terminal_upright)
        ended_base_force = torch.zeros_like(terminal_base_force)
        max_x = raw.scene["robot"].data.root_pos_w[:, 0].clone()
        trace_step = 0
        terminal_x = max_x.clone()
        trace_env = int(torch.nonzero(stones, as_tuple=False)[0, 0].item()) if args.trace else 0
        if args.student:
            from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_lidar import StonesLidar

            if len(student.forward.schema.arguments) != 3:
                raise ValueError("此评估要求本体历史和雷达栅格双输入学生，请使用新版蒸馏脚本导出")
            if args.teacher:
                runner.load(args.teacher, inference=True)
                reference = runner.get_inference_policy()
            sensor = StonesLidar(raw.num_envs, env.device, raw.step_dt, args.seed + 1000, pitch_deg=getattr(student, "pitch", 0.))
            dones = torch.ones_like(stones)
            totals = torch.zeros(6, device=env.device)

            fast = getattr(student, "motor_hz", 0) == 200
            if fast:
                legs = raw.action_manager.get_term("joint_pos")
                wheels = raw.action_manager.get_term("joint_vel")
                data = raw.scene["robot"].data
                joint_ids = legs._joint_ids + wheels._joint_ids
                phase = torch.zeros(raw.num_envs, 2, device=env.device)
                ticks = torch.zeros_like(phase[:, 0])
                last = torch.zeros(raw.num_envs, 16, device=env.device)
                buffer = torch.zeros_like(obs)
                old_apply = legs.apply_actions

                def motor_step():
                    nonlocal buffer
                    q = data.joint_pos[:, legs._joint_ids] - legs._offset
                    dq = data.joint_vel[:, joint_ids]
                    gyro = data.root_ang_vel_b
                    frame = torch.cat((phase, gyro*.25, data.projected_gravity_b, cmd.vel_command_b,
                                       q, torch.zeros_like(last[:, :4]), dq*.05, last), 1)
                    buffer = torch.cat((buffer[:, 59:], frame), 1)
                    last.copy_(student(buffer, sensor_grid))
                    legs.process_actions(last[:, :12])
                    wheels.process_actions(last[:, 12:])
                    old_apply()
                    speed = cmd.vel_command_b[:, 0]
                    phase[:, 0] += torch.where(ticks < 44, .295/44, torch.where(speed > .1, speed, .39)*.005)
                    phase[:, 1] += gyro[:, 2]*.005
                    ticks.add_(1)
                legs.apply_actions = motor_step
                sensor_grid = torch.zeros(raw.num_envs, 2, 32, 20, device=env.device)

            def policy(history):
                grid = sensor.observe(raw, dones)
                if fast:
                    sensor_grid.copy_(grid)
                    for state in (buffer, ticks, last, phase):
                        state[dones.bool()] = 0.
                    history = buffer
                actions = student(history, grid)
                coverage = grid[:, 1].mean((1, 2))
                totals[0] += active.sum()
                totals[1] += (coverage * active).sum()
                totals[2] += ((coverage == 0) & active).sum()
                if args.check_inputs:
                    masked = student(history, torch.zeros_like(grid))
                    totals[3] += ((actions - masked).abs().mean(1) * active).sum()
                if args.teacher:
                    expected = reference(history)
                    totals[4] += ((actions - expected).square().mean(1) * active).sum()
                    totals[5] += (expected.square().mean(1) * active).sum()
                return actions
        elif args.planner_only:
            def policy(history):
                return torch.zeros(raw.num_envs, raw.action_manager.total_action_dim, device=env.device)
        else:
            policy = runner.get_inference_policy()
            if args.check_inputs:
                with torch.inference_mode():
                    critic = env.get_critic_observations()
                    baseline = policy(obs)
                    for name in ("local_elevation", "foot_plan"):
                        masked = critic.clone()
                        masked[:, env.critic_term_slices[name]] = 0.
                        changed = runner.alg.actor_critic.act_inference(obs, masked)
                        effect = (baseline[stones] - changed[stones]).abs().mean()
                        print(f"清零 {name} 后策略动作平均绝对变化 {effect.item():.6g}", flush=True)
                        assert torch.isfinite(effect) and effect > 0, name
        if args.trace:
            body_ids, _ = raw.scene["robot"].find_bodies(
                ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
            )
            initial_z = raw.scene["robot"].data.body_pos_w[trace_env, body_ids, 2] - raw.scene.env_origins[trace_env, 2]
            print(f"trace env={trace_env} initial base_z={raw.scene['robot'].data.root_pos_w[trace_env, 2].item():.3f} wheel_z={initial_z.tolist()}", flush=True)
        wheel_ids, _ = raw.scene.sensors["contact_forces"].find_bodies(".*_foot")
        with torch.inference_mode():
            step_limit = raw.max_episode_length + 1 if args.max_steps is None else min(
                raw.max_episode_length + 1, args.max_steps,
            )
            for _ in range(step_limit):
                terminal_goal.zero_()
                terminal_floor.zero_()
                terminal_illegal.zero_()
                terminal_timeout.zero_()
                x = raw.scene["robot"].data.root_pos_w[:, 0].clone()
                max_x = torch.where(active, torch.maximum(max_x, x), max_x)
                if args.trace and active[trace_env] and trace_step % 10 == 0:
                    plan = getattr(raw, "_dog_w1_stone_foot_plan", None)
                    wheel_body_ids, _ = raw.scene["robot"].find_bodies(
                        ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
                    )
                    wheel_sensor_ids, _ = raw.scene.sensors["contact_forces"].find_bodies(
                        ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True
                    )
                    base_sensor_id, _ = raw.scene.sensors["contact_forces"].find_bodies("base")
                    wheel_joint_ids, _ = raw.scene["robot"].find_joints(
                        ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"],
                        preserve_order=True,
                    )
                    contact = raw.scene.sensors["contact_forces"].data.current_contact_time[
                        trace_env, wheel_sensor_ids
                    ] > 0
                    position = raw.scene["robot"].data.root_pos_w[trace_env, :2] - raw.scene.env_origins[trace_env, :2]
                    feet = raw.scene["robot"].data.body_pos_w[
                        trace_env, wheel_body_ids, :3
                    ] - raw.scene.env_origins[trace_env, None, :3]
                    indices = plan["index"][trace_env].tolist() if plan is not None else []
                    reached = int(plan["visited_stones"][trace_env].sum().item()) if plan is not None else 0
                    targets = plan["targets"][torch.arange(4, device=env.device), plan["index"][trace_env]].tolist() if plan is not None else []
                    path_xyz = plan["path"][trace_env].tolist() if plan is not None and "path" in plan else []
                    command = cmd.vel_command_b[trace_env, 0].item()
                    actual = raw.scene["robot"].data.root_lin_vel_b[trace_env, 0].item()
                    base_z = (raw.scene["robot"].data.root_pos_w[trace_env, 2]
                              - raw.scene.env_origins[trace_env, 2]).item()
                    upright = -raw.scene["robot"].data.projected_gravity_b[trace_env, 2].item()
                    support_count = int(contact.sum().item())
                    base_force = raw.scene.sensors["contact_forces"].data.net_forces_w[
                        trace_env, base_sensor_id
                    ].norm(dim=-1).max().item()
                    target_errors = (feet[:, :2] - torch.tensor(
                        targets, device=env.device, dtype=feet.dtype,
                    )).norm(dim=-1).tolist()
                    wheel_velocity = raw.scene["robot"].data.joint_vel[trace_env, wheel_joint_ids].tolist()
                    print(f"trace step={trace_step} base={position.tolist()} base_z={base_z:.3f} upright={upright:.2f} base_force={base_force:.1f}N support={support_count}/4 vx={actual:.2f}/{command:.2f} wheel_vel={wheel_velocity} feet_xyz={feet.tolist()} contact={contact.tolist()} plan={indices} target_error={target_errors} targets={targets} path={path_xyz} stones={reached}/6", flush=True)
                obs, reward, dones, _ = env.step(policy(obs))
                trace_step += 1
                assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
                ended = active & dones.bool()
                success |= ended & terminal_goal
                success_reward_recorded |= ended & (terminal_success_reward > 0.0)
                falls |= ended & terminal_floor
                illegal_episodes |= ended & terminal_illegal
                timeout_episodes |= ended & terminal_timeout
                ended_plan_index = torch.where(ended[:, None], terminal_plan_index, ended_plan_index)
                ended_success_reward = torch.where(ended, terminal_success_reward, ended_success_reward)
                ended_visited_stones |= ended[:, None] & terminal_visited_stones
                ended_stone_complete_time = torch.where(
                    ended, terminal_stone_complete_time, ended_stone_complete_time
                )
                ended_illegal_bodies |= ended[:, None] & terminal_illegal_bodies
                ended_pose = torch.where(ended[:, None], terminal_pose, ended_pose)
                ended_speed = torch.where(ended, terminal_speed, ended_speed)
                ended_upright = torch.where(ended, terminal_upright, ended_upright)
                ended_base_force = torch.where(ended, terminal_base_force, ended_base_force)
                terminal_x = torch.where(ended, x, terminal_x)
                active &= ~ended
                if not active.any():
                    break
        if args.max_steps is None:
            assert not active.any()
            assert torch.equal(success, success_reward_recorded), "成功终止与成功奖励不一致"
            assert ended_visited_stones[success].all(), "成功回合漏桩"
        if args.student:
            stats = (totals / totals[0].clamp_min(1)).tolist()
            print(f"桩组有效格平均占比 {stats[1]:.2%}，全空帧占比 {stats[2]:.2%}", flush=True)
            if args.check_inputs:
                print(f"清零雷达栅格后动作平均绝对变化 {stats[3]:.6g}", flush=True)
                if args.max_steps is None:
                    assert stats[3] > 0, "学生策略未响应雷达输入"
            if args.teacher:
                print(f"学生闭环动作 MSE {stats[4]:.6g}，相对均方根误差 {(stats[4]/max(stats[5],1e-9))**.5:.2%}", flush=True)
        max_progress = (max_x[stones] - raw.scene.env_origins[stones, 0]).median().item()
        fall_progress = (
            (terminal_x[falls] - raw.scene.env_origins[falls, 0]).median().item()
            if falls.any() else 0.0
        )
        illegal_count = int(illegal_episodes.sum())
        timeout_count = int(timeout_episodes.sum())
        final_plan_median = ended_plan_index[stones].sum(dim=1).float().median().item()
        reached_stone_count = ended_visited_stones[stones].sum(dim=1)
        reached_stones_median = reached_stone_count.float().median().item()
        completed_six_count = int((reached_stone_count == 6).sum())
        six_time_mask = stones & torch.isfinite(ended_stone_complete_time)
        six_time_median = (
            ended_stone_complete_time[six_time_mask].median().item()
            if six_time_mask.any() else float("nan")
        )
        illegal_progress = (
            (terminal_x[illegal_episodes & stones] - raw.scene.env_origins[illegal_episodes & stones, 0]).median().item()
            if (illegal_episodes & stones).any() else 0.0
        )
        body_hits = {
            name: int(ended_illegal_bodies[stones, index].sum())
            for index, name in enumerate(illegal_body_names)
        }
        illegal_mask = illegal_episodes & stones
        illegal_pose_median = ended_pose[illegal_mask].median(dim=0).values.tolist() if illegal_mask.any() else [0.0] * 3
        illegal_speed_median = ended_speed[illegal_mask].median().item() if illegal_mask.any() else 0.0
        illegal_upright_median = ended_upright[illegal_mask].median().item() if illegal_mask.any() else 0.0
        illegal_base_force_median = ended_base_force[illegal_mask].median().item() if illegal_mask.any() else 0.0
        print(
            f"完整过桩 {int(success.sum())}/{int(stones.sum())}，"
            f"stone_success奖励事件 {int(success_reward_recorded.sum())}/{int(stones.sum())}，"
            f"成功奖励回合累计中位数 {ended_success_reward[stones].median().item():.1f}，"
            f"桩组触地 {int(falls.sum())}/{int(stones.sum())}，平地组 {int((~stones).sum())} 个环境不计入过桩统计，"
            f"最大前进距离中位数 {max_progress:.2f} m，触地前一控制步位置中位数 {fall_progress:.2f} m，"
            f"非法接触 {illegal_count}，超时 {timeout_count}，非法接触位置中位数 {illegal_progress:.2f} m，"
            f"不同桩完成数中位数 {reached_stones_median:.1f}/6、完成6/6 {completed_six_count}/{int(stones.sum())}，"
            f"完成6桩时间中位数 {six_time_median:.2f} s，"
            f"终止时四轮计划序号总和中位数 {final_plan_median:.1f}，碰撞刚体计数 {body_hits}，"
            f"非法终止位姿中位数 xyz={illegal_pose_median} m、速度={illegal_speed_median:.2f} m/s、"
            f"upright={illegal_upright_median:.2f}、base接触力={illegal_base_force_median:.1f} N"
        )
    finally:
        env.close()


try:
    evaluate()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    raise
else:
    sys.stdout.flush()
    app.close()
