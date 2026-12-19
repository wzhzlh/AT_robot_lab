"""按地形等级评估教师或热启动盲策略，每个并行环境统计首个完整回合。"""

import argparse
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--collect_joint", help="保存无规划教师的闭环示范")
parser.add_argument("--flat_policy", default="logs/rsl_rl/atdog_dog_w1_flat_him/Flat/exported/policy.pt")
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
parser.add_argument("--show_lidar", action=argparse.BooleanOptionalAction, default=None,
                    help="显示首个桩组学生的雷达高程方格，有窗口时默认开启")
parser.add_argument("--terrain_feedback", action="store_true", help="由学生雷达栅格选择步态和修正进度")
parser.add_argument("--layout", choices=["normal","mirror","shift","floor"], default="normal")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations
import robot_lab.tasks  # noqa: F401


def evaluate():
    task = "RobotLab-Isaac-Velocity-StonesLegacy-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
    unified = False
    if args.collect_joint and (not args.student or args.check_inputs or args.layout != "normal"):
        raise ValueError("采集需要 --student 和标准场景，关闭消融测试")
    if args.student:
        student = torch.jit.load(args.checkpoint, map_location=args.device).eval()
        direct_net = getattr(student, "no_planner", False)
        unified = bool(args.collect_joint) or getattr(student, "unified_stones", False)
        if unified:
            from robot_lab.him.stones_unified import JointTeacher
            flat = torch.jit.load(args.flat_policy, map_location=args.device).eval()
            if args.collect_joint:
                if not direct_net or getattr(student, "unified_stones", False):
                    raise ValueError("采集需使用直接关节过桩网络")
                teacher = JointTeacher(flat, student).eval()
            cfg.commands.base_velocity.joint_teacher = True
            cfg.observations.critic.foot_plan = None
            for key in ("foothold_approach", "foothold_trajectory", "stone_landing", "stone_milestone"):
                setattr(cfg.rewards, key, None)
        if direct_net and args.terrain_feedback:
            raise ValueError("直接蒸馏学生禁止挂接旧地形相位控制器")
        if getattr(student, "direct", False):
            if args.teacher or args.planner_only:
                raise ValueError("直接动作学生不能与教师残差直接比较，也不能开启规划器控制")
            cfg.actions.joint_pos.planner_single_leg = False
            cfg.actions.joint_pos.direct_stones = True
            cfg.actions.joint_vel.stone_max_wheel_speed = None
            print("Student 直接关节动作，已关闭规划逆解和轮速前馈", flush=True)
    if (args.terrain_feedback or args.layout != "normal") and (
            not args.student or getattr(student, "motor_hz", 0) != 200):
        raise ValueError("地形测试需要 200 Hz 反馈学生")
    if args.student:
        from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_layout import (
            STONE_XY, SUPPORTS, FLOOR_Z, HEIGHT,
        )
        centers = [(x + (.05 if args.layout == "shift" and i in (1,3) else 0.),
                    -y if args.layout == "mirror" else y) for i,(x,y) in enumerate(STONE_XY)]
        boxes = [(1.55,0.,8.,0.,FLOOR_Z)]
        for i,(x,y) in enumerate(centers):
            obj = getattr(cfg.scene, f"stone_{i+1}")
            obj.init_state.pos = (x,y,-1. if args.layout=="floor" else FLOOR_Z + HEIGHT/2)
            if args.layout != "floor":
                boxes.append((x,y,.20,FLOOR_Z,FLOOR_Z+HEIGHT))
        if args.layout == "floor":
            cfg.scene.start_platform.spawn.size = (6.,6.,HEIGHT)
            cfg.scene.start_platform.init_state.pos = (1.55,0.,FLOOR_Z+HEIGHT/2)
            cfg.scene.end_platform.init_state.pos = (3.1,0.,-1.)
            boxes.append((1.55,0.,6.,FLOOR_Z,FLOOR_Z+HEIGHT))
        else:
            boxes.extend((x,y,size,FLOOR_Z,FLOOR_Z+HEIGHT) for x,y,size in (SUPPORTS[0],SUPPORTS[-1]))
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
        runner = None if unified else HIMOnPolicyRunner(env, agent.to_dict(), device=env.device)
        if not args.student and not args.planner_only:
            runner.load(args.checkpoint, inference=not args.blind, weights_only=args.blind)
        obs = env.get_observations()
        raw = env.unwrapped
        cmd = raw.command_manager.get_term("base_velocity")
        if args.trace:
            planner_action = raw.action_manager._terms["joint_pos"]
            print(f"planner_action={type(planner_action).__name__} enabled={planner_action.cfg.planner_single_leg}", flush=True)
        stones = ~cmd.flat
        floor_test = unified and args.layout == "floor"
        if floor_test:
            requests = obs.new_tensor([[.39,0,0],[-.4,0,0],[0,.3,0],[0,0,.6],[0,0,0]])
            groups = torch.arange(int(stones.sum()), device=env.device) % len(requests)
            measured = obs.new_zeros((len(groups),3))
            counts = obs.new_zeros(len(groups))
            update_command = cmd._update_command

            def floor_command():
                update_command()
                cmd.vel_command_b[stones] = requests[groups]

            cmd._update_command = floor_command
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
            if unified:
                terminal_visited_stones[env_ids] = cmd.visited[env_ids]
                terminal_stone_complete_time[env_ids] = cmd.complete_time[env_ids]
            return original_reset_idx(env_ids)

        raw._reset_idx = capture_terminal_terms
        active = stones.clone()
        # 只统计首回合，使用真实轮心位置判断后轮跨越时对角前轮是否也离地。
        from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_planner import WHEEL_Z
        diagonal_ids = raw.scene["robot"].find_bodies(
            ["FL_foot", "FR_foot", "RR_foot", "RL_foot"], preserve_order=True
        )[0]
        rear_sensor = raw.scene.sensors["contact_forces"]
        rear_ids = rear_sensor.find_bodies(["RR_foot", "RL_foot"], preserve_order=True)[0]
        prev_loaded = torch.zeros(raw.num_envs, 2, dtype=torch.bool, device=env.device)
        height_history = torch.zeros(round(.10 / raw.step_dt), raw.num_envs, 2, device=env.device)
        landing_counts = torch.zeros(2, dtype=torch.long, device=env.device)
        lifted_counts = torch.zeros_like(landing_counts)
        rear_frames = torch.zeros(2, dtype=torch.long, device=env.device)
        dual_frames = torch.zeros_like(rear_frames)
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
            from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_lidar import StonesLidar, StonesLidarMarkers

            if len(student.forward.schema.arguments) != 3:
                raise ValueError("此评估要求本体历史和雷达栅格双输入学生，请使用新版蒸馏脚本导出")
            if args.teacher:
                runner.load(args.teacher, inference=True)
                reference = runner.get_inference_policy()
            sensor = StonesLidar(raw.num_envs, env.device, raw.step_dt, args.seed + 1000, boxes=boxes)
            # 只给评估器更新触桩判据。地形控制器不接收布局名称或真值桩坐标。
            (cmd.centers if unified else cmd.planner.centers).copy_(torch.tensor(centers,device=env.device))
            if args.terrain_feedback:
                from robot_lab.him.stones_terrain import TerrainFeedback
                terrain = torch.jit.script(TerrainFeedback(student).to(env.device).eval())
                route = torch.zeros(raw.num_envs,3,device=env.device)
                modes = torch.zeros(4,device=env.device)
                peak = torch.zeros_like(route[:,1])
                first_lift = torch.zeros_like(route[:,1])
                first_cross = torch.zeros_like(first_lift)
                first_contact = torch.zeros_like(first_lift)
                front_ids = rear_sensor.find_bodies(["FL_foot","FR_foot"], preserve_order=True)[0]
            show_grid = not args.headless if args.show_lidar is None else args.show_lidar
            overlay = None
            if show_grid and stones.any():
                overlay = StonesLidarMarkers(int(stones.nonzero()[0, 0]))
                print(f"雷达栅格 env={overlay.env_id}，蓝色低处、青色中间高度、橙色高处，未观测格留空")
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
                if direct_net:
                    # 学生内部已处理零指令，轮速不再受教师终点时钟控制。
                    wheels.velocity_target = lambda: wheels.processed_actions

                motor_tick = 0
                if unified:
                    assert cmd.planner is None
                    flat_history = torch.zeros_like(obs)
                    flat_active = stones.clone() if floor_test else cmd.flat.clone()
                    flat_stats = torch.zeros(2, device=env.device)
                    records = []

                def motor_step():
                    nonlocal buffer, motor_tick
                    q = data.joint_pos[:, legs._joint_ids] - legs._offset
                    dq = data.joint_vel[:, joint_ids]
                    gyro = data.root_ang_vel_b
                    command = cmd.vel_command_b
                    if direct_net and not unified:
                        # 使用原始速度请求，避免教师按轨迹进度生成的停车信号泄漏给学生。
                        command = command.clone()
                        command[:, 0] = torch.where(cmd.flat, command[:, 0], cmd.speed)
                    frame = torch.cat((phase, gyro*.25, data.projected_gravity_b, command,
                                       q, torch.zeros_like(last[:, :4]), dq*.05, last), 1)
                    buffer = torch.cat((buffer[:, 59:], frame), 1)
                    if unified:
                        both = torch.cat((flat_history, buffer), 1)
                        if args.collect_joint:
                            last.copy_(teacher(both, sensor_grid, stones))
                            if motor_tick % 4 == 0:
                                records.append((both.cpu(), sensor_grid.half().cpu(), last.cpu(), (active | flat_active).cpu()))
                        else:
                            last.copy_(student(both, sensor_grid))
                        motor_tick += 1
                        mismatch = (last - flat(flat_history)).abs().amax(1) > .001
                        flat_stats[0] += flat_active.sum()
                        flat_stats[1] += (flat_active & mismatch).sum()
                    elif args.terrain_feedback:
                        last.copy_(terrain(buffer, sensor_grid, route))
                    else:
                        last.copy_(student(buffer, sensor_grid))
                    legs.process_actions(last[:, :12])
                    wheels.process_actions(last[:, 12:])
                    old_apply()
                    if direct_net:
                        return
                    speed = cmd.vel_command_b[:, 0]
                    advance = torch.where(ticks < 44, .295/44, torch.where(speed > .1, speed, .39)*.005)
                    if args.terrain_feedback:
                        running = (route[:,2].abs()==1) & ((speed > .05) | (phase[:,0] >= 2.95))
                        advance = torch.where(running,advance,0.)
                    phase[:, 0] += advance
                    phase[:, 1] += gyro[:, 2]*.005
                    ticks.add_(running.float() if args.terrain_feedback else 1)
                legs.apply_actions = motor_step
                sensor_grid = torch.zeros(raw.num_envs, 2, 48, 48, device=env.device)

            def policy(history):
                grid = sensor.observe(raw, dones)
                if overlay is not None:
                    overlay.draw(sensor, raw, grid)
                if fast:
                    sensor_grid.copy_(grid)
                    for state in (buffer, ticks, last, phase):
                        state[dones.bool()] = 0.
                    if unified:
                        flat_history.copy_(history)
                        history = torch.cat((history, buffer), 1)
                    else:
                        history = buffer
                if args.collect_joint:
                    actions = teacher(history, grid, stones)
                elif args.terrain_feedback:
                    route[dones.bool()] = 0.
                    route.copy_(terrain.observe(grid,phase[:,0],route))
                    for i,code in enumerate((1,-1,2,0)):
                        modes[i] += ((route[:,2]==code) & active).sum()
                    peak.copy_(torch.where(active,torch.maximum(peak,route[:,1].abs()),peak))
                    actions = terrain(history,grid,route)
                else:
                    actions = student(history, grid)
                coverage = grid[:, 1].mean((1, 2))
                totals[0] += active.sum()
                totals[1] += (coverage * active).sum()
                totals[2] += ((coverage == 0) & active).sum()
                if args.check_inputs:
                    empty = torch.zeros_like(grid)
                    masked = terrain(history,empty,terrain.observe(empty,phase[:,0],route)) if args.terrain_feedback else student(history,empty)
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
                    )).norm(dim=-1).tolist() if targets else []
                    wheel_velocity = raw.scene["robot"].data.joint_vel[trace_env, wheel_joint_ids].tolist()
                    print(f"trace step={trace_step} base={position.tolist()} base_z={base_z:.3f} upright={upright:.2f} base_force={base_force:.1f}N support={support_count}/4 vx={actual:.2f}/{command:.2f} wheel_vel={wheel_velocity} feet_xyz={feet.tolist()} contact={contact.tolist()} plan={indices} target_error={target_errors} targets={targets} path={path_xyz} stones={reached}/6", flush=True)
                data = raw.scene["robot"].data
                height = data.body_pos_w[:, diagonal_ids, 2] - raw.scene.env_origins[:, 2:3] - WHEEL_Z
                if args.terrain_feedback:
                    # 用实际前轮高出桩面 3 cm 的时刻交叉验证，不用网络预测的起步侧代替。
                    lifted = height[:,:2] > .03
                    single = lifted.sum(1) == 1
                    first_lift = torch.where(active & single & (first_lift == 0),
                                             lifted[:,0].float()-lifted[:,1].float(),first_lift)
                    front_xy = data.body_pos_w[:,diagonal_ids[:2],:2] - raw.scene.env_origins[:,None,:2]
                    cross = front_xy[:,:,0] > .60
                    load = rear_sensor.data.net_forces_w[:,front_ids,2] > 2.
                    on_first = (front_xy - cmd.planner.centers[0]).abs().amax(2) <= .10
                    hit = on_first & load & (height[:,:2].abs() < .025)
                    for mask, event in ((cross,first_cross),(hit,first_contact)):
                        event.copy_(torch.where(active & mask.any(1) & (event==0),
                            torch.where(mask.all(1), 2., mask[:,0].float()-mask[:,1].float()),event))
                # 过滤出生、倒地和轻微接触弹跳，按 [RR→FL, RL→FR] 分别计数。
                reference = cmd.reference_x()
                moving = active & (reference > .32) & (reference < 2.94) & (data.projected_gravity_b[:, 2] < -.9)
                rear_air = (height[:, 2:] > .01) & moving[:, None]
                # 只计后轮从空中回到桩面或平台时的接触沿，忽略连续承重。
                loaded = rear_sensor.data.net_forces_w[:, rear_ids, 2] > 2.
                slot = trace_step % len(height_history)
                landing = loaded & ~prev_loaded & moving[:, None]
                landing &= (height[:, 2:].abs() < .025) & (height_history[slot] > .015)
                landing_counts += landing.sum(0)
                lifted_counts += (landing & (height[:, :2] > .01)).sum(0)
                height_history[slot].copy_(height[:, 2:])
                prev_loaded = loaded
                rear_frames += rear_air.sum(0)
                dual_frames += (rear_air & (height[:, :2] > .01)).sum(0)
                if floor_test:
                    cmd.vel_command_b[stones] = requests[groups]
                    obs[stones,-51:-48] = requests[groups]
                obs, reward, dones, _ = env.step(policy(obs))
                if floor_test and trace_step >= 50:
                    valid = (active & ~dones.bool())[stones]
                    speed = torch.cat((data.root_lin_vel_b[:,:2],data.root_ang_vel_b[:,2:3]),1)
                    measured += speed[stones] * valid[:,None]
                    counts += valid
                trace_step += 1
                assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
                if unified:
                    flat_active &= ~dones.bool()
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
        if args.terrain_feedback:
            print("首次单前轮离地 左/右/未检测", [int(((first_lift==v)&stones).sum()) for v in (1,-1,0)])
            for name, event in (("越出平台", first_cross),("接触首桩",first_contact)):
                print(name,"左/右/同时/未检测", [int(((event==v)&stones).sum()) for v in (1,-1,2,0)],flush=True)
            print("雷达模式帧占比 左先/右先/滚动/等待", (modes/modes.sum()).tolist(),
                  "相位修正峰值中位数 mm", float(peak[stones].median()*1000),flush=True)
        if unified:
            print("平地电机帧数及偏离原策略帧数", flat_stats.tolist(), flush=True)
            if args.collect_joint:
                from pathlib import Path
                dest = Path(args.collect_joint)
                dest.parent.mkdir(parents=True, exist_ok=True)
                samples = {k:torch.stack(v) for k,v in zip(("history","grid","actions","active"),zip(*records))}
                torch.save(dict(**samples, obstacle=stones.cpu(), flat=args.flat_policy,
                                stones=args.checkpoint, seed=args.seed), dest)
                print("保存示范", dest, flush=True)
        if args.layout == "floor":
            if floor_test:
                for i, request in enumerate(requests):
                    mask = (groups==i) & (counts>0)
                    if mask.any():
                        print("平地目标与实测均速", request.tolist(),
                              (measured[mask]/counts[mask,None]).mean(0).tolist(),int(mask.sum()),flush=True)
            print("连续平台前进位置中位数",float((max_x-raw.scene.env_origins[:,0])[stones].median()),flush=True)
            return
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
        for pair, dual, total in zip(("RR→FL", "RL→FR"), dual_frames.tolist(), rear_frames.tolist()):
            if total:
                print(f"{pair} 后轮离地期间对角前轮也离地超过 1 cm 的帧占比 {dual}/{total} ({dual/total:.2%})")
        for pair, lifted, total in zip(("RR→FL", "RL→FR"), lifted_counts.tolist(), landing_counts.tolist()):
            if total:
                print(f"{pair} 后轮落地时对角前轮离地超过 1 cm 的事件占比 {lifted}/{total} ({lifted/total:.2%})")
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
        plan_report = "" if unified else f"终止时四轮计划序号总和中位数 {final_plan_median:.1f}，"
        print(
            f"完整过桩 {int(success.sum())}/{int(stones.sum())}，"
            f"stone_success奖励事件 {int(success_reward_recorded.sum())}/{int(stones.sum())}，"
            f"成功奖励回合累计中位数 {ended_success_reward[stones].median().item():.1f}，"
            f"桩组触地 {int(falls.sum())}/{int(stones.sum())}，平地组 {int((~stones).sum())} 个环境不计入过桩统计，"
            f"最大前进距离中位数 {max_progress:.2f} m，触地前一控制步位置中位数 {fall_progress:.2f} m，"
            f"非法接触 {illegal_count}，超时 {timeout_count}，非法接触位置中位数 {illegal_progress:.2f} m，"
            f"不同桩完成数中位数 {reached_stones_median:.1f}/6、完成6/6 {completed_six_count}/{int(stones.sum())}，"
            f"完成6桩时间中位数 {six_time_median:.2f} s，"
            f"{plan_report}碰撞刚体计数 {body_hits}，"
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
