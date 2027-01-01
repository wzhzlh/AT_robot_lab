"""DogW1 本体感知，Flat 分段训练、Wall 续训和独立回放。"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--seed", type=int, default=4827)
parser.add_argument("--blocks", type=int, default=1, help="每段 200 轮，0 表示不做 PPO 更新")
parser.add_argument("--resume", type=Path)
parser.add_argument("--compare", type=Path, nargs="+", help="在同一环境复测同一训练目录的不同轮次")
teachers = parser.add_mutually_exclusive_group()
teachers.add_argument("--teacher", type=Path, help="平地示范策略，57 维用于低速起步，旧版 59 维用于初始化")
teachers.add_argument("--roll_teacher", type=Path, help="用稳定直行的 57 维平地策略示范轮滚，保留当前迈步策略")
teachers.add_argument("--turn_teacher", type=Path, help="仅用 57 维平地策略示范原地转向，保留直行和横移策略")
parser.add_argument("--wall", action="store_true", help="从指定检查点续训越墙")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or args.num_envs % 8 or args.blocks < 0:
    parser.error("环境数量须为 8 的正整数倍，训练段数须非负")
if args.compare and (args.blocks or args.resume):
    parser.error("对比回放请使用 --blocks 0 且不指定 --resume")
if args.wall and (not args.resume or args.num_envs % 20):
    parser.error("Wall 必须指定续训检查点，环境数应能精确按 65% 和 35% 分组")
teacher_path = args.teacher or args.roll_teacher or args.turn_teacher
if teacher_path and (args.wall or not args.resume or args.compare):
    parser.error("示范学习必须从无相位平地检查点开始")
app = AppLauncher(args).app

import gymnasium as gym
import torch
import numpy as np
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab.utils.io import dump_yaml
import robot_lab.tasks
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations


from robot_lab.him.exporter import export_him_policy_as_jit, export_him_deployment_metadata
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.rewards import wheel_contact_velocity


@torch.inference_mode()
def replay(runner, seed, folder):
    env = runner.env
    raw = env.unwrapped
    raw.seed(seed)
    obs, _ = env.reset()
    cmd = raw.command_manager.get_term("base_velocity")
    robot = raw.scene["robot"]
    foot_names = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]
    feet, _ = robot.find_bodies(foot_names, preserve_order=True)
    wheels, _ = robot.find_joints(raw.cfg.wheel_joint_names, preserve_order=True)
    it = runner.current_learning_iteration
    policy = runner.get_inference_policy()
    if args.wall:
        wall = cmd.wall_episode
        assert int(wall.sum()) * 20 == raw.num_envs * 13
        done_once = torch.zeros_like(wall)
        success = torch.zeros_like(wall)
        samples = []
        for _ in range(raw.max_episode_length):
            obs, _, done, _ = env.step(policy(obs))
            success |= ~done_once & raw.termination_manager.get_term("wall_success")
            done_once |= done.bool()
            data = robot.data
            samples.append(torch.cat((data.root_pos_w - raw.scene.env_origins,
                                      data.body_pos_w[:, feet, 2] - raw.scene.env_origins[:, 2:3],
                                      data.joint_vel[:, wheels], cmd.vel_command_b, done[:, None]), dim=1))
        trace = torch.stack(samples)
        assert torch.isfinite(trace).all()
        np.savez_compressed(folder/f"replay_{it}_{seed}.npz", states=trace.cpu().numpy(),
                            wall=wall.cpu().numpy(), success=success.cpu().numpy())
        result = dict(iteration=it, seed=seed, wall=int(wall.sum()), flat=int((~wall).sum()),
                      successes=int((success & wall).sum()), success_rate=float(success[wall].float().mean()))
    else:
        commands = [[.6,0,0],[-.6,0,0],[0,.4,0],[0,-.4,0],[0,0,.8],[0,0,-.8],[0,0,0],[.4,.25,.4]]
        if raw.num_envs % 16 == 0:
            commands += [[0,.1,0],[0,-.1,0],[0,0,.1],[0,0,-.1],[0,1.,0],[0,-1.,0],[0,0,1.],[0,0,-1.]]
        count = len(commands)
        targets = torch.tensor(commands, device=raw.device).repeat(raw.num_envs//count, 1)
        command_slice = env.policy_one_step_term_slices["velocity_commands"]
        samples = []
        positions, slips = [], []
        sensor = raw.scene.sensors["contact_forces"]
        contact_ids, _ = sensor.find_bodies(foot_names, preserve_order=True)
        contacts = []
        failed = torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device)
        for step in range(200):
            cmd.is_heading_env[:] = False
            cmd.is_standing_env[:] = False
            cmd.time_left[:] = 10.
            cmd.vel_command_b[:] = targets
            obs.view(-1, env.history_length, env.num_one_step_obs)[:, -1, command_slice] = targets
            obs, _, done, _ = env.step(policy(obs))
            failed |= done.bool()
            contacts.append(sensor.data.current_contact_time[:, contact_ids] > 0.)
            data = robot.data
            speed = torch.cat((data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]), dim=1)
            height = data.body_pos_w[:, feet, 2] - raw.scene.env_origins[:, 2:3]
            samples.append(torch.cat((speed, height, data.joint_vel[:, wheels]), dim=1))
            positions.append(data.root_pos_w[:, :2] - raw.scene.env_origins[:, :2])
            velocity = wheel_contact_velocity(data.body_pos_w[:, feet], data.body_com_pos_w[:, feet],
                                              data.body_lin_vel_w[:, feet], data.body_ang_vel_w[:, feet], .0765)
            slips.append(velocity[:, :, :2].norm(dim=2))
        trace = torch.stack(samples)
        assert torch.isfinite(trace).all()
        contact = torch.stack(contacts)
        xy, slip = torch.stack(positions), torch.stack(slips)
        np.savez_compressed(folder/f"replay_{it}_{seed}.npz", states=trace.cpu().numpy(),
                            xy=xy.cpu().numpy(), slip=slip.cpu().numpy(),
                            contact=contact.cpu().numpy(), targets=targets.cpu().numpy(), failed=failed.cpu().numpy())
        # 每组排除前一秒的响应时间，提前终止单列计数。
        v = trace[50:]
        err = (v[:, :, :3]-targets).abs()
        lift = (v[:, :, 3:7].amax(2) > .09).float()
        metrics = torch.cat((err, lift.unsqueeze(2), (v[:, :, 7:] * v.new_tensor([1,-1,1,-1])).std(2, keepdim=True)), 2)
        # 轮底净空超过 15 mm、离地后重新接触才计一次，至少保留两轮支撑。
        ground = contact[50:]
        valid = ~failed
        high = (v[:, :, 3:7] > .0915) & ~ground & (ground.sum(2, keepdim=True) >= 2)
        frames = torch.arange(1, len(v)+1, device=raw.device)[:, None, None]
        last_lift = (high * frames).cummax(0).values
        last_touch = (ground * frames).cummax(0).values
        touchdown = ground[1:] & (last_lift[:-1] > last_touch[:-1])
        steps = touchdown.sum(0) * valid[:, None]
        speed = v[:, :, :3].mean(0)
        stats = torch.cat((speed, steps, (steps.min(1).values >= 2)[:, None], failed[:, None]), 1)
        # 轮面速度和接地滑移单位 m/s。原地转向用稳定段内相对起点的最大偏移。
        rolling = v[:, :, 7:] * v.new_tensor([-.0765, .0765, -.0765, .0765])
        diff = (rolling[:, :, ::2] - rolling[:, :, 1::2]).mean(2)
        slide = (slip[50:] * ground).sum((0, 2)) / ground.sum((0, 2)).clamp_min(1)
        radius = (xy[50:] - xy[50]).norm(dim=2).amax(0)
        quality = torch.stack((slide, diff.abs().mean(0), diff.mean(0).abs(), radius), 1)
        result = dict(iteration=it, seed=seed, failures=int(failed.sum()),
                      commands=commands, slip_diff_bias_displacement=quality.reshape(-1, count, 4).mean(0).cpu().tolist(),
                      velocity_steps_all_four_failure=stats.reshape(-1, count, 9).mean(0).cpu().tolist(),
                      errors_lift_spread=metrics.reshape(len(v), -1, count, 5).mean((0,1)).cpu().tolist())
    print("[回放结果]", json.dumps(result), flush=True)
    with (folder/"results.jsonl").open("a") as f:
        f.write(json.dumps(result)+"\n")
    export_him_policy_as_jit(runner.alg.actor_critic, str(folder/f"export_{it}"))
    export_him_deployment_metadata(runner.alg.actor_critic, env, str(folder/f"export_{it}"))


def main():
    terrain = "Wall" if args.wall else "Flat"
    task = f"RobotLab-Isaac-Velocity-{terrain}-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
    cfg.scene.num_envs, cfg.seed, cfg.sim.device = args.num_envs, args.seed, args.device
    if args.headless:
        cfg.commands.base_velocity.debug_vis = False
    if args.resume and not args.wall:
        # 无相位策略微调也沿用示范训练的学习率上限，防止首次更新破坏原步态。
        agent.algorithm.learning_rate = 5.e-5
        agent.algorithm.max_learning_rate = 1.e-4
        agent.algorithm.estimator_learning_rate = 5.e-5
        agent.algorithm.entropy_coef = .001
    agent.save_interval = 200
    agent.max_iterations = args.blocks * 200
    cfg.observations.policy.history_length = agent.policy.history_length
    cfg.observations.policy.flatten_history_dim = True
    align_him_critic_observations(cfg, agent)
    folder = Path("logs/rsl_rl") / agent.experiment_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder.mkdir(parents=True)
    print(f"[{terrain}]", folder, flush=True)
    dump_yaml(str(folder/"params/env.yaml"), cfg)
    dump_yaml(str(folder/"params/agent.yaml"), agent)
    env = HIMVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions,
                           num_one_step_obs=agent.policy.num_one_step_obs, history_order=agent.policy.history_order,
                           estimator_target_term_names=agent.policy.estimator_target_term_names)
    try:
        runner = HIMOnPolicyRunner(env, agent.to_dict(), log_dir=str(folder), device=args.device)
        if args.resume:
            runner.load(str(args.resume))
            (folder/"source.txt").write_text(str(args.resume))
        if teacher_path:
            # 示范模型只生成监督标签。学生输入保持六帧本体历史，冻结 HIM 估计器。
            metadata = json.loads(teacher_path.with_name("policy_metadata.json").read_text())
            legacy = metadata["num_one_step_obs"] == env.num_one_step_obs + 2
            names = ["phase", *env.policy_term_names] if legacy else list(env.policy_term_names)
            if ((legacy and not args.teacher) or metadata["policy_term_names"] != names
                    or (not legacy and metadata["critic_obs_dim"] != env.num_privileged_obs)
                    or metadata["history_layout"] != "time_major_oldest_to_current"
                    or metadata["history_length"] != env.history_length
                    or metadata["num_one_step_obs"] != env.num_one_step_obs + 2 * int(legacy)
                    or metadata["num_actions"] != env.num_actions or "terrain_scan" in metadata):
                raise ValueError("示范模型应为与当前本体输入顺序一致的 Flat，不能使用地图模型")
            teacher = torch.jit.load(str(teacher_path), map_location=args.device).eval()
            model = runner.alg.actor_critic
            raw = env.unwrapped
            command = raw.command_manager.get_term("base_velocity")
            teacher_name = "turn_teacher" if args.turn_teacher else "roll_teacher" if args.roll_teacher else "teacher"
            (folder/f"{teacher_name}.txt").write_text(str(teacher_path))
            features, labels, weights = [], [], []
            command_slice = env.policy_one_step_term_slices["velocity_commands"]
            pivot = torch.zeros(2, device=raw.device)
            with torch.no_grad():
                for batch in range(3):
                    obs, _ = env.reset()
                    if args.roll_teacher:
                        # 一半保留随机运动，另三组覆盖直行、横移反向、停车再起步。
                        size = raw.num_envs // 6
                        axis = torch.rand(3 * size, device=raw.device)
                        straight = torch.empty_like(axis[:size]).uniform_(.07, .23)
                        straight[size//2:] = torch.empty_like(straight[size//2:]).uniform_(.75, 1.)
                        lateral = torch.empty_like(straight).uniform_(.7, 1.)
                        fixed = torch.zeros(3 * size, 3, device=raw.device)
                        fixed[:size, 0] = straight
                        fixed[size:2*size, 1] = lateral
                        fixed *= torch.where(axis[:, None] < .5, -1., 1.)
                    elif not legacy:
                        # 先停车，再分别给小幅前后和左右指令，防止把起步误判为继续停车。
                        size = raw.num_envs // (10 if args.turn_teacher else 6)
                        fixed = torch.zeros(2 * size, 3, device=raw.device)
                    if legacy:
                        clock = torch.zeros(raw.num_envs, device=raw.device)
                        history = torch.zeros(raw.num_envs, env.history_length, 2, device=raw.device)
                    for step in range(160):
                        if step == 80:
                            command.time_left[:] = 0.
                        frames = obs.view(-1, env.history_length, env.num_one_step_obs)
                        velocity = frames[:, -1, command_slice]
                        if not legacy and step in (0, 81):
                            if step == 81:
                                slow = torch.empty(size, device=raw.device).uniform_(.07, .16)
                                slow *= torch.randint(0, 2, (size,), device=raw.device) * 2 - 1
                                if args.roll_teacher:
                                    fixed.neg_()
                                    fixed[2*size::2, 1] = slow[::2]
                                    fixed[2*size+1::2, 2] = slow[1::2]
                                else:
                                    fixed[:size, 0] = slow
                                    fixed[size:, 1] = slow
                            command.is_heading_env[:len(fixed)] = False
                            command.is_standing_env[:len(fixed)] = False
                            command.vel_command_b[:len(fixed)] = fixed
                            velocity[:len(fixed)] = fixed
                        if legacy:
                            active = velocity[:, 1:].abs().amax(1) >= .05
                            clock = torch.where(active, (clock + raw.step_dt / metadata["gait_cycle_time"]) % 1., 0.)
                            angle = 2 * torch.pi * clock
                            history = history.roll(-1, 1)
                            history[:, -1] = torch.stack((angle.sin(), angle.cos()), 1)
                            demo = teacher(torch.cat((history, frames), 2).flatten(1))
                        else:
                            # 只调整示范者的输入。学生、仿真和回放始终使用真实指令。
                            teacher_obs = frames.clone()
                            speed = velocity[:, 1:].abs().amax(1)
                            low = (velocity[:, 0] == 0.) & (speed >= .05) & (speed < .2)
                            roll = (velocity[:, 0].abs() >= .05) & (speed == 0.)
                            guide = teacher_obs[:, -1, command_slice]
                            # 第 80 步后环境重采样，下一帧才读到新指令。
                            start = step < 18 or 81 <= step < 99
                            if start and not args.turn_teacher:
                                slow_roll = roll & (velocity[:, 0].abs() < .25)
                                guide[:, 0] = torch.where(slow_roll, velocity[:, 0].sign() * .25, guide[:, 0])
                                guide[:, 1:] *= torch.where(low, .24 / speed.clamp_min(.05), 1.)[:, None]
                            if args.turn_teacher:
                                # 只给原地转向换示范，避免漂移补偿影响快速反向时的轮滚、横移。
                                turn = (velocity[:, :2].abs().amax(1) == 0.) & (velocity[:, 2].abs() >= .2)
                                restart = low & (velocity[:, 1] != 0.) & (81 <= step < 99)
                                guide[:, 1] = torch.where(restart, velocity[:, 1].sign() * .22, velocity[:, 1])
                                demo = torch.where(turn[:, None], teacher(obs), model.act_inference(teacher_obs.flatten(1)))
                                weights.append(1. + 2. * turn + 3. * restart)
                            elif args.roll_teacher:
                                # 直行模仿轮滚；横移、转向用当前策略示范，稳定后按实际误差微调。
                                if not start:
                                    adjust = (.8 * command.filtered_error).clamp(-.08, .08)
                                    step_axis = (velocity[:, 0] == 0.) & (speed >= .2)
                                    guide -= (step_axis & (speed < .75))[:, None] * adjust
                                    # 左右转独立估计侧向速度与角速度之比，校正转动中心。
                                    turn = step_axis & (velocity[:, 1] == 0.)
                                    yaw = velocity[:, 2] * turn
                                    rates = torch.stack((yaw.clamp_min(0.), yaw.clamp_max(0.)), 1)
                                    offset = (rates * command.filtered_error[:, 1:2]).sum(0) / rates.square().sum(0).clamp_min(1.)
                                    pivot.lerp_(offset.clamp(-.08, .08), .08)
                                    guide[:, 1] -= 2. * (pivot * rates).sum(1)
                                if 81 <= step < 106:
                                    # 示范者先减速再反向，学生第一帧就收到完整的新指令。
                                    guide[size//2:size, 0] *= min(1., (step - 80) / 18.)
                                    guide[size:2*size, 1] *= (step - 80) / 12.5 - 1.
                                demo = torch.where(roll[:, None], teacher(teacher_obs.flatten(1)),
                                                   model.act_inference(teacher_obs.flatten(1)))
                                weight = 1. + 3. * low + roll * (velocity[:, 0].abs() < .25)
                                if 81 <= step < 106:
                                    weight[size//2:2*size] = 2.
                                weights.append(weight)
                            else:
                                demo = teacher(teacher_obs.flatten(1))
                                weights.append(1. + (4. if start else 1.) * low)
                        features.append(model._actor_input(obs, *model.estimator(obs), None))
                        labels.append(demo)
                        obs, _, done, _ = env.step(demo + (.14 if legacy else .06) * torch.randn_like(demo))
                        if legacy:
                            history[done.bool()] = 0.
                            clock[done.bool()] = 0.
                    print("[示范采样]", batch+1, flush=True)
            x, y = torch.cat(features), torch.cat(labels)
            del teacher, features, labels
            sample_weight = torch.cat(weights) if weights else torch.ones(len(x), device=x.device)
            optimizer = torch.optim.Adam(model.actor.parameters(), lr=.001 if legacy else .0001)
            for update in range(3000):
                if update in (2000, 2700):
                    optimizer.param_groups[0]["lr"] *= .3
                ids = torch.randint(len(x), (1024,), device=x.device)
                loss = ((model.actor(x[ids]) - y[ids]).square().mean(1) * sample_weight[ids]).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if (update + 1) % 500 == 0:
                    print("[示范拟合]", update+1, float(loss), flush=True)
            del optimizer, x, y, weights, sample_weight
            runner.alg.optimizer.state.clear()
            if legacy:
                with torch.no_grad():
                    model.std.clamp_(.14, .25)
            runner.save(str(folder/f"model_{runner.current_learning_iteration}.pt"))
        if args.resume:
            replay(runner, args.seed+10000, folder)
        for candidate in args.compare or []:
            runner.load(str(candidate), inference=True)
            with (folder/"source.txt").open("a") as f:
                f.write("\n"+str(candidate))
            replay(runner, args.seed+10000, folder)
        for block in range(args.blocks):
            env.unwrapped.seed(args.seed + block)
            with torch.inference_mode():
                env.reset()
            print("[开始训练]", block+1, flush=True)
            runner.learn(num_learning_iterations=200, init_at_random_ep_len=True)
            replay(runner, args.seed+10000, folder)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()
