"""从普通 Stones PPO 检查点续训，按标准六桩全程回放结果停止。"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--residual", action="store_true", help="使用轮端阻抗和 PPO 残差执行")
parser.add_argument("--fixed_centers", action="store_true")
parser.add_argument("--flat_init", action="store_true")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=160)
parser.add_argument("--interval", type=int, default=300)
parser.add_argument("--one_block", action="store_true", help="完成一段训练与验收后退出，供检查和修改")
parser.add_argument("--seed", type=int, default=4719)
parser.add_argument("--level", type=int, choices=(-1, 0, 1, 2), default=0)
parser.add_argument("--transfer_envs", type=int, default=0)
parser.add_argument("--standard_envs", type=int, default=0)
parser.add_argument("--bridge", type=float, default=0.)
parser.add_argument("--adaptive_six", action="store_true")
parser.add_argument("--mid_envs", type=int, default=0)
parser.add_argument("--tail_course", action="store_true")
parser.add_argument("--relay", action="store_true")
parser.add_argument("--encoder_gate", action="store_true")
parser.add_argument("--per_target", action="store_true")
parser.add_argument("--canonical", action="store_true")
parser.add_argument("--evaluate_only", action="store_true")
parser.add_argument("--compare_residual", action="store_true", help="只验收，同种子复测关闭关节和轮速修正的效果")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.compare_residual and not (args.residual and args.evaluate_only):
    parser.error("--compare_residual 只支持 --residual --evaluate_only")
if args.residual:
    args.fixed_centers = True
    if args.mid_envs:
        parser.error("残差训练只允许完整起台")
if args.fixed_centers and (args.canonical or args.adaptive_six or args.transfer_envs or args.tail_course):
    parser.error("固定桩心训练不允许镜像或位置课程")
if args.per_target and not args.canonical:
    parser.error("--per_target 需要 --canonical")
if not 0 <= args.bridge <= 1:
    parser.error("错位进度必须在 0 和 1 之间")
if args.num_envs <= 0 or args.num_envs % 20 or args.interval < 1:
    parser.error("环境数需为 20 的正整数倍，评估间隔必须为正")
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab.utils.io import dump_yaml
import robot_lab.tasks
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations
from stones_benchmark import benchmark, focus_step


def main():
    task = "RobotLab-Isaac-Velocity-Stones-ATDog-DogW1-v0"
    if args.residual:
        task = "RobotLab-Isaac-Velocity-StonesResidual-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
    if not args.fixed_centers:
        # 保留旧版 136 维地形输入的历史实验回放。
        from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_ppo import StonesPPOEnvCfg
        from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.agents.rsl_rl_him_cfg import StonesPPORunnerCfg
        cfg, agent = StonesPPOEnvCfg(), StonesPPORunnerCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.stones_level = 2 if args.adaptive_six or args.fixed_centers else args.level
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.observations.policy.history_length = agent.policy.history_length
    cfg.observations.policy.flatten_history_dim = True
    align_him_critic_observations(cfg, agent)
    folder = Path("logs/rsl_rl") / agent.experiment_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_fixed" if args.fixed_centers else "%Y-%m-%d_%H-%M-%S_six")
    if args.residual:
        folder = folder.with_name(folder.name + "_residual")
    folder.mkdir(parents=True)
    print(f"[六桩] {folder}", flush=True)
    if args.residual and args.num_envs == 320:
        # 每轮 320 × 12 = 3840 个样本，与 160 × 24 相同。
        agent.num_steps_per_env = 12
    if args.evaluate_only:
        agent.num_steps_per_env = 1
    # 保留腿部探索，降低轮速目标在窄桩面上受到的随机扰动。
    agent.training_start_min_std = .08
    agent.training_start_max_std = .18
    agent.save_interval = args.interval
    dump_yaml(str(folder / "params/env.yaml"), cfg)
    dump_yaml(str(folder / "params/agent.yaml"), agent)
    wrapper = HIMVecEnvWrapper
    if args.canonical:
        from stones_wrapper import StonesWrapper
        wrapper = StonesWrapper
    (folder / "arguments.json").write_text(json.dumps(vars(args), default=str, indent=2))
    env = wrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions,
                           num_one_step_obs=agent.policy.num_one_step_obs, history_order=agent.policy.history_order,
                           estimator_target_term_names=agent.policy.estimator_target_term_names)
    try:
        if args.canonical:
            env.frame.per_target = args.per_target
        runner = HIMOnPolicyRunner(env, agent.to_dict(), log_dir=str(folder), device=args.device)
        runner.load(args.checkpoint, weights_only=args.flat_init)
        print(f"[初始化] {args.checkpoint} 仅加载权重={args.flat_init} 当前轮次={runner.current_learning_iteration}", flush=True)
        if args.fixed_centers and not args.evaluate_only:
            # 仅提高腿部探索，最后四维轮速沿用原来的噪声上限。
            runner.cfg["training_start_max_std"] = .32 if runner.current_learning_iteration < 1900 else .23
            runner.max_wheel_std = .18
            with torch.no_grad():
                runner.alg.actor_critic.std[:12].clamp_(min=.28 if runner.current_learning_iteration < 1900 else .17)
        cmd = env.unwrapped.command_manager.get_term("base_velocity")
        # 不让创建环境和载入检查点时的零长度回合进入课程统计。
        cmd.recent.zero_()
        cmd.windows = 0
        cmd.curriculum_limit = 2
        cmd.bridge = args.bridge
        groups = args.num_envs * 13 // 20
        if not 0 <= args.standard_envs < groups:
            raise ValueError("固定六桩环境数必须小于障碍环境数")
        if not 0 <= args.transfer_envs <= groups - args.standard_envs:
            raise ValueError("交接环境数超过可用课程环境数")
        if args.fixed_centers and not 0 <= args.mid_envs < groups:
            raise ValueError("后段训练需要保留从起台出发的环境")
        if not args.fixed_centers and args.mid_envs and (not args.adaptive_six or not 0 < args.mid_envs < args.standard_envs):
            raise ValueError("中段训练要求自适应六桩并保留从起台出发的标准环境")
        cmd.mid_envs = args.mid_envs
        cmd.tail_course = args.tail_course
        cmd.relay = args.relay and not args.fixed_centers
        cmd.encoder_gate = (args.encoder_gate or args.fixed_centers) and not args.residual
        cmd.transfer_envs = args.transfer_envs
        cmd.offset_difficulty.fill_(.98 if args.relay and not args.tail_course else args.bridge)
        cmd.standard_envs = groups if args.fixed_centers else args.standard_envs
        cmd.adaptive_six = args.adaptive_six
        cmd.difficulty.fill_(args.bridge)
        rounds = (200 + groups - 1) // groups
        checkpoint = args.checkpoint
        cycle = 0
        while True:
            iteration = runner.current_learning_iteration
            for trial in range(2):
                seed = 900001 + 2 * iteration + trial
                if args.compare_residual:
                    seed = args.seed
                    if trial == 1:
                        raw = env.unwrapped
                        raw.action_manager.get_term("joint_pos").cfg.planner_support_action_scale = 0.
                        raw.action_manager.get_term("joint_vel").cfg.stone_wheel_residual_scale = 0.
                result = benchmark(runner, seed, rounds)
                if args.compare_residual:
                    result["controller_only"] = trial == 1
                result.update(checkpoint=str(checkpoint), iteration=iteration, level=cmd.level, bridge=cmd.bridge, canonical=args.canonical, per_target=args.per_target, encoder_gate=cmd.encoder_gate, residual=args.residual, fixed_centers=args.fixed_centers, trial=trial)
                with (folder / "results.jsonl").open("a") as stream:
                    stream.write(json.dumps(result) + "\n")
                print("[六桩]", json.dumps(result), flush=True)
                if args.compare_residual:
                    if trial == 1:
                        return
                    continue
                verified = result["single_swing_passed"] if args.fixed_centers else result["passed"]
                if 5 * verified <= 4 * result["episodes"]:
                    break
            else:
                (folder / "passed.json").write_text(json.dumps(result, indent=2))
                print("[六桩] 两批独立回放均超过 80%，停止训练。", flush=True)
                return
            if args.evaluate_only or (args.one_block and cycle > 0):
                return
            if args.fixed_centers:
                cmd.focus_step = focus_step(result)
                print("[分步训练] 重点步序号（0 表示无）", cmd.focus_step + 1, flush=True)
            cycle += 1
            with torch.inference_mode():
                env.unwrapped.seed(args.seed + iteration + 1)
                cmd.lidar.generator.manual_seed(args.seed + iteration + 1)
                cmd.lidar.tick = 0
                env.reset()
                standard = (cmd.group_level == 2) & ~cmd.flat
                if args.fixed_centers:
                    sizes = cmd.box[standard, 8:14, 2]
                    assert standard.sum() == groups and (sizes == .20).all()
                    print("[固定六桩] 训练边长及数量", torch.unique(sizes, return_counts=True), flush=True)
                if cmd.adaptive_six or cmd.level in (0, 1):
                    assert standard.sum() == cmd.standard_envs
                assert ((cmd.box[standard, 8:14, 4] == .2).all()
                        and (cmd.box[cmd.flat, :, 4] < 0).all())
                print(f"[训练分组] 标准六桩={int(standard.sum())} 课程={int((~cmd.flat & ~standard).sum())} "
                      f"平地={int(cmd.flat.sum())}", flush=True)
            runner.learn(num_learning_iterations=args.interval, init_at_random_ep_len=False)
            checkpoint = folder / f"model_{runner.current_learning_iteration}.pt"
    finally:
        env.close()


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
