"""从普通 Stones PPO 检查点续训，按标准六桩全程回放结果停止。"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--residual", action="store_true", help="使用轮端阻抗和 PPO 残差执行")
parser.add_argument("--fixed_centers", action="store_true", default=True, help=argparse.SUPPRESS)
parser.add_argument("--flat_init", action="store_true")
parser.add_argument("--restore_flat", help="残差续训前从 Flat 检查点恢复本体策略和历史编码器")
parser.add_argument("--full_flat", action="store_true", help="回放时同时跟踪平地组首个完整回合")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=160)
parser.add_argument("--interval", type=int, default=200)
parser.add_argument("--one_block", action="store_true", help="完成一段训练与验收后退出，供检查和修改")
parser.add_argument("--seed", type=int, default=4719)
parser.add_argument("--mid_envs", type=int, default=0)
parser.add_argument("--evaluate_only", action="store_true")
parser.add_argument("--eval_seed", type=int, help="独立验收首批种子，第二批使用相邻种子")
parser.add_argument("--compare_residual", action="store_true", help="只验收，同种子复测关闭关节和轮速修正的效果")
parser.add_argument("--refresh_elevation", action="store_true", help="使用新版同尺寸高程图续训，保留原桩心或沟沿")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.restore_flat and (not args.residual or args.evaluate_only or args.flat_init):
    parser.error("--restore_flat 仅用于残差续训，不可与 --flat_init 同时使用")
if args.eval_seed is not None and (not args.evaluate_only or args.compare_residual):
    parser.error("--eval_seed 仅用于独立验收，残差对照使用 --seed")
if args.compare_residual and not (args.residual and args.evaluate_only):
    parser.error("--compare_residual 只支持 --residual --evaluate_only")
if args.residual:
    if args.mid_envs:
        parser.error("残差训练只允许完整起台")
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
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.observations.policy.history_length = agent.policy.history_length
    cfg.observations.policy.flatten_history_dim = True
    align_him_critic_observations(cfg, agent)
    folder = Path("logs/rsl_rl") / agent.experiment_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_fixed")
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
    (folder / "arguments.json").write_text(json.dumps(vars(args), default=str, indent=2))
    env = wrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions,
                           num_one_step_obs=agent.policy.num_one_step_obs, history_order=agent.policy.history_order,
                           estimator_target_term_names=agent.policy.estimator_target_term_names)
    try:
        runner = HIMOnPolicyRunner(env, agent.to_dict(), log_dir=str(folder), device=args.device)
        model = runner.alg.actor_critic
        if args.restore_flat:
            # 复用检查点观测校验与首层扩展，避免混用不同历史顺序或关节排列。
            runner.load(args.restore_flat, weights_only=True)
            flat_state = {k: v.clone() for k, v in model.state_dict().items()
                          if k.startswith(("actor.", "estimator."))}
        runner.load(args.checkpoint, weights_only=args.flat_init, allow_observation_migration=not args.evaluate_only,
                    refresh_elevation=args.refresh_elevation)
        print(f"[初始化] {args.checkpoint} 仅加载权重={args.flat_init} 当前轮次={runner.current_learning_iteration}", flush=True)
        if not args.evaluate_only:
            if args.residual and runner.current_learning_iteration >= 3600:
                # 残差微调阶段收敛学习率与探索噪声，保持在 tanh(residual/0.15) 线性区内。
                runner.cfg["training_start_min_std"] = .06
                runner.cfg["training_start_max_std"] = .15
                runner.max_wheel_std = .12
                runner.alg.learning_rate = 2e-5
                runner.alg.min_learning_rate = 5e-6
                runner.alg.max_learning_rate = 3e-5
                runner.alg.entropy_coef = .0005
                for group in runner.alg.optimizer.param_groups:
                    group["lr"] = runner.alg.learning_rate
                with torch.no_grad():
                    runner.alg.actor_critic.std[:12].clamp_(max=.15)
                    runner.alg.actor_critic.std[-4:].clamp_(max=.12)
            else:
                # 仅提高腿部探索，最后四维轮速沿用原来的噪声上限。
                runner.cfg["training_start_max_std"] = .32 if runner.current_learning_iteration < 1900 else .23
                runner.max_wheel_std = .18
                with torch.no_grad():
                    runner.alg.actor_critic.std[:12].clamp_(min=.28 if runner.current_learning_iteration < 1900 else .17)
        cmd = env.unwrapped.command_manager.get_term("base_velocity")
        assert "contact_forces" not in env.unwrapped.scene.sensors
        print("[固定六桩] 无接触传感器，按轮胎碰撞凸包、轮轴位姿和垂向速度评估贴地，按里程换步。", flush=True)
        # 不让创建环境和载入检查点时的零长度回合进入课程统计。
        cmd.recent.zero_()
        cmd.windows = 0
        groups = args.num_envs * 13 // 20
        if not 0 <= args.mid_envs < groups:
            raise ValueError("后段训练需要保留从起台出发的环境")
        cmd.mid_envs = args.mid_envs
        cmd.standard_envs = groups
        rounds = (200 + groups - 1) // groups
        checkpoint = args.checkpoint
        if args.residual and not args.evaluate_only:
            # 平地的地形输入恒为零。锁定共享的本体映射，仅训练地形列、地图投影、价值网络和探索噪声。
            weight = model.actor[0].weight
            width = weight.shape[1] - model.terrain_latent_dim
            if args.restore_flat:
                flat_state["actor.0.weight"][:, width:] = weight.detach()[:, width:]
                model.load_state_dict(flat_state, strict=False)
                runner.alg.optimizer.state.clear()
                model.estimator.optimizer.state.clear()
                checkpoint = folder / f"model_{runner.current_learning_iteration}.pt"
                runner.save(checkpoint)
            model.estimator.encoder.requires_grad_(False)
            model.actor.requires_grad_(False)
            weight.requires_grad_(True)
            # 旧的 Adam 动量也会更新零梯度列，首次冻结时必须清理。
            runner.alg.optimizer.state.pop(weight, None)
            weight.register_hook(lambda grad: torch.nn.functional.pad(grad[:, width:], (width, 0)))
            print("[固定六桩] 已保护平地本体策略，使用单一动作网络。", flush=True)
        cycle = 0
        while True:
            iteration = runner.current_learning_iteration
            if cycle and args.residual:
                from robot_lab.him.exporter import export_him_policy_as_jit, export_him_deployment_metadata
                output = folder / f"exported_{iteration}"
                export_him_policy_as_jit(model, str(output))
                export_him_deployment_metadata(model, env, str(output))
            for trial in range(2):
                seed = (900001 + 2 * iteration if args.eval_seed is None else args.eval_seed) + trial
                if args.compare_residual:
                    seed = args.seed
                    if trial == 1:
                        raw = env.unwrapped
                        raw.action_manager.get_term("joint_pos").cfg.planner_support_action_scale = 0.
                        raw.action_manager.get_term("joint_vel").cfg.stone_wheel_residual_scale = 0.
                result = benchmark(runner, seed, rounds, full_flat=args.full_flat)
                result.update(support_method="wheel_convex_hull", height_tol_m=cfg.support_height_tol,
                              vertical_speed_tol_m_s=cfg.support_speed_tol, settle_frames=cmd.plan.settle_frames)
                if args.residual:
                    result.update(scene_seed=args.seed, speed=cfg.stone_speed, lateral_shift=cfg.lateral_shift,
                                  exit_shift=cfg.exit_shift, contact_d=cfg.contact_d,
                                  front_swing_preload=cfg.front_swing_preload, support_share=cfg.support_share)
                if args.compare_residual:
                    result["controller_only"] = trial == 1
                result.update(checkpoint=str(checkpoint), iteration=iteration, residual=args.residual, fixed_centers=True, trial=trial)
                with (folder / "results.jsonl").open("a") as stream:
                    stream.write(json.dumps(result) + "\n")
                print("[六桩]", json.dumps(result), flush=True)
                if args.compare_residual:
                    if trial == 1:
                        return
                    continue
                verified = result["single_swing_passed"]
                if trial == 0:
                    first_verified = verified
                if 5 * verified <= 4 * result["episodes"]:
                    if not args.one_block:
                        break
            else:
                if args.one_block and 5 * min(first_verified, verified) <= 4 * result["episodes"]:
                    if cycle or args.evaluate_only:
                        return
                elif args.one_block and not cycle and not args.evaluate_only:
                    print("[六桩] 初始权重已达标，按 --one_block 继续训练一段。", flush=True)
                else:
                    (folder / "passed.json").write_text(json.dumps(result, indent=2))
                    print("[六桩] 两批独立回放均超过 80%，停止训练。", flush=True)
                    return
            if args.evaluate_only or (args.one_block and cycle > 0):
                return
            cmd.focus_step = focus_step(result)
            print("[分步训练] 重点步序号（0 表示无）", cmd.focus_step + 1, flush=True)
            cycle += 1
            with torch.inference_mode():
                env.unwrapped.seed(args.seed + iteration + 1)
                env.reset()
                standard = (cmd.group_level == 2) & ~cmd.flat
                sizes = cmd.box[standard, 8:14, 2]
                assert standard.sum() == groups and (sizes == .20).all()
                print("[固定六桩] 训练边长及数量", torch.unique(sizes, return_counts=True), flush=True)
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
