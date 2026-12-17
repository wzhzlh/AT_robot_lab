"""滚动助跑、蹬伸、腾空收腿、落地缓冲。用交叉熵法优化对称关节动作与姿态反馈。"""
import argparse
import json
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--flat", default="logs/rsl_rl/atdog_dog_w1_flat_him/Flat/model_7600.pt")
parser.add_argument("--num_envs", type=int, default=640)
parser.add_argument("--seed", type=int, default=43)
parser.add_argument("--epochs", type=int)
parser.add_argument("--evaluate", action="store_true", help="只评估 --resume 指定的跳跃教师")
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--check_recovery", action="store_true", help="落稳后继续运行，统计是否恢复平地策略")
parser.add_argument("--trace_flat", action="store_true", help="保存首次偏离平地策略的观测以排查误触发")
parser.add_argument("--collect_direct", action="store_true", help="保存关节教师示范和平地策略，供直接蒸馏")
parser.add_argument("--distill", action="store_true")
parser.add_argument("--student", type=Path, help="仅评估已导出的学生")
parser.add_argument("--resume", type=Path)
parser.add_argument("--tune_timing", action="store_true", help="从已有跳跃教师联合搜索六个过渡阶段的时长")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.check_recovery and (not args.student or args.num_envs < 2):
    parser.error("恢复测试需要双输入学生和至少两个环境")
if args.collect_direct:
    if args.num_envs < 20 or args.num_envs % 20:
        parser.error("采集环境数必须为 20 的正整数倍，以保持 65% 沟壑和 35% 平地")
    if args.distill or args.student or not args.resume:
        parser.error("直接示范需要单独指定 --resume 跳跃教师")
    args.evaluate = True
if args.distill and (args.student or not args.resume):
    parser.error("蒸馏需要 --resume 指向搜索得到的教师参数，不能同时使用 --student")
if args.evaluate and (not args.resume or args.distill or args.student):
    parser.error("--evaluate 需要单独指定 --resume")
if args.tune_timing and (not args.resume or args.student or args.distill or args.evaluate):
    parser.error("--tune_timing 仅用于从 --resume 继续训练教师")
if args.epochs is None:
    args.epochs = 1 if args.student or args.evaluate else 2 if args.distill else 40
if not (args.distill or args.student or args.evaluate) and (args.num_envs < 160 or args.num_envs % 160):
    parser.error("搜索需要至少160个环境，数量须为160的倍数")
app = AppLauncher(args).app
import torch
import gymnasium as gym
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import robot_lab.tasks
from robot_lab.him.gap_jump import FlatActor, GapJumpStudent, jump_actions
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_lidar import StonesLidar
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_layout import GAP_BOXES, GAP_DEPTH, GAP_SIZE, GAP_WIDTH, gap_lidar_contract
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations

task = "RobotLab-Isaac-Velocity-Gap-ATDog-DogW1-v0"
cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
if args.check_recovery:
    from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.gap_env_cfg import GapGoal

    class RecoveryGoal(GapGoal):
        def __call__(self, env):
            env.landed_before_recovery = super().__call__(env)
            return torch.zeros_like(self.flew)

    cfg.terminations.gap_goal.func = RecoveryGoal
cfg.seed = args.seed
n = cfg.scene.num_envs = args.num_envs
m = max(1, round(n * .65))
print(f"沟壑 {m}，平地 {n-m}", flush=True)
device = cfg.sim.device = args.device
cfg.observations.policy.history_length = agent.policy.history_length
cfg.observations.policy.flatten_history_dim = True
align_him_critic_observations(cfg, agent)
env = HIMVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions,
    history_order=agent.policy.history_order, estimator_target_term_names=agent.policy.estimator_target_term_names)
raw = env.unwrapped
if not args.student or n > m:
    runner = HIMOnPolicyRunner(env, agent.to_dict(), device=device)
    runner.load(args.flat, weights_only=True)
    base = runner.get_inference_policy()
data = raw.scene["robot"].data
sensor = raw.scene.sensors["contact_forces"]
ids, _ = sensor.find_bodies(".*_foot")
feet, _ = raw.scene["robot"].find_bodies(".*_foot")
rows = torch.arange(n, device=device)
# 每段为前后腿大腿、小腿、前后轮速的对称动作。硬件左右轴符号相反。
mean = torch.tensor([
    [.05,.25,.05,.25,6.,6.],
    [.15,-.25,.15,-.25,6.,6.],
    [-.55,1.15,-.15,.25,6.,6.],
    [.05,-.35,-.65,1.2,6.,6.],
    [.1,-.3,-.45,.95,6.,6.],
    [-.1,.25,.15,-.45,6.,6.],
    [.0,.20,.0,.20,5.,5.],
    [.0,.23,.0,.23,4.,4.]], device=device)
if args.resume:
    mean = torch.load(args.resume, weights_only=True, map_location=device)
bootstrap = not (args.resume or args.student)
if not bootstrap and mean.size(0)==8:
    mean = torch.cat((mean,torch.zeros(3,6,device=device)))
if args.tune_timing and mean.size(0) == 11:
    mean = torch.cat((mean, mean.new_tensor([[5,4,4,4,4,5]])))
if not bootstrap and mean.shape not in ((11,6), (12,6)):
    raise ValueError("需要跳跃教师的阶段动作和反馈参数")
best_score = -float("inf")
std = torch.ones_like(mean)*torch.tensor([.19,.34,.19,.34,1.,1.],device=device)
if bootstrap:
    std[[0,-1],:4] *= .35
else:
    std[:8] *= .16
    std[0,:4] *= .4
    std[8:11] = torch.tensor([.12,.015,.15,.02,.18,.02],device=device)
    std[11:] = 0
    if args.tune_timing:
        std[:11] *= .7
rollout_steps = raw.max_episode_length if args.student or args.distill or args.evaluate else (100 if bootstrap else 135)

args.out.mkdir(exist_ok=True, parents=True)
if args.distill or args.student or args.collect_direct:
    lidar = StonesLidar(n, device, raw.step_dt, args.seed+1000, boxes=GAP_BOXES)
    flat_lidar = StonesLidar(n-m, device, raw.step_dt, args.seed+2000,
                             boxes=((0.,0.,GAP_SIZE,0.,GAP_DEPTH),(GAP_SIZE,0.,GAP_SIZE,0.,GAP_DEPTH))) if n > m else None
    samples = []
    if args.student:
        student = torch.jit.load(str(args.student), map_location=device).eval()
    elif args.collect_direct:
        flat_model = FlatActor(runner.alg.actor_critic).to(device).eval()
        torch.jit.script(flat_model).save(str(args.out / "flat.pt"))
    else:
        student = GapJumpStudent(runner.alg.actor_critic, mean).to(device)
    direct_policy = args.collect_direct or (args.student and getattr(student,"unified_gap",False))
    if args.check_recovery and not direct_policy:
        raise ValueError("恢复检查仅适用于统一平地和跳沟的学生")
else:
    direct_policy = False
try:
    with torch.inference_mode():
        for epoch in range(args.epochs):
            if args.distill or args.student or args.evaluate:
                params = mean.expand(n, -1, -1)
                reset = torch.ones(n, dtype=torch.bool, device=device)
            elif bootstrap:
                # 第一阶段独立采样，暂时关闭姿态反馈。
                params = mean + std*torch.randn(n,*mean.shape,device=device)
                params[:n//8] = mean
                params = torch.cat((params, params.new_zeros((n,3,6))),1)
            else:
                # 每个候选在八个随机环境中评分，前八分之一环境复测当前均值。
                params = (mean + std*torch.randn(n//8,*mean.shape,device=device)).repeat_interleave(8,0)
                if mean.size(0) == 12:
                    # 每个候选只改一段，另留一半候选单独搜索动作。六帧历史限制最长时长。
                    params[:,11] = mean[11]
                    if args.tune_timing:
                        groups = torch.arange(n//8,device=device)
                        change = torch.randint(4,(n//8,),device=device)
                        delta = (change == 1).float() - (change == 0).float()
                        timing = params[::8,11].clone()
                        timing[groups,torch.randint(6,(n//8,),device=device)] += delta
                        params[:,11] = timing.clamp(3,6).repeat_interleave(8,0)
                params[:8*(m//64 or 1)] = mean
            durations = params[:,11].long() if params.size(1)==12 else rows.new_tensor([5,4,4,4,4,5]).expand(n,-1)
            boundaries = torch.cat((rows.new_zeros(n,1), durations.cumsum(1)),1)
            obs,_ = env.reset()
            # 平地组第二块平台紧贴第一块。每批只计首次重置后的回合。
            if n > m:
                platform = raw.scene["gap_platform_1"]
                pose = platform.data.root_pose_w.clone()
                pose[m:, 0] = raw.scene.env_origins[m:, 0] + GAP_SIZE
                platform.write_root_pose_to_sim(pose)
            if direct_policy:
                # 按环境固定平地指令，用真实命令项更新后续观测与步态时钟。
                command = raw.command_manager.get_command("base_velocity")
                cases = command.new_tensor([[1.2,0,0],[-.5,0,0],[0,.35,0],[0,0,.6],[0,0,0],[.5,0,0]])
                command[m:] = cases[rows[m:] % len(cases)]
                obs[m:, -51:-48] = command[m:]
                samples = []
                mismatch = torch.zeros_like(rows)
                flat_delta = torch.zeros(n,device=device)
                flat_ticks = torch.zeros_like(rows)
            active = torch.ones(n,dtype=torch.bool,device=device)
            success = torch.zeros_like(active)
            recovery_ticks = torch.zeros_like(rows)
            recovered = torch.zeros_like(active)
            flew = torch.zeros_like(active)
            max_air = torch.zeros(n,device=device)
            clearance = torch.zeros_like(max_air)
            landing_cost = torch.zeros_like(max_air)
            descending = torch.zeros_like(max_air)
            was_airborne = torch.zeros_like(active)
            best = torch.zeros(n,device=device)
            count = torch.full_like(rows,-1)
            trace = []
            for t in range(rollout_steps):
                if args.student or args.distill or args.collect_direct:
                    grid = lidar.observe(raw, reset)
                    if flat_lidar is not None:
                        grid[m:] = flat_lidar.update(data.root_pos_w[m:] - raw.scene.env_origins[m:],
                            data.root_quat_w[m:], data.heading_w[m:], reset[m:])
                flat_actions = base(obs) if not args.student or n > m else None
                if args.student:
                    a = student(obs, grid)
                else:
                    z = env.get_critic_observations()[:,env.critic_term_slices["local_elevation"]].view(n,32,20)
                    edge = (z[:,8:19,6:14].mean(2) < z[:,5:8,6:14].mean((1,2))[:,None]-.20).any(1)
                    edge[m:] = False
                    count = torch.where((count>=0)|edge,count+1,count)
                    stage = (count[:,None] >= boundaries).sum(1)
                    a = jump_actions(obs, flat_actions, params, stage)
                    if args.distill and t < 80:
                        keep = active & (count <= 3)
                        samples.append((grid[keep].half(), edge[keep]))
                # 教师示范与旧版评估使用平地基线。统一学生评估不能覆盖任何环境的动作。
                if n > m and not (args.student and direct_policy):
                    a[m:] = flat_actions[m:]
                if direct_policy:
                    if args.collect_direct:
                        if t == 0:
                            torch.testing.assert_close(flat_model(obs),flat_actions,rtol=1e-4,atol=1e-4)
                        mode = torch.where(rows < m, stage, 8)
                        samples.append((obs.clone(),grid.half(),a.clone(),mode,active.clone()))
                    else:
                        delta = (a-flat_actions).abs().amax(1) if n>m else flat_delta
                        if args.trace_flat and n>m:
                            bad = (delta[m:] > .001) & active[m:] & (mismatch[m:] == 0)
                            if bad.any():
                                ix = bad.nonzero().flatten()+m
                                print("平地偏离", t,ix.tolist(),(data.root_pos_w-raw.scene.env_origins)[ix].tolist(),flush=True)
                                torch.save((obs[ix],grid[ix],a[ix]),args.out/f"flat_{epoch}_{t}.pt")
                        if args.check_recovery:
                            recovery_ticks = torch.where(active & success & (delta < .001)
                                & (-data.projected_gravity_b[:,2] > .9), recovery_ticks + 1, 0)
                            recovered |= recovery_ticks >= 5
                        mismatch += (delta > .001) & active
                        flat_delta = torch.maximum(flat_delta,torch.where(active,delta,0.))
                        flat_ticks += active
                pos = data.root_pos_w - raw.scene.env_origins
                x = pos[:,0]
                upright = -data.projected_gravity_b[:,2]
                low = data.body_pos_w[:,feet,2].amin(1)-raw.scene.env_origins[:,2]
                air = sensor.data.current_air_time[:,ids].amin(1)
                flew |= active & (x>=1.) & (x<=1.36) & (air>=.04)
                over = active & (x >= GAP_SIZE / 2) & (x <= GAP_SIZE / 2 + GAP_WIDTH)
                max_air = torch.where(over, torch.maximum(max_air, air), max_air)
                clearance = torch.where(over, torch.maximum(clearance, low - GAP_DEPTH - .0765), clearance)
                # 在腾空后的触地沿读取前一帧下降速度，避免碰撞求解后的速度掩盖冲击。
                touchdown = active & was_airborne & (max_air >= .04) & (air == 0)
                was_airborne = air > 0
                cost = descending.clamp_max(3.) * .20 + (1.-upright).clamp(0,.5)*2.
                landing_cost = torch.where(touchdown, torch.maximum(landing_cost,cost),landing_cost)
                descending = (-data.root_lin_vel_w[:,2]).clamp_min(0.)
                quality = x.clamp_max(1.9) + .4*upright + .6*low.clamp_max(.65) + .25*flew
                best = torch.where(active,torch.maximum(best,quality),best)
                if not args.student and t%5==0:
                    trace.append(torch.stack((x,pos[:,2],data.root_lin_vel_w[:,0],upright,low,stage.float()),1))
                obs,_,done,_ = env.step(a)
                reset = done.bool()
                goal = raw.landed_before_recovery if args.check_recovery else raw.termination_manager.get_term("gap_goal")
                success |= active & goal
                active &= ~done.bool()
                if not active[:m].any() and (not args.distill or t >= 79) and (not direct_policy or t>=99):
                    break
            if args.check_recovery:
                print("落稳后连续五步恢复原平地动作",int(recovered[:m].sum()),"/",int(success[:m].sum()),flush=True)
            if args.collect_direct:
                records = {key:torch.stack(vals).cpu() for key,vals in zip(
                    ("history","grid","actions","mode","active"),zip(*samples))}
                torch.save(records,args.out/f"rollout_{epoch}.pt")
                meta = dict(teacher=str(args.resume.resolve()),flat=str(Path(args.flat).resolve()),
                    seed=args.seed,gap_envs=m,flat_envs=n-m,grid=gap_lidar_contract(),
                    action_joint_order=cfg.leg_joint_names+cfg.wheel_joint_names)
                (args.out/"source.json").write_text(json.dumps(meta,indent=2))
            elif direct_policy and n>m:
                print("平地偏离原策略步数",int(mismatch[m:].sum()),"/",int(flat_ticks[m:].sum()),
                      "最大动作差",float(flat_delta[m:].max()),flush=True)
            # 强化四轮共同腾空，避免依靠前后轮搭桥。必须满足原有落稳判据。
            direct = success & (max_air >= .08) & (clearance >= .04)
            k = m if args.distill or args.student or args.evaluate else 8*(m//64 or 1)
            print(epoch, f"落稳 {success[:k].sum().item()}/{k} 直接跳过 {direct[:k].sum().item()}/{k} "
                  f"四轮腾空中位 {max_air[:k].median().item():.3f}s 净空中位 {clearance[:k].median().item():.3f}m",flush=True)
            if args.distill or args.student or args.evaluate:
                continue
            score = (best + success*3 + direct*3 + max_air.clamp_max(.22)*4 + clearance.clamp(0,.18)*4)[:m]
            if args.tune_timing:
                # 奖励在达标后饱和，不以过度抬升换取分数。
                score = (best + success*4 + direct*5 + max_air.clamp_max(.15)*3
                         + clearance.clamp(0,.10)*4 - landing_cost)[:m]
            if bootstrap:
                elite = params[score.topk(m//12).indices,:8]
            else:
                scores = score.reshape(-1,8).mean(1)
                elite = params[::8][scores[k//8:].topk(m//40).indices+k//8]
                validation = score[:k].mean().item()
                if validation > best_score:
                    best_score = validation
                    torch.save(mean, args.out/"best.pt")
                    print("最佳复测轮", epoch, "得分", round(validation,3), "阶段步数", durations[0].tolist(),flush=True)
            print(epoch, "mean",success[:k].sum().item(),"all",success[:m].sum().item(),"flew",flew[:m].sum().item(),"best",best.max().item(),"median",best.median().item(),flush=True)
            if epoch%5==0:
                print(torch.stack(trace)[:,0].cpu(),flush=True)
            torch.save(mean,args.out/f"epoch_{epoch}.pt")
            if args.tune_timing:
                # 仅在最优候选明显优于本轮均值时接受其离散时序。
                if scores[k//8:].max().item() > validation + .3:
                    mean[11] = elite[0,11]
                elite = elite.clone()
                elite[:,11] = mean[11]
            mean = mean.lerp(elite.mean(0),.55 if args.tune_timing else .7)
            std = std.lerp(elite.std(0), .45 if bootstrap else .5).clamp_min(.012 if bootstrap else .005)
    if args.distill and not args.student:
        grids = torch.cat([x for x,_ in samples]).float()
        labels = torch.cat([y for _,y in samples]).float()
        optimizer = torch.optim.AdamW(student.edge.parameters(), lr=.002)
        for step in range(1500):
            idx = torch.randint(len(labels),(512,),device=device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(student.logits(grids[idx]),labels[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print("起跳分类样本", len(labels), "末批损失", loss.item(), flush=True)
        torch.jit.script(student.cpu().eval()).save(str(args.out/"student_1500.pt"))
        meta = dict(teacher=str(args.resume.resolve()), flat=str(Path(args.flat).resolve()), seed=args.seed,
                    phase_steps=durations[0].tolist(), gap_envs=m, flat_envs=n-m, requires_external_skill_switch=True,
                    supports_stop_command=False, jump_profile="symmetric_flight",
                    terrain="gap", history_dim=354, history_length=6, history_order="oldest_to_latest",
                    inputs=["history","lidar_elevation"], actions=16, grid=gap_lidar_contract(),
                    control_hz=50, scan_hz=10, sensor="MID-360", memory_s=4.,
                    requires_stones_controller=False, action_mode="direct_joint_targets_normalized",
                    phase_source="last_six_actions", active_skill="forward_gap_0.36m",
                    action_scale=[-.125,.25,.25,.125,.25,.25,.125,.25,.25,-.125,.25,.25,-5.,5.,-5.,5.],
                    default_leg_pos=[0.,-.8,0.,0.,.8,0.,0.,-.8,0.,0.,.8,0.],
                    action_joint_order=cfg.leg_joint_names+cfg.wheel_joint_names)
        (args.out/"student.json").write_text(json.dumps(meta, indent=2))
finally:
    env.close()
    app.close()
