"""在 Flat HIM 上优化沟沿触发的关节策略，按每批首回合统计。"""
import argparse
import json
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--flat", default="logs/rsl_rl/atdog_dog_w1_flat_him/Flat/model_7600.pt")
parser.add_argument("--num_envs", type=int, default=768)
parser.add_argument("--seed", type=int, default=43)
parser.add_argument("--epochs", type=int)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--distill", action="store_true")
parser.add_argument("--student", type=Path, help="仅评估已导出的学生")
parser.add_argument("--pitch", type=float, default=45.)
parser.add_argument("--resume", type=Path)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.distill and (args.student or not args.resume):
    parser.error("蒸馏需要 --resume 指向搜索得到的教师参数，不能同时使用 --student")
if args.epochs is None:
    args.epochs = 1 if args.student else 2 if args.distill else 40
if not (args.distill or args.student) and (args.num_envs < 128 or args.num_envs % 64):
    parser.error("搜索需要至少128个环境，数量须为64的倍数")
app = AppLauncher(args).app
import torch
import gymnasium as gym
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import robot_lab.tasks
from robot_lab.him.gap_jump import GapJumpStudent, jump_actions
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_lidar import StonesLidar
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_layout import GAP_BOXES
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations

task = "RobotLab-Isaac-Velocity-Gap-ATDog-DogW1-v0"
cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
cfg.seed = args.seed
n = cfg.scene.num_envs = args.num_envs
device = cfg.sim.device = args.device
cfg.observations.policy.history_length = agent.policy.history_length
cfg.observations.policy.flatten_history_dim = True
align_him_critic_observations(cfg, agent)
env = HIMVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions,
    history_order=agent.policy.history_order, estimator_target_term_names=agent.policy.estimator_target_term_names)
raw = env.unwrapped
if not args.student:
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
std = torch.ones_like(mean)*torch.tensor([.19,.34,.19,.34,1.,1.],device=device)
if bootstrap:
    std[[0,-1],:4] *= .35
else:
    std[:8] *= .35
    std[0,:4] *= .4
    std[8:] = torch.tensor([.35,.04,.4,.05,.5,.05],device=device)
rollout_steps = raw.max_episode_length if args.student or args.distill else (100 if bootstrap else 135)

args.out.mkdir(exist_ok=True, parents=True)
if args.distill or args.student:
    lidar = StonesLidar(n, device, raw.step_dt, args.seed+1000, boxes=GAP_BOXES, pitch_deg=args.pitch)
    samples = []
    if args.student:
        student = torch.jit.load(str(args.student), map_location=device).eval()
    else:
        student = GapJumpStudent(runner.alg.actor_critic, mean).to(device)
try:
    with torch.inference_mode():
        for epoch in range(args.epochs):
            if args.distill or args.student:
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
                params[:n//8] = mean
            obs,_ = env.reset()
            active = torch.ones(n,dtype=torch.bool,device=device)
            success = torch.zeros_like(active)
            flew = torch.zeros_like(active)
            best = torch.zeros(n,device=device)
            count = torch.full_like(rows,-1)
            trace = []
            for t in range(rollout_steps):
                if args.student:
                    grid = lidar.observe(raw, reset)
                    a = student(obs, grid)
                else:
                    z = env.get_critic_observations()[:,env.critic_term_slices["local_elevation"]].view(n,32,20)
                    edge = (z[:,8:19,6:14].mean(2) < z[:,5:8,6:14].mean((1,2))[:,None]-.20).any(1)
                    count = torch.where((count>=0)|edge,count+1,count)
                    stage = (count[:,None] >= count.new_tensor([0,5,9,13,17,21,26])).sum(1)
                    a = jump_actions(obs, base(obs), params, stage)
                    if args.distill and t < 80:
                        grid = lidar.observe(raw, reset)
                        keep = active & (count <= 3)
                        samples.append((grid[keep].half(), edge[keep]))
                pos = data.root_pos_w - raw.scene.env_origins
                x = pos[:,0]
                upright = -data.projected_gravity_b[:,2]
                low = data.body_pos_w[:,feet,2].amin(1)-raw.scene.env_origins[:,2]
                air = sensor.data.current_air_time[:,ids].amin(1)
                flew |= active & (x>=1.) & (x<=1.36) & (air>=.04)
                quality = x.clamp_max(1.9) + .4*upright + .6*low.clamp_max(.65) + .25*flew
                best = torch.where(active,torch.maximum(best,quality),best)
                if not args.student and t%5==0:
                    trace.append(torch.stack((x,pos[:,2],data.root_lin_vel_w[:,0],upright,low,stage.float()),1))
                obs,_,done,_ = env.step(a)
                reset = done.bool()
                success |= active & raw.termination_manager.get_term("gap_goal")
                active &= ~done.bool()
                if not active.any():
                    break
            if args.distill or args.student:
                print(f"首回合成功 {success.sum().item()}/{n}，腾空 {flew.sum().item()}/{n}", flush=True)
                continue
            score = best + success*3
            if bootstrap:
                elite = params[score.topk(n//12).indices,:8]
            else:
                scores = score.reshape(-1,8).mean(1)
                elite = params[::8][scores[n//64:].topk(n//40).indices+n//64]
            print(epoch, "mean",success[:n//8].sum().item(),"all",success.sum().item(),"flew",flew.sum().item(),"best",best.max().item(),"median",best.median().item(),flush=True)
            if epoch%5==0:
                print(torch.stack(trace)[:,0].cpu(),flush=True)
            torch.save(mean,args.out/f"epoch_{epoch}.pt")
            mean = mean.lerp(elite.mean(0),.7)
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
                    terrain="gap", history_dim=354, history_length=6, history_order="oldest_to_latest",
                    inputs=["history","lidar_elevation"], actions=16, grid=cfg.stones_elevation_contract,
                    control_hz=50, scan_hz=10, pitch_deg=args.pitch, sensor="MID-360", memory_s=4.,
                    requires_stones_controller=False, action_mode="direct_joint_targets_normalized",
                    phase_source="last_six_actions", active_skill="forward_gap_0.36m",
                    action_scale=[-.125,.25,.25,.125,.25,.25,.125,.25,.25,-.125,.25,.25,-5.,5.,-5.,5.],
                    default_leg_pos=[0.,-.8,0.,0.,.8,0.,0.,-.8,0.,0.,.8,0.],
                    action_joint_order=cfg.leg_joint_names+cfg.wheel_joint_names)
        (args.out/"student.json").write_text(json.dumps(meta, indent=2))
finally:
    env.close()
    app.close()
