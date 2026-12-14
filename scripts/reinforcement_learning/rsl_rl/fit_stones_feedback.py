"""利用教师电机步数据拟合按步态相位插值的局部线性反馈策略。"""
import argparse
from pathlib import Path
import json
import runpy
import torch
from torch import nn

class Feedback(nn.Module):
    def __init__(self, pitch: float):
        super().__init__()
        self.pitch = pitch
        self.direct = True
        self.motor_hz = 200
        self.grid = nn.Sequential(nn.Linear(643, 192), nn.ELU(), nn.Linear(192, 96), nn.ELU(), nn.Linear(96, 2))
        self.register_buffer("scale", torch.tensor([-.125,.25,.25,.125,.25,.25,.125,.25,.25,-.125,.25,.25]))
        self.register_buffer("coef", torch.zeros(332, 38, 16))

    def forward(self, history: torch.Tensor, lidar_elevation: torch.Tensor):
        frame = history[:, -59:]
        phase = (frame[:, 0] * 100.).clamp(0., 330.)
        index = phase.long()
        grid = ((lidar_elevation[:, 0] + .32) * 4.).clamp(-1., 1.)
        grid = torch.where(lidar_elevation[:, 1] > .5, grid, 0.).flatten(1)
        angle = frame[:, :1] * 10.472
        offset = self.grid(torch.cat((grid, angle.sin()*3., angle.cos()*3., frame[:, :1]*2.), 1))
        lateral = offset[:, :1].clamp(-2., 2.)
        drift = offset[:, 1:].clamp(-2., 2.)
        feat = torch.cat((torch.ones_like(lateral), lateral, frame[:, 1:2]*10, frame[:, 2:5]*.4,
                          frame[:, 5:7], frame[:, 11:23], frame[:, 27:43]*.2, drift,
                          (phase-index).unsqueeze(1)), 1)
        weights = self.coef[index]
        raw = torch.bmm(feat.unsqueeze(1), weights).squeeze(1)
        legs = (frame[:, 11:23] - .52*frame[:, 27:39] + raw[:, :12]) / self.scale
        return torch.cat((legs, raw[:, 12:].clamp(-2.4, 2.4)), 1)

def save_contract(output, data):
    layout = Path(__file__).resolve().parents[3] / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1/stones_layout.py"
    grid = runpy.run_path(str(layout))["elevation_contract"]()
    metadata = dict(teacher=str(Path(data["teacher"]).resolve()), seed=data["seed"],
                    num_envs=data["states"].size(1), steps=4200, history_dim=354, history_length=6,
                    history_order="oldest_to_latest", inputs=["history","lidar_elevation"], actions=16,
                    grid=grid, sensor="MID-360", pitch_deg=data["pitch"], motor_hz=200, grid_hz=50,
                    scan_hz=10, terrain="stones", requires_stones_controller=False,
                    action_mode="direct_joint_targets_normalized", proprio_layout="stones_motor_feedback_v1",
                    phase_channels=["command_progress_m", "integrated_gyro_z_rad"],
                    active_history="latest_frame", action_scale=[-.125,.25,.25,.125,.25,.25,.125,.25,.25,-.125,.25,.25,-5.,5.,-5.,5.])
    output.with_name("student.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(43)
    data = torch.load(args.samples, weights_only=True, map_location="cpu")
    model = Feedback(data["pitch"]).cuda()
    states = data["states"].cuda()
    valid = (states[:, :, -1] > 0) & (states[:, :, 3] > .49) & (states[:, :, 2].abs() < .12)
    maps = data["maps"][valid[::4].cpu()].cuda().float()
    grid = torch.where(maps[:, 1] > .5, ((maps[:, 0]+.32)*4.).clamp(-1.,1.), 0.).flatten(1)
    y = states[::4][valid[::4]][:, 2:3]*20.
    positions = states[::4][valid[::4]]
    ref = positions[:, :1] - .005 * positions[:, 56:57]
    ref = torch.where(positions[:,55:56] <= 44, (positions[:,55:56]-1)*.295/44, ref)
    angle = ref*10.472
    grid = torch.cat((grid, angle.sin()*3.,angle.cos()*3.,ref*2.),1)
    y = torch.cat((y, ((positions[:,1:2]-ref)*20.).clamp(-2.,2.)),1)
    opt = torch.optim.AdamW(model.grid.parameters(), lr=.002)
    for step in range(4200):
        idx = torch.randint(len(grid), (512,), device="cuda")
        loss = (model.grid(grid[idx])-y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("横纵向归一化拟合误差", loss.item())
    x = states[valid].double()
    # 训练时用教师进度对齐不同起点和速度的示范。推理只积分自身指令。
    phase = torch.where(x[:, 55] <= 44, (x[:,55]-1)*.295/44, x[:,0]-.005*x[:,56]).clamp(0,3.30)*100
    index = phase.long()
    features = torch.cat((torch.ones_like(x[:,:1]), x[:,2:3]*20, x[:,4:5]*10, x[:,5:8]*.1,
                          x[:,8:10], x[:,11:23], x[:,23:39]*.01, ((x[:,1:2]-phase[:,None]*.01)*20).clamp(-2.,2.), phase[:,None]-index[:,None]),1)
    labels = torch.cat((x[:,39:51]*model.scale-x[:,11:23]+.026*x[:,23:35], x[:,51:55]),1)
    F = torch.cat((features, labels),1)
    sums = torch.zeros(332,54,54,device="cuda",dtype=torch.double)
    for block, ids in zip(F.split(8192),index.split(8192)):
        sums.index_add_(0,ids,block[:,:,None]*block[:,None,:])
    reg = torch.eye(38,device="cuda",dtype=torch.double)*.02
    reg[0,0] = 1e-6
    reg[36,36] = reg[1,1] = reg[2,2] = 1e-4
    model.coef.copy_(torch.linalg.solve(sums[:,:38,:38]+reg, sums[:,:38,38:]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(model.cpu().eval()).save(str(args.output))
    save_contract(args.output, data)
