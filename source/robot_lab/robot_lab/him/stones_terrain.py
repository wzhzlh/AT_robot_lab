"""用实际雷达格选择起步侧、滚动或等待，并按前方支撑面修正换步相位。"""
import torch
from torch import nn


class TerrainFeedback(nn.Module):
    def __init__(self, student):
        super().__init__()
        self.student = student
        # FR FL RR RL，腿部每组 3 轴，最后为四轮。
        self.register_buffer("swap", torch.tensor([3,4,5,0,1,2,9,10,11,6,7,8,13,12,15,14]))
        self.register_buffer("action_sign", torch.tensor([1.,-1.,-1.]*4 + [1.]*4))
        self.register_buffer("x", (torch.arange(48) + .5)*.05 - 1.2)

    @torch.jit.export
    def observe(self, grid: torch.Tensor, progress: torch.Tensor, state: torch.Tensor):
        # state 三列为起步侧、相位修正量和当前模式。调用方在每回合清零。
        z = grid[:,0]
        seen = (grid[:,1] > .5) & z.isfinite()
        top = (seen & (z > -.60)).float()
        # 行向前，列向右。只在支撑列上找凸出于低地的桩顶。
        left = top[:,:,17:23].sum(2)
        right = top[:,:,25:31].sum(2)
        near = (left[:,29:34] - right[:,29:34]).sum(1)
        far = (right[:,34:40] - left[:,34:40]).sum(1)
        flat = (top[:,29:42,17:31].mean((1,2)) > .78)
        confident = (near.abs() >= 4) & (far.abs() >= 4) & (near * far > 0)
        side = torch.where(state[:,0] != 0, state[:,0], torch.where(confident & ~flat, near.sign(), 0.))
        # 比较下一落点与交错列中相邻支撑的距离，消除共同的前进误差。
        # 每帧仅微调相位，避免栅格量化令腿部目标突变。
        pair = ((progress - .2) / .3).floor().clamp(0,4)
        first_left = (pair.remainder(2) == 0) == (side > 0)
        a = torch.where(first_left[:,None],left,right)
        b = torch.where(first_left[:,None],right,left)
        expected = .8 + .30*pair - progress.clamp_min(.295) - .15
        wa = a * ((self.x - expected[:,None]).abs() < .16)
        wb = b * ((self.x - expected[:,None] - .30).abs() < .16)
        ca = (wa*self.x).sum(1) / wa.sum(1).clamp_min(1.)
        cb = (wb*self.x).sum(1) / wb.sum(1).clamp_min(1.)
        reliable = (wa.sum(1) >= 7) & (wb.sum(1) >= 7) & (progress > .30) & (progress < 1.92)
        spacing = cb - ca - .30
        target = torch.where(reliable, -spacing.sign()*(spacing.abs()-.025).clamp(0.,.06)*.35, 0.)
        correction = state[:,1] + (target-state[:,1]).clamp(-.0015,.0015)
        enough = seen[:,15:40,15:33].float().mean((1,2)) > .20
        mode = torch.where(side != 0, side, torch.where(flat, 2., 0.))
        return torch.stack((side,correction,torch.where(enough,mode,0.)),1)

    def forward(self, history: torch.Tensor, grid: torch.Tensor, state: torch.Tensor):
        reverse = state[:,0:1] < 0
        # 旧反馈学生只使用最后一帧。镜像时角速度是轴向量，重力是极向量。
        f = history[:,-59:]
        mirrored = torch.cat((f[:,:1], -f[:,1:3], f[:,3:4], -f[:,4:5], f[:,5:6],
                              -f[:,6:7], f[:,7:9], -f[:,9:11], -f[:,11:27][:,self.swap],
                              -f[:,27:43][:,self.swap], f[:,43:][:,self.swap]*self.action_sign),1)
        frame = torch.where(reverse,mirrored,f)
        inputs = torch.cat((history[:,:-59],frame[:,:1]+state[:,1:2],frame[:,1:]),1)
        aligned = torch.where(reverse[:,:,None,None],grid.flip(3),grid)
        act = self.student(inputs,aligned)
        act = torch.where(reverse,act[:,self.swap]*self.action_sign,act)
        # 无地形证据时不启动。平面只给轮速，不生成摆腿目标。
        roll = torch.zeros_like(act)
        roll[:,12:] = .39 / (.0765*5.)
        moving = torch.where(state[:,2:3].abs()==1,act,torch.where(state[:,2:3]==2,roll,0.))
        # 起点必须有正向命令。终点仍让原有反馈完成制动，不能提前切到默认站姿。
        enabled = (f[:,8:9] > .05) | ((f[:,:1] >= 2.95) & (state[:,2:3].abs()==1))
        return torch.where(enabled, moving, 0.)
