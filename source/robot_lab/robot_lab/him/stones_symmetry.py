"""DogW1 的左右对称变换。可按首个或当前有效目标选择坐标方向。"""

import torch


class StonesSymmetry:
    def __init__(self, n, device):
        self.per_target = False
        self.chosen = torch.zeros(n, dtype=torch.bool, device=device)
        self.flip = torch.zeros_like(self.chosen)
        # 关节为 FR、FL、RR、RL；规划目标为 FL、FR、RL、RR。
        self.swap = torch.tensor([3,4,5,0,1,2,9,10,11,6,7,8,13,12,15,14], device=device)
        self.target_swap = torch.tensor([1,0,3,2,4,5,6,7], device=device)
        self.target_sign = torch.tensor([1.,1.,1.,1.,1.,-1.,1.,1.], device=device)
        self.sign = torch.tensor([1.,-1.,-1.]*4 + [1.]*4, device=device)
        self.body_sign = torch.tensor([-1.,1.,-1.,1.,-1.,1.,1.,-1.,-1.], device=device)
        self.vel_sign = torch.tensor([1.,-1.,1.], device=device)

    def select(self, target, reset):
        self.chosen &= ~reset
        self.flip &= ~reset
        if self.per_target:
            left = (target[:, 0] > .5) | (target[:, 2] > .5)
            self.flip.copy_(torch.where(target[:, 7] > .5, left, self.flip))
            return
        new = (target[:, 7] > .5) & ~self.chosen
        self.flip |= new & (target[:, 0] > .5)
        self.chosen |= new

    def action(self, a):
        return torch.where(self.flip[:, None], a[:, self.swap]*self.sign, a)

    def body(self, frame):
        # 依次为角速度、投影重力、速度命令、相对关节角、关节速度及归一化动作。
        return torch.cat((frame[..., :9]*self.body_sign, -frame[..., 9:25][..., self.swap],
                          -frame[..., 25:41][..., self.swap], frame[..., 41:57][..., self.swap]*self.sign), -1)

    def history(self, obs):
        f = obs.reshape(len(obs), 6, 59)
        mirrored = torch.cat((f[:, :, :2], self.body(f[:, :, 2:])), -1).flatten(1)
        return torch.where(self.flip[:, None], mirrored, obs)

    def critic(self, obs):
        grid = obs[:, 62:-8].reshape(len(obs), 4, 96, 64)
        mirrored = torch.cat((obs[:, :3]*self.vel_sign, self.body(obs[:, 3:60]), obs[:, 60:62],
                              grid.flip(3).flatten(1), obs[:, -8:][:, self.target_swap]*self.target_sign), 1)
        return torch.where(self.flip[:, None], mirrored, obs)
