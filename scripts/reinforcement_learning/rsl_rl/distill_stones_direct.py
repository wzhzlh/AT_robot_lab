"""离线行为克隆。标签为教师经过足端规划、逆解和残差后的电机目标。"""

import argparse
import importlib.util
from pathlib import Path
import torch
from fit_stones_feedback import save_contract

# 离线训练无需启动 Isaac Sim。
spec = importlib.util.spec_from_file_location(
    "stones_direct", Path(__file__).resolve().parents[3] / "source/robot_lab/robot_lab/him/stones_direct.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def train(args):
    torch.manual_seed(args.seed)
    data = torch.load(args.samples, map_location="cpu", weights_only=True, mmap=True)
    device = args.device
    x = data["states"].to(device)
    flat = data["flat"].to(device)
    resets = data["resets"].to(device).long()
    resets[0] = 1
    episode = resets.cumsum(0).repeat_interleave(4, 0)
    command = data["commands"].to(device).repeat_interleave(4, 0)
    # 去掉教师根据参考位置生成的终点停车信号，学生自行从观测学习制动。
    command[:, ~flat, 0] = x[:, ~flat, 56]
    labels = x[:, :, 39:55]
    prev = labels.roll(1, 0)
    prev[episode != episode.roll(1, 0)] = 0
    prev[0] = 0
    frames = torch.cat(
        (
            torch.zeros_like(x[:, :, 0:2]),
            x[:, :, 5:8] * 0.25,
            x[:, :, 8:11],
            command,
            x[:, :, 11:23],
            torch.zeros_like(x[:, :, :4]),
            x[:, :, 23:39] * 0.05,
            prev,
        ),
        2,
    )
    maps = data["maps"].to(device)
    assert maps.shape == (len(x) // 4, len(flat), 2, 48, 48)
    # 按环境划分，整条轨迹只进入一侧。每批严格保持 65% 桩组和 35% 平地。
    groups = []
    valid = (x[:, :, 10] < -0.75) & (flat[None] | (x[:, :, 3] > 0.49))
    for group in (~flat, flat):
        ids = group.nonzero().flatten()
        if len(ids) < 2:
            raise ValueError("两组均需要至少两个独立环境")
        train_ids = group.clone()
        train_ids[ids[: max(1, len(ids) // 10)]] = False
        groups.append([(valid & mask).nonzero() for mask in (train_ids, group & ~train_ids)])
    offsets = torch.arange(-5, 1, device=device)
    swap = torch.tensor([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14], device=device)
    sign = x.new_tensor([1, -1, -1] * 4 + [1] * 4)

    def batch(split):
        pairs = []
        for g, count in zip(groups, (260, 140)):
            pool = g[split]
            pairs.append(pool[torch.randint(len(pool), (count,), device=device)])
        t, e = torch.cat(pairs).unbind(1)
        time = t[:, None] + offsets
        hist = frames[time, e[:, None]]
        hist[(time < 0) | (episode[time, e[:, None]] != episode[t, e, None])] = 0
        grid = maps[t // 4, e].float()
        target = labels[t, e]
        if not split:
            # 将雷达、本体和动作一起镜像，训练左右两种排列。推理无需选侧逻辑。
            mirror = torch.rand(len(t), device=device) < 0.5
            f = hist
            flipped = torch.cat(
                (
                    f[:, :, :2],
                    -f[:, :, 2:3],
                    f[:, :, 3:4],
                    -f[:, :, 4:5],
                    f[:, :, 5:6],
                    -f[:, :, 6:7],
                    f[:, :, 7:9],
                    -f[:, :, 9:11],
                    -f[:, :, 11:27][:, :, swap],
                    -f[:, :, 27:43][:, :, swap],
                    f[:, :, 43:][:, :, swap] * sign,
                ),
                2,
            )
            hist = torch.where(mirror[:, None, None], flipped, hist)
            grid = torch.where(mirror[:, None, None, None], grid.flip(3), grid)
            target = torch.where(mirror[:, None], target[:, swap] * sign, target)
            # 防止简单复制上一拍动作。
            hist[:, :, 43:] *= torch.rand(len(t), 1, 1, device=device) > 0.5
        return hist.flatten(1), grid, target

    model = module.DirectStonesStudent(absolute=args.absolute).to(device)
    if args.init:
        model.load_state_dict(torch.jit.load(args.init, map_location=device).state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.0001)
    args.out.mkdir(parents=True, exist_ok=True)
    for i in range(1, args.steps + 1):
        h, g, y = batch(0)
        loss = torch.nn.functional.smooth_l1_loss(model(h, g), y, beta=0.2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
        if i % 500 == 0 or i == args.steps or i == 1:
            with torch.no_grad():
                h, g, y = batch(1)
                pred = model(h, g)
                err = (pred - y).abs()
                wrong = model(h, g.roll(1, 0))
                print(
                    i,
                    "验证腿/轮 MAE",
                    err[:, :12].mean().item(),
                    err[:, 12:].mean().item(),
                    "桩组正确/错配栅格 MAE",
                    err[:260].mean().item(),
                    (wrong - y)[:260].abs().mean().item(),
                    flush=True,
                )
    output = args.out / f"student_{args.steps}.pt"
    torch.jit.script(model.eval().cpu()).save(str(output))
    save_contract(output, data, steps=args.steps, direct=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--absolute", action="store_true", help="复现直接预测绝对目标的第一版网络")
    p.add_argument("--init", help="从已蒸馏的同结构 TorchScript 学生继续拟合")
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--samples", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=43)
    train(p.parse_args())
