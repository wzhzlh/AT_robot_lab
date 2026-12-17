"""随机生成雷达扫描并学习安全落点。标签来自地形生成器，教师和原学生均保持冻结。"""

import argparse
from pathlib import Path
import json
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--batch", type=int, default=80)
parser.add_argument("--seed", type=int, default=71)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.batch % 20 or args.batch < 20 or args.steps < 1:
    parser.error("批量须为 20 的正整数倍，步数必须为正")
app = AppLauncher(args).app

import torch
from robot_lab.him.foothold import SupportNet
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_lidar import StonesLidar
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_layout import lidar_contract


def sample(sensor):
    # 每 4 帧重新采样一批独立场景，沿前进方向累计短时点云。
    n, dev = args.batch, args.device
    m = n * 13 // 20

    def rand(*shape):
        return torch.rand(n, *shape, device=dev)

    obstacles = torch.randperm(n, device=dev) < m
    sign = torch.where(rand() > 0.5, 1.0, -1.0)
    count = torch.randint(3, 10, (n,), device=dev)
    j = torch.arange(9, device=dev)
    x = 0.80 + 0.30 * j + (rand(9) - 0.5) * 0.12
    y = sign[:, None] * (1 - 2 * (j % 2)) * 0.20 + (rand(9) - 0.5) * 0.08
    # 训练中包含缺桩、非交替侧和长度变化，拒绝只按序号推断位置。
    y = torch.where(rand(9) < 0.12, -y, y)
    exists = (j < count[:, None]) & (rand(9) > 0.09) & obstacles[:, None]
    x = torch.where(exists, x, 20.0)
    end = 0.80 + 0.30 * (count - 1) + 0.8
    start = torch.where(obstacles, 0.0, 20.0)
    last = torch.where(obstacles, end, 20.0)
    boxes = [(1.55, 0.0, 8.0, 0.0, 0.1), (start[:, None], 0.0, 1.2, 0.1, 0.3), (last[:, None], 0.0, 1.2, 0.1, 0.3)]
    boxes += [(x[:, i : i + 1], y[:, i : i + 1], 0.20, 0.1, 0.3) for i in range(9)]
    sensor.boxes = boxes
    bx = torch.where(rand() < 0.35, -0.2 + rand() * 0.52, rand() * end)
    by = (rand() - 0.5) * 0.20
    bz = torch.where(obstacles, 0.3, 0.1) + 0.26 + (rand() - 0.5) * 0.11
    yaw = (rand() - 0.5) * 0.52
    c, s = yaw.cos(), yaw.sin()
    quat = torch.stack(((yaw * 0.5).cos(), yaw * 0, yaw * 0, (yaw * 0.5).sin()), 1)
    keep = torch.randint(1, 5, (n,), device=dev)
    for t in range(4):
        pos = torch.stack((bx - (3 - t) * 0.039, by, bz), 1)
        # 每个时刻代表一次 10 Hz 扫描，按 50 Hz 地图时钟推进时间戳。
        grid = sensor.update(pos, quat, yaw, t == (4 - keep))
        sensor.tick += sensor.period - 1
    wx = bx[:, None] + c[:, None] * (sensor.x + 0.15) + s[:, None] * sensor.y
    wy = by[:, None] + s[:, None] * (sensor.x + 0.15) - c[:, None] * sensor.y
    d2 = ((wx[:, :, None] - x[:, None]) ** 2 + (wy[:, :, None] - y[:, None]) ** 2).amin(2)
    center = torch.exp(-d2 / (2 * 0.038**2))
    platform = (~obstacles[:, None]) | ((wy.abs() < 0.6) & ((wx.abs() < 0.6) | ((wx - end[:, None]).abs() < 0.6)))
    target = torch.stack((center, platform.float()), 1).reshape_as(grid)
    return grid, target


try:
    torch.manual_seed(args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    net = SupportNet().to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    sensor = StonesLidar(args.batch, args.device, 0.02, args.seed + 100)
    weights = torch.tensor([12.0, 1.0], device=args.device).view(1, 2, 1, 1)
    for step in range(args.steps):
        grid, target = sample(sensor)
        logits = net(grid)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, weight=1 + weights * target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 100 == 0 or step + 1 == args.steps:
            print(f"step={step+1} loss={loss.item():.5f}", flush=True)
    with torch.inference_mode():
        stats = torch.zeros(2, 3, device=args.device)
        for i in range(20):
            grid, target = sample(sensor)
            pred = net(grid).sigmoid() > 0.5
            truth = target > 0.5
            stats += torch.stack(((pred & truth).sum((0, 2, 3)), pred.sum((0, 2, 3)), truth.sum((0, 2, 3))), 1)
        ratios = stats[:, :1] / stats[:, 1:].clamp_min(1)
        print("新场景逐格精确率、召回率（桩心、平台）", ratios.tolist(), flush=True)
    torch.jit.script(net.eval().cpu()).save(str(args.out / "support.pt"))
    (args.out / "support.json").write_text(
        json.dumps(
            dict(
                grid=lidar_contract(),
                steps=args.steps,
                seed=args.seed,
                batch=args.batch,
                obstacle_fraction=0.65,
                outputs=["stone_center_logit", "platform_logit"],
                validation_precision_recall=ratios.tolist(),
            ),
            indent=2,
        )
    )
finally:
    app.close()
