"""蒸馏无足端规划器的关节教师。训练用专家标签只用于监督，不进入学生推理输入。"""

import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
import importlib.util

spec = importlib.util.spec_from_file_location(
    "gap_direct", Path(__file__).resolve().parents[3] / "source/robot_lab/robot_lab/him/gap_direct.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
GapDirectStudent = module.GapDirectStudent


def train(args):
    torch.manual_seed(args.seed)
    src = args.samples
    meta = json.loads((src / "source.json").read_text())
    device = args.device
    model = GapDirectStudent(torch.jit.load(str(src / "flat.pt"), map_location=device)).to(device)
    data = []
    for path in sorted(src.glob("rollout_*.pt")):
        d = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        data.append([d[k][d["active"]].to(device) for k in ("history", "grid", "actions", "mode")])
    h, g, y, m = [torch.cat(parts) for parts in zip(*data)]
    with torch.no_grad():
        base = torch.cat([model.flat(b) for b in h.split(1024)])
        feat = model.feedback(h, base).double()
        for k in range(8):
            use = m == k
            model.centers[k] = y[use, 12:].mean(0)
            # 用完整 16 维关节目标拟合各局部反馈头，不复制教师动作表或时长。
            x = feat[use]
            model.heads[k] = torch.linalg.solve(
                x.T @ x + 0.00001 * torch.eye(22, device=device), x.T @ y[use].double()
            )
        scan = torch.cat([model.scan_features(v.float()) for v in g.split(512)])
        motion = model.motion_features(h)
        prev = motion.view(-1, 6, 8)[:, -1, 1:].amax(1) > 0.5
        scan_label = torch.where(m == 8, 2, m.clamp_max(1))
        motion_label = torch.where(prev, m, 8)
        # 平地与障碍各自均匀随机抽样，保持 65/35。
        gap, flat = [(m != 8).nonzero().flatten(), (m == 8).nonzero().flatten()]
        if not len(flat) or not len(gap):
            raise ValueError("需要同时采集沟壑和平地")
    opt = torch.optim.AdamW([*model.scan.parameters(), *model.motion.parameters()], lr=0.002)
    for i in range(args.steps):
        ids = torch.cat([p[torch.randint(len(p), (n,), device=device)] for p, n in ((gap, 260), (flat, 140))])
        eligible = ~prev[ids]
        sl = F.cross_entropy(model.scan(scan[ids][eligible]), scan_label[ids][eligible])
        ml = F.cross_entropy(model.motion(motion[ids]), motion_label[ids])
        opt.zero_grad()
        (sl + ml).backward()
        opt.step()
        if (i + 1) % 500 == 0:
            print(i + 1, "雷达及动作分类损失", sl.item(), ml.item(), flush=True)
    with torch.no_grad():
        pred = torch.cat([model(a, b.float()) for a, b in zip(h.split(512), g.split(512))])
        print(
            "各组示范动作平均绝对误差",
            [(pred[m == i] - y[m == i]).abs().mean().item() for i in range(9)],
            flush=True,
        )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.jit.script(model.cpu().eval()).save(str(args.out / f"student_{args.steps}.pt"))
    meta.update(
        terrain="gap",
        history_dim=354,
        history_length=6,
        history_order="oldest_to_latest",
        inputs=["history", "lidar_elevation"],
        actions=16,
        control_hz=50,
        grid_hz=50,
        scan_hz=10,
        sensor="MID-360",
        memory_s=4.0,
        requires_stones_controller=False,
        requires_foothold_planner=False,
        requires_external_skill_switch=False,
        supports_stop_command=True,
        steps=args.steps,
        action_mode="direct_joint_targets_normalized",
        obstacle_fraction=0.65,
        action_scale=[
            -0.125,
            0.25,
            0.25,
            0.125,
            0.25,
            0.25,
            0.125,
            0.25,
            0.25,
            -0.125,
            0.25,
            0.25,
            -5.0,
            5.0,
            -5.0,
            5.0,
        ],
    )
    (args.out / "student.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=43)
    train(p.parse_args())
