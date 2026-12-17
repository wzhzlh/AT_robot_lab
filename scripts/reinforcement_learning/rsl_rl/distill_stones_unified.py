"""从无足端规划的双专家教师蒸馏雷达学生，保留两个预训练动作分支。"""

import argparse
import importlib.util
import json
from pathlib import Path
import torch
from torch.nn import functional as F

spec = importlib.util.spec_from_file_location(
    "stones_unified", Path(__file__).resolve().parents[3] / "source/robot_lab/robot_lab/him/stones_unified.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@torch.no_grad()
def fit_joint_head(teacher_branch, history, grid, targets, pos):
    """迁移特征层，去掉原动作头，用教师关节目标做线性最小二乘蒸馏。"""
    spec = importlib.util.spec_from_file_location(
        "stones_direct", Path(module.__file__).with_name("stones_direct.py")
    )
    direct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(direct)
    branch = direct.DirectStonesStudent(absolute=teacher_branch.absolute).to(history.device).eval()
    branch.load_state_dict(teacher_branch.state_dict())
    head = branch.actor[-1]
    head.weight.zero_()
    head.bias.zero_()
    features = []
    handle = head.register_forward_pre_hook(lambda layer, args: features.append(args[0]))
    # 输出层清零后只剩实测关节位置、速度反馈，标签中减去这部分。
    base = torch.cat([branch(history[j, 354:], grid[j]) for j in pos.split(512)])
    handle.remove()
    x = torch.cat(features)
    x = torch.cat((x, torch.ones_like(x[:, :1])), 1).double()
    # 在 CPU 上用 SVD 处理不满秩的特征矩阵。
    w = torch.linalg.lstsq(x.cpu(), (targets[pos] - base).double().cpu(), driver="gelsd").solution
    head.weight.copy_(w[:-1].T)
    head.bias.copy_(w[-1])
    return branch


def train(args):
    torch.manual_seed(args.seed)
    data = torch.load(args.samples, map_location="cpu", weights_only=True, mmap=True)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    device = args.device
    flat, stones = (torch.jit.load(data[k], map_location=device).eval() for k in ("flat", "stones"))
    teacher = module.JointTeacher(flat, stones).eval()
    active = data["active"]
    y = data["obstacle"].expand_as(active)[active].to(device)
    pos, neg = [v.nonzero().flatten() for v in (y, ~y)]
    if not len(pos) or not len(neg):
        raise ValueError("示范必须同时包含平地和梅花桩")
    history, grid, targets = [data[k][active].to(device).float() for k in ("history", "grid", "actions")]
    with torch.no_grad():
        a = torch.cat([flat(h[:, :354]) for h in history.split(512)])
        b = torch.cat([stones(h[:, 354:], g) for h, g in zip(history.split(512), grid.split(512))])
        print(
            "半精度栅格回放教师动作 MAE", (torch.where(y[:, None], b, a) - targets).abs().mean().item(), flush=True
        )
    branch = fit_joint_head(stones, history, grid, targets, pos)
    net = module.UnifiedStones(flat, branch).to(device)
    with torch.no_grad():
        b = torch.cat([branch(h[:, 354:], g) for h, g in zip(history.split(512), grid.split(512))])
        print("动作头蒸馏 MAE", (b[pos] - targets[pos]).abs().mean().item(), flush=True)
    opt = torch.optim.AdamW(net.gate.parameters(), lr=0.001)
    for i in range(1, args.steps + 1):
        idx = torch.cat(
            [ids[torch.randint(len(ids), (count,), device=device)] for ids, count in ((pos, 260), (neg, 140))]
        )
        logits = net.logits(grid[idx])
        actions = torch.lerp(a[idx], b[idx], logits.sigmoid())
        loss = F.smooth_l1_loss(actions, targets[idx]) + F.binary_cross_entropy_with_logits(
            logits, y[idx, None].float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 250 == 0:
            print(i, "蒸馏损失", loss.item(), flush=True)
    with torch.no_grad():
        net.eval()
        student = torch.jit.script(net)
        for ids in (pos, neg):
            diff = torch.cat([student(history[j], grid[j]) - targets[j] for j in ids.split(512)])
            print("训练集帧数", len(ids), "动作 MAE", diff.abs().mean().item(), flush=True)
        h = history[:32]
        for z in (0.0, -0.5, -0.65):
            g = torch.zeros_like(grid[:32])
            g[:, 0] = z
            g[:, 1] = float(z != 0.0)
            torch.testing.assert_close(student(h, g), flat(h[:, :354]))
        torch.jit.script(teacher).save(str(out / "teacher.pt"))
        student.save(str(out / f"student_{args.steps}.pt"))
    src = Path(data["stones"])
    meta = json.loads((src.parent / "student.json").read_text())
    order = json.loads((src.parent / "exported" / src.stem / "policy_metadata.json").read_text())[
        "action_joint_order"
    ]
    layout = json.loads(Path(data["flat"]).with_name("policy_metadata.json").read_text())
    meta.update(
        teacher=str(out / "teacher.pt"),
        pretrained_stones=str(src),
        legacy_teacher=meta["teacher"],
        flat=data["flat"],
        num_envs=len(data["obstacle"]),
        seed=args.seed,
        collection_seed=data["seed"],
        history_dim=708,
        proprio_layout="stones_unified_v1",
        active_history="flat_50hz_then_motor_200hz",
        phase_channels=[0, 1],
        policy_terms_per_frame=layout["policy_terms"],
        action_joint_order=order,
        motor_zero_slots=[0, 1, 23, 24, 25, 26],
        steps=args.steps,
        trained_parameters=["gate", "stones.actor.4"],
        requires_external_skill_switch=False,
    )
    (out / "student.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--device", default="cuda:0")
    train(parser.parse_args())
