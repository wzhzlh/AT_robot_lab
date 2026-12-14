"""从 train_gap_stride.py 的首回合轨迹复核动作顺序、净距和传感器接触。"""

import argparse
import numpy as np


def report(path, release=False):
    b = np.load(path)
    start = len(b) - 426
    if b.ndim != 3 or b.shape[2] != 20 or start not in (25, 125):
        raise ValueError("不匹配的逐轮测试轨迹")
    alive = b[:, :, -1] > 0
    x = b[:, :, 6:10]
    z = b[:, :, 10:14]
    c = b[:, :, 15:19] > 0
    t = np.arange(len(b))[:, None, None]
    inside = (x > 0.40) & (z > 0.065) & (z < 0.09) & c
    order = [1, 0, 3, 2]
    first = np.where(inside[:, :, order], t, len(b)).min(0)
    enter = np.where(x[:, :, order] > 0, t, len(b)).min(0)
    sequence = (first[:, :-1] < enter[:, 1:]).all(1) & (first < len(b)).all(1)
    end = (
        alive[-1]
        & inside[-5:].all((0, 2))
        & (np.linalg.norm(b[-5:, :, 3:5], axis=2) < 0.3).all(0)
    )
    sep = (x[:, :, :2] - x[:, :, 2:]).min((0, 2))
    clear = end & sequence & (sep >= 0.20)
    bridge = c[start + 180 : start + 260].all((0, 2))
    loss = (c[start + 70 :].sum(2) < 3).sum(0)
    strict = clear & bridge & (loss == 0)
    print(path, "环境数", b.shape[1])
    print(
        "末段到岸",
        end.sum(),
        "顺序和轮距合格",
        clear.sum(),
        "再满足桥接",
        (clear & bridge).sum(),
        "连续支撑合格",
        strict.sum(),
    )
    # 检查过沟前最后一次支撑和进入沟后第一次接触，避免滚至对岸后才满足落点阈值。
    before = np.where(c[:, :, order] & (t < enter[None]), t, -1).max(0)
    after = np.where(c[:, :, order] & (t >= enter[None]), t, len(b)).min(0)
    depart = np.take_along_axis(
        x[:, :, order], before.clip(0, len(b) - 1)[None], axis=0
    )[0]
    touch = np.take_along_axis(x[:, :, order], after.clip(0, len(b) - 1)[None], axis=0)[
        0
    ]
    margin = (
        (before >= 0)
        & (after < len(b))
        & (depart <= -0.04)
        & (touch >= 0.40)
        & (touch - depart >= 0.44)
    ).all(1)
    swing = (after[:, :-1] < before[:, 1:]).all(1)
    print("连续支撑且四轮离落岸位置、摆动顺序合格", (strict & margin & swing).sum())
    if clear.any():
        print(
            "顺序及轮距合格组，少于三轮接触的累计帧数，最少/中位",
            loss[clear].min(),
            np.median(loss[clear]),
        )
    if start == 125:
        print(
            "接近中段平均速度 m/s",
            round(b[25:85, :, 14].mean(), 3),
            "压缩前航向≤3°",
            (np.abs(b[start + 28, :, 5]) <= np.pi / 60).sum(),
        )
    for j, (name, k) in enumerate(
        zip(["FL", "FR", "RL", "RR"], [94, 140, 275, 310 if release else 325])
    ):
        a = slice(start + k, start + k + 32)
        missing = (~c[a][:, :, order[j]]).any(0)
        others = np.delete(c[a], order[j], axis=2).all((0, 2))
        print(
            name,
            "窗口内摆动并保持另三轮接触",
            (missing & others & alive[start + k + 31]).sum(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+")
    p.add_argument("--release", action="store_true")
    args = p.parse_args()
    for path in args.traces:
        report(path, args.release)
