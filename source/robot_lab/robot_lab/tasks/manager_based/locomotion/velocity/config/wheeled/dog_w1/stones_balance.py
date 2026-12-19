"""固定六桩支撑保护和训练奖励。"""

import torch


def balance_cost(y, vy, wheel_z, supports):
    """每秒代价。中线附近允许重心转移，已偏离时主要抑制向外加速。"""
    drift = ((y.abs() - .055) / .10).clamp(0., 2.)
    outward = (y.sign() * vy).clamp(0., 1.)
    high = ((wheel_z - .39) / .10).clamp(0., 2.).sum(1)
    sparse = (2 - supports).clamp_min(0.)
    return 16.*drift + 24.*drift.clamp_max(1.)*outward + 8.*high + 12.*sparse


def landing_bonus(first, landed, central, supports, y):
    """同一轮同一桩只计首次安全承重；没有第二个支点时不给落脚加分。"""
    centered = (landed * central).sum((1, 2))
    rear = landed[:, 2:].sum((1, 2))
    later = first[:, 3:].sum(1)
    alignment = (1. - (y.abs() - .05).clamp_min(0.) / .10).clamp_min(0.)
    return (supports >= 2) * (4.*centered + 8.*rear + 6.*first[:, 2:].sum(1)
                              + 6.*alignment*later + 12.*alignment*later*(supports >= 3))


def update_coverage(previous, covered, contact):
    """与独立整段回放一致，要求同一轮连续两帧在同一桩顶承重。"""
    return covered | (previous & contact).any(1)


def guard_knees(target, current, side, enabled, swing, load):
    """仅允许指定腿在其余三轮承重时主动缩腿，左右膝关节正向相反。"""
    # 仅承重轮允许被动屈膝缓冲，卸载后限制继续收腿。
    allowed = swing & ((load > 2.) | swing).all(1, keepdim=True) & (swing.sum(1, keepdim=True) == 1)
    # 直膝角约为左右 ±π/2，限制支撑腿继续向屈膝方向收缩。
    bend = current - side * 1.5708
    guarded = side * 1.5708 + (target - side * 1.5708).clamp(-bend.abs(), bend.abs())
    # 失载时先抑制继续屈膝，限制单次修正幅度，减少刚性限位引起的冲击。
    guarded = target + (guarded - target).clamp(-.10, .10)
    compliance = (load > 2.).float() * ~swing
    return torch.where(enabled[:, None] & ~allowed, torch.lerp(guarded, target, compliance), target)


def support_margin(feet_xy, base_xy, stance_ids):
    """机身投影到三条支撑边的最小有符号距离，支撑轮按逆时针排列。"""
    corners = feet_xy.gather(1, stance_ids[..., None].expand(-1, -1, 2))
    edges = corners.roll(-1, 1) - corners
    delta = base_xy[:, None] - corners
    cross = edges[..., 0]*delta[..., 1] - edges[..., 1]*delta[..., 0]
    return (cross / edges.norm(dim=2).clamp_min(.01)).amin(1)
