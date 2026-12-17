"""局部支撑热图。输入只含雷达相对高程和有效位。"""

import torch
from torch import nn


class SupportNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.ELU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.ELU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 2, 1),
        )

    def forward(self, grid: torch.Tensor):
        z = grid[:, 0]
        valid = (grid[:, 1] > 0.5) & torch.isfinite(z)
        relative = torch.where(valid, ((z + 0.59) * 9.0).clamp(-2.0, 2.0), 0.0)
        # 通道 0 表示局部桩心，通道 1 表示连续的大平台。
        return self.net(torch.stack((relative, valid.float()), 1))


class SupportMap:
    """每个环境独立维护局部里程计坐标下的桩顶与连续平台。仅接收网络输出和测量。"""

    def __init__(self, n, device):
        axis = (torch.arange(48, device=device) + 0.5) * 0.05 - 1.2
        self.gx, self.gy = (v.flatten() for v in torch.meshgrid(axis, -axis, indexing="ij"))
        self.xy = torch.zeros(n, 24, 2, device=device)
        self.hits = torch.zeros(n, 24, device=device)
        self.age = torch.full_like(self.hits, 100.0)
        self.edge = torch.full((n,), 10.0, device=device)
        self.end = self.edge.clone()
        self.known = torch.zeros_like(self.edge, dtype=torch.bool)
        self.flat = self.known.clone()
        self.lane_end = self.edge[:, None].repeat(1, 2)
        self.rows = torch.arange(n, device=device)[:, None]

    def update(self, grid, logits, sensor_xy, yaw, reset):
        self.lane_end[reset] = 10.0
        self.hits[reset] = 0
        self.age[reset] = 100
        self.edge[reset] = self.end[reset] = 10.0
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        x = sensor_xy[:, :1] + c * self.gx - s * self.gy
        y = sensor_xy[:, 1:] + s * self.gx + c * self.gy
        valid = (grid[:, 1] > 0.5) & grid[:, 0].isfinite()
        top = valid & (grid[:, 0] > -0.61)
        self.known = valid[:, 17:42, 14:34].float().mean((1, 2)) > 0.25
        confidence, platform = logits.sigmoid().unbind(1)
        # 真实回波密度门限，拒绝纯插值产生的落脚点。
        density = torch.nn.functional.avg_pool2d(top.float(), 5, 1, 2)
        confidence = confidence * (density >= 0.24)
        peak = torch.nn.functional.max_pool2d(confidence, 5, 1, 2)
        score, idx = (confidence * (confidence == peak)).flatten(1).topk(8, 1)

        # 在峰值附近按置信度求亚栅格质心。
        def centroid(v):
            return torch.nn.functional.avg_pool2d(v, 5, 1, 2).flatten(1).gather(1, idx)

        weight = confidence.square()
        points = torch.stack([centroid(weight * v.view_as(weight)) for v in (x, y)], 2)
        points /= centroid(weight).clamp_min(0.0001)[:, :, None]
        good = (score > 0.52) & (points[:, :, 1].abs() < 0.39)
        # 同一落点只累计一次，每帧更新跟踪，历史点超过 4 秒强制失效。
        self.age += 1
        self.hits.masked_fill_(self.age > 200, 0.0)
        dist = (points[:, :, None] - self.xy[:, None]).abs().amax(-1)
        distance, slot = torch.where(self.hits[:, None] > 0, dist, 10.0).min(2)
        new = good & (distance > 0.125)
        free = (self.hits > 0).int().argsort(1)
        slot = torch.where(new, free.gather(1, (new.long().cumsum(1) - 1).clamp_min(0)), slot)
        match = (slot[:, :, None] == torch.arange(24, device=x.device)) & good[:, :, None]
        found = match.any(1)
        obs = match.float().transpose(1, 2) @ points / match.sum(1).clamp_min(1)[:, :, None]
        gain = found.float() / (self.hits.clamp_max(12.0) + 1.0)
        self.xy += gain[:, :, None] * (obs - self.xy)
        self.hits += found
        self.age.masked_fill_(found, 0.0)

        # 横向分带估计大平台的前后边缘，避免单点误判。坐标相对本次启动，无地图原点。
        surface = (platform.flatten(1) > 0.55) & top.flatten(1)
        bands = x.new_tensor([-0.51, -0.42, 0.42, 0.51])
        visible = surface[:, None] & ((y[:, None] - bands[None, :, None]).abs() < 0.05)
        last = torch.where(visible, x[:, None] + 0.025, -10.0).amax(2).median(1).values
        first = (
            torch.where(visible & (x[:, None] > self.edge[:, None, None] + 0.14), x[:, None] - 0.025, 10.0)
            .amin(2)
            .median(1)
            .values
        )
        self.flat = surface.view_as(valid)[:, 28:41, 16:32].float().mean((1, 2)) > 0.72
        take = (last > 0.04) & (last < 1.0) & ~self.flat
        edge = torch.where(self.edge == 10.0, last, self.edge.lerp(last, 0.15))
        self.edge = torch.where(take & ((self.edge == 10.0) | ((last - self.edge).abs() < 0.10)), edge, self.edge)
        # 分别验证左右轮道是否有连续台面延伸。不能把另一侧的缺口当成本侧缺口。
        lanes = (y[:, None] - x.new_tensor([0.20, -0.20])[None, :, None]).abs() < 0.075
        along = x[:, None] - self.edge[:, None, None]
        lane_surface = lanes & surface[:, None]
        bins = (along / 0.05).floor().long().clamp(0, 15).expand_as(lanes)
        covered = x.new_zeros(len(x), 2, 16)
        covered.scatter_add_(2, bins, (lane_surface & (along >= 0) & (along < 0.80)).float())
        length = (covered >= 1).int().cumprod(2).sum(2) * 0.05
        extension = self.edge[:, None] + length
        self.lane_end = torch.where(
            (length >= 0.25) & ((self.lane_end > 9.0) | (extension > self.lane_end)), extension, self.lane_end
        )
        # 平台一旦驶入雷达近端盲区，保留先前观测的前沿。
        end = torch.where(self.end == 10.0, first, self.end.lerp(first, 0.14))
        self.end = torch.where(
            (first < 9.0) & ((self.end == 10.0) | ((first - self.end).abs() < 0.09)), end, self.end
        )

    def next_support(self, edge, side):
        # 每轮分别查询前方支撑，既不输入桩序号，也不要求左右按固定顺序交替。
        dx = self.xy[:, None, :, 0] - edge[:, :, None]
        dy = self.xy[:, None, :, 1] - side[None, :, None] * 0.20
        candidate = (self.hits[:, None] >= 2) & (self.age[:, None] < 50) & (dx > 0.12) & (dy.abs() < 0.13)
        gap, index = torch.where(candidate, dx, 10.0).min(2)
        center = self.xy[self.rows, index]
        to_end = self.end[:, None] - edge
        platform = (to_end > 0.035) & (to_end < gap) & (self.end[:, None] < 9.0)
        # 后轮也要到达同一支撑，留出轮半径和桩边安全裕度。
        reachable = torch.where(platform, to_end <= 0.49, gap <= 0.58)
        return center, platform, reachable & self.known[:, None]


class WheelPlanner:
    """FL、FR、RL、RR 四轮事件调度。只在检测到断面、可达落点及支撑接触时起摆。"""

    def __init__(self, n, device):
        self.map = SupportMap(n, device)
        self.side = torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)
        self.front = torch.tensor([True, True, False, False], device=device)
        self.normal = torch.tensor([0.255, 0.255, -0.255, -0.255], device=device)
        self.x = torch.zeros(n, device=device)
        self.clock = torch.zeros_like(self.x)
        self.edge = torch.full((n, 4), 10.0, device=device)
        self.anchor = torch.zeros_like(self.edge)
        self.since = self.anchor.clone()
        self.in_air = self.anchor.bool()
        self.entered = self.in_air.clone()
        self.arrived = self.in_air.clone()
        self.from_x = self.anchor.clone()
        self.to_x = self.anchor.clone()
        self.to_y = self.anchor.clone()
        self.next_edge = self.anchor.clone()
        self.to_end = self.in_air.clone()
        self.short_final = self.in_air.clone()
        self.begin = self.anchor.clone()
        self.duration = self.anchor.clone()
        self.stopped = self.x.bool()
        self.stable = self.anchor.clone()
        self.unloaded = self.in_air.clone()
        self.pause = self.x.clone()
        self.line = self.x.clone()
        self.count = self.anchor.clone()
        self.tick = torch.zeros(n, device=device, dtype=torch.long)

    def observe(self, grid, logits, sensor_xy, yaw, reset):
        self.map.update(grid, logits, sensor_xy, yaw, reset)
        self.edge[reset] = 10.0
        for v in (
            self.unloaded,
            self.tick,
            self.clock,
            self.x,
            self.in_air,
            self.entered,
            self.arrived,
            self.stable,
            self.pause,
            self.line,
            self.count,
            self.since,
            self.stopped,
        ):
            v[reset] = 0
        self.anchor[reset] = self.normal
        # 只在进入前修正初始平台边缘。滚动过程中发现缺口时从当前轮心继续。
        initial = ~self.entered & ~self.in_air
        self.edge = torch.where(initial & (self.tick[:, None] < 44), self.map.edge[:, None], self.edge)
        self.edge = torch.where(initial & (self.edge > 9.0), self.map.edge[:, None], self.edge)
        lane_end = self.map.lane_end.repeat(1, 2)
        self.edge = torch.where(initial & (lane_end < 9.0), lane_end, self.edge)
        center, platform, reachable = self.map.next_support(self.edge, self.side)
        self.rolling = initial & (lane_end < 9.0) & (lane_end > self.x[:, None] + self.normal + 0.15)
        self.ok = reachable & ~self.rolling
        self.platform = platform
        # 起步前若整个下一次可达范围已在视野内，先检查落下之后能否继续。
        # 只有部分可见时不将视野外判作缺桩，由接近边缘时的逐轮检查接管。
        after = center[:, :, 0] + 0.10
        _, _, onward = self.map.next_support(after, self.side)
        visible = after + 0.58 < sensor_xy[:, :1] + 1.16 * yaw.cos()[:, None] - 0.3 * yaw.sin().abs()[:, None]
        dead_end = self.ok & ~platform & visible & ~onward
        self.block_start = ~self.entered.any(1) & ~self.in_air.any(1) & dead_end[:, :2].any(1)
        distance = center[:, :, 0] - self.edge
        gap = torch.where(platform, self.map.end[:, None] - self.edge, distance - 0.10)
        # 桩面上从后沿滚向前沿；近、远两侧由当前实测间隙决定。
        near = gap < 0.25
        offset = torch.where(self.front, 0.025, 0.06)
        self.depart = self.edge - torch.where(self.entered, torch.where(self.front, 0.022, 0.03), offset)
        self.land = torch.where(
            platform,
            self.map.end[:, None]
            + torch.where(self.front, torch.where(near, 0.14, 0.065), torch.where(near, 0.12, 0.065)),
            center[:, :, 0] - torch.where(self.front, 0.052, 0.061),
        )
        self.ok &= (self.land - self.depart <= 0.55) & (self.land > self.depart)
        first = torch.where(self.front, torch.where(near, -0.28, -0.14), torch.where(near, 0.02, 0.35))
        later = torch.where(self.front, -0.10, 0.35)
        due = self.edge + torch.where(self.entered, later, first)
        due += torch.where(self.entered & ~platform & self.ok, (distance - 0.50).clamp(-0.06, 0.06) * 0.35, 0.0)
        due += torch.where(platform & ~self.front & near, -0.01, 0.0)
        due -= torch.where(self.front, 0.0, 0.023)
        self.due = torch.where(self.arrived | self.rolling | (self.edge > 9.0), 10.0, due)
        # 用已观测左右支撑的横向中心校正航向线，不读取出生位置和路线真值。
        y = center[:, :, 1] - 0.20 * self.side
        use = self.ok & ~platform & ~self.arrived
        desired = (y * use).sum(1) / use.sum(1).clamp_min(1)
        self.line = torch.where(use.any(1), self.line.lerp(desired.clamp(-0.07, 0.07), 0.10), self.line)
        self.lateral = torch.where(platform, self.line[:, None], y)
        self.length = torch.where(self.entered, 0.13, torch.where(self.front, torch.where(near, 0.12, 0.14), 0.13))
        self.order = self.due.argmin(1)
        self.near_end = (self.map.end[:, None] - self.edge) < 0.25

    def step(self, foot, contact, speed, dt=0.005):
        # 轮心与目标支撑面水平重叠且确实承重才释放下一腿。
        self.stable = torch.where(contact, self.stable + 1, 0.0)
        ref = self.x[:, None]
        phase = ((ref - self.begin) / self.duration.clamp_min(0.01)).clamp(0.0, 1.0)
        self.unloaded |= self.in_air & ~contact
        landed = self.unloaded & self.in_air & (phase >= 0.999) & (self.stable >= 2)
        landed &= ((foot[:, :, 0] - self.to_x).abs() < 0.105) & (
            (foot[:, :, 1] - 0.20 * self.side - self.to_y).abs() < 0.105
        )
        landed &= self.to_end | ((foot[:, :, 0] - self.next_edge + 0.1).abs() < 0.10)
        self.unloaded &= ~landed
        self.entered |= landed
        self.arrived |= landed & self.to_end
        self.anchor = torch.where(landed, self.to_x, self.anchor)
        self.since = torch.where(landed, ref, self.since)
        self.edge = torch.where(landed, self.next_edge, self.edge)
        self.count += landed
        self.in_air &= ~landed
        # 交接后一帧内禁止复用旧断面。
        self.due.masked_fill_(landed, 10.0)
        self.depart = torch.where(landed, self.to_x, self.depart)
        self.ok &= ~landed
        select = torch.arange(4, device=foot.device) == self.order[:, None]
        urgent = (ref >= self.due) & select
        ambiguous = self.block_start | (
            ~self.ok & ~self.arrived & (self.edge < 9.0) & (ref >= self.due - 0.065)
        ).any(1)
        # 起点两列支撑必须同时可靠；一侧缺桩时不迈出第一步。
        ambiguous |= ~self.entered.any(1) & ~(self.ok | self.rolling)[:, :2].all(1) & ~self.map.flat
        run = (speed > 0.05) & (self.tick >= 44) & self.map.known & ~self.stopped
        busy = self.in_air.any(1)
        release = (contact.sum(1) >= 2) & ~busy & ~landed.any(1) & ~ambiguous
        launch = urgent & self.ok & (run & release)[:, None]
        self.in_air |= launch
        for target, source in (
            (self.from_x, self.depart),
            (self.to_x, self.land),
            (self.to_y, self.lateral),
            (self.to_end, self.platform),
            (self.short_final, self.near_end),
            (self.next_edge, self.land + torch.where(self.front, 0.152, 0.161)),
            (self.begin, ref),
            (self.duration, self.length),
        ):
            target.copy_(torch.where(launch, source, target))
        phase = ((ref - self.begin) / self.duration.clamp_min(0.01)).clamp(0.0, 1.0)
        wait = (self.in_air & (phase >= 0.999)).any(1)
        block = (ambiguous | (urgent.any(1) & ~launch.any(1))) & ~self.in_air.any(1)
        self.pause = torch.where((block | wait | ~self.map.known) & (self.tick >= 44), self.pause + dt, 0.0)
        self.stopped |= self.pause > 0.40
        self.brake = self.stopped | (speed <= 0.05) | ~self.map.known | (ambiguous & ~self.in_air.any(1))
        moving = run & ~block & ~wait
        stop_x = self.map.end + 0.55
        ratio = ((stop_x - self.x) / 0.18).clamp(0.0, 1.0).sqrt()
        v = torch.where(moving, speed * ratio, 0.0)
        # 位置、速度连续的单腿摆动；未被选中的轮仅在自身现有支撑面内滚动。
        normal = ref + self.normal
        end_target = stop_x[:, None] + torch.where(self.front, 0.21, -0.26)
        finish = torch.where(self.arrived, stop_x[:, None], self.due)
        dest = torch.where(self.arrived, end_target, self.depart)
        run_length = (finish - self.since).clamp_min(0.015)
        u = ((ref - self.since) / run_length).clamp(0.0, 1.0)
        curve = torch.where(self.entered & ~self.front, 0.14, 0.0)
        curve = torch.where(
            self.arrived,
            torch.where(
                self.front, torch.where(self.short_final, 0.2, 0.4), torch.where(self.short_final, 0.0, 0.22)
            ),
            curve,
        )
        curve = torch.minimum(curve, (dest - self.anchor).clamp_min(0.0))
        roll = self.anchor + (dest - self.anchor) * u - curve * u * (1 - u)
        rate = (dest - self.anchor - curve * (1 - 2 * u)) / run_length
        continuous = (self.rolling | (self.edge > 9.0)) & ~self.arrived
        roll = torch.where(continuous, normal, roll)
        rate = torch.where(continuous, 1.0, rate)
        lift = 16 * phase.square() * (1 - phase).square() * self.in_air
        swing = self.from_x + (self.to_x - self.from_x) * phase.square() * (3 - 2 * phase)
        px = torch.where(self.in_air, swing, roll)
        rate = torch.where(
            self.in_air, (self.to_x - self.from_x) * 6 * phase * (1 - phase) / self.duration.clamp_min(0.01), rate
        )
        lat = self.line[:, None] * (-0.5 + 1.5 * (4 * lift).clamp_max(1))
        lat += (self.to_y - self.line[:, None]).clamp(-0.035, 0.035) * (4 * lift).clamp_max(1)
        self.clock = torch.where(self.arrived.all(1) & (self.x >= stop_x - 0.002), self.clock + dt, 0.0)
        self.tick += 1
        self.x = self.x + v * dt
        return ref[:, 0], px, lift, rate * v[:, None], lat, (self.clock > 0.65) | self.stopped
