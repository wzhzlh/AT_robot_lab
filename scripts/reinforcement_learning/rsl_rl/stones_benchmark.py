"""普通 Stones 独立整段评估。每个障碍环境取相同回合数，避免短失败回合过采样。"""

import torch


@torch.inference_mode()
def benchmark(runner, seed, rounds=2, full_flat=False):
    env = runner.env
    raw = env.unwrapped
    cmd = raw.command_manager.get_term("base_velocity")
    group = (~cmd.flat).nonzero(as_tuple=True)[0]
    n = len(group)
    assert n * 20 == raw.num_envs * 13
    old_level, old_windows = cmd.level, cmd.windows
    previous = cmd.recent.clone()
    original = raw._reset_idx
    cmd.level = 2
    cmd.evaluating = True
    raw.seed(seed)
    policy = runner.get_inference_policy()
    total = n * rounds
    records = torch.zeros(total, 10, device=raw.device)
    qualified = torch.zeros(3, device=raw.device, dtype=torch.long)
    releases = torch.zeros(16, device=raw.device, dtype=torch.long)
    rr_support = torch.zeros(5, device=raw.device, dtype=torch.long)
    milestones = torch.zeros(5, 16, device=raw.device, dtype=torch.long)
    counts = torch.zeros(8, device=raw.device, dtype=torch.long)
    flat_counts = torch.zeros(3, device=raw.device, dtype=torch.long)
    flat_steps = []
    support_y, landing_y = [], []
    # 用动作执行前的步号归因。第 17 个桶记录换步全部结束后的滚动。
    faults = torch.zeros(2, 17, 4, device=raw.device, dtype=torch.long)
    try:
        for r in range(rounds):
            obs, _ = env.reset()
            assert (cmd.box[group, 0, 0] == .20).all() and (cmd.box[group, 1, 0] == 2.90).all()
            assert (cmd.box[group, :2, 2] == .80).all()
            assert (cmd.box[group, 8:14, 4] == .2).all()
            if hasattr(cmd, "centers"):
                assert (cmd.box[group, 8:14, 2] == .20).all()
                torch.testing.assert_close(cmd.box[group, 8:14, :2], cmd.centers[group, :, :2])
            active = ~cmd.flat
            flat_active = cmd.flat.clone()
            seen = torch.zeros(4, raw.num_envs, 16, device=raw.device, dtype=torch.bool)
            rows = torch.arange(raw.num_envs, device=raw.device)
            fixed = hasattr(cmd, "centers")
            ever = torch.zeros(raw.num_envs, 6, dtype=torch.bool, device=raw.device)
            prior = torch.zeros(raw.num_envs, 4, 6, dtype=torch.bool, device=raw.device)
            touched = torch.zeros_like(prior)
            peaks = torch.zeros_like(cmd.speed)
            result = torch.zeros(raw.num_envs, 10, device=raw.device)
            middle = torch.zeros_like(active)
            drift = torch.zeros_like(peaks)
            high = torch.zeros_like(active)
            violated = torch.zeros_like(active)
            swung = torch.zeros_like(active)
            left = cmd.box[:, 8, 1] > 0

            def capture(ids):
                # 只计平地首次终止。姿态超限或机身过低与超时同帧时仍算失败。
                flat_ids = ids[flat_active[ids]]
                tilt = raw.termination_manager.get_term("bad_orientation")[flat_ids]
                timeout = raw.termination_manager.time_outs[flat_ids] & ~tilt & ~cmd.ended[flat_ids]
                flat_counts[0] += tilt.sum()
                flat_counts[1] += timeout.sum()
                flat_counts[2] += (~tilt & ~timeout).sum()
                flat_active[flat_ids] = False
                ids_active = ids[active[ids]]
                goal = raw.termination_manager.get_term("crossed")
                passed = goal & ever.all(1) & ~cmd.ended & ~raw.termination_manager.time_outs
                clean = passed & active & swung & ~violated
                qualified[0] += clean[ids].sum()
                if fixed:
                    # 单独核对每一步的抬轮，避免低净空滚过缺口也被计为完成全部摆动。
                    lifted = seen[0, ids].all(1)
                    qualified[1] += ((passed & active)[ids] & lifted).sum()
                    qualified[2] += (clean[ids] & lifted & seen[3, ids].all(1)).sum()
                stats = torch.stack((passed, cmd.bottom, ever.sum(1), peaks, left, goal, ever[:, 0], middle, drift, high), 1)
                result[ids_active] = stats[ids_active]
                active[ids] = False
                original(ids)

            raw._reset_idx = capture
            for step in range(raw.max_episode_length + 1):
                requested = cmd.target[:, :4].bool().clone()
                if fixed:
                    phase = cmd.plan.index.clone()
                    before = phase.clamp_max(15)
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)
                data = cmd.robot.data
                feet = data.body_pos_w[:, cmd.feet] - raw.scene.env_origins[:, None]
                boxes = cmd.box[:, None, 8:14]
                xy = (feet[:, :, None, :2] - boxes[..., :2]).abs().amax(3)
                z = (feet[:, :, None, 2] - .0765 - boxes[..., 4]).abs()
                loaded = cmd.loaded()
                support = loaded[:, :, None] & (xy < boxes[..., 2] / 2) & (z < .02)
                # 每轮每桩首次连续两帧贴地记一次落脚。正误差为向场地中线内偏。
                on_top = support & active[:, None, None]
                first = on_top & prior & ~touched
                touched |= first
                dy = (boxes[..., 1] - feet[:, :, None, 1]) * boxes[..., 1].sign()
                inward = (dy * on_top).sum(2)
                support_y.append(inward.masked_fill(~on_top.any(2), torch.nan))
                landing_y.append(inward.masked_fill(~first.any(2), torch.nan))
                ever |= (prior & support).any(1)
                prior = support
                peaks = torch.maximum(peaks, data.root_pos_w[:, 0] - raw.scene.env_origins[:, 0])
                base = data.root_pos_w - raw.scene.env_origins
                # 不计初始落地、重置帧和掉落后的空转。用动作执行前的目标检查实际抬腿。
                moving = active & (base[:, 0] > cmd.box[:, 0, 0] + .08) & (base[:, 0] < 2.95) & (feet[:, :, 2].amin(1) > .18)
                raised = (feet[:, :, 2] > .2965) & ~loaded
                swing = raised.any(1) & moving
                launch = cmd.target[:, :4].bool() & ~requested
                issued = active & launch.any(1)
                platforms = cmd.box[:, None, :2]
                on_platform = ((feet[:, :, None, :2] - platforms[..., :2]).abs().amax(3) < platforms[..., 2]/2)
                on_platform &= (feet[:, :, None, 2] - .0765 - platforms[..., 4]).abs() < .02
                if hasattr(cmd, "centers"):
                    leg, key = cmd.plan.order[before].unbind(1)
                    valid = active & requested.any(1)
                    rr = valid & (leg == 3) & (key == 1)
                    rr_support[0] += rr.sum()
                    rr_support[1:] += (rr[:, None] & loaded).sum(0)
                    hit = torch.where(key < 6, support[rows, leg, key.clamp_max(5)],
                                      on_platform[rows, leg, 1] & loaded[rows, leg])
                    seen[0, rows, before] |= valid & raised[rows, leg]
                    seen[1, rows, before] |= valid & hit
                    seen[2, rows, before] |= valid & hit & loaded.all(1)
                    seen[3, rows, before] |= valid & (cmd.plan.index > before)
                    releases.scatter_add_(0, cmd.plan.index.clamp_max(15), issued.long())
                # 固定六桩按实体顶面几何贴地评分，并检查每次抬腿与指令一致。
                bearing = loaded & (support.any(2) | on_platform.any(2))
                if fixed:
                    faults[0].index_add_(0, phase, (swing[:, None] & raised & ~requested).long())
                    faults[1].index_add_(0, phase, (swing[:, None] & ~bearing & ~raised).long())
                swung |= swing
                violated |= swing & ((raised.sum(1) != 1) | (bearing.sum(1) < 3) | (raised != requested).any(1))
                violated |= issued & ~loaded.all(1)
                counts += torch.stack([mask.sum() for mask in (
                    moving, swing, swing & (raised.sum(1) > 1), swing & (loaded.sum(1) < 3),
                    swing & (raised & ~requested).any(1), issued, issued & ~loaded.all(1),
                    moving & (loaded.sum(1) < 3))])
                in_zone = active & (base[:, 0] > .85) & (base[:, 0] < 1.55)
                middle |= in_zone
                drift = torch.maximum(drift, in_zone * base[:, 1].abs())
                high |= in_zone & (feet[:, :, 2].amax(1) > .39)
                if r == 0 and step % 10 == 0 and active[0]:
                    trace = torch.cat((data.root_pos_w[0] - raw.scene.env_origins[0], cmd.target[0],
                                       feet[0, :, 0], feet[0, :, 2], loaded[0])).tolist()
                    print("[回放]", step, [round(v, 3) for v in trace], flush=True)
                if step % 10 == 0 and not active.any():
                    break
            elapsed = step + 1
            if full_flat:
                while elapsed < raw.max_episode_length and flat_active.any():
                    obs, _, _, _ = env.step(policy(obs))
                    elapsed += 1
            flat_steps.append(elapsed)
            raw._reset_idx = original
            if active.any():
                raise RuntimeError("评估回合未结束")
            records[r*n:(r+1)*n] = result[group]
            milestones[:4] += seen.sum(1)
            milestones[4] += (seen[2] & seen[3]).sum(0)
    finally:
        raw._reset_idx = original
        cmd.level = old_level
        cmd.windows = old_windows
        cmd.recent.copy_(previous)
        cmd.group_level.fill_(-2)
        cmd.evaluating = False
        runner.alg.actor_critic.train()
    passed, bottom, stones, distance, left, goal, first, middle, drift, high = records.cpu().T
    gait = dict(zip(("moving", "swing", "multi_lift", "swing_under_three", "off_target_lift",
                     "issued", "issued_unsettled", "under_three"), counts.tolist()))
    tilt, timeout, other = flat_counts.tolist()
    flat_total = (raw.num_envs - n) * rounds
    lateral = {}
    for label, samples in (("landing", landing_y), ("support", support_y)):
        values = torch.cat(samples) * 1000.
        valid = values[values.isfinite()]
        if valid.numel():
            lateral[label] = dict(count=valid.numel(), inward_mm=valid.mean().item(),
                                  mae_mm=valid.abs().mean().item(), p95_mm=valid.abs().quantile(.95).item(),
                                  peak_mm=valid.abs().max().item(),
                                  leg_inward_mm=(values.nansum(0) / values.isfinite().sum(0).clamp_min(1)).tolist())
    return dict(wheel_y=lateral, flat_episodes=flat_total, flat_observed_steps=flat_steps, flat_bad_orientation=tilt,
                flat_other_failures=other, flat_timeouts=timeout, flat_survived=flat_total-tilt-other,
                off_target_by_step_leg=faults[0].tolist(), missing_support_by_step_leg=faults[1].tolist(),
                rr_support_frames=rr_support.tolist(), step_stats=dict(zip(("raised", "hit", "all_loaded", "confirmed", "settled"), milestones.tolist())),
                step_releases=releases.tolist(), single_swing_passed=int(qualified[0]),
                all_steps_lifted_passed=int(qualified[1]), all_steps_clean_passed=int(qualified[2]),
                gait_frames=gait, seed=seed, episodes=total, passed=int(passed.sum()), rate=passed.mean().item(),
                middle_episodes=int(middle.sum()), lateral_over_10cm=int((drift > .10).sum()),
                mean_peak_lateral_m=float(drift.sum() / middle.sum().clamp_min(1)), lift_over_11cm=int(high.sum()),
                floor=int(bottom.sum()), end_platform=int(goal.sum()), mean_peak_x=distance.mean().item(),
                contacts_histogram=stones.long().bincount(minlength=7).tolist(),
                first_left=int((first*left).sum()), first_right=int((first*(1-left)).sum()),
                left=[int((passed*left).sum()), int(left.sum())],
                right=[int((passed*(1-left)).sum()), int((1-left).sum())])

def focus_step(result):
    """按各步发出目标后未能实际承重并确认的回合数量排序。"""
    stats = result["step_stats"]
    losses = [max(0, issued - settled)
              for issued, settled in zip(result["step_releases"], stats["settled"])]
    return losses.index(max(losses)) if max(losses) >= .05 * result["episodes"] else -1
