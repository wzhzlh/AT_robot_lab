"""从 Mixed HIM 的 TensorBoard 日志汇总采样通过比例。"""

import argparse
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="训练目录")
    parser.add_argument("--window", type=int, default=100, help="统计轮数")
    parser.add_argument("--end", type=int, help="截止迭代，默认最新一轮")
    args = parser.parse_args()
    if args.window < 1 or not args.run.is_dir():
        parser.error("请检查训练目录和统计轮数")
    events = EventAccumulator(str(args.run), size_guidance={"scalars": 0}).Reload()
    prefix = "Curriculum/terrain_levels/"
    terrains = ("slope", "sand", "wall", "stairs", "tires")
    tags = events.Tags()["scalars"]
    data = {}
    for terrain in terrains:
        for metric in ("passes", "attempts"):
            tag = f"{prefix}{terrain}_{metric}"
            if tag not in tags:
                parser.error(f"日志缺少 {tag}")
            data[terrain, metric] = {x.step: x.value for x in events.Scalars(tag)}
    steps = set.intersection(*(set(values) for values in data.values()))
    if not steps:
        parser.error("没有完整的采样记录")
    end = max(steps) if args.end is None else args.end
    selected = sorted(step for step in steps if end - args.window < step <= end)
    if not selected:
        parser.error("指定范围内没有完整的采样记录")
    print(f"迭代 {selected[0]} 至 {selected[-1]}，共 {len(selected)} 轮")
    print("地形       通过样本    尝试样本    样本通过比例")
    for terrain in terrains:
        passed, attempts = (sum(data[terrain, metric][i] for i in selected)
                            for metric in ("passes", "attempts"))
        ratio = f"{passed / attempts:.1%}" if attempts else "—"
        print(f"{terrain.title():<10}{passed:>6g}{attempts:>12g}{ratio:>14}")
    print("仅统计日志采样的重置批次，非全部环境的通过率。")


if __name__ == "__main__":
    main()
