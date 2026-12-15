"""G1 累计轮次计划。可独立读取，不导入训练框架。"""
import argparse


STAGES = {
    1_000: "检查训练稳定性",
    10_000: "验证动作模仿能力",
    40_000: "评估是否接近 SONIC",
    60_000: "对比论文早期性能，结束训练",
}
MILESTONES = tuple(STAGES)
MAX_ROUNDS = MILESTONES[-1]
FULL_EVAL_STAGES = MILESTONES[-2:]


def planned_rounds(target, completed=0):
    """Yield public, one-based round numbers, never repeating a saved round."""
    if type(target) is not int or not 1 <= target <= MAX_ROUNDS:
        raise ValueError(f"累计目标必须在 1 至 {MAX_ROUNDS} 轮之间")
    if type(completed) is not int or not 0 <= completed < target:
        raise ValueError(f"断点已完成 {completed} 轮，无法续训至 {target} 轮")
    return range(completed + 1, target + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=MAX_ROUNDS)
    parser.add_argument("--count-only", action="store_true")
    args = parser.parse_args()
    try:
        rounds = planned_rounds(args.target)
    except ValueError as exc:
        parser.error(str(exc))
    if args.count_only:
        print(len(rounds))
        return
    previous = 0
    for step, goal in STAGES.items():
        if step > args.target:
            break
        print(f"累计 {step:>6,} 轮　新增 {step-previous:>6,} 轮　{goal}")
        previous = step
    print(f"本次目标 {args.target:,} 轮，硬上限 {MAX_ROUNDS:,} 轮。仅查看计划。")


if __name__ == "__main__":
    main()
