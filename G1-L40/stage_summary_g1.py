"""从一条 G1 训练日志生成已完成阶段的只读报告。"""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median

from compare_g1 import number
from schedule_g1 import MAX_ROUNDS, MILESTONES, STAGES


METRICS = {
    "wm_loss": "世界模型损失", "policy_loss": "策略损失", "value_loss": "价值损失",
    "wm_grad_norm": "世界模型梯度范数", "grad_norm": "策略梯度范数",
    "critic_grad_norm": "价值梯度范数", "reward": "平均回合回报",
    "episode_length": "平均回合长度（步）", "policy_reward": "想象轨迹回报率",
    "body_pos": "身体位置误差（米）", "joint_pos": "关节误差范数（弧度）",
    "lr": "策略学习率", "wm_lr": "世界模型学习率", "critic_lr": "价值学习率",
}


def configuration(folder, end):
    cfg = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    runner, local = cfg["runner_cfg"], cfg.get("local", {})
    scene = cfg.get("env_cfg", {}).get("scene", {})
    counts = []
    for key, old in (("world_size", runner.get("world_size")), ("num_envs", scene.get("num_envs"))):
        x = local.get(key, old)
        if type(x) is not int or x <= 0 or (old is not None and old != x):
            raise ValueError(f"配置中的 {key} 缺失、无效或不一致")
        counts.append(x)
    cards, envs = counts
    ids = [s.strip() for s in (local.get("gpus") or "").split(",") if s.strip()]
    if ids and (len(ids) != cards or len(set(ids)) != cards or any(i not in "0123" or len(i) != 1 for i in ids)):
        raise ValueError("GPU 物理编号与进程数量不符")
    interval = runner.get("log_interval")
    if interval is not None and (type(interval) is not int or interval <= 0):
        raise ValueError("日志间隔无效")
    if runner.get("max_iterations", end) < end:
        raise ValueError("请求的阶段超出本次配置的目标")
    return cards, envs, ids, interval


def records(folder, previous, end):
    """Stop at the exact cut. Later rows may still be in flight."""
    rows, last, stamp = [], 0, 0.0
    base = None if previous else 0.0
    with (folder / "metrics.jsonl").open(encoding="utf-8") as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            step, seconds = row.get("step"), row.get("elapsed_s")
            if (row.get("robot", "G1") != "G1" or type(step) is not int or step <= last
                    or not number(seconds) or seconds <= stamp):
                raise ValueError(f"第 {line} 行无效，须为轮次和累计秒数严格递增的 G1 记录")
            if step > end:
                break
            last, stamp = step, seconds
            if step == previous:
                base = stamp
            if step > previous:
                rows.append(row)
            if step == end:
                break
    if last != end:
        raise ValueError(f"缺少第 {end} 轮记录，阶段尚未完成或日志缺行")
    if base is None or (not previous and rows[0]["step"] != 1):
        raise ValueError(f"缺少第 {previous or 1} 轮记录，无法核对阶段起始时间")
    return rows, base


def summarize(run_dir, end, price=None):
    if end not in MILESTONES or (price is not None and (not number(price) or price < 0)):
        raise ValueError("阶段终点或整机小时价无效")
    folder = Path(run_dir)
    index = MILESTONES.index(end)
    previous = MILESTONES[index - 1] if index else 0
    cards, envs, ids, interval = configuration(folder, end)
    rows, base = records(folder, previous, end)
    warnings, invalid = [], {}
    steps = {r["step"] for r in rows}
    if interval:
        gaps = len(set(range((previous // interval + 1) * interval, end + 1, interval)) - steps)
        if gaps:
            warnings.append(f"阶段内缺少 {gaps} 个常规日志点，均值只使用已记录读数")
    width = min(500, (end - previous) // 5)
    head = [r for r in rows if r["step"] <= previous + width]
    tail = [r for r in rows if r["step"] > end - width]
    recent = [r for r in rows if r["step"] >= end - width]
    if not head or len(recent) < 3:
        raise ValueError("首尾窗口缺少足够的记录，无法比较近期速度")

    def values(key, low=None, high=None):
        points = []
        for r in rows:
            x = r.get(key)
            if x is None:
                continue
            if (not number(x) or (low is not None and x < low) or (high is not None and x > high)):
                invalid[key] = invalid.get(key, 0) + 1
                continue
            points.append((r["step"], x))
        return points

    metrics = {}
    for key in METRICS:
        samples = values(key, None if key in {"reward", "policy_loss", "policy_reward"} else 0)
        first = [x for s, x in samples if s <= previous + width]
        last = [x for s, x in samples if s > end - width]
        metrics[key] = dict(first_mean=fmean(first) if first else None, first_n=len(first),
                            last_mean=fmean(last) if last else None, last_n=len(last))
        if key.endswith("grad_norm"):
            metrics[key]["stage_max"] = max((x for _, x in samples), default=None)
    gpus = {}
    if not ids:
        warnings.append("未记录参与训练的物理卡号，不推定可见显卡均参加训练")
    for i in ids:
        # gpuN_peak_gib is cumulative and can include an earlier stage.
        mem = values(f"gpu{i}_mem_gib", 0)
        util = values(f"gpu{i}_util", 0, 100)
        temp = values(f"gpu{i}_temp_c", 0)
        gpus[i] = dict(peak_gib=max((x for _, x in mem), default=None), memory_n=len(mem),
                       mean_util=fmean(x for _, x in util) if util else None, util_n=len(util),
                       max_temp_c=max((x for _, x in temp), default=None))
        if not mem or not util:
            warnings.append(f"GPU {i} 缺少显存或利用率记录")
    if invalid:
        warnings.append("已排除无效读数，字段和数量见 invalid")

    def period(start, t0, finish):
        seconds = finish["elapsed_s"] - t0
        iterations = finish["step"] - start
        return dict(start=start + 1, end=finish["step"], rounds=iterations, seconds=seconds,
                    iter_s=seconds / iterations, env_steps_per_s=cards * envs * iterations / seconds,
                    gpu_hours=seconds * cards / 3600, cost=None if price is None else seconds * price / 3600)

    speed = period(recent[0]["step"], recent[0]["elapsed_s"], rows[-1])
    durations = sorted((b["elapsed_s"] - a["elapsed_s"]) / (b["step"] - a["step"])
                       for a, b in zip(recent, recent[1:]))
    speed.update(median_iter_s=median(durations), p90_iter_s=durations[math.ceil(.9 * len(durations)) - 1])
    eta = {str(t): (t - end) * speed["iter_s"] for t in MILESTONES if t > end}
    return dict(run=folder.name, stage=index + 1, goal=STAGES[end], cards=cards,
                envs_per_card=envs, price_per_machine_hour=price, records=len(rows),
                stage_time=period(previous, base, rows[-1]), cumulative=period(0, 0, rows[-1]),
                opening=period(previous, base, head[-1]), recent=speed, eta_seconds=eta,
                remaining_s=(MAX_ROUNDS - end) * speed["iter_s"],
                first_window=[head[0]["step"], head[-1]["step"]],
                last_window=[tail[0]["step"], tail[-1]["step"]],
                metrics=metrics, gpus=gpus, invalid=invalid, warnings=warnings)


def display(report):
    def fmt(v):
        return "—" if v is None else f"{v:.6g}"

    print(f"{report['run']} · 第 {report['stage']} 阶段 · {report['goal']}")
    print(f"{report['cards']} 卡，每卡 {report['envs_per_card']} 个环境，共 {report['records']} 条记录")
    for key, name in (("stage_time", "本阶段"), ("cumulative", "累计"),
                      ("opening", "阶段开头"), ("recent", "近期区间")):
        r = report[key]
        print(f"{name} {r['start']}–{r['end']} 轮，{r['seconds']:.2f} 秒，{r['iter_s']:.5f} 秒/轮，"
              f"{r['env_steps_per_s']:,.1f} 环境步/秒，{r['gpu_hours']:.4f} 卡时，估算费用 {fmt(r['cost'])}")
    speed = report["recent"]
    print(f"近期日志区间中位数 {speed['median_iter_s']:.5f} 秒/轮，90 分位 {speed['p90_iter_s']:.5f} 秒/轮")
    for end, seconds in report["eta_seconds"].items():
        print(f"按近期速度到第 {end} 轮预计还需 {seconds/3600:.3f} 小时")
    print(f"首尾窗口 {report['first_window']} → {report['last_window']}，括号内为有效记录数")
    for key, m in report["metrics"].items():
        peak = f"，本阶段最大 {fmt(m['stage_max'])}" if "stage_max" in m else ""
        print(f"{METRICS[key]}　{fmt(m['first_mean'])} ({m['first_n']}) → "
              f"{fmt(m['last_mean'])} ({m['last_n']}){peak}")
    for gpu, values in report["gpus"].items():
        print(f"GPU {gpu}　采样显存峰值 {fmt(values['peak_gib'])} GiB，"
              f"平均利用率 {fmt(values['mean_util'])}%，最高温度 {fmt(values['max_temp_c'])} ℃")
    for note in report["warnings"]:
        print("提示　" + note)
    if report["invalid"]:
        print("无效读数　" + str(report["invalid"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", required=True, type=Path, help="一个运行目录")
    cli.add_argument("--end", required=True, type=int, choices=MILESTONES, help="已完成的阶段终点")
    cli.add_argument("--price", type=float, help="整机每小时价格，缺省时不报价")
    cli.add_argument("--json", action="store_true", help="输出 JSON")
    args = cli.parse_args()
    try:
        report = summarize(args.run_dir, args.end, args.price)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            display(report)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        cli.error(f"无法生成阶段报告，请核对日志及配置。{exc}")


if __name__ == "__main__":
    main()
