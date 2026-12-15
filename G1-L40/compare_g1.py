"""Read-only throughput and cost comparison from G1 training logs."""
import argparse
import json
import math
from pathlib import Path


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def read_run(folder):
    folder = Path(folder)
    cfg = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    local = cfg.get("local", {})
    runner, env = cfg["runner_cfg"], cfg["env_cfg"]
    sizes = []
    for name, old in (("world_size", runner.get("world_size")),
                      ("num_envs", env.get("scene", {}).get("num_envs"))):
        value = local.get(name, old)
        if type(value) is not int or value <= 0 or old is not None and value != old:
            raise ValueError(f"{folder} 的 {name} 缺失、无效或记录不一致")
        sizes.append(value)
    cards, envs = sizes
    if cards not in (1, 2, 4):
        raise ValueError(f"{folder} 的卡数须为 1、2 或 4")
    if local.get("gpus"):
        ids = [s.strip() for s in local["gpus"].split(",")]
        if not all(ids) or len(ids) != cards or len(set(ids)) != cards:
            raise ValueError(f"{folder} 的显卡列表与卡数不符")
    motion = local.get("motion_sha256")
    if not motion:
        motion = env.get("commands", {}).get("motion", {}).get("motion_file")
        if not motion:
            raise ValueError(f"{folder} 缺少动作哈希及动作路径")
    # Compare runner settings without rank, run identity, duration or scaled LR.
    signature = {k: v for k, v in runner.items()
                 if k not in ("rank", "run_name", "world_size", "max_iterations")}
    rates = {}
    for name in ("wm", "policy"):
        group = signature[name]
        for key in ("batch_size", "horizon"):
            if type(group.get(key)) is not int or group[key] <= 0:
                raise ValueError(f"{folder} 缺少有效的 {name}.{key}")
        rate = group.pop("lr", None)
        if rate is not None and (not number(rate) or rate <= 0):
            raise ValueError(f"{folder} 的学习率无效")
        rates[name] = rate
    signature.update(num_envs=envs, motion=motion, launcher_sha=local.get("launcher_sha"),
                     decimation=env.get("decimation"), seed=env.get("seed"),
                     timestep=env.get("sim", {}).get("mujoco", {}).get("timestep"))
    for key in ("solver_iterations", "check_interval", "evaluation_interval",
                "full_evaluation_interval", "evaluation_sample", "video_first",
                "video_every", "video_seconds"):
        signature[key] = local.get(key)
    times = {}
    previous = -1
    with (folder / "metrics.jsonl").open(encoding="utf-8") as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            step, seconds = row.get("step"), row.get("elapsed_s")
            if (row.get("robot", "G1") != "G1" or type(step) is not int or
                    step <= previous or not number(seconds) or seconds < 0 or
                    previous >= 0 and seconds <= times[previous]):
                raise ValueError(f"{folder} 第 {line} 行的机器人、轮次或耗时无效，需严格递增的 G1 日志")
            times[step] = seconds
            previous = step
    if not times:
        raise ValueError(f"{folder} 没有可用训练记录")
    return cards, signature, rates, times, bool(local.get("motion_sha256"))


def compare(folders, start=None, end=None, prices=None):
    prices = prices or {}
    runs = {}
    for folder in folders:
        cards, signature, rates, times, hashed = read_run(folder)
        if cards in runs:
            raise ValueError(f"重复提供 {cards} 卡运行，每种规模只接受一次运行")
        runs[cards] = (signature, rates, times, hashed)
    if 1 not in runs or len(runs) < 2:
        raise ValueError("需要单卡基准和至少一个双卡或四卡运行")
    if any(k not in runs or not number(v) or v < 0 for k, v in prices.items()):
        raise ValueError("整机小时价须为已提供规模的非负有限数")
    baseline, base_lr, _, has_hash = runs[1]
    common = set(runs[1][2])
    first = 0
    for n, (config, rates, times, hashed) in runs.items():
        if hashed != has_hash:
            raise ValueError("动作哈希记录不完整，无法确认数据集一致")
        changed = [k for k in config.keys() | baseline.keys()
                   if k not in baseline or k not in config or config[k] != baseline[k]]
        if changed:
            raise ValueError(f"{n} 卡配置与单卡不匹配，检查 " + "、".join(sorted(changed)))
        for name, lr in rates.items():
            base = base_lr[name]
            if lr != base and (lr is None or base is None or
                               not math.isclose(lr, base * math.sqrt(n), rel_tol=1e-5)):
                raise ValueError(f"{n} 卡 {name} 学习率与单卡不匹配")
        common.intersection_update(times)
        first = max(first, min(times))
    low = first + 1000 if start is None else start
    if low < 0 or end is not None and end <= low:
        raise ValueError("起始轮次须非负，结束轮次须晚于起始轮次")
    points = sorted(s for s in common if s >= low and (end is None or s <= end))
    if len(points) < 3:
        raise ValueError("共同区间不足 3 个记录点，无法比较。请检查预热期和起止轮次")
    a, b = points[0], points[-1]
    envs = baseline["num_envs"]
    rows = []
    for n in sorted(runs):
        times = runs[n][2]
        seconds = times[b] - times[a]
        steps = (b - a) * envs * n
        speed = steps / seconds
        gain = speed / rows[0]["speed"] if rows else 1.0
        rows.append(dict(cards=n, seconds=seconds, steps=steps, speed=speed,
                         gain=gain, efficiency=gain / n, gpu_hours=n * seconds / 3600,
                         cost=prices[n] * seconds / 3600 if n in prices else None))
    return a, b, envs, has_hash, rows


def main(argv=None):
    cli = argparse.ArgumentParser(description="离线比较 G1 同一动作集的单卡、双卡与四卡训练日志")
    cli.add_argument("runs", nargs="+", metavar="运行目录")
    cli.add_argument("--start", type=int, help="起点下限，默认各次略过最初 1000 轮")
    cli.add_argument("--end", type=int, help="终点上限，默认取最后一个共同记录点")
    cli.add_argument("--price", action="append", default=[], metavar="卡数=整机小时价")
    args = cli.parse_args(argv)
    prices = {}
    try:
        for pair in args.price:
            key, value = pair.split("=")
            if int(key) in prices:
                raise ValueError("同一卡数重复报价")
            prices[int(key)] = float(value)
        a, b, envs, hashed, rows = compare(args.runs, args.start, args.end, prices)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        cli.error(f"无法比较，检查配置、记录和报价。{exc}")
    print(f"共同区间 {a} → {b}，共 {b-a} 轮，每卡 {envs} 个环境")
    if not hashed:
        print("旧日志仅核对动作路径，无法验证动作内容。")
    for row in rows:
        n, seconds, speed = row["cards"], row["seconds"], row["speed"]
        print(f"{n} 卡　{seconds:.2f} 秒　{seconds/(b-a):.5f} 秒/轮　"
              f"{row['steps']:,} 个环境步　{speed:,.1f} 步/秒　"
              f"加速 {row['gain']:.3f} 倍　并行效率 {row['efficiency']:.1%}")
        cost = row["cost"]
        bill = ("未提供整机报价" if cost is None else
                f"区间费用 {cost:.4f}，每亿环境步 {cost * 1e8 / row['steps']:.4f}")
        print(f"      区间 {row['gpu_hours']:.5f} GPU·小时　"
              f"每亿环境步 {n * 1e8 / speed / 3600:.4f} GPU·小时　{bill}")
    print("按相同采样量比较。日志未验证策略达到相同跟踪质量。")


if __name__ == "__main__":
    main()
