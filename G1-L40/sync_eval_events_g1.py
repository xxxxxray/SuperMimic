"""为已停止写入的 G1 实验补录已发布评测，只新增一份 TensorBoard 事件文件。"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time


SPLITS = {"sample": "抽样", "full": "全量", "validation": "验证", "unseen": "未见"}
MODES = {"clean": "无扰动", "push": "扰动"}
TAGS = {"success_rate": "成功率百分比", "failed": "失败动作数",
        "normalized_return": "归一化回报", "body_pos": "身体误差_米",
        "joint_pos": "关节角误差_弧度", "wm_mse8": "世界模型第8步加权均方误差",
        "wm_windows": "世界模型有效窗口数"}
ALERT = "警报/回报下降/text_summary"
EVENTS = "events.out.tfevents."


def inputs(run):
    """只追踪原子发布后的评测、选优索引及本次运行根目录的事件文件。"""
    files = {}
    for pattern in ("evaluations/it*/summary.json", "best/*.json", EVENTS + "*"):
        for path in sorted(run.glob(pattern)):
            if path.name.startswith(".") or path.name.endswith(".profile-empty"):
                continue
            if not path.is_file() or path.resolve() != path:
                raise ValueError(f"异常文件或链接 {path.name}")
            stat = path.stat()
            files[path] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return files


def published(files):
    reports = {}
    for path in files:
        if path.name != "summary.json":
            continue
        d = json.loads(path.read_bytes())
        step, split, mode = d["step"], d["split"], d["mode"]
        if (type(step) is not int or not 1 <= step <= 60000
                or split not in SPLITS or mode not in MODES or d["robot"] != "G1"
                or d["evaluation_id"] != path.parent.name
                or not path.parent.name.startswith(f"it{step:07d}-{split}-{mode}-")
                or not re.fullmatch("[0-9a-f]{64}", d["dataset_sha256"])
                or d["snapshot"] != f"it{step:07d}.pt"
                or not re.fullmatch("[0-9a-f]{64}", d["snapshot_sha256"])):
            raise ValueError(f"评测身份与目录不符 {path.parent.name}")
        for key in TAGS:
            value = d.get(key)
            if value is None and key in ("wm_mse8", "wm_windows"):
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{path.parent.name} 的 {key} 无效")
        if (type(d["clips"]) is not int or d["clips"] <= 0 or type(d["failed"]) is not int
                or not 0 <= d["failed"] <= d["clips"]
                or not math.isclose(1 - d["failed"] / d["clips"], d["success_rate"], abs_tol=1e-9)):
            raise ValueError(f"{path.parent.name} 的成功率与失败数不一致")
        key = step, split, mode
        if key in reports:
            raise ValueError(f"同一轮次、动作集和条件有多份评测，无法唯一确定 {key}")
        reports[key] = d
    return reports


def rank(d):
    return (d["success_rate"], d["normalized_return"], -d["body_pos"], -d["joint_pos"])


def expected(run, files):
    """沿训练轮次重建历史。晚发布的早期快照也参与比较。"""
    reports = published(files)
    values, highs = {}, {}
    best = None
    for (step, split, mode), d in sorted(reports.items()):
        prefix = f"评测/{SPLITS[split]}/{MODES[mode]}"
        for field, tag in TAGS.items():
            if d.get(field) is not None:
                values[step, f"{prefix}/{tag}"] = d[field] * (100 if field == "success_rate" else 1)
        if mode != "clean":
            continue
        digest = d["dataset_sha256"]
        score = d["normalized_return"]
        previous = highs.get((split, digest), score)
        highs[split, digest] = max(previous, score)
        values[step, prefix + "/历次最高归一化回报"] = highs[split, digest]
        if previous - score > .02:
            warning = f"{prefix}第 {step} 轮归一化回报 {score:.4f}，低于先前最高 {previous:.4f}"
            values[step, ALERT] = (values.get((step, ALERT), "") + "\n\n" + warning).strip()
        if split != "full" or d.get("training_list_checked") is not True:
            continue
        if best is not None and digest != best["dataset_sha256"]:
            raise ValueError("多个已核验全量数据指纹无法共用历史最佳标签")
        if best is None or rank(d) > rank(best):
            best = d
            values[step, "历史最佳/入选轮次"] = step
            for field in ("failed", "success_rate", "normalized_return"):
                values[step, "历史最佳/" + TAGS[field]] = values[step, prefix + "/" + TAGS[field]]
    if best:
        index = run / "best" / (best["dataset_sha256"] + ".json")
        if index not in files or json.loads(index.read_bytes()) != best or best.get("best") is not True:
            raise ValueError("按轮次重算的全量最佳与已发布选优索引不一致，未补写事件")
    return values


def missing(values, paths):
    """逐条读取，不使用可能抽样或清除旧步数的事件缓存。"""
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.util.tensor_util import make_ndarray

    found = set()
    latest = 0.
    for path in paths:
        size = 0
        for raw in RawEventFileLoader(str(path)).Load():
            size += len(raw) + 16  # TFRecord 长度、头尾校验码
            event = Event.FromString(raw)
            latest = max(latest, event.wall_time)
            for item in event.summary.value:
                key = event.step, item.tag
                if key not in values:
                    if item.tag.startswith("历史最佳/"):
                        raise ValueError(f"已记录的最佳历史与现有全量评测冲突 {key}")
                    continue
                if item.tag != ALERT:
                    if item.HasField("simple_value"):
                        number = item.simple_value
                    elif item.HasField("tensor"):
                        number = float(make_ndarray(item.tensor).item())
                    else:
                        raise ValueError(f"无法核对事件类型 {key}")
                    if not math.isclose(values[key], number, rel_tol=1e-6, abs_tol=1e-8):
                        raise ValueError(f"已有值与评测不一致，拒绝覆盖 {key}")
                found.add(key)
        # RawEventFileLoader 将被截断的尾记录当作暂未写完，不能据此补写。
        if size != path.stat().st_size:
            raise ValueError(f"事件文件不完整或校验失败 {path.name}")
    return {k: v for k, v in values.items() if k not in found}, latest


def encode(tag, value):
    from tensorboard.compat.proto.summary_pb2 import Summary
    if tag != ALERT:
        return Summary.Value(tag=tag, simple_value=value)
    from tensorboard.plugins.text.metadata import create_summary_metadata
    from tensorboard.util.tensor_util import make_tensor_proto
    return Summary.Value(tag=tag, metadata=create_summary_metadata("", ""),
                         tensor=make_tensor_proto([value.encode("utf-8")]))


def publish(run, files, paths, pending, latest):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.record_writer import RecordWriter

    # 新文件必须排在原日志之后。并发补录同一批输入使用同名目标，硬链接拒绝覆盖。
    stamp = max(int(latest), max(stat[2] // 10**9 for stat in files.values()),
                max((int(p.name[len(EVENTS):].split(".")[0]) for p in paths), default=0)) + 1
    name = EVENTS + f"{stamp:010d}.g1-evaluations"
    if paths and name <= max(p.name for p in paths):
        raise ValueError("不能确保补录文件排在原事件文件之后")
    wall = max(time.time(), latest + .001)
    grouped = {}
    for (step, tag), value in sorted(pending.items()):
        grouped.setdefault(step, []).append(encode(tag, value))
    # v2 只有 SessionLog.START 会清除旧事件。这里不写入重启标记或 purge_step。
    with tempfile.TemporaryDirectory(dir=run, prefix=".sync-eval-") as tmp:
        staged = Path(tmp) / "records"
        with staged.open("xb") as stream:
            writer = RecordWriter(stream)
            writer.write(Event(wall_time=wall, file_version="brain.Event:2").SerializeToString())
            for step, items in grouped.items():
                wall += .001
                event = Event(step=step, wall_time=wall, summary=Summary(value=items))
                writer.write(event.SerializeToString())
            writer.flush()
            os.fsync(stream.fileno())
        if missing(pending, [staged])[0] or inputs(run) != files:
            raise ValueError("补录回读失败或源日志已变化，请待写入完成后再运行")
        os.link(staged, run / name)
    return name


def sync(run, dry_run=False):
    run = Path(run).resolve(strict=True)
    if not run.is_dir():
        raise ValueError("运行目录不存在")
    files = inputs(run)
    paths = [p for p in files if p.name.startswith(EVENTS)]
    values = expected(run, files)
    pending, latest = missing(values, paths)
    print(f"评测标签与轮次共 {len(values)} 项，已记录 {len(values)-len(pending)} 项，缺 {len(pending)} 项。")
    if pending and not dry_run:
        print("已追加", publish(run, files, paths, pending, latest))
    return len(pending)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="包含 evaluations 的原实验目录")
    parser.add_argument("--dry-run", action="store_true", help="只核对并统计缺项，不写文件")
    args = parser.parse_args(argv)
    try:
        sync(args.run_dir, args.dry_run)
    except (ImportError, OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        print("评测事件核对失败", exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
