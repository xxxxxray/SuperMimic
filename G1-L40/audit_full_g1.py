"""离线复核 G1 四次训练库全量无扰动评测及最佳索引，独占写入审计报告。"""
import argparse
from array import array
import csv
import hashlib
import io
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from compare_evaluations_g1 import MEANS, RULES, TRANSITIONS, group, read_result


STEPS = (28000, 32000, 40000, 60000)
EXPECTED_CLIPS = 129543
REVIEW_COUNTS = {"no_foot_contact": 690, "speed_over_40": 1015, "union": 1701}
CSV_NAMES = {step: f"full-failures-{step}.csv" for step in STEPS}
REPORT = "full-audit.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rank(summary):
    # 与 eval_g1.publish 一致，按原始发布精度排序，保留先发布的并列最佳。
    return (summary["success_rate"], summary["normalized_return"],
            -summary["body_pos"], -summary["joint_pos"])


def check_best(run, digest, published):
    index = json.loads((run / "best" / f"{digest}.json").read_text(encoding="utf-8"))
    step = index.get("step") if isinstance(index, dict) else None
    if (type(step) is not int or step not in published or index.get("best") is not True
            or index != published[step] or rank(index) != max(map(rank, published.values()))):
        raise ValueError("最佳索引与四次全量评测的原始摘要或排名不一致")
    return step


def candidate(run, step):
    stem = f"it{step:07d}"
    folders = [p for p in (run / "evaluations").glob(f"{stem}-full-clean-*") if p.is_dir()]
    if len(folders) != 1:
        raise ValueError(f"第 {step} 轮须有唯一全量无扰动评测，发现 {len(folders)} 份")
    folder = folders[0]
    published = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    expected = dict(evaluation_id=folder.name, step=step, split="full", mode="clean",
                    training_list_checked=True, solver_iterations=20, clips=EXPECTED_CLIPS,
                    snapshot=f"{stem}.pt")
    if not isinstance(published, dict) or type(published.get("best")) is not bool:
        raise ValueError(f"第 {step} 轮缺少有效评测摘要或历史入选标记")
    for key, value in expected.items():
        if published.get(key) != value or type(published[key]) is not type(value):
            raise ValueError(f"第 {step} 轮 {key} 不符合要求，应为 {value}")
    source = run / "snapshots" / f"{stem}.pt"
    copy = folder / "snapshot.pt"
    for path in [source] + ([copy] if copy.exists() else []):
        if not path.stat().st_size or sha256(path) != published.get("snapshot_sha256"):
            raise ValueError(f"第 {step} 轮快照 SHA-256 不一致，{path}")
    # read_result 重算均值并核对每条记录，原始摘要另留给最佳索引校验。
    summary, rows = read_result(folder)
    return published, summary, rows


def catalog(rows):
    entries, groups = {}, {}
    for i, (name, row) in enumerate(rows.items()):
        label, token = group(name)
        entries[name] = (row["frames"], label, token)
        groups.setdefault(label, []).append(i)
    return entries, groups


def read_review(path, entries):
    """匹配本次训练库的预处理复查表。两标记可重叠，复查表缺行会污染补集。"""
    raw = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    flags = ("no_foot_contact", "speed_over_40")
    if len(set(fields)) != len(fields) or not {"clip", "frames", *flags}.issubset(fields):
        raise ValueError("复查表表头重复或缺少必要字段")
    groups = {key: set() for key in REVIEW_COUNTS}
    union = groups["union"]
    for row in reader:
        name = row["clip"]
        if None in row or None in row.values() or name not in entries or name in union:
            raise ValueError(f"复查表第 {reader.line_num} 行字段不齐、动作不属于训练库或重复，{name}")
        frames = entries[name][0]
        if row["frames"] != str(frames):
            raise ValueError(f"复查表的参考帧数不一致，{name}")
        for key in (*flags, "elevated", "penetration", "floating", "infeasible"):
            if key in row and row[key] not in ("True", "False"):
                raise ValueError(f"复查表 {key} 不是有效布尔值，{name}")
        # 与 audit_g1.py 的标记规则一致。此库没有仅因关节越界入表的片段。
        if "contact_frames" in row:
            contacts = row["contact_frames"]
            if (not contacts.isdecimal() or int(contacts) > frames
                    or (int(contacts) == 0) != (row["no_foot_contact"] == "True")):
                raise ValueError(f"复查表接触帧数与标记不符，{name}")
        if "max_speed_rad_s" in row:
            speed = float(row["max_speed_rad_s"])
            if (not math.isfinite(speed) or speed < 0
                    or (speed > 40) != (row["speed_over_40"] == "True")):
                raise ValueError(f"复查表峰值速度与标记不符，{name}")
        for key in flags:
            if row[key] == "True":
                groups[key].add(name)
                union.add(name)
        if name not in union:
            raise ValueError(f"复查表未命中任何复查标记，{name}")
    for key, count in REVIEW_COUNTS.items():
        if len(groups[key]) != count:
            raise ValueError(f"复查表 {key} 数量不符，应为 {count}，实际 {len(groups[key])}")
    groups["complement"] = [name for name in entries if name not in union]
    return groups, hashlib.sha256(raw).hexdigest()


def review_summary(rows, names):
    selected = [rows[name] for name in names]
    count = len(selected)
    failed = sum(row["failed"] for row in selected)
    return dict(clips=count, failed=failed, success_rate=1 - failed / count if count else None,
                **{key: math.fsum(row[key] for row in selected) / count if count else None
                   for key in MEANS})


def collect(path, step, entries, rows):
    # 只保留首轮字典次序下的回报及失败位，后续评测允许不同的逐段顺序。
    scores, failed = array("d"), bytearray()
    if len(rows) != len(entries):
        raise ValueError(f"第 {step} 轮动作数量不同")
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=",")
        writer.writerow(["训练轮次", "动作名称", "名称分组", "命中单词", "参考帧数", "已评步数",
                         "归一化回报", "身体误差_米", "关节误差_弧度", "世界模型第8步均方误差", "有效窗口数"])
        for name, (frames, label, token) in entries.items():
            row = rows.get(name)
            if row is None or frames != row["frames"]:
                raise ValueError(f"第 {step} 轮动作名称或参考帧数不匹配，{name}")
            scores.append(row["normalized_return"])
            failed.append(row["failed"])
            if row["failed"]:
                safe = "'" + name if name.lstrip().startswith(("=", "+", "-", "@")) else name
                writer.writerow([step, safe, label, token, frames, row["evaluated_steps"],
                                 row["normalized_return"], row["body_pos"], row["joint_pos"],
                                 row["wm_mse8"], row["wm_windows"]])
    return scores, failed


def group_summary(values, indices):
    scores, flags = values
    count = len(indices)
    failed = sum(flags[i] for i in indices)
    return dict(clips=count, failed=failed, success_rate=1 - failed / count,
                normalized_return=math.fsum(scores[i] for i in indices) / count)


def changes(left, right, groups):
    scores_a, flags_a = left
    scores_b, flags_b = right
    by_group = {}
    for label, indices in groups.items():
        counts = dict(clips=len(indices), improved=0, declined=0, unchanged=0,
                      **dict.fromkeys(TRANSITIONS, 0))
        for i in indices:
            status = (("both_success", "new"), ("resolved", "persistent"))[flags_a[i]][flags_b[i]]
            counts[status] += 1
            x, y = scores_a[i], scores_b[i]
            counts["improved" if y > x else "declined" if y < x else "unchanged"] += 1
        by_group[label] = counts
    total = {key: sum(g[key] for g in by_group.values()) for key in next(iter(by_group.values()))}
    return dict(**total, groups=by_group)


def build(run, stage, review_csv=None):
    published, candidates, values = {}, {}, {}
    for step in STEPS:
        published[step], summary, rows = candidate(run, step)
        if step == STEPS[0]:
            digest = summary["dataset_sha256"]
            entries, groups = catalog(rows)
            if review_csv is not None:
                review, review_digest = read_review(review_csv, entries)
        elif summary["dataset_sha256"] != digest:
            raise ValueError(f"第 {step} 轮数据指纹不同")
        values[step] = collect(stage / CSV_NAMES[step], step, entries, rows)
        if review_csv is not None:
            summary["review_groups"] = {k: review_summary(rows, names) for k, names in review.items()}
        del rows
        summary["best_when_published"] = summary.pop("best")
        summary["failures_csv"] = CSV_NAMES[step]
        summary["groups"] = {k: group_summary(values[step], ids) for k, ids in groups.items()}
        candidates[str(step)] = summary
    best = check_best(run, digest, published)
    comparisons = {f"{a}-{b}": changes(values[a], values[b], groups)
                   for a, b in combinations(STEPS, 2)}
    report = dict(dataset_sha256=digest, clips=EXPECTED_CLIPS, best_step=best,
                best_evaluation_id=published[best]["evaluation_id"],
                candidates=candidates, comparisons=comparisons,
                group_priority=list(RULES), group_keywords=RULES,
                notes=["训练库核验采用评测记录，另核对四份数据指纹、逐段名称和帧数，未重读原始动作张量。",
                       "按名称中的英文单词依序分组，每段只计一次，未命中归入未分类。分组不代表失败原因。",
                       "成功率以 0 至 1 表示，回报按段等权。improved、declined、unchanged 逐段直接比较归一化回报。",
                       "resolved 为转成功，new 为新增失败，persistent 为两次失败，both_success 为两次成功。"])
    if review_csv is not None:
        report["review_csv_sha256"] = review_digest
        report["review_overlap"] = len(review["no_foot_contact"] & review["speed_over_40"])
        report["notes"].append("预处理复查标记按动作名及帧数匹配。无足底接触、峰值角速度超过 40 rad/s "
                               "可重叠，union 按动作去重，complement 为其余动作。复查标记不改变评测结果。")
    return report


def audit(run, output=None, review_csv=None):
    run = Path(run)
    output = Path(output) if output else run
    names = [*CSV_NAMES.values(), REPORT]
    for name in names:
        target = output / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"拒绝覆盖已有文件 {target}")
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        report = build(run, stage, review_csv)
        (stage / REPORT).write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                               allow_nan=False) + "\n", encoding="utf-8")
        output.mkdir(parents=True, exist_ok=True)
        # 所有校验通过才发布。独占创建防止并发覆盖，最后写入 JSON。
        created = []
        try:
            for name in names:
                target = output / name
                with (stage / name).open("rb") as src, target.open("xb") as dst:
                    created.append(target)
                    shutil.copyfileobj(src, dst)
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="含 snapshots、evaluations 和 best 的归档运行目录")
    parser.add_argument("--output-dir", type=Path, help="输出目录，默认写入归档运行目录")
    parser.add_argument("--review-csv", type=Path, help="按本次训练库预处理 review.csv 补充非互斥分组")
    args = parser.parse_args()
    try:
        report = audit(args.run, args.output_dir, args.review_csv)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error) as exc:
        parser.error(f"审计未通过。{exc}")
    for step, item in report["candidates"].items():
        print(f"第 {step} 轮　{item['clips']:,} 段　失败 {item['failed']:,}　"
              f"成功率 {item['success_rate']:.5%}　平均回报 {item['normalized_return']:.8f}")
    print(f"最佳索引核验通过，第 {report['best_step']} 轮。报告已保存至 {(args.output_dir or args.run) / REPORT}")


if __name__ == "__main__":
    main()
