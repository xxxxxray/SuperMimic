"""只读比较两次同条件的 G1 独立评测，不导入训练或仿真模块。"""
import argparse
import csv
import json
import math
from pathlib import Path
import re


SPLITS = {"sample": "抽样", "full": "已核验训练库全量", "unseen": "未见集", "validation": "验证集"}
TRANSITIONS = {"resolved": "转为成功", "persistent": "两次失败", "new": "新增失败",
               "both_success": "两次成功"}
RULES = {
    "舞蹈": "dance dancing dancer hiphop ballet tango waltz",
    "翻滚": "flip flips backflip frontflip somersault cartwheel roll rolling",
    "跳跃": "jump jumps jumping leap leaping hop hopping",
    "跑步": "run running jog jogging sprint sprinting",
    "行走": "walk walking stroll strolling",
    "爬行": "crawl crawling",
    "跪姿": "kneel kneeling",
    "蹲姿": "squat squatting crouch crouching",
    "转身": "turn turning",
    "待机": "idle",
}
MEANS = ("normalized_return", "body_pos", "joint_pos")
DELTA = ("failed", "success_rate", *MEANS, "wm_mse8", "wm_windows", "pushed")


def group(name):
    tokens = set(re.findall("[a-z]+", name.lower()))
    for label, words in RULES.items():
        for word in words.split():
            if word in tokens:
                return label, word
    return "未分类", ""


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def validate_row(row, mode):
    if not isinstance(row, dict) or not isinstance(row.get("clip"), str) or not row["clip"].strip():
        raise ValueError("动作名称缺失")
    name, frames, steps = row["clip"], row.get("frames"), row.get("evaluated_steps")
    if not integer(frames, 2) or not integer(steps, 1) or steps >= frames:
        raise ValueError(f"{name} 的帧数或评测步数无效")
    # The evaluator counts the terminal step. Clip-end timeouts take priority.
    if row.get("failed") is not (steps < frames - 1):
        raise ValueError(f"{name} 的提前结束与失败标记不一致")
    kick = min((frames - 1) // 2, 150)
    pushed = mode == "push" and steps > kick
    if row.get("pushed") is not pushed:
        raise ValueError(f"{name} 的推扰标记与评测步数不符")
    if (not all(finite(row.get(k)) for k in MEANS) or row["normalized_return"] > 1
            or min(row["body_pos"], row["joint_pos"]) < 0):
        raise ValueError(f"{name} 的回报或误差无效")
    # WorldModelMetric scores disjoint 8-step windows, excluding done and the kick.
    windows = (steps - 1) // 8
    if pushed and kick < windows * 8:
        windows -= 1
    error = row.get("wm_mse8")
    if (not integer(row.get("wm_windows")) or row["wm_windows"] != windows
            or "wm_mse8" not in row or (windows and (not finite(error) or error < 0))
            or (not windows and error is not None)):
        raise ValueError(f"{name} 的世界模型窗口数或误差不符")


def aggregate(rows):
    count = len(rows)
    failed = sum(r["failed"] for r in rows)
    windows = sum(r["wm_windows"] for r in rows)
    weighted = math.fsum(r["wm_mse8"] * r["wm_windows"] for r in rows if r["wm_windows"])
    return dict(clips=count, failed=failed, success_rate=1 - failed / count,
                pushed=sum(r["pushed"] for r in rows), wm_windows=windows,
                wm_mse8=weighted / windows if windows else None,
                **{k: math.fsum(r[k] for r in rows) / count for k in MEANS})


def read_result(folder):
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or summary.get("robot") != "G1" or not integer(summary.get("step"), 1):
        raise ValueError(f"{folder} 缺少有效的 G1 轮次")
    split, mode = summary.get("split"), summary.get("mode")
    checked, speed = summary.get("training_list_checked"), summary.get("push_speed")
    if (split not in SPLITS or mode not in ("clean", "push") or type(checked) is not bool
            or (split != "sample" and not checked) or not integer(summary.get("solver_iterations"), 1)
            or not finite(speed) or not (speed == 0 if mode == "clean" else 0 < speed <= 4)):
        raise ValueError(f"{folder} 的评测条件无效或未核验训练清单")
    if not re.fullmatch("[0-9a-f]{64}", summary.get("dataset_sha256", "")):
        raise ValueError(f"{folder} 缺少有效的数据指纹")
    if "snapshot" in summary and summary["snapshot"] != f"it{summary['step']:07d}.pt":
        raise ValueError(f"{folder} 的快照文件名与轮次不符")
    data = json.loads((folder / "per_clip.json").read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{folder} 没有逐动作结果")
    by_name = {}
    for row in data:
        validate_row(row, mode)
        if row["clip"] in by_name:
            raise ValueError(f"动作名重复，{row['clip']}")
        by_name[row["clip"]] = row
    actual = aggregate(data)
    for key, expected in actual.items():
        value = summary.get(key)
        if expected is None:
            valid = key in summary and value is None
        elif type(expected) is int:
            valid = integer(value) and value == expected
        else:
            valid = finite(value) and math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12)
        if not valid:
            raise ValueError(f"{folder} 的 {key} 与逐动作重算结果不符")
    summary.update(actual)
    return summary, by_name


def compare(before_dir, after_dir):
    a, left = read_result(before_dir)
    b, right = read_result(after_dir)
    if a["step"] >= b["step"]:
        raise ValueError("请先传入较早轮次，再传入较晚轮次")
    conditions = ("split", "mode", "training_list_checked", "solver_iterations", "push_speed", "dataset_sha256")
    for key in conditions:
        if a[key] != b[key]:
            raise ValueError(f"两次评测的 {key} 不同，拒绝混合统计")
    if left.keys() != right.keys():
        raise ValueError("两次逐动作清单不同")
    transitions = dict.fromkeys(TRANSITIONS, 0)
    groups, details = {}, []
    for name in sorted(left):
        x, y = left[name], right[name]
        if x["frames"] != y["frames"]:
            raise ValueError(f"{name} 的两次参考帧数不同")
        status = (("both_success", "new"), ("resolved", "persistent"))[x["failed"]][y["failed"]]
        transitions[status] += 1
        label, token = group(name)
        g = groups.setdefault(label, dict(clips=0, failed_before=0, failed_after=0,
                                          **dict.fromkeys(TRANSITIONS, 0)))
        g["clips"] += 1
        g["failed_before"] += x["failed"]
        g["failed_after"] += y["failed"]
        g[status] += 1
        if status != "both_success":
            details.append(dict(clip=name, group=label, keyword=token, transition=status,
                                frames=x["frames"], before={k: v for k, v in x.items() if k not in ("clip", "frames")},
                                after={k: v for k, v in y.items() if k not in ("clip", "frames")}))
    delta = {k: b[k] - a[k] if a[k] is not None and b[k] is not None else None for k in DELTA}
    return dict(conditions={k: a[k] for k in conditions}, before=a, after=b, delta=delta,
                transitions=transitions, groups=groups, group_priority=list(RULES),
                group_keywords=RULES, failures=details)


def write_csv(path, report):
    a, b = report["before"], report["after"]
    condition = "无扰动" if a["mode"] == "clean" else f"推扰 {a['push_speed']} 米/秒"
    with Path(path).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        columns = ("失败", "实际受扰", "已评步数", "归一化回报", "身体误差_米", "关节误差_弧度",
                   "世界模型第8步均方误差", "有效窗口数")
        writer.writerow(["动作集", "评测条件", "数据指纹", "动作名称", "名称分组", "命中单词", "转移", "帧数",
                         *(f"第{r['step']}轮_{col}" for r in (a, b) for col in columns)])
        for detail in report["failures"]:
            name = detail["clip"]
            if name.lstrip().startswith(("=", "+", "-", "@")):
                name = "'" + name
            cells = [SPLITS[a["split"]], condition, a["dataset_sha256"], name, detail["group"],
                     detail["keyword"], TRANSITIONS[detail["transition"]], detail["frames"]]
            for r in (detail["before"], detail["after"]):
                cells.extend(["是" if r["failed"] else "否", "是" if r["pushed"] else "否",
                              r["evaluated_steps"], *(r[k] for k in MEANS), r["wm_mse8"], r["wm_windows"]])
            writer.writerow(cells)


def display(report):
    a, b, diff = report["before"], report["after"], report["delta"]
    condition = "无扰动" if a["mode"] == "clean" else f"推扰 {a['push_speed']} 米/秒"
    print(f"G1 第 {a['step']:,} → {b['step']:,} 轮 · {SPLITS[a['split']]} · {condition} · {a['clips']:,} 段")
    print(f"数据指纹 {a['dataset_sha256']}，求解器迭代上限 {a['solver_iterations']}")
    if a["split"] == "sample":
        print("仅代表这批抽样动作，不能据此推断全量动作成功率。")
    print(f"成功率 {100*a['success_rate']:.4f}% → {100*b['success_rate']:.4f}%"
          f"（{100*diff['success_rate']:+.4f} 个百分点）")
    for key, title in (("failed", "失败段数"), ("normalized_return", "归一化回报"),
                       ("body_pos", "身体误差（米）"), ("joint_pos", "关节误差（弧度）"),
                       ("wm_mse8", "第 8 步加权均方误差"), ("wm_windows", "有效窗口数"),
                       ("pushed", "实际受扰段数")):
        def fmt(v):
            return "—" if v is None else f"{v:.8g}"
        print(f"{title}　{fmt(a[key])} → {fmt(b[key])}，变化 {fmt(diff[key])}")
    print("　".join(f"{v} {report['transitions'][k]}" for k, v in TRANSITIONS.items()))
    print("依据名称单词按规则优先级分组，每段只计一次。分组不能确定失败原因。")
    for label, g in report["groups"].items():
        print(f"{label} {g['clips']} 段　失败 {g['failed_before']} → {g['failed_after']}，"
              f"转为成功 {g['resolved']}，两次失败 {g['persistent']}，新增失败 {g['new']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="较早的独立评测目录")
    parser.add_argument("after", type=Path, help="较晚的独立评测目录")
    parser.add_argument("--csv", type=Path, metavar="新文件", help="导出至少一次失败的动作明细，不覆盖")
    parser.add_argument("--json", action="store_true", help="向标准输出写入 JSON，成功率采用 0 至 1 的比例")
    args = parser.parse_args()
    try:
        report = compare(args.before, args.after)
        if args.csv:
            write_csv(args.csv, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
        else:
            display(report)
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
        parser.error(f"无法比较评测。{exc}")


if __name__ == "__main__":
    main()
