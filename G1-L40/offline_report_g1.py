"""从一个 G1 归档生成自包含中文报告。视频与模型使用相对链接。"""
import argparse
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import quote

STAGES = (1000, 10000, 40000, 60000)
SAMPLES = tuple(sorted({*STAGES, *range(4000, 60001, 4000)}))
FULL = (28000, 32000, 40000, 60000)
SHA = re.compile("[0-9a-f]{64}")
FIELDS = (("normalized_return", "归一化回报", 1., "越高越好"),
          ("body_pos", "身体误差 · 厘米", 100., "越低越好"),
          ("joint_pos", "关节误差 · 弧度", 1., "越低越好"),
          ("wm_mse8", "世界模型 8 步误差", 1., "越低越好"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def duration(seconds):
    minutes, sec = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} 时 {minutes:02d} 分 {sec:02d} 秒"


def valid_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def summary_ok(row, count):
    return (row["robot"] == "G1" and row["solver_iterations"] == 20
            and row["snapshot"] == f'it{row["step"]:07d}.pt'
            and SHA.fullmatch(row["snapshot_sha256"]) and SHA.fullmatch(row["dataset_sha256"])
            and row["clips"] == count and type(row["failed"]) is int
            and 0 <= row["failed"] <= count
            and math.isclose(row["success_rate"], 1 - row["failed"] / count, abs_tol=1.e-9)
            and all(valid_number(row[key]) for key, *_ in FIELDS))


def rank(row):
    return row["success_rate"], row["normalized_return"], -row["body_pos"], -row["joint_pos"]


class Archive:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.cfg = read(self.root / "run_config.json")
        self.stages = [read(self.root / f"stage-{s}.json") for s in STAGES]
        self.run = self.stages[0]["run"]
        local = self.cfg["local"]
        require(local["world_size"] == 4 and local["num_envs"] == 2048
                and local["solver_iterations"] == 20, "运行配置不符合四卡 G1 归档")
        for s, end, start in zip(self.stages, STAGES, (0, *STAGES[:-1]), strict=True):
            require(s["run"] == self.run and s["stage_time"]["start"] == start + 1
                    and s["stage_time"]["end"] == s["cumulative"]["end"] == end
                    and s["cards"] == 4 and s["envs_per_card"] == 2048,
                    f"阶段来源或轮数不一致 {end}")

        self.samples, self.full, self.unseen = {}, {}, {}
        self.problem = ""
        for path in sorted((self.root / "evaluations").glob("it*/summary.json")):
            row = read(path)
            split, mode, n = row["split"], row["mode"], row["step"]
            name = path.parent.name
            require(name == row["evaluation_id"] and name.startswith(f"it{n:07d}-{split}-{mode}-")
                    and re.fullmatch("[a-zA-Z0-9_-]+", name), f"评测编号不符 {name}")
            if split == "sample" and mode == "clean" and n in SAMPLES and row["clips"] == 64:
                require(n not in self.samples and summary_ok(row, 64), f"抽样结果重复或不完整 {n}")
                self.samples[n] = row
            elif split == "full" and mode == "clean" and n in FULL:
                if n in self.full:
                    self.problem = "同一轮有多份全量记录，需要复核。"
                self.full[n] = row
            elif split == "unseen" and mode in ("push", "clean") and row["clips"] == 40:
                require((n, mode) not in self.unseen and summary_ok(row, 40)
                        and row["training_list_checked"] is True, f"未见集记录不一致 {n}")
                self.unseen[n, mode] = row
        require(set(self.samples) == set(SAMPLES)
                and len({s["dataset_sha256"] for s in self.samples.values()}) == 1,
                "需要同一数据指纹、同一口径的 17 份固定 64 段抽样结果")
        require(len({s["dataset_sha256"] for s in self.unseen.values()}) <= 1
                and all(self.matches_sample(s) for s in self.unseen.values()), "未见集或模型指纹不一致")
        self.static = {}
        for path in sorted((self.root / "extra-eval/static").glob("*.json")):
            row = read(path)
            n, solver = row["step"], row["solver_iterations"]
            kind = "push" if row["pushed"] else "control"
            require(path.name == f"it{n:07d}-solver{solver}-{kind}.json"
                    and self.matches_sample(row) and row["seed"] == 0
                    and row["frequency"] == 50 and row["count"] == 40,
                    f"静态测试来源不一致 {path.name}")
            self.static[n, solver, kind] = row
        require(len({s["reference_sha256"] for s in self.static.values()}) <= 1, "静态姿态不一致")
        self.winner = self.select()

    def matches_sample(self, row):
        sample = self.samples.get(row["step"])
        return sample is not None and row["snapshot_sha256"] == sample["snapshot_sha256"]

    def select(self):
        if set(self.full) != set(FULL):
            self.problem = "尚缺 " + "、".join(f"{n:,}" for n in FULL if n not in self.full) + " 轮全量结果。"
        if self.problem:
            return None
        try:
            if (not all(summary_ok(r, 129543) and self.matches_sample(r)
                        and r["training_list_checked"] is True for r in self.full.values())
                    or len({s["dataset_sha256"] for s in self.full.values()}) != 1):
                self.problem = "全量段数、训练库核验、模型指纹或评测口径不一致。"
                return None
            expected = max(self.full.values(), key=rank)
            path = self.root / "best" / (expected["dataset_sha256"] + ".json")
            if not path.is_file():
                self.problem = "缺少与全量数据指纹匹配的最佳模型索引。"
                return None
            index = read(path)
            row = self.full.get(index["step"])
            if row != index or index["best"] is not True or rank(index) != rank(expected):
                self.problem = "最佳模型索引与原始摘要或排名不符。"
                return None
            snap = self.root / "evaluations" / index["evaluation_id"] / "snapshot.pt"
            if not snap.exists():
                snap = self.root / "snapshots" / index["snapshot"]
            if not snap.is_file() or digest(snap) != index["snapshot_sha256"]:
                self.problem = "入选快照缺失或其 SHA-256 与评测记录不符。"
                return None
            return row
        except (KeyError, ValueError, TypeError, OSError):
            self.problem = "归档文件不完整，暂时无法核对最佳模型。"
            return None

    def url(self, rel):
        path = self.root / rel
        if path.is_file() and path.resolve().is_relative_to(self.root) and path.stat().st_size:
            return quote(Path(rel).as_posix())
        return ""

    def link(self, rel, label):
        url = self.url(rel)
        if not url:
            return '<span class="muted">未归档</span>'
        attr = ' data-play' if url.endswith(".mp4") else ''
        return f'<a href="{url}"{attr}>{escape(label)}</a>'


def evaluation(row):
    return "evaluations/" + row["evaluation_id"]


def video(step):
    return f"videos/G1_it{step:07d}.mp4"


def table(caption, heads, rows):
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{caption}">'
            f'<table><caption>{caption}</caption><thead><tr>'
            + "".join(f'<th scope="col">{v}</th>' for v in heads) + '</tr></thead><tbody>'
            + "".join(f'<tr><th scope="row">{cells[0]}</th>'
                      + "".join(f"<td>{c}</td>" for c in cells[1:]) + "</tr>" for cells in rows)
            + '</tbody></table></div>')


def chart(a):
    tabs, plots = [], []
    for j, (key, label, factor, direction) in enumerate(FIELDS):
        values = [a.samples[n][key]*factor for n in SAMPLES]
        gap = max(max(values) - min(values), 0.01) * 0.13
        lo, hi = max(0, min(values)-gap) if min(values) >= 0 else min(values)-gap, max(values)+gap
        points = [(100*n/60000, 100*(hi-v)/(hi-lo)) for n, v in zip(SAMPLES, values)]
        line = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
        tabs.append(f'<button type="button" aria-controls="plot{j}" aria-pressed="{str(j==0).lower()}">'
                    f'{label}</button>')
        grid = "".join(f'<div class="tick" style="top:{k*25}%"><span>{hi-(hi-lo)*k/4:.3f}</span></div>'
                       for k in range(5))
        grid += "".join(f'<span class="xlabel" style="left:{k/6*100}%">{k}万</span>' for k in range(7))
        dots = []
        for n, v, (x, y) in zip(SAMPLES, values, points, strict=True):
            title = f"{n:,} 轮 · {v:.5f}"
            link = a.url(video(n))
            tag = "a" if link else "span"
            attr = f'href="{link}" data-play' if link else 'tabindex="0"'
            action = "播放训练实录" if link else "训练实录未归档"
            side = "right" if x > 74 else "left" if x < 20 else ""
            dots.append(f'<{tag} {attr} style="left:{x}%;top:{y}%" class="dot {side}" '
                        f'aria-label="{title}，{action}"><span>{title}</span></{tag}>')
        plots.append(f'<div class="plot" id="plot{j}" aria-label="{label}"><p>{label} · {direction}</p>'
                     f'<div class="grid">{grid}<svg viewBox="0 0 100 100" preserveAspectRatio="none" '
                     f'aria-hidden="true"><polygon points="{line} 100,100 1.667,100"/>'
                     f'<polyline points="{line}" vector-effect="non-scaling-stroke"/></svg>'
                     f'{"".join(dots)}</div></div>')
    rows = []
    for n in SAMPLES:
        r = a.samples[n]
        rows.append([a.link(evaluation(r)+"/summary.json", f"{n:,}"),
                     *[f"{r[k]*factor:.5f}" for k, _, factor, _ in FIELDS],
                     str(r["failed"]), a.link(video(n), "播放实录")])
    return ('<div class="card"><div class="tabs" role="group" aria-label="切换曲线">' + "".join(tabs)
            + '</div>' + "".join(plots)
            + '<p>悬停或用键盘聚焦圆点查看数值，点击播放该轮训练实录。横轴为累计训练轮次。</p>'
            + '<details><summary>查看 17 个轮次的数值、摘要与实录</summary>'
            + table("固定 64 段抽样", ["轮次", "回报", "身体误差 cm", "关节误差 rad", "8 步误差", "失败", "训练实录"], rows)
            + '</details></div>')


def movies(a):
    tiles, fingerprint = [], None
    for n in STAGES:
        movie = None
        for row in (a.full.get(n), a.samples[n]):
            if row and row.get("video_suite_sha256") and a.matches_sample(row):
                path = evaluation(row) + "/clip.mp4"
                if a.url(path) and SHA.fullmatch(row["video_suite_sha256"]):
                    fingerprint = fingerprint or row["video_suite_sha256"]
                    if row["video_suite_sha256"] == fingerprint:
                        movie = path
                        break
        poster = a.url(movie + ".jpg") if movie else ""
        cover = f'<img loading="lazy" src="{poster}" alt="">' if poster else ""
        if movie:
            player = (f'<a class="preview" data-play href="{a.url(movie)}" '
                      f'aria-label="第 {n:,} 轮，播放固定四动作对照">{cover}<span>▶ 播放对照</span></a>')
        else:
            player = '<span class="preview">对照录像待核验</span>'
        tiles.append(f'<div>{player}<div class="between"><b>{n:,} 轮</b>{a.link(video(n), "训练实录")}</div></div>')
    return '<div class="tiles">' + "".join(tiles) + '</div>'


def models(a):
    if not a.winner:
        return f'<div class="note"><strong>全量选优待核验</strong>　{a.problem}抽样峰值不参与全量排名。</div>'
    winner = a.winner
    folder = evaluation(winner)
    base = folder + "/export/"
    links = [a.link("best/" + winner["dataset_sha256"] + ".json", "选优索引")]
    snap = folder + "/snapshot.pt"
    links.append(a.link(snap if a.url(snap) else "snapshots/"+winner["snapshot"], "入选快照"))
    if a.url(base+"contract.json"):
        contract = read(a.root/base/"contract.json")
        if (contract.get("snapshot_sha256") == winner["snapshot_sha256"]
                and contract.get("evaluation_id") == winner["evaluation_id"]):
            links.append(a.link(base+"contract.json", "导出校验记录"))
            for name in ("actor.pt", "critic.pt", "world_model.pt", "policy.onnx", "policy.pt"):
                rel = base+name
                if a.url(rel) and digest(a.root/rel) == contract.get("sha256", {}).get(name):
                    links.append(a.link(rel, name))
            for name, text in (("replay.json", "原生回放结果"), ("replay.mp4", "播放原生回放")):
                if a.url(folder+"/"+name):
                    links.append(a.link(folder+"/"+name, text))
    return (f'<div class="note good"><strong>全量选优已核验 · {winner["step"]:,} 轮</strong>'
            f'<p>成功率 {winner["success_rate"]:.4%}，失败 {winner["failed"]:,} 段，'
            f'归一化回报 {winner["normalized_return"]:.6f}。</p>'
            f'<div class="links">{"".join(links)}</div><small>仅列出可核对来源的模型文件。'
            f'快照 SHA-256　{winner["snapshot_sha256"]}</small></div>')


def alternatives(a):
    """将回报峰值和按成功率选优的结论分别呈现。"""
    if not a.winner:
        return ""
    peak = max(a.full.values(), key=lambda row: row["normalized_return"])
    note = (f'四个候选中最高全量回报为 {peak["normalized_return"]:.6f}，'
            f'来自第 {peak["step"]:,} 轮，失败 {peak["failed"]:,} 段。')
    links = []
    if peak is not a.winner:
        note += f'按成功率优先的规则，正式入选第 {a.winner["step"]:,} 轮。'
    for row, label in ((a.winner, "入选模型"), (peak, "最高回报")):
        if row is peak and label == "最高回报" and peak is a.winner:
            continue
        name = f'G1-{row["step"]}-推理包.zip'
        folder = evaluation(row)
        if a.url(name) and a.url(name + ".sha256") and a.url(folder + "/export/contract.json"):
            contract = read(a.root / folder / "export/contract.json")
            if (contract.get("evaluation_id") == row["evaluation_id"]
                    and contract.get("snapshot_sha256") == row["snapshot_sha256"]
                    and digest(a.root / name) == (a.root / (name + ".sha256")).read_text("utf8").strip()):
                links.append(a.link(name, f'{label} · {row["step"]:,} 轮推理包'))
                if row is not a.winner and a.url(folder + "/replay.mp4"):
                    links.append(a.link(folder + "/replay.mp4", "播放最高回报模型的原生回放"))
    for rel, title in (("full-40000-60000.csv", "40,000 与 60,000 轮失败变化"),
                       ("full-audit.json", "四轮统计明细")):
        if a.url(rel):
            links.append(a.link(rel, title))
    return f'<p>{note}</p><div class="links">{"".join(links)}</div>'


def full_table(a):
    rows = []
    for n in FULL:
        r = a.full.get(n)
        if not r or not all(valid_number(r.get(k)) for k in
                            ("clips", "failed", "normalized_return", "success_rate", "body_pos", "joint_pos")):
            rows.append([f"{n:,}", "待核验" if r else "待归档", *(["—"] * 8)])
            continue
        label = f"{n:,}" + (" · 入选" if r is a.winner else "")
        rows.append([a.link(evaluation(r)+"/summary.json", label), f'{r["clips"]:,}',
                     f'{r["success_rate"]:.4%}', f'{r["failed"]:,}', f'{r["normalized_return"]:.6f}',
                     f'{100*r["body_pos"]:.3f}', f'{r["joint_pos"]:.4f}',
                     f'{r["wm_mse8"]:.6f}' if valid_number(r.get("wm_mse8")) else "—",
                     a.link(f"full-failures-{n}.csv", "失败清单"),
                     a.link(evaluation(r)+"/clip.mp4", "播放对照")])
    return table("BONES-SEED 全量无扰动评测",
                 ["轮次", "动作数", "成功率", "失败", "回报", "身体误差 cm", "关节误差 rad",
                  "世界模型误差", "逐段明细", "独立录像"], rows)


def diagnostics(a):
    unseen = []
    for (n, mode), r in sorted(a.unseen.items()):
        label = "无扰动" if mode == "clean" else f'+Y {r["push_speed"]:g} m/s'
        unseen.append([a.link(evaluation(r)+"/summary.json", f"{n:,}"), label, str(r["pushed"]),
                       f'{r["clips"]-r["failed"]} / {r["clips"]}', f'{r["normalized_return"]:.5f}',
                       f'{100*r["body_pos"]:.2f}', a.link(evaluation(r)+"/clip.mp4", "播放")])
    held = table("LAFAN1 未见动作", ["轮次", "条件", "实际受扰", "成功段数", "回报", "身体误差 cm", "录像"], unseen)
    rows = []
    for n, solver in sorted({(n, solver) for n, solver, _ in a.static}, key=lambda p: (-p[1], p[0])):
        c = a.static.get((n, solver, "control"))
        p = a.static.get((n, solver, "push"))
        base = f"extra-eval/static/it{n:07d}-solver{solver}"
        rows.append([f"{n:,}", str(solver),
                     a.link(base+"-control.json", f'{c["pre_speed_median"]:.3f}') if c else "—",
                     f'{c["displacement_median_m"]:.3f}' if c else "—",
                     f'{c["fell"]} / 40' if c else "—",
                     a.link(base+"-push.json", f'{p["settled"]} / 40') if p else "—",
                     f'{p["fell"]} / 40' if p else "—"])
    hold = table("静态 T 姿态保持与水平推扰", ["轮次", "求解上限", "静态速度 m/s", "净位移 m", "无扰跌倒", "受扰恢复", "受扰跌倒"], rows)
    start, end = (a.static.get((n, 20, "control")) for n in (40000, 60000))
    note = ""
    if start and end:
        note = (f'<p class="note">相同求解上限 20 下，静态无扰动的净位移中位数从第 40,000 轮的 '
                f'{start["displacement_median_m"]:.3f} 米变为第 60,000 轮的 '
                f'{end["displacement_median_m"]:.3f} 米。单看是否跌倒会漏掉持续漂移。</p>')
    return ((held if unseen else "<p>未见集结果待归档。</p>")
            + '<p>未见动作与训练库分开核验。动态推扰在中点或第 150 步中较早的一步，沿世界坐标 +Y 增加根部速度。'
            '两种条件下的失败片段可能不同。</p>' + (hold if rows else "<p>静态测试待归档。</p>")
            + note + '<p>静态测试用同一姿态模拟 12 秒。无扰动组展示第 2 至 3 秒速度中位数、全程水平净位移中位数和跌倒数。'
            '推扰组在第 3 秒施加 5 档速度、8 个方向的扰动。恢复要求未跌倒，且至结束时速度保持低于 0.1 m/s，'
            '关节角均方根误差低于推前基准加 0.03 弧度。求解上限 10 的结果仅用于敏感性分析。</p>')


STYLE = """
*{box-sizing:border-box}
:root{color-scheme:light;--ink:#142f3b;--muted:#465e68;--line:#d7e3e5;--teal:#00695e;--paper:#f4f7f7}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
a{color:var(--teal);text-underline-offset:4px;text-decoration-thickness:1px}
a:hover{text-decoration-thickness:2px}
p,.muted,small{color:var(--muted)}
p{margin:.7rem 0 1rem}
small{display:block;overflow-wrap:anywhere;font-size:.84rem}
a:focus-visible,button:focus-visible,summary:focus-visible,[tabindex]:focus-visible{outline:3px solid #ce5d00;outline-offset:3px}
.skip{position:absolute;top:-9em;left:4px;padding:.5em;background:white;z-index:3}.skip:focus{top:4px}
.wrap{max-width:1160px;padding:0 clamp(16px,4vw,50px);margin:auto}
header{background:#102f3b;color:white;padding:30px 0 36px;border-bottom:5px solid #36bfab}
.between{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header .between{font-size:.85rem;color:#a3eadb;letter-spacing:.09em}
h1,h2,h3{line-height:1.25;margin:0;font-weight:730}
h1{font-size:clamp(1.8rem,4.8vw,3.45rem);letter-spacing:-.04em;margin:24px 0 10px}
header p{color:#dcebef;max-width:48rem}
.stats,.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px}
.stats{margin-top:27px}
.stats div{padding-top:12px;border-top:1px solid #4a6672;color:#c2dbdf;font-size:.9rem}
.stats strong{display:block;color:white;font-size:clamp(1.2rem,2vw,1.7rem);font-weight:620}
nav{background:white;border-bottom:1px solid var(--line)}
nav .wrap{display:flex;flex-wrap:wrap;gap:0 1.4rem}
nav a{padding:13px 0;text-decoration:none;font-weight:650;font-size:.94rem}
nav a:hover{text-decoration:underline}
section{margin-top:46px;scroll-margin-top:1rem}
h2{font-size:clamp(1.3rem,2.6vw,1.85rem);letter-spacing:-.03em;margin-bottom:14px}
h2 span{display:inline-block;font-size:.8em;letter-spacing:0;color:var(--teal);margin-right:14px}
.card,.scroll{background:white;border:1px solid var(--line);border-radius:14px}
.card{padding:clamp(14px,2.5vw,26px)}
.card p{font-size:.9rem}
summary{cursor:pointer;color:var(--teal);font-weight:650;padding:.45rem 0}
.tabs{display:none;gap:.5rem;flex-wrap:wrap}
.js .tabs,.links{display:flex;gap:.5rem;flex-wrap:wrap}
button,.links a{background:white;color:var(--teal);padding:8px 14px;cursor:pointer;font:inherit;border-radius:8px;border:1px solid #98bcb9;font-size:.94rem}
button:hover,.links a:hover{background:#e5f7f1}
button[aria-pressed=true]{color:white;border-color:var(--teal);background:var(--teal)}
.grid{position:relative;height:clamp(210px,28vw,325px);margin:34px 18px 51px 55px}
.tick{position:absolute;width:100%;border-top:1px dashed #c9d8db}
.tick span,.xlabel{position:absolute;font-size:.8rem;color:var(--muted);white-space:nowrap}
.tick span{right:calc(100% + 10px);transform:translateY(-50%)}
.xlabel{top:calc(100% + 10px);transform:translateX(-50%)}
.grid svg{position:absolute;width:100%;height:100%;overflow:visible}
polygon{fill:#089681;fill-opacity:.09}
polyline{fill:none;stroke:var(--teal);stroke-width:2.5;stroke-linejoin:round}
.dot{display:grid;place-items:center;position:absolute;transform:translate(-50%,-50%);width:26px;height:26px;border-radius:50%}
.dot:before{content:"";background:var(--teal);width:9px;height:9px;border-radius:50%;border:2px solid white;box-shadow:0 0 0 1px var(--teal)}
.dot span{position:absolute;bottom:110%;white-space:nowrap;background:#102f3b;color:white;font-size:.9rem;border-radius:6px;padding:4px 10px;display:none}
.dot.left span{left:-18px}.dot.right span{right:0}
.dot:is(:hover,:focus) span{display:block}.dot:is(:hover,:focus){z-index:2}
.dot:is(:hover,:focus):before{background:#bd4800;width:13px;height:13px}
.scroll{margin:16px 0;overflow-x:auto}
table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap;font-size:.94rem}
caption{text-align:left;padding:14px 18px 8px;font-weight:bold;font-size:1.02rem}
th,td{padding:11px 15px;border-bottom:1px solid #e0e9ea}
thead th{background:#f1f6f6;color:#344f59;font-weight:600}
th:first-child{text-align:left;position:sticky;left:0;background:#f3f8f8}
tbody tr:last-child>*{border-bottom:none}tbody tr:hover{background:#eefaf8}
.note{padding:17px 20px;border-radius:0 12px 12px 0;background:#fff1dc;border-left:4px solid #a55812;color:#75410c;margin:17px 0}
.good{background:#ddf5eb;border-color:var(--teal);color:#00564f}
.links{margin:12px 0}.links a{text-decoration:none}
.preview{display:grid;place-items:center;position:relative;aspect-ratio:16/9;background:#173e48;border-radius:12px;overflow:hidden;color:white;font-size:.9rem}
.preview img{position:absolute;width:100%;height:100%;object-fit:cover}
.preview span{position:absolute;bottom:9px;left:9px;padding:3px 10px;background:#082632e8;border-radius:6px}
.preview:hover span{background:var(--teal)}
.tiles .between{font-size:.9rem;margin:8px 0}
footer{border-top:1px solid var(--line);padding:16px 0 36px;margin-top:40px}
dialog{border:0;border-radius:14px;background:#102f3b;color:white;width:min(94vw,1040px);padding:14px}
dialog::backdrop{background:#001921cc}dialog video{width:100%;max-height:74vh;display:block;background:black;margin-top:12px}
@media(max-width:820px){.stats,.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:620px){
body{font-size:15px}header{padding:20px 0}section{margin-top:32px}
header .between{font-size:.75rem;letter-spacing:0}
nav .wrap{gap:0 .48rem;justify-content:space-between}nav a{padding:11px 0;font-size:.82rem}
.card{padding:12px}.tabs button{flex:1 0 45%;padding:8px 4px;font-size:.85rem}
.grid{margin:46px 14px 45px 42px}
.grid .dot{width:14px;height:24px}.tick span,.xlabel{font-size:.73rem}
.dot:before{width:6px;height:6px;border-width:1px}
.dot span{font-size:.8rem;padding:5px 6px}
.tick span{right:calc(100% + 6px)}
.dot.left span{left:-34px}
.tiles .between{font-size:.83rem;gap:5px}.preview span{font-size:.82rem}
th,td{padding:10px 12px}.note{padding:14px}
}
@media(max-width:380px){.tiles{grid-template-columns:1fr}}
@media print{header{background:white}header,header p,header .stats div,header .stats strong,header .between{color:#132e39}
nav,.tabs,dialog{display:none!important}.plot[hidden]{display:block}.plot,.scroll,.tiles{break-inside:avoid}
.grid{height:175px}.scroll{overflow:visible}th,td{font-size:10px;padding:5px}.links a{padding:2px}}
"""

SCRIPT = """
const buttons = document.querySelectorAll('.tabs button');
function choose(b) {
  for (const tab of buttons) {
    const show = tab === b;
    tab.setAttribute('aria-pressed', String(show));
    document.getElementById(tab.getAttribute('aria-controls')).hidden = !show;
  }
}
for (const tab of buttons) tab.addEventListener('click', () => choose(tab));
choose(buttons[0]);
document.documentElement.classList.add('js');
const dialog = document.querySelector('dialog');
const media = dialog.querySelector('video');
if (typeof dialog.showModal === 'function') {
  document.addEventListener('click', e => {
    const link = e.target.closest('a[data-play]');
    if (!link || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    const path = link.getAttribute('href');
    const step = path.match(/it(\\d+)/);
    const label = path.includes('replay.') ? '原生回放' :
                  path.startsWith('videos/') ? '训练实录' : '独立评测';
    dialog.querySelector('strong').textContent = label + (step ? ' · 第 ' + Number(step[1]).toLocaleString('zh-CN') + ' 轮' : '');
    media.src = path;
    dialog.showModal();
    media.play().catch(() => {});
  });
  dialog.addEventListener('close', () => { media.pause(); media.removeAttribute('src'); media.load(); });
}
"""


def render(root):
    a = Archive(root)
    local = a.cfg["local"]
    last = a.stages[-1]
    cum = last["cumulative"]
    price = last.get("price_per_machine_hour")
    money = f'¥{cum["cost"]:.2f}' if price is not None and cum.get("cost") is not None else "未计价"
    basis = (f"按四卡整机每小时 {price:.6f} 元均匀折算，实际扣费以账单为准。"
             if price is not None else "归档无整机费率，未估算费用。")
    stats = [("训练循环用时", duration(cum["seconds"])), ("累计 GPU 小时", f'{cum["gpu_hours"]:.3f}'),
             ("平均环境步 / 秒", f'{cum["env_steps_per_s"]:,.0f}'), ("训练费用估算", money)]
    highlights = "".join(f"<div>{k}<strong>{v}</strong></div>" for k, v in stats)
    peak = max(a.samples.values(), key=lambda r: r["normalized_return"])
    end = a.samples[60000]
    change = end["normalized_return"] - peak["normalized_return"]
    headline = "后期跟踪精度下降" if change < 0 and end["body_pos"] > peak["body_pos"] else "峰值与末轮对比"
    budget = []
    for s in a.stages:
        t = s["stage_time"]
        budget.append([a.link(f'stage-{t["end"]}.json', f'{t["start"]:,} – {t["end"]:,}'),
                       duration(t["seconds"]), f'{t["iter_s"]:.4f}', f'{t["gpu_hours"]:.3f}',
                       f'{t["cost"]:.2f}' if t.get("cost") is not None else "—"])
    status = ""
    exit_path = a.root / "train-01.log.exit"
    if exit_path.is_file() and exit_path.read_text(encoding="utf8").strip() != "0":
        status = ('<p class="note">训练日志已记录末轮数据，启动器最终以非零状态退出。'
                  '请结合故障记录核对训练结束和进程退出的时间。'
                  + a.link("train-01.log.gz", "训练日志") + '</p>')
    time_table = table("分阶段训练循环统计", ["累计轮次区间", "阶段用时", "秒 / 轮", "GPU 小时", "估算元"], budget)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>宇树 G1 · 60,000 轮全身动作跟踪实验</title><style>{STYLE}</style></head>
<body><a class="skip" href="#main">跳至实验结果</a>
<header><div class="wrap"><div class="between"><b>SuperMimic　/　Unitree G1</b><span>单次实验　·　离线归档</span></div>
<h1>宇树 G1 全身动作跟踪</h1>
<p>BONES-SEED 全量训练　·　29 自由度　·　4 张 L40　·　8,192 个并行环境　·　累计 60,000 轮</p>
<div class="stats">{highlights}</div></div></header>
<nav aria-label="报告目录"><div class="wrap">
<a href="#main">训练轨迹</a><a href="#full">全量与模型</a><a href="#video">录像对照</a>
<a href="#tests">未见与推扰</a><a href="#cost">时间与费用</a></div></nav>
<main class="wrap" id="main">
<section><h2><span>01</span>固定抽样 · {headline}</h2>
<p>同一条训练轨迹共测量 17 次，每次使用相同的 64 段训练动作，关闭探索噪声与扰动。
第 <b>{peak['step']:,}</b> 轮的抽样回报最高，为 <b>{peak['normalized_return']:.5f}</b>。
末轮为 <b>{end['normalized_return']:.5f}</b>，相对峰值变化 {change:+.5f}。
身体误差从 {peak['body_pos']*100:.2f} 厘米变为 {end['body_pos']*100:.2f} 厘米，
末轮完成 {64-end['failed']} / 64 段。</p>
{chart(a)}
<p>身体误差为水平位置与偏航对齐后的刚体位置误差均值，关节误差为 29 个关节角误差向量的二范数。
世界模型误差按有效的 8 步窗口统计，比较末步状态的加权均方误差。手机上可展开数值表，左右滑动查看各列。</p></section>
<section id="full"><h2><span>02</span>全量覆盖与模型选择</h2>
<p>每次全量评测覆盖 129,543 段训练动作。每段从首帧开始，只计第一次尝试。回报按完整动作的最高可得奖励归一化，
再对各段等权平均。论文使用 129,514 段，两个集合相差 29 段，失败数只宜作参考。</p>
{models(a)}{alternatives(a)}{full_table(a)}
<p>四份无扰动全量结果按成功率、回报从高到低排序，再按身体与关节误差从低到高打破平局。
报告同时核对训练库检查标志、同轮模型指纹、最佳索引与实际入选快照。</p></section>
<section id="video"><h2><span>03</span>四个里程碑的固定动作对照</h2>
<p>行走、慢跑、跳跃、街舞各 4 秒。独立对照展示参考与策略的首次尝试，失败后两侧定格。训练实录保留采样过程中的探索噪声和重置。</p>
{movies(a)}</section>
<section id="tests"><h2><span>04</span>未见动作、静态保持与推扰</h2>
<p>以下测试独立于训练库选优。动态跟踪和静态姿态保持分别报告。</p>{diagnostics(a)}</section>
<section id="cost"><h2><span>05</span>训练时间与费用</h2>{time_table}{status}
<p>时间按训练循环日志边界计算。每卡 2,048 个环境，四张卡同时运行一小时计 4 GPU 小时。
{basis}与训练重叠的评测时间只计一次，启动前的准备和结束后单独的评测均未计入。</p></section>
<footer><small>运行目录　{escape(a.run)}　·　{a.link("run_config.json","查看运行配置")}</small>
<small>运行版本　{escape(local['launcher_sha'] or '未记录')}</small>
<small>动作库 SHA-256　{escape(local['motion_sha256'])}</small>
<small>固定抽样 SHA-256　{end['dataset_sha256']}</small>
<small>请保留归档的相对目录结构。报告无需联网，点击表格内轮次可查看原始摘要。</small></footer>
</main>
<dialog aria-labelledby="video-title"><form method="dialog" class="between">
<strong id="video-title">录像</strong><button>关闭</button></form>
<video controls playsinline preload="none" aria-labelledby="video-title"></video></dialog>
<script>{SCRIPT}</script></body></html>"""


def generate(root, output):
    root, output = Path(root).resolve(strict=True), Path(output)
    require(output.parent.resolve(strict=True) == root and output.suffix.lower() == ".html",
            "输出必须为归档根目录内的 HTML 文件，确保相对链接可用")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"拒绝覆盖已有报告 {output}")
    content = render(root)
    # A same-directory hard link publishes a complete file without replacing
    # an existing result, including a competing writer's result.
    with tempfile.NamedTemporaryFile(dir=root, delete=False, suffix=".tmp") as f:
        tmp = Path(f.name)
        try:
            f.write(content.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.link(tmp, output)
        finally:
            f.close()
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path, help="单次运行的本地归档目录")
    cli.add_argument("--output", type=Path, required=True, help="归档根目录中的新 HTML 文件")
    args = cli.parse_args()
    generate(args.run, args.output)
    print(f"已生成 {args.output}")
