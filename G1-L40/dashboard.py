"""Read-only Unitree G1 training dashboard. Forward localhost:6010 over SSH."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from resources_g1 import sample
from schedule_g1 import STAGES


FIELDS = frozenset((
    "step total_steps progress elapsed_s eta_s iter_s fps reward episode_length "
    "policy_reward wm_loss value_loss grad_norm policy_loss lr wm_lr body_pos "
    "joint_pos gpu_gib success_rate failed normalized_return cpu_percent ram_gib "
    "ram_total_gib disk_free_gib disk_total_gib state_free_gib critic_lr "
    "wm_grad_norm critic_grad_norm gpu_hours global_fps ram_percent stage "
    "overall_progress overall_eta_s"
).split()) | {f"{name}_{field}" for name in ("disk", "root_disk", "shm")
              for field in ("total_gib", "used_gib", "free_gib", "percent")}
GPU_FIELD = re.compile(r"gpu[0-9]+_(?:util|mem_gib|mem_percent|peak_gib|total_gib|temp_c|power_w)")


def finite(value):
    return type(value) in (int, float) and abs(value) < 1e100 and math.isfinite(value)


def read_log(path):
    """Ignore unfinished appends and sample long runs while retaining the tail."""
    points, name = [], ""
    stride = 1
    count, last = 0, None
    with path.open("rb") as log:
        for line in log:
            try:
                entry = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(entry, dict) or entry.get("robot") != "G1":
                continue
            point = {k: v for k, v in entry.items()
                     if (k in FIELDS or GPU_FIELD.fullmatch(k)) and finite(v)}
            if "step" not in point:
                continue
            if isinstance(entry.get("run"), str):
                name = entry["run"][:150]
            if count % stride == 0:
                points.append(point)
                if len(points) >= 2400:
                    points = points[::2]
                    stride *= 2
            count += 1
            last = point
    if count and (count - 1) % stride:
        points.append(last)
    return name, points, count


@lru_cache(maxsize=12)
def _log_at(path, mtime_ns, size):
    # Avoid re-parsing finished runs on each dashboard refresh.
    return read_log(path)


def safe_file(root, path):
    try:
        return path.resolve(strict=True) == path and path.is_relative_to(root) and path.is_file()
    except (OSError, RuntimeError):
        return False


def index_video(root, file, videos, kind):
    if not safe_file(root, file):
        return None
    url = "/video/" + hashlib.sha256(str(file).encode()).hexdigest()
    videos[url] = file
    return {"name": file.name, "url": url, "kind": kind}


def metadata(root, path):
    if safe_file(root, path):
        try:
            if path.stat().st_size <= 1024 * 1024:
                data = json.loads(path.read_bytes())
                if isinstance(data, dict):
                    return data
        except (OSError, ValueError, RecursionError):
            pass
    return {}


def evaluations(root, folder, videos):
    """Only publish summary scalars and two known videos. Do not expose raw logs."""
    reports, best = [], {}
    for path in (folder / "best").glob("*.json"):
        if re.fullmatch(r"[a-f0-9]{64}", path.stem):
            best[path.stem] = metadata(root, path).get("evaluation_id")
    for path in (folder / "evaluations").glob("*/summary.json"):
        data = metadata(root, path)
        if not finite(data.get("step")) or data.get("robot", "G1") != "G1":
            continue
        if data.get("split") not in ("full", "unseen", "validation", "sample"):
            continue
        if data.get("mode") not in ("clean", "push"):
            continue
        report = {k: data[k] for k in ("step", "clips", "failed", "normalized_return", "push_speed", "pushed",
                                      "body_pos", "joint_pos", "wm_mse8", "wm_windows") if finite(data.get(k))}
        rate = data.get("success_rate")
        if finite(rate) and 0 <= rate <= 1:
            report["success_rate"] = 100 * rate  # Reports store a fraction, logs a percent.
        snap = data.get("snapshot")
        digest = data.get("dataset_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            digest = ""
        verified = (data["mode"] == "clean" and data["split"] == "full"
                    and data.get("training_list_checked") is True and bool(digest))
        current = verified and best.get(digest) == path.parent.name
        report.update(id=path.parent.name, split=data["split"], mode=data["mode"],
                      dataset=digest[:12], current_best=current, verified=verified,
                      snapshot=Path(snap).name if isinstance(snap, str) else "",
                      best=verified and data.get("best") is True, modified=int(path.stat().st_mtime), videos=[])
        for name, kind in (("clip.mp4", "evaluation"), ("replay.mp4", "replay")):
            clip = index_video(root, path.with_name(name), videos, kind)
            if clip:
                report["videos"].append(clip)
        reports.append(report)
    return sorted(reports, key=lambda r: (r["modified"], r["id"]), reverse=True)


def checkpoints(root, folder, reports):
    """Stat weight files without deserializing arbitrary model or optimizer state."""
    files = []
    paths = [(folder / k, t, None) for k, t in (
        ("actor.pt", "策略权重"), ("critic.pt", "价值网络"), ("world_model.pt", "世界模型"))]
    paths.extend((p, "ONNX 导出", None) for p in folder.glob("*.onnx"))
    latest = metadata(root, folder / "latest.json")
    for p in (folder / "snapshots").glob("it*.pt"):
        match = re.fullmatch(r"it([0-9]{1,15})[.]pt", p.name)
        if match:
            step = int(match[1])
            current = latest.get("iteration") == step and latest.get("path") == "snapshots/" + p.name
            paths.append((p, "最新快照" if current else "评测快照", step))
    for report in reports:
        base = folder / "evaluations" / report["id"]
        kind = "当前最佳" if report["current_best"] else "历史最佳" if report["best"] else "评测快照"
        paths.append((base / "snapshot.pt", kind, report["step"]))
        for name in ("policy.pt", "policy.onnx"):
            paths.append((base / "export" / name, "策略导出", report["step"]))
    for path, kind, step in paths:
        if not safe_file(root, path):
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        files.append({"name": path.relative_to(folder).as_posix(), "step": step, "kind": kind,
                      "size": stat.st_size, "modified": int(stat.st_mtime)})
    return sorted(files, key=lambda f: (f["modified"], f["name"]), reverse=True)


def recovery(root, folder):
    """Read only the configured state root, never a location chosen by a log file."""
    pointer = metadata(root, folder / "recovery.json")
    step = pointer.get("iteration")
    if type(step) is not int or step < 0:
        return None
    result = {"step": step, "status": "仅有索引，未核对状态文件"}
    default = f"/dev/shm/supermimic-{os.getuid()}" if hasattr(os, "getuid") else folder / "state"
    base = Path(os.environ.get("STATE_DIR") or default).expanduser().resolve()
    state = base / folder.name / f"it{step:07d}"
    if pointer.get("path") != str(state):
        return result
    manifest = metadata(base, state / "manifest.json")
    files = manifest.get("files")
    if (manifest.get("format") != "supermimic-g1-a6ae3e2-v2" or manifest.get("iteration") != step
            or manifest.get("run") != str(folder) or not isinstance(files, dict) or len(files) < 2):
        return result
    names = {"shared.pt"} | {f"rank-{i}.pt" for i in range(len(files) - 1)}
    result["status"] = "状态分片缺失或大小不符"
    if set(files) != names:
        return result
    try:
        for k, value in files.items():
            path = state / k
            if (not safe_file(base, path) or not isinstance(value, dict)
                    or path.stat().st_size != value.get("size")):
                return result
    except OSError:
        return result
    result.update(status="分片齐全，未校验哈希", size=sum(v["size"] for v in files.values()))
    return result


def scan(root):
    runs, videos = [], {}
    for log in root.glob("*/*/metrics.jsonl"):
        if not safe_file(root, log):
            continue
        try:
            stat = log.stat()
            name, rows, count = _log_at(log, stat.st_mtime_ns, stat.st_size)
            if not rows:
                continue
            folder = log.parent
            clips = []
            for file in sorted((folder / "videos").glob("*.mp4"), reverse=True):
                clip = index_video(root, file, videos, "training")
                if clip:
                    clips.append(clip)
            reports = evaluations(root, folder, videos)
            runs.append(dict(id=folder.relative_to(root).as_posix(), robot="G1",
                             name=name or folder.name, modified=int(stat.st_mtime),
                             evaluations=reports, checkpoints=checkpoints(root, folder, reports),
                             recovery=recovery(root, folder),
                             rows=rows, count=count, clips=clips))
        except OSError:
            continue
    return sorted(runs, key=lambda r: -r["modified"]), videos


class Dashboard(BaseHTTPRequestHandler):
    def send_headers(self, size, mime, status=200, content_range=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
        if mime == "video/mp4":
            self.send_header("Accept-Ranges", "bytes")
        if content_range:
            self.send_header("Content-Range", content_range)
        self.end_headers()

    def do_GET(self):
        if self.headers.get("Host", "").split(":")[0] not in ("localhost", "127.0.0.1"):
            return self.send_error(403)
        try:
            route = urlsplit(self.path).path
        except ValueError:
            return self.send_error(400)
        try:
            if route == "/":
                data = PAGE.encode()
                self.send_headers(len(data), "text/html; charset=utf-8")
            elif route == "/api/runs":
                runs, self.server.videos = scan(self.server.root)
                data = json.dumps(runs, allow_nan=False).encode()
                self.send_headers(len(data), "application/json")
            elif route == "/api/resources":
                data = json.dumps(sample(), allow_nan=False).encode()
                self.send_headers(len(data), "application/json")
            elif route == "/api/previews":
                preview = self.server.root / "previews" / "G1.mp4"
                data = json.dumps(["G1"] if safe_file(self.server.root, preview) else []).encode()
                self.send_headers(len(data), "application/json")
            else:
                file = self.server.videos.get(route)
                if route == "/previews/G1.mp4":
                    file = self.server.root / route[1:]
                if file and safe_file(self.server.root, file):
                    return self.video(file)
                return self.send_error(404)
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except OSError:
            self.send_error(404)

    def video(self, path):
        size = path.stat().st_size
        start, end = 0, size - 1
        content_range = None
        if "Range" in self.headers:
            match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", self.headers["Range"])
            if match and any(match.groups()):
                a, b = match.groups()
                start = int(a) if a else max(0, size - int(b))
                if a and b:
                    end = min(end, int(b))
            else:
                start = size
            if start > end:
                return self.send_headers(0, "video/mp4", 416, f"bytes */{size}")
            content_range = f"bytes {start}-{end}/{size}"
        remaining = end - start + 1
        with path.open("rb") as stream:
            stream.seek(start)
            self.send_headers(remaining, "video/mp4", 206 if content_range else 200, content_range)
            while remaining:
                buf = stream.read(min(remaining, 256 * 1024))
                if not buf:
                    break
                self.wfile.write(buf)
                remaining -= len(buf)


PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>宇树 G1 · SuperMimic 训练监控</title>
<style>
*{box-sizing:border-box}
[hidden]{display:none!important}
body{--ink:#057669;--compare:#6157ba;--muted:#546a7b;--line:#dbe5ea;margin:0;background:#f4f7f9;color:#142e42;font:14px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main,header{width:min(1420px,94%);margin:auto}
header,.row,.pair,.bar,nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{padding:22px 0 18px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(21px,3vw,27px);letter-spacing:-.5px}
h2{font-size:17px}
h3,label{font-size:14px;font-weight:600}
small,p,#status,.muted{color:var(--muted);font-size:13px}
.brand{color:var(--ink);font-size:12px;letter-spacing:2px;font-weight:750}
select,a,button{padding:8px 12px;border:1px solid var(--line);background:white;color:inherit;font:inherit;border-radius:8px;cursor:pointer;text-decoration:none}
a,button[aria-pressed=true]{background:#142f40;color:white}
a:hover,select:hover,button:hover{border-color:var(--ink)}
select{max-width:100%;min-width:0;flex:1;overflow:hidden;text-overflow:ellipsis}
select:disabled{cursor:default}
.bar,article,.sheet,.live{background:white;border:1px solid var(--line);border-radius:12px;padding:16px;min-width:0}
.bar .pair{min-width:0;flex:1 1 410px}
.bar label:before,.legend span:before{content:"";display:inline-block;width:9px;height:9px;margin-right:6px;border-radius:50%;background:var(--ink)}
.bar .pair:nth-child(2) label:before,.legend span:nth-child(2):before{background:var(--compare)}
section,.live{margin-bottom:15px}
#message{margin:8px 0 12px;overflow-wrap:anywhere}
#empty{padding:20px 0 4px}
#plan{margin-top:16px}
#stages{list-style:none;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(228px,100%),1fr));gap:10px;padding:0;margin:8px 0 0}
#stages li{background:white;border:1px solid var(--line);border-radius:10px;padding:12px 14px}
#stages b{font-size:17px}
#stages li[data-phase="current"]{border-color:var(--ink);background:#f2fbf8}
#stages li[data-phase="reached"] small,#stages li[data-phase="current"] small{color:var(--ink);font-weight:600}
#progress{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,2fr);gap:12px}
.progress{background:#104940;color:white;border:0;display:flex;justify-content:center;flex-direction:column;gap:6px}
.progress p,.progress small{color:#d5faf5}
.progress strong{font-size:24px}
.track{height:6px;border-radius:10px;background:#e8eff2;overflow:hidden}
.track span{display:block;height:100%;background:var(--ink);border-radius:10px}
.progress .track{height:8px;background:#32665e}
.progress .track span{background:#87e6c4}
.cards,.plots,.hardware{display:grid;gap:12px;grid-template-columns:repeat(3,minmax(0,1fr))}
.cards article{padding:11px 14px}
.cards strong{display:block;font-size:clamp(17px,1.5vw,22px);overflow-wrap:anywhere}
.live>summary{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.live>summary:after{content:"展开 ＋";margin-left:auto;color:var(--ink);font-weight:500;font-size:13px}
.live[open]>summary:after{content:"收起 −"}
.live summary small{font-weight:400}
.hardware{grid-template-columns:repeat(auto-fit,minmax(min(230px,100%),1fr));margin-top:12px}
.hardware>div{background:#f4f8fa;padding:10px 14px;border-radius:8px}
.hardware .track{margin:6px 0}
.hardware p{font-size:12px}
#host>div{background:transparent;border:1px solid var(--line)}
#host{grid-template-columns:repeat(auto-fit,minmax(min(190px,100%),1fr))}
#scores{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:12px;margin-top:12px}
#scores strong{color:var(--ink);font-size:19px}
#scores small{display:block;overflow-wrap:anywhere}
#stage{color:#dbf7e7}
#devices b{color:var(--ink)}
nav{justify-content:flex-start;gap:6px;margin:18px 0 12px}
nav button{padding:6px 13px}
.legend{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:10px;color:var(--muted);overflow-wrap:anywhere}
.legend span{max-width:100%}
.plots svg{display:block;width:100%;margin:10px auto;cursor:crosshair}
text{fill:var(--muted);font:11px system-ui}
.plots b{color:var(--ink);font-size:14px}
.plots .compare{color:var(--compare)}
.plots .values{font-size:13px;display:flex;gap:10px;flex-wrap:wrap}
.plots p{padding-top:9px;border-top:1px solid var(--line)}
.plots .missing{text-align:center;padding:32px 0;color:var(--muted)}
.sheet{overflow:auto;margin-bottom:12px}
.sheet h2,.sheet p{margin-bottom:6px}
table{width:100%;text-align:left;font-size:13px;border-collapse:collapse;white-space:nowrap}
th{font-weight:500;color:var(--muted);background:#f3f7fa}
th,td{padding:9px 12px;border-bottom:1px solid #e7eef2}
td:first-child{font-weight:600}
tr:last-child td{border-bottom:none}
tr:hover{background:#f3faf9}
td button{color:var(--ink);font-size:12px;padding:3px 8px;margin-right:5px}
.playback{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,2fr);gap:22px;align-items:start}
.playback select{width:100%;margin:10px 0}
#type{font-weight:600;color:var(--ink);font-size:13px}
video{width:100%;max-height:470px;background:#142335;border-radius:9px}
footer{padding:8px 0 28px}
summary{cursor:pointer;color:var(--ink);font-weight:600}
details p{margin-top:6px}
@media(max-width:1140px){.plots{grid-template-columns:repeat(2,minmax(0,1fr))}#progress{grid-template-columns:1fr}}
@media(max-width:760px){.playback{grid-template-columns:minmax(0,1fr);gap:10px}.bar .pair{flex-basis:100%}.live summary small{display:none}}
@media(max-width:650px){.plots,.hardware{grid-template-columns:minmax(0,1fr)}.cards{grid-template-columns:repeat(2,minmax(0,1fr))}header{padding:14px 0}.bar,article,.live,.sheet{padding:12px}.row{gap:8px}a,nav button{padding:6px 10px;font-size:13px}}
</style>
<header>
 <div><div class="brand">SUPERMIMIC</div><h1>宇树 G1 训练监控</h1></div>
 <div class="row"><span id="status" role="status">正在读取日志…</span>
 <a target="_blank" rel="noopener" href="http://127.0.0.1:6011">打开 TensorBoard ↗</a></div>
</header>
<main>
 <div class="bar">
  <div class="pair"><label for="run">当前任务</label><select id="run" disabled></select></div>
  <div class="pair"><label for="compare">对比任务</label><select id="compare" disabled></select></div>
 </div>
 <section id="empty" hidden>
  <h2>暂无 G1 训练记录</h2>
  <p>写入第一条日志后，训练进度、任务对比、曲线和检查点会自动显示。</p>
 </section>
 <section id="plan">
  <div class="row"><h2>累计训练计划</h2><small>按当前任务已记录的轮次标记，评测结果单独查看</small></div>
  <ol id="stages">__STAGE_LIST__</ol>
 </section>
 <section id="overview" hidden>
  <p id="message"></p>
  <div id="progress">
   <article class="progress">
    <b id="stage"></b>
    <div class="row"><b>总进度</b><strong id="percent"></strong></div>
    <div id="bar"></div><div class="row"><span id="steps"></span><small id="eta"></small></div>
    <small id="runTarget"></small>
   </article>
   <div class="cards"></div>
  </div>
  <div id="scores"></div>
 </section>
 <details class="live" open>
  <summary>服务器实时资源 <small>按物理 GPU 编号统计，包含其他进程</small></summary>
  <div id="devices" class="hardware"></div>
  <div id="host" class="hardware"></div>
  <p id="hostInfo"></p>
 </details>
 <section id="training" hidden>
  <div id="comparison" class="sheet" hidden></div>
  <nav aria-label="训练数据分类">
   <button aria-pressed="true">跟踪质量</button><button>模型与优化</button>
   <button>进度与速度</button><button>资源历史</button>
   <button>独立评测</button><button>检查点</button>
  </nav>
  <div class="legend"></div>
  <div class="plots"></div>
  <div id="records"></div>
 </section>
 <article class="playback" hidden>
  <div><div class="row"><h2><label for="clip" style="font-size:inherit">动作回放</label></h2><span id="type"></span></div>
   <select id="clip" disabled></select>
   <p id="caption"></p>
  </div>
  <video controls playsinline preload="metadata" hidden></video>
 </article>
 <footer>
  <p>曲线横轴为训练轮次，长日志会抽样。指针移到曲线上可查看最近记录，缺失读数显示为 —。</p>
  <details><summary>如何看训练指标和录像</summary>
   <p>回报和回合长度取最近完成的仿真回合均值。对比任务时先确认参考动作、随机种子、环境数量与奖励设置。进度仅表示计划轮次完成比例。</p>
   <p>实时资源来自看板所在主机。资源历史取自训练时的日志。主进程的显存峰值只统计 PyTorch 分配量，单卡实时显存包含其他进程。</p>
   <p>训练录像可能包含探索和回合重置。参考动作预览只展示目标。比较检查点时，请使用相同动作集、相同扰动条件下的独立评测。</p>
  </details>
 </footer>
</main>
<script>
const $=selector=>document.querySelector(selector);
const run=$('#run'),compare=$('#compare'),clip=$('#clip'),video=$('video');
const fmt=n=>Number.isFinite(n)?n.toLocaleString('zh-CN',{maximumSignificantDigits:5}):'—';
const exact=n=>Number.isFinite(n)?n.toLocaleString('zh-CN'):'—';
const pct=n=>Number.isFinite(n)?fmt(n)+'%':'—';
const success=n=>Number.isFinite(n)?n.toFixed(4)+'%':'—';
const dur=t=>Number.isFinite(t)&&t>=0?Math.floor(t/3600)+'时 '+Math.floor(t%3600/60)+'分 '+Math.floor(t%60)+'秒':'—';
const date=t=>new Date(t*1000).toLocaleString('zh-CN');
const split={full:'全量',unseen:'未见动作',validation:'验证集',sample:'抽样'};
const mode={clean:'无扰动',push:'推扰'};
const titles={training:'训练实录',evaluation:'独立评测',replay:'导出回放',reference:'参考动作预览'};
const captions={
 training:'录像来自主进程的第一个仿真环境，可能包含回合重置。',
 evaluation:'使用所选检查点单独运行评测。指标请见独立评测页。',
 replay:'使用导出策略在独立 MuJoCo 环境中回放。',
 reference:'这是 G1 的参考动作，只展示目标姿态，不代表训练结果。'
};
const groups=[
 [
  ['reward','平均回合回报','最近完成回合的累计奖励均值，受回合长度与奖励设置影响。'],
  ['episode_length','平均回合长度 · 步','最近完成的回合平均持续步数，频繁提前终止会缩短回合。'],
  ['body_pos','身体位置误差 · 米','跟踪刚体相对位置的平均偏差，越低通常越好。'],
  ['joint_pos','关节角误差 · 弧度','所有关节角度差的向量范数，并非单关节平均值。'],
  ['success_rate','全量成功率 · %','仅显示已核对训练清单的全量无扰动独立评测，抽样结果见独立评测页。'],
  ['failed','全量失败数','仅统计已核验全量无扰动评测。比较前请确认动作集相同。'],
  ['normalized_return','全量归一化回报','来自已核验全量无扰动独立评测。']
 ],
 [
  ['wm_loss','世界模型损失','多步状态预测的加权误差，需结合实际跟踪结果判断。'],
  ['policy_loss','策略损失','训练器记录的策略优化目标。指标缺失时不从回报反推。'],
  ['value_loss','价值函数损失','价值预测与训练目标的偏差。'],
  ['grad_norm','梯度范数','策略梯度大小。突增时检查损失与仿真回报。'],
  ['wm_grad_norm','世界模型梯度范数','裁剪前的梯度范数。'],
  ['critic_grad_norm','价值网络梯度范数','裁剪前的梯度范数。'],
  ['policy_reward','想象轨迹回报率','由世界模型预测，不能直接当作真实仿真回报。'],
  ['lr','策略学习率','策略参数更新的步长。'],
  ['wm_lr','世界模型学习率','动力学模型参数更新的步长。'],
  ['critic_lr','价值网络学习率','价值函数参数更新的步长。']
 ],
 [
  ['overall_progress','累计总进度 · %','当前轮次占累计 60,000 轮预算的比例。'],
  ['progress','本次目标进度 · %','按本次运行的累计目标轮数计算。'],
  ['gpu_hours','累计训练卡时','累计训练时长乘训练卡数。租赁计费还可能包括空闲时间。'],
  ['iter_s','每轮耗时 · 秒','单轮训练所需时间，编译和保存检查点可能引起波动。'],
  ['global_fps','整机吞吐 · 环境步/秒','同步轮数增量乘每卡环境数和卡数，除以相邻两条日志的实际耗时。'],
  ['fps','主进程采样 · 环境步/秒','上游单进程记录，用于检查主进程采样速度。'],
  ['elapsed_s','累计训练时长 · 秒','含已恢复断点中记录的训练时长，不含停机等待。'],
  ['overall_eta_s','距累计上限 · 秒','按最近区间速度推算到 60,000 轮，不含阶段间等待。'],
  ['eta_s','本次目标预计剩余 · 秒','按训练速度估算，启动阶段误差可能较大。'],
  ['total_steps','计划轮次','本次运行设定的目标。']
 ],
 [
  ['gpu_gib','主进程峰值显存 · GiB','仅统计主进程 PyTorch 分配峰值。'],
  ['cpu_percent','CPU 使用率 · %','两次采样间非空闲 CPU 时间的占比。'],
  ['ram_percent','系统内存使用率 · %','优先按容器内存用量和配额计算，包含内存盘和文件缓存。'],
  ['ram_gib','系统内存已用 · GiB','优先使用容器的实际用量。'],
  ['ram_total_gib','系统内存上限 · GiB','优先取容器内存配额。'],
  ...[['disk','数据盘','项目目录'],['root_disk','系统盘','根目录'],['shm','内存盘','/dev/shm']].flatMap(([id,name,path])=>
    [['percent','使用率 · %'],['used_gib','已用 · GiB'],['free_gib','可用 · GiB'],['total_gib','容量 · GiB']].map(([key,label])=>
      [id+'_'+key,name+label,path+' 所在文件系统。使用率按已用容量占总量的比例计算。'])),
  ['state_free_gib','恢复目录可用 · GiB','完整恢复状态所在文件系统的可用空间。']
 ]
];
const gpuLabels={util:'使用率 · %',mem_gib:'显存已用 · GiB',mem_percent:'显存使用率 · %',peak_gib:'采样显存峰值 · GiB',total_gib:'显存总量 · GiB',temp_c:'温度 · ℃',power_w:'功耗 · W'};
let items=[],hasPreview=false,selected=[],clips=[],tab=0;
function node(parent,tag,text,cls){
 const el=document.createElement(tag);
 if(text!==undefined)el.textContent=text;
 if(cls)el.className=cls;
 parent.append(el);return el;
}
function choose(sel,choices,label){
 const old=sel.value;
 sel.replaceChildren(...choices.map(([key,text])=>new Option(text,key)));
 if(choices.some(([key])=>key===old))sel.value=old;
 sel.disabled=!choices.length;
 if(sel.disabled)sel.add(new Option(label,''));
}
function bar(parent,value){
 if(!Number.isFinite(value))return;
 const line=node(parent,'div',undefined,'track');
 node(line,'span').style.width=Math.min(100,Math.max(0,value))+'%';
}
function hardware(data){
 $('#host').replaceChildren();$('#devices').replaceChildren();
 const missing=[];
 for(const id of [0,1,2,3]){
  const gpu=node($('#devices'),'div'),row=node(gpu,'div',undefined,'row');
  const val=k=>data['gpu'+id+'_'+k];
  if(!Object.keys(gpuLabels).some(k=>Number.isFinite(val(k))))missing.push(id);
  node(row,'b','GPU '+id+' 利用率');node(row,'strong',pct(val('util')));
  bar(gpu,val('util'));
  node(gpu,'p','显存 '+fmt(val('mem_gib'))+' / '+fmt(val('total_gib'))+' GiB · '+pct(val('mem_percent')));
  node(gpu,'p','温度 '+fmt(val('temp_c'))+' ℃ · 功耗 '+fmt(val('power_w'))+' W');
 }
 for(const [key,name] of [['cpu','CPU'],['ram','系统内存'],['shm','内存盘'],['root_disk','系统盘'],['disk','数据盘']]){
   const box=node($('#host'),'div'),row=node(box,'div',undefined,'row');
   const percent=data[key+'_percent'];
   node(row,'small',name+'使用率');node(row,'b',pct(percent));bar(box,percent);
   if(key==='cpu'){node(box,'p','两次采样间的平均占用');continue}
   const used=key==='ram'?data.ram_gib:data[key+'_used_gib'];
   node(box,'p','已用 '+fmt(used)+' / '+fmt(data[key+'_total_gib'])+' GiB');
   if(key!=='ram')node(box,'p','可用 '+fmt(data[key+'_free_gib'])+' GiB');
 }
 $('#hostInfo').textContent=(missing.length?'未读到 GPU '+missing.join('、')+' 的计数器。':'')+
   '内存盘占用计入系统内存。数据盘按项目目录统计，默认内存盘断点在实例重启后可能丢失。';
}
function plot(series,[key,label,help]){
 const card=node($('.plots'),'article');
 node(card,'h3',label);
 const values=node(card,'div',undefined,'values');
 const sets=series.map((rows,i)=>({rows,pts:rows.filter(d=>Number.isFinite(d[key])),
  color:i?'var(--compare)':'var(--ink)',out:node(values,'b','—',i?'compare':'')}));
 const all=sets.flatMap(s=>s.pts),xs=series.flat().map(d=>d.step);
 if(!all.length){node(card,'div','暂无读数','missing');node(card,'p',help);return}
 const ys=all.map(d=>d[key]),lo=Math.min(...ys),hi=Math.max(...ys),left=Math.min(...xs),right=Math.max(...xs);
 const x=d=>65+259*(d.step-left)/(right-left||1),y=d=>hi===lo?59:103-88*(d[key]-lo)/(hi-lo);
 const marks=sets.map(({rows,pts,color},idx)=>{
  if(!pts.length)return '';
  const lines=rows.map((d,i)=>Number.isFinite(d[key])?((i&&Number.isFinite(rows[i-1][key]))?'L':'M')+x(d).toFixed(2)+' '+y(d).toFixed(2):'').join('');
  const last=pts.at(-1);
  return '<path stroke="'+color+'" stroke-width="2" stroke-dasharray="'+(idx?'5 3':'none')+'" fill="none" d="'+lines+'"/><circle r="3" fill="'+color+'" cx="'+x(last)+'" cy="'+y(last)+'"/>';
 }).join('');
 const tick=v=>String(fmt(v)).length>9?v.toExponential(2):fmt(v);
 card.insertAdjacentHTML('beforeend','<svg viewBox="0 0 340 135"><path d="M65 15H324M65 59H324M65 103H324" stroke="#e6edf2"/><text y="19">'+tick(hi)+'</text><text y="107">'+tick(lo)+'</text><text x="65" y="127">'+exact(left)+'</text><text x="324" text-anchor="end" y="127">'+exact(right)+'</text>'+marks+'<line y1="10" y2="105" stroke="#9bafbd" visibility="hidden"/></svg>');
 node(card,'p',help);
 const svg=card.querySelector('svg'),guide=svg.querySelector('line');
 svg.onpointermove=e=>{
  const r=svg.getBoundingClientRect(),cx=Math.max(65,Math.min(324,340*(e.clientX-r.left)/r.width));
  guide.setAttribute('visibility','visible');guide.setAttribute('x1',cx);guide.setAttribute('x2',cx);
  for(const {pts,out} of sets){
   if(!pts.length)continue;
   const d=pts.reduce((a,b)=>Math.abs(x(a)-cx)<Math.abs(x(b)-cx)?a:b);
   out.textContent='第 '+exact(d.step)+' 轮 · '+fmt(d[key]);
  }
 };
 svg.onpointerleave=()=>{
  guide.setAttribute('visibility','hidden');
  for(const s of sets)s.out.textContent=fmt(s.rows.at(-1)?.[key]);
 };
 svg.onpointerleave();
}
function table(parent,headers,rows){
 const t=node(parent,'table'),head=node(node(t,'thead'),'tr');
 for(const title of headers)node(head,'th',title);
 const body=node(t,'tbody');
 for(const row of rows){
  const tr=node(body,'tr');
  for(const v of row){
   const td=node(tr,'td');
   if(v instanceof HTMLElement)td.append(v);else td.textContent=v;
  }
 }
}
function play(){
 const current=clips.find(c=>c.url===clip.value);
 $('.playback').hidden=!current;
 video.hidden=!current;
 $('#type').textContent=current?titles[current.kind]:'';
 $('#caption').textContent=current?captions[current.kind]:'';
 if(clip.value===video.dataset.url)return;
 video.dataset.url=clip.value;
 if(current)video.src=current.url;
 else{video.removeAttribute('src');video.load()}
}
function videos(){
 clips=[];
 for(const [i,item] of selected.entries()){
  const prefix=selected.length===2?(i?'对比 · ':'当前 · '):'';
  for(const c of item.clips){
   const it=/^G1_it([0-9]+)[.]mp4$/.exec(c.name);
   clips.push({...c,label:prefix+'训练实录 · '+(it?'第 '+exact(Number(it[1]))+' 轮':c.name)});
  }
  for(const r of item.evaluations)for(const c of r.videos){
   clips.push({...c,label:prefix+titles[c.kind]+' · 第 '+exact(r.step)+' 轮 · '+split[r.split]+' · '+mode[r.mode]+' · '+r.id});
  }
 }
 if(hasPreview)clips.push({url:'/previews/G1.mp4',kind:'reference',label:'参考动作预览 · 非训练'});
 choose(clip,clips.map(c=>[c.url,c.label]),'暂无视频');play();
}
function showRecords(item){
 const block=node($('#records'),'div',undefined,'sheet');
 node(block,'h2',item.name);
 if(tab===4){
  if(!item.evaluations.length){node(block,'p','尚无独立评测结果。');return}
  node(block,'p','按评测时间倒序显示。请核对动作集和扰动条件后再比较。');
  table(block,['轮次','动作集','条件','片段数','成功率','失败数','归一化回报','身体误差 · 米','关节误差 · 弧度','世界模型第 8 步加权均方误差','有效窗口数','最佳记录','录像','评测编号','数据指纹'],item.evaluations.map(r=>{
   const links=document.createElement('span');
   for(const c of r.videos){
    const button=node(links,'button',titles[c.kind]);
    button.onclick=()=>{clip.value=c.url;play();video.scrollIntoView({block:'center'})};
   }
   const condition=r.mode==='push'?'推扰 '+fmt(r.push_speed)+' 米/秒 · '+exact(r.pushed)+' 段':mode[r.mode];
   return [exact(r.step),split[r.split],condition,exact(r.clips),success(r.success_rate),exact(r.failed),fmt(r.normalized_return),fmt(r.body_pos),fmt(r.joint_pos),fmt(r.wm_mse8),exact(r.wm_windows),r.current_best?'当前最佳':r.best?'曾入选':'—',r.videos.length?links:'—',r.id,r.dataset||'—'];
  }));
 }else{
  node(block,'p','目录 '+item.id+' · 只列文件及大小，不加载模型。');
  const rec=item.recovery;
  node(block,'p',rec?'完整恢复状态 · 第 '+exact(rec.step)+' 轮 · '+rec.status+(rec.size?' · '+fmt(rec.size/1073741824)+' GiB':''):'暂无完整恢复索引。单独的模型权重和评测快照不能完整续训。');
  if(!item.checkpoints.length){node(block,'p','尚无检查点。');return}
  table(block,['相对路径','训练轮次','文件类型','大小 · MiB','修改时间'],item.checkpoints.map(c=>
   [c.name,exact(c.step),c.kind,fmt(c.size/1048576),date(c.modified)]));
 }
}
function showTab(){
 const legend=$('.legend');
 legend.replaceChildren();$('.plots').replaceChildren();$('#records').replaceChildren();
 if(!selected.length)return;
 if(tab>=4){selected.forEach(showRecords);return}
 selected.forEach((item,i)=>node(legend,'span',(i?'对比 · ':'当前 · ')+item.name));
 const series=selected.map(r=>r.rows);
 for(const metric of groups[tab]){
  const full=['success_rate','failed','normalized_return'].includes(metric[0]);
  plot(full?selected.map(r=>r.evaluations.filter(e=>e.verified)
    .sort((a,b)=>a.step-b.step)):series,metric);
 }
 if(tab===3){
  const gpuKeys=new Set();
  for(const rows of series)for(const row of rows)for(const key of Object.keys(row))if(/^gpu[0-9]+_/.test(key))gpuKeys.add(key);
  for(const key of [...gpuKeys].sort()){
   const [,id,k]=/^gpu([0-9]+)_(.*)$/.exec(key);
   plot(series,[key,'GPU '+id+' '+gpuLabels[k],k==='peak_gib'?'本次运行的整卡已用显存采样最大值，可能错过短时峰值。':'物理显卡在训练采样时的整卡读数。']);
  }
 }
}
function scores(reports){
 const box=$('#scores');
 box.replaceChildren();
 function card(title,r,empty){
  const cell=node(box,'article');
  node(cell,'b',title);
  if(!r){node(cell,'p',empty);return}
  node(cell,'small','第 '+exact(r.step)+' 轮 · '+split[r.split]+' · '+mode[r.mode]+' · '+(r.dataset||'无指纹'));
  node(cell,'strong',success(r.success_rate)+' 成功');
  node(cell,'p','失败 '+exact(r.failed)+' / '+exact(r.clips)+' 段 · 归一化回报 '+fmt(r.normalized_return));
 }
 const latest=items=>items.reduce((a,b)=>!a||a.step<b.step?b:a,null);
 card('最近无扰动抽样',latest(reports.filter(r=>r.mode==='clean'&&r.split==='sample')),'尚无抽样结果。');
 card('最近已核验全量',latest(reports.filter(r=>r.verified)),'尚无匹配训练清单的全量无扰动结果。');
 const best=reports.filter(r=>r.current_best);
 if(!best.length)card('本次运行历史最佳',null,'仅在全量无扰动评测核验训练清单并选优后显示。');
 for(const r of best)card('本次运行历史最佳',r);
}
function draw(){
 const item=items.find(r=>r.id===run.value);
 choose(compare,[['','不对比'],...items.filter(r=>r!==item).map(r=>[r.id,r.name])],'不对比');
 compare.disabled=items.length<2;
 const other=items.find(r=>r.id===compare.value);
 selected=[item,other].filter(Boolean);
 $('#overview').hidden=$('#training').hidden=!item;
 $('#empty').hidden=Boolean(item);
 const point=item?.rows.at(-1);
 let next=true;
 for(const entry of document.querySelectorAll('#stages li')){
  const target=Number(entry.dataset.round);
  const reached=point && point.step>=target;
  const inRange=point && (!point.total_steps || point.total_steps>=target);
  const current=!reached && inRange && next;
  if(current)next=false;
  entry.dataset.phase=reached?'reached':current?'current':'pending';
  entry.querySelector('small').textContent=reached?'已到达':current?'下一节点':!point?'计划':inRange?'待到达':'本次范围外';
 }
 videos();
 if(!item)return;
 const d=item.rows.at(-1);
 const stages=[...document.querySelectorAll('#stages li')];
 const idx=stages.findIndex(el=>d.step<=Number(el.dataset.round));
 const budget=Number(stages.at(-1).dataset.round);
 const total=d.overall_progress??(d.step<=budget?100*d.step/budget:undefined);
 const eta=d.overall_eta_s??(d.total_steps===budget?d.eta_s:undefined);
 $('#stage').textContent=idx<0?'计划范围外':'第'+['一','二','三','四'][idx]+'阶段 · '+stages[idx].querySelector('p').textContent;
 $('#message').textContent=exact(item.count)+' 条记录 · 日志更新于 '+date(item.modified);
 $('#percent').textContent=pct(total);
 $('#bar').replaceChildren();bar($('#bar'),total);
 $('#steps').textContent='第 '+exact(d.step)+' / '+exact(budget)+' 轮';
 $('#eta').textContent='预计剩余 '+dur(eta);
 $('#runTarget').textContent=d.total_steps&&d.total_steps!==budget?
  '本次目标 '+exact(d.total_steps)+' 轮 · 已完成 '+pct(d.progress)+' · 预计剩余 '+dur(d.eta_s):'';
 scores(item.evaluations);
 const cards=$('.cards');
 cards.replaceChildren();
 for(const [label,value] of [
  ['累计训练时长',dur(d.elapsed_s)],['每轮耗时 · 秒',fmt(d.iter_s)],['整机吞吐 · 环境步/秒',fmt(d.global_fps)],
  ['平均回合回报',fmt(d.reward)],['平均回合长度 · 步',fmt(d.episode_length)],['主进程显存峰值 · GiB',fmt(d.gpu_gib)]]){
  const card=node(cards,'article');node(card,'small',label);node(card,'strong',value);
 }
 const block=$('#comparison');
 block.hidden=!other;block.replaceChildren();
 if(other)table(block,['任务','轮次','本次目标进度','回合回报','世界模型损失','身体误差 · 米','关节误差 · 弧度','每轮耗时 · 秒','整机吞吐 · 环境步/秒'],selected.map(r=>{
  const e=r.rows.at(-1);return [r.name,exact(e.step),pct(e.progress),fmt(e.reward),fmt(e.wm_loss),fmt(e.body_pos),fmt(e.joint_pos),fmt(e.iter_s),fmt(e.global_fps)];
 }));
 showTab();
}
const buttons=document.querySelectorAll('nav button');
buttons.forEach((b,i)=>b.onclick=()=>{
 tab=i;buttons.forEach(v=>v.setAttribute('aria-pressed',String(b===v)));showTab();
});
run.onchange=compare.onchange=draw;clip.onchange=play;

async function read(url){
 const response=await fetch(url);
 if(!response.ok)throw Error();
 return response.json();
}
async function refresh(){
 const status=$('#status');
 try{
  const [logs,refs]=await Promise.all([read('/api/runs'),read('/api/previews')]);
  items=logs;hasPreview=refs.includes('G1');
  choose(run,items.map(r=>[r.id,r.name]),'暂无运行');
  draw();
  status.textContent='每 10 秒刷新 · '+new Date().toLocaleTimeString('zh-CN');
 }catch{
  status.textContent='读取失败，10 秒后重试';
 }
 setTimeout(refresh,10000);
}
async function resources(){
 try{hardware(await read('/api/resources'))}
 catch{$('#host').replaceChildren();$('#devices').replaceChildren();$('#hostInfo').textContent='资源读取失败，10 秒后重试。'}
 setTimeout(resources,10000);
}
refresh();resources();
</script></html>""".replace("__STAGE_LIST__", "".join(
    f'<li data-round="{step}"><div class="row"><b>{step:,} 轮</b><small>计划</small></div>'
    f'<p>{goal}</p></li>' for step, goal in STAGES.items()
))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=6010)
    parser.add_argument("--logdir", type=Path, default=Path(__file__).resolve().parent / "logs")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Dashboard) as server:
        server.root = args.logdir.resolve()
        server.videos = {}
        print(f"http://127.0.0.1:{server.server_port}  {server.root}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
