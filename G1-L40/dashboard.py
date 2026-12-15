"""Read-only Unitree G1 training dashboard. Forward localhost:6010 over SSH."""
import argparse
import hashlib
import json
import math
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


FIELDS = "step elapsed_s fps reward episode_length policy_reward wm_loss body_pos joint_pos gpu_gib".split()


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
            point = {}
            for field in FIELDS:
                val = entry.get(field)
                if type(val) in (int, float) and abs(val) < 1e100 and math.isfinite(val):
                    point[field] = val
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


def safe_file(root, path):
    try:
        return path.resolve(strict=True) == path and path.is_relative_to(root) and path.is_file()
    except (OSError, RuntimeError):
        return False


def scan(root):
    runs, videos = [], {}
    for log in root.glob("*/*/metrics.jsonl"):
        if not safe_file(root, log):
            continue
        try:
            name, rows, count = read_log(log)
            if not rows:
                continue
            folder = log.parent
            clips = []
            for file in sorted((folder / "videos").glob("*.mp4"), reverse=True):
                if safe_file(root, file):
                    url = "/video/" + hashlib.sha256(str(file).encode()).hexdigest()
                    videos[url] = file
                    clips.append({"name": file.name, "url": url})
            runs.append(dict(id=folder.relative_to(root).as_posix(), robot="G1",
                             name=name or folder.name, modified=int(log.stat().st_mtime),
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
        route = urlsplit(self.path).path
        try:
            if route == "/":
                data = PAGE.encode()
                self.send_headers(len(data), "text/html; charset=utf-8")
            elif route == "/api/runs":
                runs, self.server.videos = scan(self.server.root)
                data = json.dumps(runs, allow_nan=False).encode()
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
body{--ink:#087769;--muted:#566d7d;--line:#dce6e9;margin:0;background:#f3f7f8;color:#152c3a;font:14px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main,header{width:min(1380px,94%);margin:auto}
header,.row,.bar{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{padding:25px 0 20px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(20px,3vw,28px);letter-spacing:-.6px}
h2{font-size:17px}
h3,label{font-size:14px;font-weight:600}
small,p,#status{color:var(--muted);font-size:13px}
.brand{color:var(--ink);font-size:12px;letter-spacing:2px;font-weight:750}
select,a{padding:8px 12px;border:1px solid var(--line);background:white;color:inherit;font:inherit;border-radius:8px;cursor:pointer;text-decoration:none}
a{background:#142f40;color:white;font-weight:600}
a:hover,select:hover{border-color:var(--ink)}
select{max-width:100%;min-width:0;flex:1;overflow:hidden;text-overflow:ellipsis}
select:disabled{cursor:default}
.bar,article{background:white;border:1px solid var(--line);border-radius:12px;padding:16px;min-width:0}
.bar .row{min-width:0;flex:1 1 410px}
.cards,.plots{display:grid;gap:12px;grid-template-columns:repeat(6,minmax(0,1fr));margin:12px 0 20px}
.plots{grid-template-columns:repeat(3,minmax(0,1fr))}
.cards strong{display:block;font-size:clamp(18px,1.7vw,23px);overflow-wrap:anywhere;margin-top:4px}
.cards article:first-child{background:var(--ink);color:#fff}
.cards article:first-child small{color:#d5faf5}
svg{display:block;width:100%;margin-top:6px;cursor:crosshair}
text{fill:var(--muted);font:12px system-ui}
.plots b{color:var(--ink)}
.plots p{padding:38px 0;text-align:center}
.plots article:nth-child(3),.plots article:nth-child(4){--ink:#425fae}
.plots article:nth-child(n+5){--ink:#865333}
.playback{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,2fr);align-items:start;gap:24px}
.playback select{width:100%;margin:12px 0}
video{width:100%;max-height:480px;background:#142335;border-radius:8px}
footer{padding:20px 0 30px}
details{margin-top:8px}
summary{cursor:pointer;color:var(--ink);font-weight:600}
details p{margin-top:6px}
#empty{padding:24px 0}
@media(max-width:1140px){.cards{grid-template-columns:repeat(3,minmax(0,1fr))}.plots{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:760px){.playback{grid-template-columns:minmax(0,1fr);gap:12px}.bar .row{flex-basis:100%}}
@media(max-width:630px){.plots{grid-template-columns:minmax(0,1fr)}.cards{grid-template-columns:repeat(2,minmax(0,1fr))}header{padding:14px 0}.bar,article{padding:12px}.row{gap:8px}a{padding:6px 10px;font-size:13px}}
</style>
<header>
 <div><div class="brand">SUPERMIMIC</div><h1>宇树 G1 训练监控</h1></div>
 <div class="row"><span id="status" role="status">正在读取日志…</span>
 <a target="_blank" rel="noopener" href="http://127.0.0.1:6011">打开 TensorBoard ↗</a></div>
</header>
<main>
 <div class="bar">
  <div class="row"><label for="run">训练记录</label><select id="run" disabled></select></div>
  <p id="message"></p>
 </div>
 <section id="empty" hidden>
  <h2>暂无 G1 训练记录</h2>
  <p>首次写入训练日志后，指标和曲线会自动显示。</p>
 </section>
 <section id="training" hidden>
  <div class="cards"></div>
  <div class="row"><h2>训练曲线</h2><p>横轴为训练轮次，移动指针可查看读数。</p></div>
  <div class="plots"></div>
 </section>
 <article class="playback" hidden>
  <div><h2><label for="clip" style="font-size:inherit">动作回放</label></h2>
   <select id="clip" disabled></select>
   <p id="caption"></p>
  </div>
  <video controls playsinline preload="metadata" hidden></video>
 </article>
 <footer>
  <p>采样速度和 PyTorch 显存峰值只统计主进程。长日志按间隔抽样，缺失读数显示为 —。</p>
  <details><summary>如何看训练指标和录像</summary>
   <p>回报与回合长度取最近完成的仿真回合均值。身体位置误差反映跟踪刚体相对位置的偏差，关节角误差是所有关节角度差的向量范数。两项误差越小，动作通常越接近参考。</p>
   <p>世界模型损失衡量多步状态预测误差。想象回报由世界模型估算，不能代替独立仿真评测。</p>
   <p>训练录像来自主进程第一个仿真环境，画面跳变可能对应回合重置。参考动作预览只展示动作目标。</p>
  </details>
 </footer>
</main>
<script>
const metrics=[['reward','平均回合回报'],['episode_length','平均回合长度 · 步'],['body_pos','身体位置误差 · 米'],['joint_pos','关节角误差 · 弧度'],['wm_loss','世界模型损失'],['policy_reward','想象回报']];
const fmt=n=>Number.isFinite(n)?n.toLocaleString('zh-CN',{maximumSignificantDigits:5}):'—';
const dur=t=>Number.isFinite(t)?Math.floor(t/3600)+'时 '+Math.floor(t%3600/60)+'分 '+Math.floor(t%60)+'秒':'—';
function plot(box,rows,[key,label]){
 const pts=rows.filter(d=>Number.isFinite(d[key]));
 box.innerHTML='<div class="row"><h3>'+label+'</h3><b>'+fmt(rows.at(-1)[key])+'</b></div>';
 if(!pts.length){box.innerHTML+='<p>暂无数据</p>';return}
 const xs=rows.map(d=>d.step),ys=pts.map(d=>d[key]),lo=Math.min(...ys),hi=Math.max(...ys),left=Math.min(...xs),right=Math.max(...xs);
 const x=d=>65+259*(d.step-left)/(right-left||1), y=d=>hi===lo?59:103-88*(d[key]-lo)/(hi-lo);
 const lines=rows.map((d,i)=>Number.isFinite(d[key])?((i&&Number.isFinite(rows[i-1][key]))?'L':'M')+x(d).toFixed(2)+' '+y(d).toFixed(2):'').join('');
 const last=pts.at(-1);
 box.innerHTML+='<svg viewBox="0 0 340 135"><path d="M65 15H324M65 59H324M65 103H324" stroke="#e6edf2"/><text y="19">'+fmt(hi)+'</text><text y="107">'+fmt(lo)+'</text><text x="65" y="127">'+fmt(left)+'</text><text x="324" text-anchor="end" y="127">'+fmt(right)+'</text><path stroke="var(--ink)" stroke-width="2" fill="none" d="'+lines+'"/><circle r="3" fill="var(--ink)" cx="'+x(last)+'" cy="'+y(last)+'"/></svg>';
 const svg=box.querySelector('svg'),out=box.querySelector('b');
 svg.onpointermove=e=>{const r=svg.getBoundingClientRect(),cx=340*(e.clientX-r.left)/r.width;const d=pts.reduce((a,b)=>Math.abs(x(a)-cx)<Math.abs(x(b)-cx)?a:b);out.textContent='第 '+fmt(d.step)+' 轮 · '+fmt(d[key])};
 svg.onpointerleave=()=>out.textContent=fmt(rows.at(-1)[key]);
}
function choose(sel,choices,label){
 const old=sel.value;
 sel.replaceChildren(...choices.map(([k,t])=>new Option(t,k)));
 if(choices.some(([k])=>k===old))sel.value=old;
 sel.disabled=!choices.length;
 if(sel.disabled)sel.add(new Option(label,''));
}
const run=document.getElementById('run'),clip=document.getElementById('clip');
const video=document.querySelector('video'),cards=document.querySelector('.cards'),plots=document.querySelector('.plots');
const preview='/previews/G1.mp4';
let items=[],hasPreview=false;

function play(){
 const url=clip.value;
 video.hidden=!url;
 document.getElementById('caption').textContent=url===preview
  ? '参考动作预览只展示 G1 的目标动作，可用于核对动作与姿态。'
  : '训练实录来自所选运行的第一个仿真环境。';
 if(url===video.dataset.url)return;
 video.dataset.url=url;
 if(url)video.src=url;
 else{video.removeAttribute('src');video.load()}
}

function clipLabel(name){
 const match=/^G1_it([0-9]+)[.]mp4$/.exec(name);
 return match?'训练实录 · 第 '+Number(match[1]).toLocaleString('zh-CN')+' 轮':name;
}

function draw(){
 const item=items.find(r=>r.id===run.value);
 document.getElementById('training').hidden=!item;
 document.getElementById('empty').hidden=Boolean(item);
 const videos=(item?.clips||[]).map(c=>[c.url,clipLabel(c.name)]);
 if(hasPreview)videos.push([preview,'参考动作预览 · 非训练']);
 document.querySelector('.playback').hidden=videos.length===0;
 choose(clip,videos,'暂无视频');
 play();
 const msg=document.getElementById('message');
 cards.replaceChildren();
 plots.replaceChildren();
 if(!item){msg.textContent='29 个关节';return}
 msg.textContent=item.count.toLocaleString('zh-CN')+' 条记录 · 日志更新于 '+new Date(item.modified*1000).toLocaleString('zh-CN');
 const d=item.rows.at(-1);
 const stats=[
  ['训练轮次',d.step.toLocaleString('zh-CN')],['训练时长',dur(d.elapsed_s)],
  ['采样速度 · FPS',fmt(d.fps)],['平均回合回报',fmt(d.reward)],
  ['平均回合长度 · 步',fmt(d.episode_length)],['显存峰值 · GiB',fmt(d.gpu_gib)]
 ];
 for(const [label,value] of stats){
  const card=document.createElement('article');
  card.innerHTML='<small>'+label+'</small><strong>'+value+'</strong>';
  cards.append(card);
 }
 for(const metric of metrics){
  const box=document.createElement('article');
  plots.append(box);
  plot(box,item.rows,metric);
 }
}
run.onchange=draw;
clip.onchange=play;

async function refresh(){
 const status=document.getElementById('status');
 try{
  const [logs,refs]=await Promise.all([fetch('/api/runs'),fetch('/api/previews')]);
  if(!logs.ok||!refs.ok)throw Error();
  items=await logs.json();
  hasPreview=(await refs.json()).includes('G1');
  choose(run,items.map(r=>[r.id,r.name]),'暂无运行');
  draw();
  status.textContent='每 10 秒刷新 · '+new Date().toLocaleTimeString('zh-CN');
 }catch{
  status.textContent='读取失败，10 秒后重试';
 }
 setTimeout(refresh,10000);
}
refresh();
</script></html>"""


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
