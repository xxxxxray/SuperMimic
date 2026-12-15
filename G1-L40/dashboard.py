"""Read-only training dashboard. Forward localhost:6010 over SSH."""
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
    points, robot, name = [], "", ""
    stride = 1
    count, last = 0, None
    with path.open("rb") as log:
        for line in log:
            try:
                entry = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(entry, dict):
                continue
            point = {}
            for field in FIELDS:
                val = entry.get(field)
                if type(val) in (int, float) and abs(val) < 1e100 and math.isfinite(val):
                    point[field] = val
            if "step" not in point:
                continue
            if entry.get("robot") in ("G1", "PM01"):
                robot = entry["robot"]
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
    return robot, name, points, count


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
            robot, name, rows, count = read_log(log)
            if not rows or not robot:
                continue
            folder = log.parent
            clips = []
            for file in sorted((folder / "videos").glob("*.mp4"), reverse=True):
                if safe_file(root, file):
                    url = "/video/" + hashlib.sha256(str(file).encode()).hexdigest()
                    videos[url] = file
                    clips.append({"name": file.name, "url": url})
            runs.append(dict(id=folder.relative_to(root).as_posix(), robot=robot,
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
                names = [r for r in ("PM01", "G1")
                         if safe_file(self.server.root, self.server.root / "previews" / (r + ".mp4"))]
                data = json.dumps(names).encode()
                self.send_headers(len(data), "application/json")
            else:
                file = self.server.videos.get(route)
                if route in ("/previews/G1.mp4", "/previews/PM01.mp4"):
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


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SuperMimic · 训练监控</title>
<style>
*{box-sizing:border-box}body{background:#f3f6f8;color:#15283b;font:14px/1.6 system-ui,sans-serif;margin:auto;padding:24px;max-width:1600px;font-variant-numeric:tabular-nums}
header,nav,.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header,.row{justify-content:space-between}
h1,h2,h3,p{margin:0}h1{font-size:25px;letter-spacing:-.5px}h2{font-size:20px}h3{font-size:14px}
small,p,#status{color:#5b6f82;font-size:13px}nav{margin:18px 0}button,select,a{padding:8px 14px;border:1px solid #d9e2eb;background:white;color:inherit;font:inherit;border-radius:8px;cursor:pointer;text-decoration:none}
button[aria-pressed=true],a{background:#172e46;color:white}button:hover,a:hover{border-color:#1c96b8}
select{max-width:100%;min-width:0;flex:1}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(560px,100%),1fr));gap:20px}
section{min-width:0;--ink:#007b74}section+section{--ink:#415dcc}section[hidden],article[hidden]{display:none}
section>.row:first-child{border-top:3px solid var(--ink);padding:14px 0 8px;color:var(--ink)}
.cards,.plots{display:grid;gap:10px;margin:12px 0;grid-template-columns:repeat(3,1fr)}
.plots{grid-template-columns:repeat(2,1fr)}article{background:white;border:1px solid #e1e8ef;border-radius:12px;padding:14px;min-width:0}
strong{display:block;font-size:clamp(18px,2vw,26px);overflow-wrap:anywhere}svg{display:block;width:100%;margin-top:6px}
text{fill:#61758a;font:12px system-ui}video{width:100%;max-height:450px;background:#142335;border-radius:8px;margin-top:10px}
.empty{padding:34px 18px;text-align:center}footer{padding-top:16px}.plots b{color:var(--ink)}.plots p{padding:38px 0;text-align:center}
@media(max-width:560px){body{padding:14px}.plots{grid-template-columns:1fr}.cards{grid-template-columns:1fr 1fr}nav{gap:6px}}
</style>
<header><div><h1>SuperMimic · 训练监控</h1><p>本地日志与仿真回放</p></div>
<a target="_blank" rel="noopener" href="http://127.0.0.1:6011">打开 TensorBoard ↗</a></header>
<nav><button aria-pressed="true">全部</button><button>G1</button><button>PM01</button><span id="status">读取中…</span></nav>
<main></main>
<footer><p>横轴为训练轮次，长日志按间隔抽样。每种机型的采样速度和显存峰值仅统计主进程。两组曲线各自缩放，缺失读数显示为 —。</p>
<details><summary>如何看训练指标和录像</summary>
<p>回合回报和长度取自仿真。跟踪误差越小，动作通常越接近参考。关节角误差是所有关节角度差的向量范数，机型之间不宜直接比较。</p>
<p>世界模型损失衡量多步预测误差。想象回报由世界模型估算，不能代替实际仿真评测。录像来自主进程第一个环境，画面跳变可能对应回合重置。</p></details></footer>
<script>
const metrics=[['reward','仿真回报'],['episode_length','回合长度 · 步'],['body_pos','身体位置误差 · 米'],['joint_pos','关节位置误差 · 弧度'],['wm_loss','世界模型损失'],['policy_reward','想象回报']];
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
 svg.onpointermove=e=>{const r=svg.getBoundingClientRect(),cx=340*(e.clientX-r.left)/r.width;const d=pts.reduce((a,b)=>Math.abs(x(a)-cx)<Math.abs(x(b)-cx)?a:b);out.textContent='第 '+fmt(d.step)+' 步 · '+fmt(d[key])};
 svg.onpointerleave=()=>out.textContent=fmt(rows.at(-1)[key]);
}
function choose(sel,choices,label){
 const old=sel.value;
 sel.replaceChildren(...choices.map(([k,t])=>new Option(t,k)));
 if(choices.some(([k])=>k===old))sel.value=old;
 sel.disabled=!choices.length;
 if(sel.disabled)sel.add(new Option(label,''));
}
function panel(robot,title){
 const section=document.createElement('section');document.querySelector('main').append(section);
 section.innerHTML='<div class="row"><h2>'+title+'</h2><select aria-label="选择训练运行"></select></div><p></p><div class="cards"></div><div class="plots"></div><article><div class="row"><h3>仿真回放</h3><select aria-label="选择视频"></select></div><video controls preload="metadata"></video></article>';
 const [run,clip]=section.querySelectorAll('select'),video=section.querySelector('video'),cards=section.querySelector('.cards'),plots=section.querySelector('.plots'),msg=section.querySelector('p');
 let items=[],previews=[];
 function play(){video.hidden=!clip.value;if(clip.value!==video.dataset.url){video.dataset.url=clip.value;if(clip.value)video.src=clip.value;else{video.removeAttribute('src');video.load()}}}
 function draw(){
  const item=items.find(r=>r.id===run.value);
  cards.replaceChildren();plots.replaceChildren();
  const videos=(item?.clips||[]).map(c=>[c.url,c.name]);
  if(previews.includes(robot))videos.push(['/previews/'+robot+'.mp4','参考动作预览 · 非训练']);
  choose(clip,videos,'暂无视频');play();
  if(!item){msg.textContent='暂无训练记录 · '+(robot==='G1'?'29 个关节 · 跑步参考':'教育版 · 24 个关节 · 舞蹈参考');return}
  msg.textContent=item.count+' 条记录 · 日志更新于 '+new Date(item.modified*1000).toLocaleString('zh-CN');
  const d=item.rows.at(-1);
  for(const [k,v] of [['训练步数',d.step?.toLocaleString('zh-CN')],['训练时长',dur(d.elapsed_s)],['采样速度 · FPS',fmt(d.fps)],['仿真回报',fmt(d.reward)],['回合长度 · 步',fmt(d.episode_length)],['显存峰值 · GiB',fmt(d.gpu_gib)]]){
   const a=document.createElement('article');a.innerHTML='<small>'+k+'</small><strong>'+v+'</strong>';cards.append(a)
  }
  for(const m of metrics){const a=document.createElement('article');plots.append(a);plot(a,item.rows,m)}
 }
 run.onchange=draw;clip.onchange=play;
 return {robot,section,update(data,refs){previews=refs;items=data.filter(r=>r.robot===robot);choose(run,items.map(r=>[r.id,r.name]),'暂无运行');draw()}};
}
const panels=[panel('G1','宇树 G1'),panel('PM01','众擎 PM01')];
const buttons=document.querySelectorAll('nav button');
buttons.forEach((b,i)=>b.onclick=()=>{buttons.forEach(v=>v.setAttribute('aria-pressed',String(b===v)));panels.forEach(p=>{p.section.hidden=!!i&&b.textContent!==p.robot;if(p.section.hidden)p.section.querySelector('video').pause()})});
async function refresh(){
 const status=document.getElementById('status');
 try{const resp=await fetch('/api/runs');if(!resp.ok)throw Error();const data=await resp.json(),refs=await (await fetch('/api/previews')).json();panels.forEach(p=>p.update(data,refs));status.textContent='每 10 秒刷新 · '+new Date().toLocaleTimeString('zh-CN')}
 catch{status.textContent='读取失败，10 秒后重试'}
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
