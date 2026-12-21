"""Build an offline, frame-aligned comparison from three completed single-case runs."""
import csv
import json
from pathlib import Path
import re
import shutil

import cv2

from .media import dump


MODELS = {"h3": "MiniMax-H3", "eden": "EdenLive 5B", "mundo": "Mundo-H3"}
PROTOCOL = ("case", "seed", "frames", "size", "chunk", "fps", "threshold", "history",
            "lanes", "inputs", "history_sha256", "updates")
LANES = ("rgb", "seg_a", "seg_b")
QUALITY = {
    "motion_mae": "RGB 运动 MAE ↓", "static_miou": "首帧静止 mIoU",
    "seg_a_miou": "分割 A · mIoU ↑", "seg_b_miou": "分割 B · mIoU ↑", "ab_miou": "配色一致性 ↑",
}
SEGMENT = {
    "boundary_f": "边界 F ↑", "nearest_miou": "最近色 mIoU ↑",
    "cross_chunk": "跨块首帧命中率 ↑", "recovery": "重现后命中率 ↑",
    "loss_proxy": "前景丢失率 ↓", "wrong_id_proxy": "身份错配率 ↓",
}
EFFICIENCY = {
    "rgb_fps": "RGB 帧 / 秒 ↑", "rgb_seconds": "RGB 耗时 (s)", "ttff_s": "首帧就绪 (s)",
    "age_p95_ms": "帧龄 P95 (ms)", "evaluation_s": "评测耗时 (s)",
}


def _video(path, cfg):
    cap = cv2.VideoCapture(str(path))
    try:
        size = [int(cap.get(i)) for i in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
        if (not cap.isOpened() or size != cfg["size"] or
                int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != cfg["frames"] or
                abs(cap.get(cv2.CAP_PROP_FPS) - cfg["fps"]) > .01):
            raise ValueError(f"Incompatible or missing video: {path}")
    finally:
        cap.release()


def _load(run):
    paths = list(run.glob("*/*/scores.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one scored sample in {run}")
    folder = paths[0].parent
    cfg = json.loads((folder / "config.json").read_text())
    protocol = {k: cfg.get(k) for k in PROTOCOL}
    if any(v is None for v in protocol.values()) or cfg["lanes"] != list(LANES):
        raise ValueError(f"Incomplete protocol or missing RGB/A/B lanes in {run}")
    if (folder.parent.name, folder.name) != (cfg["case"], str(cfg["seed"])):
        raise ValueError(f"Run directory conflicts with case or seed: {folder}")
    keys = {"reference.png", "prompt.txt", "code_video.mp4", f"{cfg['case']}.npz"}
    if not keys <= cfg["inputs"].keys() or not all(
            re.fullmatch("[0-9a-f]{64}", value)
            for value in [cfg["history_sha256"], *cfg["inputs"].values()]):
        raise ValueError(f"Missing or invalid input hashes in {run}")

    scores = json.loads(paths[0].read_text())
    keep = {"chunk_count", "id_names", *QUALITY, *EFFICIENCY}
    traces = {}
    for lane in LANES:
        rows = json.loads((folder / f"{lane}.json").read_text())
        traces[lane] = [[r[k] for k in ("start", "end", "seed", "history", "text")] for r in rows]
        if (not rows or [r["start"] for r in rows] != [0] + [r["end"] for r in rows[:-1]]
                or rows[-1]["end"] != cfg["frames"]
                or any(not 0 < r["end"] - r["start"] <= cfg["chunk"] for r in rows)):
            raise ValueError(f"Invalid chunk coverage: {folder}/{lane}.json")
        if lane != "rgb":
            keep.update(f"{lane}_{k}" for k in [*SEGMENT, "per_id"])
            if len(scores[f"{lane}_per_id"]) != len(scores["id_names"]):
                raise ValueError(f"Missing per-ID scores in {run}")
    for name in (*LANES, "reference", "gt"):
        _video(folder / f"{name}.mp4", cfg)
    return folder, cfg, {k: scores[k] for k in sorted(keep)}, traces


def compare(runs: list[Path], output: Path):
    """Validate conditioning before copying any assets. Keep only the reported metrics."""
    loaded = {}
    for run in runs:
        folder, cfg, scores, traces = _load(run)
        key = cfg["model"]
        if key not in MODELS or key in loaded:
            raise ValueError(f"Unknown or duplicate model: {key}")
        if loaded:
            _, ref, baseline, timings = next(iter(loaded.values()))
            for field in PROTOCOL:
                if cfg[field] != ref[field]:
                    raise ValueError(f"Different {field} in {run}")
            if scores["id_names"] != baseline["id_names"] or traces != timings:
                raise ValueError(f"Different objects or conditioning traces in {run}")
        loaded[key] = (folder, cfg, scores, traces)
    if loaded.keys() != MODELS.keys():
        raise ValueError("Expected exactly one run each for h3, eden and mundo")

    base, reference, first, traces = loaded["h3"]
    sections = {"画面与身份": QUALITY, "运行效率": EFFICIENCY}
    for lane in LANES[1:]:
        columns = {f"{lane}_id_{i}": f"{i} · {name} IoU ↑"
                   for i, name in enumerate(first["id_names"], 1)}
        sections[f"分割 {lane[-1].upper()}"] = {
            **columns, **{f"{lane}_{k}": v for k, v in SEGMENT.items()}}

    output.mkdir(parents=True, exist_ok=False)
    for filename in ("reference.mp4", "gt.mp4"):
        shutil.copyfile(base / filename, output / filename)
    data = {}
    for key, name in MODELS.items():
        src, cfg, scores, _ = loaded[key]
        dest = output / key
        dest.mkdir()
        for lane in LANES:
            for ext in ("mp4", "json"):
                shutil.copyfile(src / f"{lane}.{ext}", dest / f"{lane}.{ext}")
        dump(dest / "config.json", cfg)
        dump(dest / "scores.json", scores)
        if (src / "audit.json").is_file():
            shutil.copyfile(src / "audit.json", dest / "audit.json")
        metrics = dict(scores)
        for lane in LANES[1:]:
            for i, value in enumerate(scores[f"{lane}_per_id"], 1):
                metrics[f"{lane}_id_{i}"] = value
        data[key] = dict(name=name, steps=cfg.get("steps"), metrics=metrics,
                         audited=(dest / "audit.json").exists())

    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", *MODELS.values()])
        for section in sections.values():
            for metric in section:
                writer.writerow([metric, *(model["metrics"][metric] for model in data.values())])
    payload = dict(models=data, sections=sections, config={k: reference[k] for k in PROTOCOL},
                   chunks=traces)
    embedded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (output / "index.html").write_text(HTML.replace("$DATA", embedded), encoding="utf-8")


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Understand Before Bench · 流式视频生成对比</title>
<meta name="description" content="在同一条 CodeVideoBench 参考视频上，对照 MiniMax-H3、EdenLive 5B 和 Mundo-H3 的生成视频、身份分割和生成耗时。">
<link rel="icon" href="data:,">
<style>
*{box-sizing:border-box}body{--line:#dae1e1;--ink:#182830;--accent:#006952;color:var(--ink);
font:14px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums;margin:auto;max-width:1640px;padding:22px 3% 40px}
header,nav,.row,figcaption{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}
header{border-bottom:1px solid var(--line);padding-bottom:14px}
a,summary{color:var(--accent);text-underline-offset:3px;cursor:pointer}
header strong,header a,header div,figcaption span,figcaption a{display:flex;align-items:center;gap:7px}
header strong{font-size:18px}header div{gap:24px}header a{font-weight:550;color:var(--ink);text-decoration:none}
header a:hover{color:var(--accent);text-decoration:underline}
header strong svg{color:white;height:31px;width:31px;padding:4px;background:var(--accent);border-radius:6px}
strong{font-size:15px}h1{font-size:23px;margin:0}p{color:#56676e;margin:6px 0;overflow-wrap:anywhere}
.sample{margin:0 0 4px;font-size:12px;font-weight:600;color:var(--accent)}
.row{margin:18px 0 12px}.modes{display:flex;gap:3px;background:#edf2f2;padding:3px;border-radius:6px}
button,select{font:inherit;color:inherit;cursor:pointer;border:0;background:none;padding:0 12px;height:34px;border-radius:4px}
button:hover,select:hover{background:#dfeee9}button[aria-pressed=true],#play{background:var(--accent);color:white}
button:disabled{color:#aab5b5;cursor:default}main{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
figure{margin:0;min-width:0;position:relative}figcaption{font-size:15px;font-weight:600;border-top:3px solid #76868d;padding:5px 0;gap:2px}
figure[aria-busy=true]::after{content:'加载中';position:absolute;inset:41px 0 0;display:grid;place-items:center;color:white;background:#101616;border-radius:4px;pointer-events:none}
figcaption a,.zoom{color:#53666c;padding:0;width:28px;height:28px;justify-content:center}
figcaption a:hover{color:var(--accent)}.zoom{display:grid;place-items:center}
figcaption span:last-child{gap:0}figcaption svg{width:16px;height:16px}
figure:nth-child(2) figcaption{border-color:#00775f}figure:nth-child(3) figcaption{border-color:#3d70bc}
figure:nth-child(4) figcaption{border-color:#b85737}video{display:block;width:100%;background:#101616;object-fit:contain;border-radius:4px;cursor:zoom-in}
main.focus{display:block;max-width:1100px;margin:0 auto}main.focus figure:not(.active){display:none}
main.focus video{max-height:60vh;cursor:zoom-out}
nav{flex-wrap:nowrap;gap:6px;padding:14px 0;border-bottom:1px solid var(--line)}
nav button{display:grid;place-items:center;width:36px;padding:0}#play{border-radius:50%}#play:hover{background:#005b4c}
svg{width:18px;height:18px;stroke:currentColor;
stroke-width:2;fill:none;stroke-linecap:round;stroke-linejoin:round}input{accent-color:var(--accent);min-width:0;width:100%}
label{position:relative;display:flex;align-items:center;flex:1;margin:0 10px}
i{position:absolute;top:-3px;height:6px;border-left:2px solid #677c80;pointer-events:none}
output{white-space:nowrap;text-align:right;min-width:136px;font-family:monospace}
details p{max-width:100ch}.meta{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:5px 16px}
.meta details[open]{width:100%}
.metrics{margin-top:20px;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px 30px}
table{width:100%;border-collapse:collapse;text-align:right;table-layout:fixed;font-size:14px}
td,th{padding:7px 6px;border-bottom:1px solid #e7ebeb;overflow-wrap:anywhere}
th{color:#4b5d65;font-weight:550;font-size:13px}th:first-child{text-align:left;width:35%;padding-left:0}
thead th:nth-child(2){color:#00755e}thead th:nth-child(3){color:#305eaa}thead th:nth-child(4){color:#a04b2d}
thead th{border-bottom-color:#bec9ca}thead th:first-child{color:var(--ink);font-size:16px;font-weight:650}
tr:hover td{background:#f4f7f6}td.best{font-weight:650;color:#00654f;background:#e9f6ef}
section p,footer,.meta{font-size:13px}footer{margin-top:20px;line-height:1.8;border-top:1px solid var(--line);padding:14px 0}footer a{margin-right:12px}
summary{font-weight:600}#error{color:#a42c12}#text{white-space:pre-wrap}
@media(max-width:1040px){main{grid-template-columns:1fr 1fr}.metrics{grid-template-columns:1fr}}
@media(max-width:680px){body{padding:12px}header{gap:6px}header strong{font-size:15px}h1{font-size:18px}
header div{gap:4px}header a{font-size:0;padding:4px;gap:0}header strong svg{height:25px;width:25px}
figcaption a{display:none}.meta{font-size:12px}#info{font-size:12px}
main{gap:8px}figcaption{font-size:13px}nav{flex-wrap:wrap}label{flex:0 0 100%;order:-1;margin:6px 0}
output{font-size:12px;min-width:0}select{padding:0 3px;width:64px}td,th{padding:6px 3px;font-size:12px}
th:first-child{width:34%}thead th:first-child{font-size:14px}.row{margin:12px 0}.metrics{gap:16px}}
@media(max-width:410px){nav{gap:2px}nav button{width:30px}select{width:56px;padding:0;font-size:12px}output{font-size:11px}}
</style>
<header><strong><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2M7 12h10"/></svg>Understand Before Bench</strong>
<div><a href="https://github.com/forthloth/understand-before-bench" target="_blank" rel="noopener noreferrer" title="GitHub 仓库" aria-label="GitHub 仓库">
<svg viewBox="0 0 24 24"><path d="m18 16 4-4-4-4M6 8l-4 4 4 4M14.5 4l-5 16"/></svg>GitHub</a>
<a href="metrics.csv" download title="下载指标 CSV" aria-label="下载指标 CSV">
<svg viewBox="0 0 24 24"><path d="M12 15V3M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5"/></svg>指标 CSV</a></div></header>
<div class="row"><div><p class="sample">CodeVideoBench</p><h1>流式视频生成对比</h1><p id="info"></p></div>
<div class="modes" role="group" aria-label="视频轨道">
<button data-lane="rgb">RGB</button><button data-lane="seg_a">分割 A</button><button data-lane="seg_b">分割 B</button>
</div></div>
<main></main>
<nav aria-label="同步播放">
<!-- Lucide icons, ISC License. Copyright (c) 2026 Lucide Icons and Contributors.
Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee
is hereby granted, provided that the above copyright notice and this permission notice appear in all copies.
THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING
ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL,
DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE
USE OR PERFORMANCE OF THIS SOFTWARE.

Feather-derived icons, MIT License. Copyright (c) 2013-present Cole Bemis.
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all copies or substantial portions
of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE. -->
<button id="prev" title="上一帧" aria-label="上一帧"><svg viewBox="0 0 24 24"><path d="M13.971 4.285A2 2 0 0 1 17 6v12a2 2 0 0 1-3.029 1.715l-9.997-5.998a2 2 0 0 1-.003-3.432zM21 20V4"/></svg></button>
<button id="play" aria-label="播放" title="播放"></button>
<button id="next" title="下一帧" aria-label="下一帧"><svg viewBox="0 0 24 24"><path d="M10.029 4.285A2 2 0 0 0 7 6v12a2 2 0 0 0 3.029 1.715l9.997-5.998a2 2 0 0 0 .003-3.432zM3 4v16"/></svg></button>
<label><input type="range" aria-label="帧序号" min="0" value="0" step="1"></label>
<output></output>
<select aria-label="播放速度"><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option></select>
</nav>
<p id="error" role="alert"></p><div class="meta"><p id="condition"></p>
<details><summary>当前块提示词</summary><p id="text"></p></details></div>
<div class="metrics"></div>
<footer><details><summary>原始指标、配置与分块记录</summary><div id="links"></div></details>
<p>样本来源 <a href="https://huggingface.co/datasets/code-video-model/CodeVideoBench">CodeVideoBench</a> ·
<a href="https://huggingface.co/MiniMaxAI/MiniMax-H3">MiniMax-H3</a>
<a href="https://github.com/VAST-AI-Research/EdenLive">VAST · EdenLive</a>
<a href="https://github.com/Luo-Yihang/Mundo">Mundo</a></p></footer>
<script>
const {models,sections,config:c,chunks}=$DATA;
const $=q=>document.querySelector(q), make=(tag,parent,text='')=>{
  const node=document.createElement(tag);node.textContent=text;parent.append(node);return node;
};
const entries=Object.entries(models), n=c.frames-1, seek=$('input'), play=$('#play'), rate=$('select');
const names=['参考视频',...entries.map(([,m])=>m.name)];
const icons={
  play:'<path d="M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z"/>',
  pause:'<rect x="14" y="3" width="5" height="18" rx="1"/><rect x="5" y="3" width="5" height="18" rx="1"/>',
  expand:'<path d="M8 3H5a2 2 0 0 0-2 2v3M21 8V5a2 2 0 0 0-2-2h-3M3 16v3a2 2 0 0 0 2 2h3M16 21h3a2 2 0 0 0 2-2v-3"/>',
  shrink:'<path d="M8 3v3a2 2 0 0 1-2 2H3M21 8h-3a2 2 0 0 1-2-2V3M3 16h3a2 2 0 0 1 2 2v3M16 21v-3a2 2 0 0 1 2-2h3"/>',
  download:'<path d="M12 15V3M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5"/>'
};
function icon(node,id,title){
  node.title=title;node.setAttribute('aria-label',title);
  node.innerHTML=`<svg viewBox="0 0 24 24" aria-hidden="true">${icons[id]}</svg>`;
}
const videos=names.map(name=>{
  const tile=make('figure',$('main')),caption=make('figcaption',tile);
  const title=make('span',caption,name), actions=make('span',caption);
  const link=make('a',actions), zoom=make('button',actions);
  icon(link,'download','下载视频');zoom.className='zoom';icon(zoom,'expand','放大 '+name);
  const v=make('video',tile);v.muted=true;v.playsInline=true;v.preload='auto';
  v.onclick=zoom.onclick=()=>{
    const expanded=tile.classList.toggle('active');
    $('main').classList.toggle('focus',expanded);
    icon(zoom,expanded?'shrink':'expand',expanded?'返回对照':'放大 '+title.textContent);
  };
  v.style.aspectRatio=c.size.join(' / ');
  return v;
});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape')$('figure.active .zoom')?.click();
});
if(c.case==='robotics_simulation_01_a')$('h1').textContent='机器人实验室 · 流式视频生成对比';
$('#info').textContent=`${c.case} · 种子 ${c.seed} · ${c.size.join(' × ')} · ${c.frames} 帧 · ${c.fps} fps`;
seek.max=n;
let lane='rgb', raf=0, playing=false, token=0, lastChunk=-1;
function show(frame) {
  seek.value=frame;
  $('output').textContent=`${frame}/${n} 帧 · ${(frame/c.fps).toFixed(2)} s`;
  $('#prev').disabled=frame===0;$('#next').disabled=frame===n;
  const index=chunks[lane].findIndex(r=>frame<r[1]);
  if(index===lastChunk)return;
  lastChunk=index;
  const [start,end,seed,history,text]=chunks[lane][index];
  const palette=lane==='seg_b'?' · B 展示交换后的原始配色，左侧真值沿用 A 配色。':'';
  const views=history>1?`H3 和 Mundo 使用 ${history} 帧历史，EdenLive 取末帧`:'三模型各使用 1 张条件图';
  $('#condition').textContent=`第 ${index+1} / ${chunks[lane].length} 块 · 帧 ${start} 至 ${end-1} · 块种子 ${seed} · ${views}${palette}`;
  $('#text').textContent=text;
}
function jump(frame) {
  show(Math.min(n,Math.max(0,frame)));
  for(const v of videos)if(v.readyState)v.currentTime=(+seek.value+.25)/c.fps;
}
function stop() {
  playing=false;token++;cancelAnimationFrame(raf);icon(play,'play','播放');
  videos.forEach(v=>v.pause());
}
function tick() {
  const t=videos[0].currentTime;
  if(videos[0].ended){stop();jump(n);return}
  show(Math.min(n,Math.floor(t*c.fps)));
  for(const v of videos.slice(1))if(!v.seeking&&Math.abs(v.currentTime-t)>1/c.fps)v.currentTime=t;
  raf=requestAnimationFrame(tick);
}
play.onclick=async()=>{
  if(playing){stop();jump(+seek.value);return}
  if(+seek.value===n)jump(0);
  const id=++token;playing=true;icon(play,'pause','暂停');
  try{await Promise.all(videos.map(v=>v.play()));if(id===token)tick()}
  catch(e){if(id===token){stop();$('#error').textContent='同步播放失败，请检查浏览器的视频解码支持。'}}
};
seek.oninput=()=>{stop();jump(+seek.value)};
$('#prev').onclick=()=>{stop();jump(+seek.value-1)};
$('#next').onclick=()=>{stop();jump(+seek.value+1)};
rate.onchange=()=>videos.forEach(v=>v.playbackRate=+rate.value);
// Some static hosts serve MP4 without byte ranges. Cache short clips as seekable
// blobs for this page's lifetime, and keep direct file URLs for offline reports.
const sources=new Map();
function source(path) {
  if(location.protocol==='file:')return path;
  if(!sources.has(path))sources.set(path,fetch(path).then(response=>{
    if(!response.ok)throw Error(response.status);
    return response.blob();
  }).then(blob=>URL.createObjectURL(blob)).catch(error=>{
    sources.delete(path);throw error;
  }));
  return sources.get(path);
}
let loadId=0;
function switchLane(next) {
  stop();lane=next;lastChunk=-1;
  document.querySelectorAll('[data-lane]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.lane===lane));
  $('#error').textContent='';
  $('figcaption span').textContent=lane==='rgb'?'参考视频':'G · 可见身份真值';
  const files=[lane==='rgb'?'reference':'gt',...entries.map(([key])=>key+'/'+lane)];
  const id=++loadId;
  let pending=videos.length;
  play.disabled=true;
  videos.forEach(async(v,i)=>{
    const tile=v.parentElement, link=tile.querySelector('a'), path=files[i]+'.mp4';
    link.href=path;link.download=files[i].replace('/','-')+'.mp4';
    v.setAttribute('aria-label',tile.querySelector('span').textContent);
    tile.setAttribute('aria-busy','true');
    v.removeAttribute('src');v.load();
    v.onerror=()=>{
      if(id!==loadId)return;
      if(v.src.startsWith('blob:'))URL.revokeObjectURL(v.src);
      sources.delete(path);
      tile.removeAttribute('aria-busy');
      play.disabled=true;stop();
      $('#error').textContent=`无法加载 ${path}，请重新选择视频轨道。`;
    };
    v.onloadedmetadata=()=>{
      v.currentTime=(+seek.value+.25)/c.fps;v.playbackRate=+rate.value;
    };
    v.onloadeddata=()=>{
      tile.removeAttribute('aria-busy');
      pending--;
      play.disabled=pending>0;
    };
    try {
      const url=await source(path);
      if(id===loadId)v.src=url;
    } catch {
      if(id===loadId)v.onerror();
    }
  });
  document.querySelectorAll('label i').forEach(t=>t.remove());
  for(const [start] of chunks[lane].slice(1))make('i',$('label')).style.left=100*start/n+'%';
  show(+seek.value);
}
document.querySelectorAll('[data-lane]').forEach(b=>b.onclick=()=>switchLane(b.dataset.lane));
switchLane('rgb');
const note=[
  `身份 IoU 衡量独立生成的分割，排除首帧。距最近标签色超过 ${c.threshold} 时判作背景。配色一致性按首帧映射还原。RGB 运动误差只比较相邻帧的灰度变化。`,
  'MiniMax-H3 使用常驻服务，另两项计入每块的进程冷启动。帧龄按串行生成模拟，评测单独计时。',
  '最近色结果不设距离阈值。跨块和重现命中要求同 ID 的 IoU 至少为 0.5。∅ 表示没有可计分的对象或事件。',
  '丢失与错配按真值对象上占比过半的预测标签统计。重现窗口为重新可见后的半秒。'
];
Object.entries(sections).forEach(([title,metrics],i)=>{
  const section=make('section',$('.metrics')),table=make('table',section),head=table.createTHead().insertRow();
  make('th',head,title);
  for(const [,m] of entries)make('th',head,m.name);
  const body=table.createTBody();
  for(const [key,label] of Object.entries(metrics)) {
    const row=body.insertRow();make('th',row,label).scope='row';
    const values=entries.map(([,m])=>m.metrics[key]);
    const highlight=(label.endsWith('↑')||label.endsWith('↓'))&&key!=='rgb_fps'&&values.every(Number.isFinite);
    const best=(label.endsWith('↑')?Math.max:Math.min)(...values);
    for(const value of values){
      const cell=make('td',row,value==null?'∅':value.toFixed(value>=10000?0:value>=10?2:4));
      if(value==null)cell.title='无对应事件或可计分对象';
      if(highlight&&value===best&&values.some(v=>v!==best))cell.className='best';
    }
  }
  make('p',section,note[i]);
});
for(const [key,m] of entries){
  const line=make('p',$('#links'));make('strong',line,m.name+(m.steps?` · ${m.steps} 步`:'')+'　');
  for(const [file,label] of Object.entries({config:'配置',scores:'指标',rgb:'RGB',seg_a:'分割 A',seg_b:'分割 B'}))
    make('a',line,label).href=`${key}/${file}.json`;
  if(m.audited)make('a',line,'输入核验').href=`${key}/audit.json`;
}
</script></html>"""
