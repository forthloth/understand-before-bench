"""A portable report. Paths are relative so the run directory can be moved."""
import csv
from html import escape
import json
from statistics import mean

from .media import dump


def report(folder):
    rows = []
    for file in sorted(folder.glob("*/*/scores.json")):
        cfg = json.loads(file.with_name("config.json").read_text())
        row = {k: cfg[k] for k in ("case", "seed", "model", "steps", "chunk", "history", "frames", "threshold")}
        row.update(json.loads(file.read_text()))
        row["path"] = file.parent.relative_to(folder).as_posix()
        row["protocol"] = ("frame" if row["chunk"] == 1 else
                           "offline" if row["chunk"] >= row["frames"] and not cfg["updates"] else "chunk")
        rows.append(row)
    if not rows:
        raise ValueError(f"No complete scores in {folder}")
    fields = list(dict.fromkeys(k for row in rows for k in row if not isinstance(row[k], list)))
    with (folder / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for key in ("rgb_fps", "age_p95_ms", "motion_mae", "static_miou", "seg_a_miou", "seg_b_miou",
                "ab_miou", "x_miou", "both_correct", "both_wrong"):
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            summary[key] = {"mean": mean(values), "n": len(values)}
    dump(folder / "summary.json", dict(groups=len(rows), metrics=summary))
    payload = json.dumps(rows, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    page = HTML.replace("$NAME", escape(folder.name)).replace("$ROWS", payload)
    (folder / "index.html").write_text(page)


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>$NAME · Understand Before Bench</title>
<style>
*{box-sizing:border-box}body{font:15px/1.55 system-ui,sans-serif;color:#182627;margin:0 auto;padding:24px;max-width:1460px}
header,nav{display:flex;align-items:center;gap:16px;flex-wrap:wrap}header{justify-content:space-between}
h1{font-size:24px;margin:0;overflow-wrap:anywhere}a{color:#006854}p{color:#485754;margin:12px 0}
select,button{font:inherit;padding:5px;max-width:100%}button{color:white;background:#05644e;border:0;width:76px;cursor:pointer}
main{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:14px 0}
figure{margin:0}video{display:block;width:100%;background:#111;aspect-ratio:1.8;object-fit:contain}
figcaption{font-weight:600;margin-bottom:5px}input{flex:1;min-width:110px;accent-color:#05644e}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(142px,1fr));margin:12px 0;border-top:1px solid #cfd7d5}
dl div{padding:12px 0}dt{font-size:13px;color:#485754}dd{font-size:20px;margin:0;font-variant-numeric:tabular-nums}
output{font-variant-numeric:tabular-nums;min-width:96px}main.short{grid-template-columns:repeat(2,minmax(0,1fr))}
@media(max-width:850px){body{padding:12px}main{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}figcaption{font-size:13px}}
</style>
<header><h1>$NAME</h1><nav><a href="results.csv">逐组 CSV</a><a href="summary.json">汇总</a>
<a id="details">本组指标</a><a id="trace">文字与时序</a></nav></header>
<p><select id="sample" aria-label="样本"></select> <span id="info"></span></p>
<main></main>
<nav><button id="play">播放</button><input type="range" min="0" value="0" step="1" aria-label="帧"><output></output></nav>
<dl></dl>
<p>身份 mIoU 排除首帧。分割 B 沿用交换后的首帧配色，计分时按固定映射还原。
X 从首帧真值出发，仅用生成的 RGB 做光流跟踪。结果用于诊断，仍需人工核验。</p>
<p>延迟按 24 fps 输入、各块串行生成模拟。整段输入和分块输入的结果分别解读。</p>
<script>
const rows=$ROWS;
const el=q=>document.querySelector(q), sample=el('select'), grid=el('main'), seek=el('input'), play=el('button');
let videos=[], playing=false, ticks=0;
rows.forEach((r,i)=>sample.add(new Option(`${r.case}  /  ${r.seed}`,i)));
function pause(){playing=false; videos.forEach(v=>v.pause()); play.textContent='播放';cancelAnimationFrame(ticks)}
function frame(t){seek.value=t;el('output').textContent=`${seek.value} / ${seek.max} 帧`}
function jump(t){frame(t); videos.forEach(v=>v.currentTime=t/24)}
function tick(){
  const t=videos[0].currentTime;
  frame(Math.floor(t*24));
  if(videos[0].ended){pause();return}
  for(const v of videos.slice(1))if(Math.abs(v.currentTime-t)>.06)v.currentTime=t;
  if(playing)ticks=requestAnimationFrame(tick)
}
play.onclick=async()=>{
  if(playing){pause();return}
  if(+seek.value>=+seek.max)jump(0);
  playing=true; play.textContent='暂停';
  try{await Promise.all(videos.map(v=>v.play()));tick()}catch(e){pause()}
};
seek.oninput=()=>{pause();jump(+seek.value)};
sample.onchange=()=>{
  pause(); const r=rows[sample.value];grid.replaceChildren();videos=[];
  const items=[['reference','参考视频'],['rgb','生成 RGB']];
  if(r.x_miou!=null)items.push(['gt','G · 可见身份真值'],['x','X · RGB 跟踪']);
  if(r.seg_a_miou!=null)items.push(['seg_a','S · 配色 A']);
  if(r.seg_b_miou!=null)items.push(['seg_b','S · 配色 B']);
  grid.classList.toggle('short',items.length<=4);
  for(const [file,label] of items){
    const tile=document.createElement('figure'), v=document.createElement('video');
    v.muted=true;v.playsInline=true;v.preload='auto';v.src=`${r.path}/${file}.mp4`;
    const title=document.createElement('figcaption');title.textContent=label;
    tile.append(title,v);grid.append(tile);videos.push(v);
  }
  seek.max=r.frames-1;frame(0);
  el('#info').textContent=`${r.model} · ${r.protocol} · ${r.chunk_count} 块 · 每块至多 ${r.chunk} 帧 · 历史 ${r.history} 帧`;
  el('#details').href=r.path+'/scores.json';el('#trace').href=r.path+'/rgb.json';
  const metrics={rgb_fps:'RGB 帧/秒',ttff_s:'首帧就绪 / 秒',age_p95_ms:'帧龄 P95 / 毫秒',motion_mae:'运动 MAE',
    static_miou:'静态 mIoU',seg_a_miou:'A mIoU',seg_b_miou:'B mIoU',ab_miou:'A/B 一致性',x_miou:'X mIoU',
    seg_a_boundary_f:'A 边界 F',both_correct:'双方正确',seg_only:'仅 A 正确',x_only:'仅 X 正确',both_wrong:'双方错误'};
  el('dl').replaceChildren();
  for(const [key,label] of Object.entries(metrics))if(r[key]!=null){
    const box=document.createElement('div');box.innerHTML=`<dt>${label}</dt><dd>${Number(r[key]).toFixed(3)}</dd>`;el('dl').append(box)
  }
};
sample.onchange();
</script></html>"""
