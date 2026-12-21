# 长参考视频与生成历史

当物体再次出现时，提供一张更早的生成帧能否改善身份恢复或外观一致性？在同一条参考视频内，固定模型、种子、历史图数量和重现前的生成结果，只改变一个分块的历史来源。该实验测量模型对外部历史图片的利用能力。H3 的每个请求独立运行，无法由此推断跨请求的内部记忆。

| 参考片 | 时长 | 基线 | 干预起始帧 | 可检验的问题 |
|---|---|---|---|---|
| WorldRender `cv_024` | 1674 帧，69.75 秒 | RGB | 1560 | 表面消失 60 秒后的外观一致性 |
| WorldRender `cv_045` | 1979 帧，82.46 秒 | RGB | 1920 | 表面消失 76 秒后的外观一致性 |
| PROWBench `prow_park` | 720 帧，30 秒 | RGB | 无 | 运动跟随、静止和分块接缝 |
| 双机器人直行、交叉 | 各 2304 帧，96 秒 | 每条路线分别生成分割 A 和 RGB | 仅 64 秒组在第 1920 帧干预 | 1 至 64 秒七档遮挡下的身份和外观恢复 |

完整实验含 31 条基线和 6 条历史干预轨迹。下文复现其中的 64 秒组和两种外部数据源。七档核心实验的 28 条基线及同步播放器见[双机器人实验](long-robots.md)。WorldRender 和 PROWBench 是独立数据源。合成机器人使用 CodeVideoBench 输入布局。三者不可混算总分。

## 条件与干预

先导设置采用 MiniMax-H3 Ref2VA、864×480、24 fps、6 步、单种子 123。当前参考块最多 120 帧，块内最多前看 119 帧。每块种子为 123 加上零基起始帧号。按服务要求，用当前块最后一帧补齐长度，生成后丢弃补帧。首块读取外观图或首帧 ID 图，后续块默认读取同一轨道最近两张生成帧。

`--fork-from` 指向完整基线。分叉前的块通过相对符号链接复用，并核对输入、生成像素哈希及请求条件。分叉块保留最新一帧，用检索帧替换倒数第二帧。下一块起恢复最近两帧策略。检索只使用已经到达的参考画面。

1. 取当前块中间帧作为查询。对于长度 `n`，块内偏移为 `n // 2`。
2. 从先前参考视频每 6 帧采样，候选帧距查询至少 60 秒。用 48×27 的 RGB 缩略图计算平均绝对误差。在与最小误差相差不超过 2 个灰度级的候选中取最新帧。
3. 从当前实验、当前轨道的历史输出中取相应生成帧。保存 `retrieval.json`、两张实际历史图和 `trace.json`。检索过程中不读对应点、出口标签或目标帧真值。

该规则在试验输入上调试过，检索到的帧可能与待评测表面不匹配。分析时同时检查检索帧和重现结果。额外的历史索引也消耗存储。两组只控制了传给生成器的图片数。

## 复现

按仓库说明启动 H3，设置 `UBB_HOME` 和 `UBB_H3`。使用同一台机器的文件系统和编解码环境执行以下命令。资源使用须遵守各来源的许可。

```bash
data="$UBB_HOME/data/long"
out="$UBB_HOME/outputs/long-pilot"
python tools/prepare_worldrender.py --data "$data"
python tools/prepare_prow.py --data "$data"
python tools/long_robots.py --data "$data" --gaps 64
```

先生成一组有干预的轨迹，再计算各组指标。以下函数在 Bash 中执行。任何错误都应先检查请求状态再决定是否重试。

```bash
set -e
run_long_pair() {
  python -m ubb.long_run --data "$data" --case "$1" --lane "$2" --output "$out"
  python -m ubb.long_run --data "$data" --case "$1" --lane "$2" \
    --output "$out/retrieved" --fork-from "$out" --fork-at "$3"
}
run_long_pair cv_024 rgb 1560
run_long_pair cv_045 rgb 1920
python -m ubb.long_run --data "$data" --case prow_park --output "$out"
python tools/score_prow.py --data "$data" --video "$out/prow_park/rgb/rgb.mp4" \
  --output "$out/prow_park/scores.json"
for lane in seg_a rgb
do
  run_long_pair long_robots_64s_straight "$lane" 1920
  run_long_pair long_robots_64s_cross "$lane" 1920
done
for run in "$out" "$out/retrieved"
do
  for key in cv_024 cv_045
  do
    python tools/score_revisit.py --data "$data" --case "$key" \
      --video "$run/$key/rgb/rgb.mp4" --output "$run/$key/scores.json"
  done
  python tools/score_long_robots.py --data "$data" --run "$run" --gap 64 \
    --output "$run/robots-64-scores.json"
done
```

`progress.json` 中的 `committed` 为已提交的有效帧数。`state=complete` 表示视频编码及轨迹写入完成。恢复运行时保留原始目录，重复相同命令，已完成块会先核对再跳过。中断但未提交的块会保留在 `.incomplete-*` 目录，重新运行可能发起新的请求。先确认服务端旧请求已经结束。不同版本的 OpenCV 可能将同一个 MP4 解码为略有差异的像素，断点校验和原始分割评分应使用生成环境。

## 结果解释

- [WorldRender 重访](revisit.md)使用几何配对颜色误差和打乱对照，另可选双向 DINOv2。需要同时检查镜头是否跟随以及画面是否退化为单色。
- [PROWBench](https://huggingface.co/datasets/AlayaLab/PROWBench/tree/b2475c4dd7134f3fb0493576a90d279391b6ea57) 的公园片段使用白模首帧和固定的中性提示，未使用包含未来信息的分段描述。缺少官方外观真值，仅报告运动误差、近静止比例和分块边界变化。
- [双机器人](long-robots.md)对比重现后的前 12 个完全可见帧和遮挡前的 12 帧。分割身份按固定 ID 计算，RGB 外观通过 GT 区域内的涂装和首帧模板判断。仅 64 秒组另有历史检索干预，其得分单列。
