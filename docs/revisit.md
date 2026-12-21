# WorldRender 跨视角重访评分

在生成完一条完整 RGB 轨迹后，用 [WorldRender Cross-View](https://github.com/TencentARC/WorldRender/blob/e710c8c5c13506b9346e0d08f4d90820129ad3e0/benchmark/protocols.md)
提供的几何对应关系比较两个视角下的同一批表面。两帧均来自同一次生成。这个比较适用于
`i2v_self_rollout` 和 `self_rollout`，仅衡量场景外观的一致性。

```bash
python tools/prepare_worldrender.py --data "$UBB_HOME/data" --case cv_024
ubb run --model flow --case cv_024 --name revisit-demo --chunk 62 --rgb-only
CASE="$UBB_HOME/outputs/revisit-demo/cv_024/123"
python tools/score_revisit.py --data "$UBB_HOME/data" --case cv_024 \
  --video "$CASE/rgb.mp4" --output "$CASE/revisit.json"
```

生成器只能读取公开条件。`cross_view/eval` 下的端点和几何对应文件只用于评分。
评分器检查完整解码帧数、时间戳和对应点，再用裁剪后视频的零基局部帧号定位。
截断的冒烟测试输出不能用于重访评分。两端时间间隔包含端点邻域，严格的表面不可见时长还需扣除两侧各 `delta_s` 秒。

| 样本 | 总帧数 | 历史帧 | 重访帧 | 端点间隔 | 表面不可见时长 | 对应块数 |
|---|---:|---:|---:|---:|---:|---:|
| `cv_024` | 1674 | 130 | 1666 | 64 s | 60 s | 526 |
| `cv_045` | 1979 | 51 | 1971 | 80 s | 76 s | 2098 |

## CPU 颜色诊断

`color_diagnostic` 是本项目的辅助指标。将两帧双线性缩放到 1344×768，沿用官方
`correspondences.npz` 中去重后的 14×14 像素块配对。每个块取 0 到 1 的 RGB 均值，
底边只取有效像素。取全部对应块的通道平均绝对误差，记作 `aligned_mae`。
固定历史端，把同一批重访块打乱 64 次，随机种子为 123，取误差均值 `shuffled_mae`。

`shuffle_gain` 为打乱误差减去真实配对误差。正值表示几何配对有助于解释颜色相似性。
若任一端的块间颜色标准差按通道平均后不超过 `1/255`，`near_flat_support` 为真。
纯色画面能让两项误差都很低。即使两端都保留纹理，也应另查相机跟随、运动和接缝。

## 双向 DINOv2

可在装有 CPU PyTorch、Transformers 和 Pillow 的环境加上 `--dino-model /path/to/local/checkpoint`。
评分器只读取本机权重。有上游 `worldrender_bench` 包时，直接使用其
[特征提取与双向评分函数](https://github.com/TencentARC/WorldRender/blob/e710c8c5c13506b9346e0d08f4d90820129ad3e0/benchmark/worldrender_bench/feature_metrics.py)。
独立运行时使用兼容实现，`dino.implementation` 标明路径。

特征提取使用 ImageNet 归一化和底行复制填充至 770 像素。每对块计算源特征与目标 3×3 邻域内各块的余弦相似度，取最大值。
两个方向使用相同配对集并分别求均值，再取两者平均 `dino_bidirectional`。只比较使用相同权重和设置的结果。

官方指定 [DINOv2-Large](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c)。
Base 权重得到的值仅供本地诊断。单片脚本不验证权重版本，也不包含 SigLIP、GT-memory 查询指标或全套样本汇总，因此结果标记 `official_submission=false`。
