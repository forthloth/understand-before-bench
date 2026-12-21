# EdenLive 5B 四步推理

`ubb/eden.py` 调用 [EdenLive](https://github.com/VAST-AI-Research/EdenLive) 的
`InferenceEngine` 和 `chunk_causal` 策略。每次调用接收一个已释放的参考片段、历史图像和该段提示词。
RGB 与两次分割分别运行。模型只通过本段提示词和历史图像区分生成任务。

## 准备环境

按上游说明单独安装 EdenLive 及其 PyTorch、Diffusers、Transformers 和 Triton 依赖。
使用 [5B few-step 权重](https://huggingface.co/VAST-AI/EdenLive/tree/4efc2c4c33af7863f6048e36c2bceb2c30bfae97)。
权重根目录应包含 `dit-5b`、`scheduler-5b`、`vae-5b`、`umt5`、`vision-encoder`。
将下面的示例路径替换为实际安装位置，在基准环境中运行。

```sh
export UBB_EDEN_PYTHON=/opt/envs/eden/bin/python
export UBB_EDEN_PYTHONPATH=/opt/EdenLive
export UBB_EDEN_WEIGHTS=/data/weights/EdenLive
export CUDA_VISIBLE_DEVICES=1
python -m ubb run --model eden --case robotics_simulation_01_a \
  --steps 4 --chunk 62 --history 2 --seed 123 --name eden-robot
```

`UBB_EDEN_PYTHONPATH` 可用冒号分隔额外依赖目录和上游源码目录。
省略 `UBB_EDEN_WEIGHTS` 时使用基准权重目录下的 `EdenLive/`。
`UBB_EDEN_CONFIG` 可指定本地配置，默认使用上游 `edenlive/configs/wan22_5b_720p_few_step.yaml`。
四步采样时间表和 BF16 精度保持不变，输出尺寸改为基准的 864×480，24 fps。

## 时间对齐

- EdenLive 的图像条件只用 `history[-1]`，即使调用方提供两帧。第一块从外观图或首帧标注起步，后续块从上一块提交的最后一帧续写。块内保留原生 KV 缓存，块间重新初始化。
- Wan 每次解码 `4n+1` 帧。第一块的锚点对应全片第 0 帧，后续块在开头多解码一帧并剔除锚点。仅用当前参考片段最后一帧补齐尾部。每个 62 帧块解码 65 帧，第一块保留 `[0,62)`，第二块保留 `[1,63)`。
- Proxy-DINO 按原生潜帧时间轴每四帧取一帧参考。续写时在参考开头重复本段第一帧，对齐不输出的锚点。每块只能访问本块参考，首帧最多可见同块后续 61 帧。报告应按分块生成解读。
- 每次调用独立启动 Python 进程并加载模型。外层的生成时间包含这些开销，不能据此推算常驻模型的实时吞吐。

## 单块复现

在基准仓库根目录执行以下命令，`REQUEST_DIR` 指向单块输入目录。

```sh
PYTHONPATH="$UBB_EDEN_PYTHONPATH" "$UBB_EDEN_PYTHON" ubb/eden.py "$REQUEST_DIR"
```

`request.json` 包含 `start`、`seed`、`fps`、`steps`、`task`、`text`、`weights`。
`reference.npy` 和 `history.npy` 为 RGB 顺序的 `uint8 [T,480,864,3]` 数组。
生成的 `output.npy` 与本块参考形状一致。
