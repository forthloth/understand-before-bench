# Understand Before Bench

评测同时使用参考视频、历史帧和文字的流式视频生成模型。一个 CodeVideoBench 样本和一个种子构成一组实验。对有标注的场景，独立生成一次 RGB、一次分割 A、一次换色分割 B，检查感知和渲染的身份错误是否发生在相同位置。

## 跑通第一条样本

Python 3.10+。在仓库根目录执行。使用系统 FFmpeg 或 `imageio-ffmpeg` 自带的可执行文件。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
export UBB_HOME="$PWD/../ubb-storage"
ubb fetch --case robotics_simulation_01_a
ubb run --name rgb-demo --model flow --chunk 1
```

打开 `$UBB_HOME/outputs/rgb-demo/index.html`。`flow` 是 CPU 流程基线，以光流传播历史画面，混入当前参考帧。文字控制仅支持 `grayscale`。同一命令的运行名需唯一，省略 `--name` 时自动生成时间戳。

### 加入身份评测

先按[场景渲染说明](tools/README.md)安装 Playwright 和 Chromium。以下命令直接从公开场景程序重建可见身份真值。已有 `labels` 时跳过渲染和导入。

```bash
ubb fetch --case all
node tools/render.mjs robot loft ball
ubb import-dense "$UBB_HOME/data/dense/robot" "$UBB_HOME/data/dense/loft" "$UBB_HOME/data/dense/ball"
ubb run --name cvb22 --case all --chunk 1 --history 2 --seed 123
ubb score "$UBB_HOME/outputs/cvb22"
```

固定版本有 22 组原始输入，均为 24 fps、124 帧。内置 `robotics_simulation_01_a`、`architectural_cinematics_01`、`physical_grounding_02` 三组身份标注的生成方法。其余样本默认只做 RGB、时序和运动诊断。`score` 使用保存的生成结果重新评分，并检查输入哈希。用 `--case` 和 `--seed` 各接多个值即可组合跑批。

## MiniMax H3

在已配置 MiniMax H3 Ref2VA 的 SGLang 环境启动单卡服务。脚本使用本机离线权重，默认读 `$UBB_HOME/weights/MiniMax-H3/Ref2VA`。可以用 `H3_MODEL` 指向已有权重目录。

```bash
GPU=0 PORT=30000 sh scripts/serve_h3.sh
```

在同机另一个终端激活评测环境。已有兼容服务时直接指定 `/v1` 地址。服务必须能访问请求里的本地文件路径。

```bash
source .venv/bin/activate
export UBB_HOME="$PWD/../ubb-storage"
export UBB_H3=http://127.0.0.1:30000/v1
ubb run --model h3 --name robot-h3 --chunk 62 --history 2 --seed 123 --steps 6
ubb audit-h3 "$UBB_HOME/outputs/robot-h3"
```

这是 **Ref2VA 分块续写**。每块请求独立，历史按时间顺序作为多张图片传入，没有跨块 KV 缓存。124 帧分两块，一组需要 6 次请求。适配器按 24 fps、864×480 运行。服务接受 4 到 15 秒，帧数对齐到 `17k+5`。62 帧块用本块末帧重复补到 107 帧，只提交输出前 62 帧。`audit-h3` 在相同编解码环境下重新编码允许读取的参考片段，逐像素检查输入以及上一块传来的历史帧。

6 步用于流程验证，正式比较应固定采样步数、分辨率、种子和分块协议。`--steps` 默认 20。`--rgb-only` 单独运行 RGB。`--chunk 124` 对完整样本提供整段参考。H3 每块都承担最短时长的推理成本，小块会显著增加总计算量。

## 流式接口

```bash
ubb run --model flow --chunk 13 --updates examples/updates.json --history 4
ubb run --model my_model:build --history-video past.mp4 --history 8 --chunk 12 --rgb-only
```

`--history-video` 接收开始评测前已存在的 24 fps RGB 视频，取末尾至多 `history` 帧。默认用 `reference.png` 初始化 RGB。分割只从首帧身份配色初始化。`--updates` 是以零起始帧号为键的 JSON 字典，值替换当前 RGB 提示词。遇到更新会提前截断当前块。示例在第 48 帧切换到灰度，第 80 帧恢复彩色。使用外部历史时应自行保证其时间早于待测片段。

新模型只需提供一个可导入的 Python 工厂。每条生成轨迹会新建会话，模型可以在会话内部保留缓存。`weights` 为仓库外的权重目录。

```python
from ubb.stream import Chunk

def build(weights):
    return MySession(weights)

class MySession:
    def __init__(self, weights):
        self.model = load_your_model(weights)

    def generate(self, c: Chunk):
        return self.model.predict(reference=c.reference, history=c.history,
                                  prompt=c.text, seed=c.seed, task=c.task)
```

`reference` 为已到达的当前片段，`history` 为已提交画面。两者都是 `uint8 [T,H,W,3]` RGB 数组。生成结果须与 `reference` 同形同类型。`task` 为 `rgb` 或 `seg`。`start` 是当前起始帧，`seed` 为组种子加起始帧号。调度器传入独立副本，模型未收到未来视频、未来文字或后续真值。插件在本机进程运行，应使用可信代码。

| 协议 | 可见参考 | 解释 |
|---|---|---|
| `frame` | 每次一帧 | 逐帧因果输入 |
| `chunk` | 等齐本块再生成 | 块内首帧最多前看 `chunk-1` 帧 |
| `offline` | 一次拿完整片段 | 离线对照 |

## 输出与指标

每组写入 `outputs/<运行名>/<场景>/<种子>/`。运行目录下 `index.html` 支持换样本、播放及逐帧对照。`results.csv` 每组一行，`summary.json` 给出各项均值和有效组数。不同协议的结果请分别汇总。

| 文件 | 内容 |
|---|---|
| `config.json` | 输入哈希、帧数、尺寸、种子、阈值和分块设置 |
| `rgb.mp4`、`seg_a.mp4`、`seg_b.mp4` | 三条独立生成轨迹。分割评分读取同名 `.npy`，避免预览视频二次压缩 |
| `reference.mp4`、`gt.mp4`、`x.mp4` | 参考视频、可见身份真值 G、RGB 光流跟踪 X |
| `rgb.json`、`seg_a.json`、`seg_b.json` | 每块半开区间、种子、文字、历史长度、生成耗时和模拟帧龄 |
| `scores.json` | 逐 ID、跨块、遮挡恢复及感知与渲染联合诊断 |
| `rgb/`、`seg_a/`、`seg_b/` | H3 专用，按块保存实际请求、历史 PNG、参考片、服务回执与原始生成片 |

- **G 对 S**。排除首帧，逐个前景 ID 跨时累计交并，再对有效 ID 等权平均。报告最近色和颜色距离阈值两种口径，`--threshold 64` 沿用先导分析，需在开发集固定。`static_miou` 始终使用首帧。边界 F 容差为画面对角线的 0.5%。
- **A 对 B**。B 循环置换首帧前景配色，两个对象时即互换，使用同样的提示词和分块种子。按首帧映射解码，始终保持 ID 固定。两种配色完全一致也可能同时跟错。
- **G 对 X**。用首帧标注初始化，之后只看生成 RGB，用 DIS 光流传播标签。`wrong_id_proxy`、`loss_proxy` 根据真值可见区域内过半数的标签统计。该代理会受到初始位置偏差和跟踪漂移影响，身份结论需结合盲评。
- **S 对 X**。每个可见对象每帧按同 ID 的 IoU ≥ 0.5 计命中。统计双方正确、仅 A 正确、仅 X 正确、双方错误。跨块取后续各块首帧，恢复率取完全消失再出现后半秒内的可见帧，按事件等权。可见性变化也可能由出画造成。
- **效率**。`rgb_fps` 只计 RGB 各次 `generate()` 调用，含适配器编解码、服务等待与传输。`ttff_s` 和 `age_p95_ms` 用 24 fps 输入时钟及实测串行调用耗时模拟，未连接真实显示设备。`evaluation_s` 单独计分。`motion_mae` 比较相邻帧灰度变化图，不代表主观画质。

## 仓库结构

```text
understand-before-bench/
  ubb/
    cli.py, runner.py       命令行与实验编排
    data.py, media.py       样本、标注、视频编码
    stream.py               分块、历史、指令、计时
    flow.py, h3.py          模型适配器
    metrics.py, audit.py    评测和请求校验
    report.py               HTML、CSV、JSON
  tools/                    程序场景标注
  scripts/                  H3 单卡服务
  examples/                 动态指令
  tests/                    离线测试
ubb-storage/
  data/Cases/               每个样本含 code_video.mp4、reference.png、prompt.txt
  data/labels/              <样本>.npz，含 ids[T,H,W]、palette[K+1,3]、names[K]
  weights/                  可链接已有权重
  outputs/                  视频、分数和可视化
  runtime/                  模型服务缓存
```

测试命令为 `python -m unittest discover -s tests -v`。数据取自 [CodeVideoBench](https://huggingface.co/datasets/code-video-model/CodeVideoBench) 的固定版本 `dc00c44a3b8719b0b94ef92c34d738aa6d5dea83`，由 CodeVideoBench contributors 发布。样本和程序的使用遵循原数据集各部分许可。仓库只包含评测代码、测试和说明。
