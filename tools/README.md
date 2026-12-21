# 从场景程序生成可见身份标签

在仓库根目录执行。需要已安装的 `ubb`、Node.js 20+ 和 npm。首次使用需安装 Playwright 和 Chromium。

```sh
export UBB_HOME="${UBB_HOME:-$PWD/../ubb-storage}"
npm install --prefix tools --no-save --no-package-lock playwright@1.62.1
node tools/node_modules/playwright/cli.js install chromium

python -m ubb fetch --case robotics_simulation_01_a
node tools/render.mjs robot
python -m ubb import-dense "$UBB_HOME/data/dense/robot"
python -m ubb run --case robotics_simulation_01_a --model flow
```

同时处理三个场景时，先用 `python -m ubb fetch --case all` 准备原片，再运行以下命令。

```sh
node tools/render.mjs robot loft ball
python -m ubb import-dense "$UBB_HOME/data/dense/robot" "$UBB_HOME/data/dense/loft" "$UBB_HOME/data/dense/ball"
```

| 渲染参数 | CodeVideoBench 样本 | 前景 ID 顺序 |
|---|---|---|
| `robot` | `robotics_simulation_01_a` | 双足机器人、行人 |
| `loft` | `architectural_cinematics_01` | 沙发、楼梯及支架、躺椅 |
| `ball` | `physical_grounding_02` | 小球、保龄球、铃及铃舌、跷跷板及杯、木板 |

脚本使用 [CodeVideoBench 固定版本](https://huggingface.co/datasets/code-video-model/CodeVideoBench/tree/dc00c44a3b8719b0b94ef92c34d738aa6d5dea83/Programs)。Node 只获取所选场景和共享依赖，逐文件验证 SHA-256。Chromium 仅从内存读取这些文件，拦截其它页面请求。离线使用时将 `CVB_PROGRAMS` 指向本地 `Programs` 目录，其中应含 `shared` 和对应场景。可设置 `CHROME_BIN` 复用本机 Chrome。

渲染按 `t = i / 24` 采样 124 帧，分辨率 960×544。未标注的不透明物体仍参与遮挡，线条和透明度低于 0.9 的透明材质被忽略。`data/dense/<场景>/id_z*.png` 的红通道保存可见 ID，0 为背景，绿通道保存线性深度编码，近处较亮。`import-dense` 校验图像哈希后，将红通道、配色及对象名称写入 `data/labels/<样本>.npz`。重复运行会覆盖对应场景的产物，可指定新 `UBB_HOME` 做独立复现。
