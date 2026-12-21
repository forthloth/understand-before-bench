# Mundo 单卡推理

`--model mundo` 将 Mundo LoRA 合并到 MiniMax H3 Ref2VA，接收当前参考片段、按时间排列的历史图和本块提示词。每块启动一个独立进程。首块使用初始外观图或标注图，后续块使用已提交的生成帧。

## 运行

主程序沿用仓库的 Python 环境。`UBB_MUNDO_PYTHON` 指向安装了 PyTorch、Transformers、FlashAttention 和 Mundo 渲染依赖的独立解释器。`UBB_MUNDO_SRC` 指向包含 `mundo/render/h3/model.py` 的完整 [Mundo 源码](https://github.com/Luo-Yihang/Mundo/tree/a0ff987ad7ce19dcdb70762a65f6069d2f52cf84) 根目录。示例使用第 1 号 GPU，进程内编号为 0。

```bash
export UBB_MUNDO_PYTHON=/path/to/mundo-env/bin/python
export UBB_MUNDO_SRC=/path/to/Mundo
export UBB_MUNDO_WEIGHTS=/path/to/weights
export CUDA_VISIBLE_DEVICES=1
python -m ubb run --model mundo --case robotics_simulation_01_a \
  --steps 6 --chunk 62 --history 2 --seed 123 --name mundo-smoke
```

`--rgb-only` 可先检查 RGB。124 帧样本会发起两次 62 帧推理。样本有两个及以上物体的身份标注时，完整运行还会为两种标签配色分别执行两次推理。6 步用于验证流程，正式实验需固定步数、分块和历史长度。

## 权重

预先准备以下文件。可用软链接复用已有权重，未设置 `UBB_MUNDO_WEIGHTS` 时使用主程序传入的权重目录。

```text
weights/
  Mundo/mundo_lora.safetensors
  H3/diffusion_models/minimax_h3_ref2va_bf16.safetensors
  H3/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors
  H3/vae/minimax_h3_video_vae_fp16.safetensors
  processor/
```

用 Hugging Face CLI 准备缺少的组件。`processor/` 仅需要下列配置和分词器文件。所列权重合计约 125 GB。

```bash
hf download Luo-Yihang/Mundo mundo_lora.safetensors \
  --revision cca93526cec394aac8270d16aaa6b15ed058acf5 --local-dir "$UBB_MUNDO_WEIGHTS/Mundo"
hf download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_ref2va_bf16.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors \
  vae/minimax_h3_video_vae_fp16.safetensors \
  --revision 0543966fbdce5ba05709a8f2031c94bdba629b4a --local-dir "$UBB_MUNDO_WEIGHTS/H3"
hf download Qwen/Qwen3-VL-32B-Instruct \
  chat_template.json config.json generation_config.json merges.txt preprocessor_config.json \
  tokenizer_config.json tokenizer.json video_preprocessor_config.json vocab.json \
  --revision 0cfaf48183f594c314753d30a4c4974bc75f3ccb --local-dir "$UBB_MUNDO_WEIGHTS/processor"
```

## 评测口径

- 每块只读取本次请求中的 `reference.npy`、`history.npy` 和 `request.json`。图像数组使用 24 fps、864×480、uint8 RGB。保留完整视场，按 H3 的 `17n+5` 时间网格重复末帧，例如 62 帧补到 73 帧。输出 `output.npy` 只保留前 62 帧。
- 官方 `ConditionEncoder` 将参考视频编码为 proxy，按顺序将最多 12 张历史图编码为 context。进程内调整原版 640×480、124 帧的几何参数。每块独立采样，跨块状态只通过历史图传递，未使用官方 34 帧重叠续写。块内可以看到整个已释放参考片段。
- 先释放 Qwen 和条件编码器，再按官方 `merge_lora` 合并全部更新并加载 `reference_view_embedding`。单卡直接使用未切片的主干和 PyTorch SDPA，实时计算调制投影，避免在磁盘另存合并权重。采样时联合更新音频和视频潜变量，仅解码 RGB。
- `mundo.json` 记录合并的更新数、推理各阶段耗时、补齐后的帧数和 PyTorch 峰值显存。主程序测得的块耗时包含独立进程启动及权重加载，不能据此推断模型常驻时的实时帧率。
