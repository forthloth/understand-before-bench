#!/bin/sh
# Single GPU, loopback only. Run from the SGLang environment on the inference host.
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
store=${UBB_HOME:-"$(dirname "$repo")/ubb-storage"}
model=${H3_MODEL:-"$store/weights/MiniMax-H3/Ref2VA"}
gpu=${GPU:-0}
port=${PORT:-30000}
cache=$store/runtime/h3
mkdir -p "$cache" "$cache/output" "$cache/tmp" "$cache/xdg"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_USE_CPU_ENGINE=0
export SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2=0 SGLANG_CACHE_DIT_ENABLED=false
export SGLANG_DIFFUSION_CACHE_ROOT="$cache" XDG_CACHE_HOME="$cache/xdg"
export TRITON_CACHE_DIR="$cache/triton" SGLANG_CACHE_DIR="$cache/sglang"
export SGLANG_JIT_CACHE_DIR="$cache/sglang/jit" TMPDIR="$cache/tmp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$cache"
exec sglang serve --model-path "$model" --num-gpus 1 --attention-backend fa \
  --output-path "$cache/output" --host 127.0.0.1 --port "$port" \
  --master-port "$((port+3))" --scheduler-port "$((port+4))" --warmup-mode off \
  --performance-mode memory --enable-torch-compile false --enable-breakable-cuda-graph false \
  --layerwise-offload-components text_encoder vae --text-encoder-cpu-offload false --dit-cpu-offload false
