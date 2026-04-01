#!/usr/bin/env bash
# start_vllm.sh — 模式 A: 4 个 vLLM 实例，每实例占 2 卡（TP=2），BF16
# 用法: bash start_vllm.sh /path/to/Qwen3.5-35B-A3B
# 停止: kill $(cat /tmp/vllm_pids.txt)

set -euo pipefail

MODEL_PATH="${1:-}"

if [[ -z "${MODEL_PATH}" ]]; then
    # Fall back to the path configured in config.py
    MODEL_PATH=$(python3 -c "import config; print(config.MODEL_PATH)" 2>/dev/null || true)
fi

if [[ -z "${MODEL_PATH}" || "${MODEL_PATH}" == "/path/to/Qwen3.5-35B-A3B" ]]; then
    echo "ERROR: Please provide the model path as the first argument:" >&2
    echo "  bash start_vllm.sh /actual/path/to/Qwen3.5-35B-A3B" >&2
    exit 1
fi

COMMON_ARGS=(
    --dtype bfloat16
    --tensor-parallel-size 2
    --max-model-len 4096
    --gpu-memory-utilization 0.90
    --enable-prefix-caching
    --max-num-seqs 32
)

echo "Starting 4 vLLM instances (BF16, TP=2) for model: ${MODEL_PATH}"

pids=()

for i in 0 1 2 3; do
    gpu_a=$((i * 2))
    gpu_b=$((i * 2 + 1))
    port=$((8000 + i))

    CUDA_VISIBLE_DEVICES="${gpu_a},${gpu_b}" vllm serve "${MODEL_PATH}" \
        "${COMMON_ARGS[@]}" \
        --port "${port}" \
        --log-level warning \
        > "/tmp/vllm_instance_${i}.log" 2>&1 &

    pids+=($!)
    echo "  Instance ${i}: GPU ${gpu_a},${gpu_b} -> port ${port} (pid=${pids[-1]})"
done

printf '%s\n' "${pids[@]}" > /tmp/vllm_pids.txt
echo "All 4 instances started. PIDs saved to /tmp/vllm_pids.txt"
echo "Logs: /tmp/vllm_instance_{0..3}.log"
