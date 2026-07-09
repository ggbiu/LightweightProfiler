#!/bin/bash
# ============================================================
#  Profiler Comparison Script for Docker-based vLLM Serving
# ============================================================
#
# This script runs the same benchmark with:
#   1. No profiler (baseline)
#   2. PyTorch Profiler (vLLM built-in)
#   3. LightweightProfiler (custom)
#
# and produces a comparison report.
#
# Usage:
#   chmod +x run_docker_comparison.sh
#   ./run_docker_comparison.sh
# ============================================================

set -e

# ─── Configuration ─────────────────────────────────────────
MODEL="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4"
IMAGE="vllm/vllm-openai:latest"
HF_CACHE="$HOME/.cache/huggingface"
PROFILER_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTPUT_DIR="$PROFILER_DIR/comparison_results_$(date +%Y%m%d_%H%M%S)"

# Benchmark params
NUM_PROMPTS=10
MAX_CONCURRENCY=2
RANDOM_INPUT_LEN=32
RANDOM_OUTPUT_LEN=64
WARMUP_ITERATIONS=3

mkdir -p "$OUTPUT_DIR"

echo "============================================"
echo "  vLLM Profiler Comparison"
echo "  Output dir: $OUTPUT_DIR"
echo "============================================"

# ─── Phase 1: BASELINE (No Profiler) ──────────────────────
echo ""
echo "[Phase 1/3] Running BASELINE (no profiling)..."
echo "--------------------------------------------"

CONTAINER_NAME="vllm_baseline_$$"
docker run --gpus all -d --rm \
  --name "$CONTAINER_NAME" \
  -p 8001:8000 \
  -v "$HF_CACHE:/root/.cache/huggingface" \
  -e HF_ENDPOINT=https://hf-mirror.com \
  "$IMAGE" \
  "$MODEL" \
  --quantization gptq \
  --enforce-eager \
  --gpu-memory-utilization 0.7

# Wait for server to be ready
echo "  Waiting for server..."
for i in $(seq 1 60); do
  if curl -s http://localhost:8001/health > /dev/null 2>&1; then
    echo "  Server ready after ${i}s"
    break
  fi
  sleep 1
done

# Run benchmark
T0=$(date +%s%N)
vllm bench serve \
  --backend openai \
  --base-url http://localhost:8001 \
  --model "$MODEL" \
  --num-prompts "$NUM_PROMPTS" \
  --max-concurrency "$MAX_CONCURRENCY" \
  --dataset-name random \
  --random-input-len "$RANDOM_INPUT_LEN" \
  --random-output-len "$RANDOM_OUTPUT_LEN" \
  2>&1 | tee "$OUTPUT_DIR/baseline_bench_output.txt"
BASELINE_WALL_TIME=$(echo "scale=3; ($(date +%s%N) - $T0) / 1000000000" | bc)

docker stop "$CONTAINER_NAME" > /dev/null 2>&1 || true
echo "  Baseline wall time: ${BASELINE_WALL_TIME}s"

# ─── Phase 2: PyTorch Profiler ────────────────────────────
echo ""
echo "[Phase 2/3] Running PyTorch Profiler..."
echo "--------------------------------------------"

PT_PROFILER_DIR="$OUTPUT_DIR/pytorch_profiler"
mkdir -p "$PT_PROFILER_DIR"

CONTAINER_NAME="vllm_pt_$$"
docker run --gpus all -d --rm \
  --name "$CONTAINER_NAME" \
  -p 8002:8000 \
  -v "$HF_CACHE:/root/.cache/huggingface" \
  -v "$PT_PROFILER_DIR:/workspace/pt_traces" \
  -e HF_ENDPOINT=https://hf-mirror.com \
  "$IMAGE" \
  "$MODEL" \
  --quantization gptq \
  --enforce-eager \
  --gpu-memory-utilization 0.7 \
  --profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"/workspace/pt_traces\", \"warmup_iterations\": $WARMUP_ITERATIONS}"

echo "  Waiting for server..."
for i in $(seq 1 60); do
  if curl -s http://localhost:8002/health > /dev/null 2>&1; then
    echo "  Server ready after ${i}s"
    break
  fi
  sleep 1
done

T0=$(date +%s%N)
vllm bench serve \
  --backend openai \
  --base-url http://localhost:8002 \
  --model "$MODEL" \
  --num-prompts "$NUM_PROMPTS" \
  --max-concurrency "$MAX_CONCURRENCY" \
  --dataset-name random \
  --random-input-len "$RANDOM_INPUT_LEN" \
  --random-output-len "$RANDOM_OUTPUT_LEN" \
  --profile \
  2>&1 | tee "$OUTPUT_DIR/pytorch_bench_output.txt"
PT_WALL_TIME=$(echo "scale=3; ($(date +%s%N) - $T0) / 1000000000" | bc)

docker stop "$CONTAINER_NAME" > /dev/null 2>&1 || true

# Calculate trace size
PT_TRACE_SIZE=$(du -sb "$PT_PROFILER_DIR" 2>/dev/null | cut -f1)
PT_TRACE_SIZE_KB=$(echo "scale=1; $PT_TRACE_SIZE / 1024" | bc)
echo "  PyTorch wall time: ${PT_WALL_TIME}s"
echo "  PyTorch trace size: ${PT_TRACE_SIZE_KB} KB"

# ─── Phase 3: Lightweight Profiler ────────────────────────
echo ""
echo "[Phase 3/3] Running LightweightProfiler..."
echo "--------------------------------------------"

LW_OUTPUT_DIR="$OUTPUT_DIR/lightweight_profiler"
mkdir -p "$LW_OUTPUT_DIR"

CONTAINER_NAME="vllm_lw_$$"
docker run --gpus all -d --rm \
  --name "$CONTAINER_NAME" \
  -p 8003:8000 \
  -v "$HF_CACHE:/root/.cache/huggingface" \
  -v "$PROFILER_DIR:/workspace/profiler:ro" \
  -e PYTHONPATH=/workspace/profiler \
  -e LW_PROFILER_ENABLE=1 \
  -e LW_PROFILER_OUTPUT=/workspace/profiler/lw_profiler_out.json \
  -e LW_PROFILER_WARMUP="$WARMUP_ITERATIONS" \
  -e LW_PROFILER_TRACE_KERNELS=1 \
  -e LW_PROFILER_TRACK_MEMORY=1 \
  -e HF_ENDPOINT=https://hf-mirror.com \
  "$IMAGE" \
  "$MODEL" \
  --quantization gptq \
  --enforce-eager \
  --gpu-memory-utilization 0.7

echo "  Waiting for server..."
for i in $(seq 1 60); do
  if curl -s http://localhost:8003/health > /dev/null 2>&1; then
    echo "  Server ready after ${i}s"
    break
  fi
  sleep 1
done

T0=$(date +%s%N)
vllm bench serve \
  --backend openai \
  --base-url http://localhost:8003 \
  --model "$MODEL" \
  --num-prompts "$NUM_PROMPTS" \
  --max-concurrency "$MAX_CONCURRENCY" \
  --dataset-name random \
  --random-input-len "$RANDOM_INPUT_LEN" \
  --random-output-len "$RANDOM_OUTPUT_LEN" \
  2>&1 | tee "$OUTPUT_DIR/lightweight_bench_output.txt"
LW_WALL_TIME=$(echo "scale=3; ($(date +%s%N) - $T0) / 1000000000" | bc)

docker stop "$CONTAINER_NAME" > /dev/null 2>&1 || true

# Copy output from within the container's volume
# (The profiler writes to the mounted directory)
LW_OUTPUT_SIZE_KB=0
if [ -f "$PROFILER_DIR/lw_profiler_out.json" ]; then
  cp "$PROFILER_DIR/lw_profiler_out.json" "$LW_OUTPUT_DIR/"
  cp "$PROFILER_DIR/lw_profiler_out.txt" "$LW_OUTPUT_DIR/" 2>/dev/null || true
  LW_OUTPUT_SIZE_KB=$(echo "scale=1; $(stat -c%s "$PROFILER_DIR/lw_profiler_out.json" 2>/dev/null || echo 0) / 1024" | bc)
fi
echo "  Lightweight wall time: ${LW_WALL_TIME}s"
echo "  Lightweight output size: ${LW_OUTPUT_SIZE_KB} KB"

# ─── Comparison Report ────────────────────────────────────
echo ""
echo "============================================"
echo "  COMPARISON REPORT"
echo "============================================"
echo ""

# Calculate overheads
LW_OVERHEAD=$(echo "scale=1; ($LW_WALL_TIME - $BASELINE_WALL_TIME) / $BASELINE_WALL_TIME * 100" | bc)
PT_OVERHEAD=$(echo "scale=1; ($PT_WALL_TIME - $BASELINE_WALL_TIME) / $BASELINE_WALL_TIME * 100" | bc)
SPEEDUP=$(echo "scale=1; $PT_WALL_TIME / $LW_WALL_TIME" | bc)
DATA_REDUCTION=$(echo "scale=1; (1 - $LW_OUTPUT_SIZE_KB / $PT_TRACE_SIZE_KB) * 100" | bc)

cat << EOF
┌─────────────────────────────────────────────────────────┐
│           vLLM Profiler Comparison Results              │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ⏱️  Wall Clock Time:                                   │
│    Baseline (no profiler):   ${BASELINE_WALL_TIME}s           │
│    LightweightProfiler:      ${LW_WALL_TIME}s  (+${LW_OVERHEAD}%)      │
│    PyTorch Profiler:         ${PT_WALL_TIME}s  (+${PT_OVERHEAD}%)      │
│    → LW Profiler is ${SPEEDUP}x faster than PyTorch        │
│                                                         │
│  📦 Output Data Size:                                   │
│    LightweightProfiler:      ${LW_OUTPUT_SIZE_KB} KB                │
│    PyTorch Profiler:         ${PT_TRACE_SIZE_KB} KB                │
│    → Data reduction:         ${DATA_REDUCTION}%                  │
│                                                         │
│  📊 Data Format:                                        │
│    LightweightProfiler:  Aggregated JSON (per-kernel)   │
│    PyTorch Profiler:     Chrome trace (per-event)       │
│                                                         │
│  🔧 Integration:                                        │
│    LightweightProfiler:  env var + PYTHONPATH mount     │
│    PyTorch Profiler:     --profiler-config built-in     │
│                                                         │
├─────────────────────────────────────────────────────────┤
│  Full results saved to: $OUTPUT_DIR                     │
└─────────────────────────────────────────────────────────┘
EOF

# Save the report as JSON
cat > "$OUTPUT_DIR/comparison_report.json" << JSONREPORT
{
  "model": "$MODEL",
  "config": {
    "num_prompts": $NUM_PROMPTS,
    "max_concurrency": $MAX_CONCURRENCY,
    "input_len": $RANDOM_INPUT_LEN,
    "output_len": $RANDOM_OUTPUT_LEN,
    "warmup_iterations": $WARMUP_ITERATIONS
  },
  "results": {
    "baseline": {
      "wall_time_s": $BASELINE_WALL_TIME
    },
    "lightweight_profiler": {
      "wall_time_s": $LW_WALL_TIME,
      "overhead_pct": $LW_OVERHEAD,
      "output_size_kb": $LW_OUTPUT_SIZE_KB,
      "output_file": "$LW_OUTPUT_DIR/lw_profiler_out.json"
    },
    "pytorch_profiler": {
      "wall_time_s": $PT_WALL_TIME,
      "overhead_pct": $PT_OVERHEAD,
      "output_size_kb": $PT_TRACE_SIZE_KB,
      "output_dir": "$PT_PROFILER_DIR"
    },
    "comparison": {
      "lightweight_vs_pytorch_speedup": $SPEEDUP,
      "data_reduction_pct": $DATA_REDUCTION
    }
  }
}
JSONREPORT

echo ""
echo "Report saved to: $OUTPUT_DIR/comparison_report.json"
echo "Done!"
