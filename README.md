# LightweightProfiler — GPU Kernel Profiler for vLLM

A drop-in replacement for PyTorch Profiler designed for minimal overhead GPU profiling in vLLM serving environments.

## Quick Start (Docker)

```bash
# 1. Create startup files
echo "/workspace/profiler" > /tmp/lw_profiler.pth

cat > /tmp/lw_auto_startup.py << 'PYEOF'
import os, sys
if os.environ.get("LW_PROFILER_ENABLE") == "1":
    import lw_profiler_integration
PYEOF

# 2. Run vLLM with profiler injected
docker run --gpus all -it --rm -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v $(pwd):/workspace/profiler \
  -v /tmp/lw_profiler.pth:/usr/local/lib/python3.12/dist-packages/lw_profiler.pth \
  -v /tmp/lw_auto_startup.py:/usr/local/lib/python3.12/dist-packages/lw_auto_startup.py \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e LW_PROFILER_ENABLE=1 \
  -e LW_PROFILER_WARMUP_SEC=5 \
  -e LW_PROFILER_OUTPUT=/root/.cache/huggingface/lw_profiler_out.json \
  vllm/vllm-openai:latest \
  Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 \
  --quantization gptq --enforce-eager --gpu-memory-utilization 0.7

# 3. Run benchmark (another terminal)
vllm bench serve --backend openai --base-url http://localhost:8000 \
  --model Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 \
  --num-prompts 3 --max-concurrency 2 \
  --dataset-name random --random-input-len 32 --random-output-len 64

# 4. View results
cat ~/.cache/huggingface/lw_profiler_out_pid*_auto.json | python3 -m json.tool
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `LW_PROFILER_ENABLE` | `0` | Set to `1` to activate |
| `LW_PROFILER_WARMUP_SEC` | `30` | Seconds to skip after startup (cold-start cleanup) |
| `LW_PROFILER_RESET_ON_WARMUP` | `1` | Reset stats when warmup ends |
| `LW_PROFILER_OUTPUT` | `/tmp/lw_profiler_out.json` | Output path (PID-auto-suffixed) |

## Key Design Principles

1. **Selective Hooking** — Hook 4 Python entry points covering 99% GPU time, not 2000+ aten ops
2. **Reduce-then-Store** — Aggregate stats per kernel type at collection time (O(1) space)
3. **CUDA Event Timing** — GPU hardware timestamps, not CPU clock
4. **Time-based Warmup** — Skip first N seconds, auto-reset on warmup completion
5. **Auto-save** — Persist data every 1000 kernel calls (survives SIGKILL)

## Results Summary

| Metric | PyTorch Profiler | LightweightProfiler |
|---|---|---|
| Output size | 2.6 MB (.gz) / 40 MB | 757 bytes |
| Benchmark duration | 69.42 s | 4.86 s |
| Mean TTFT | 44,400 ms | 253 ms |
| Unique events | 10,000+ | 4 kernel types |
| GPU memory peak | N/A | 8,505 MB |

## File Structure

```
├── lw_profiler_integration.py   # Core profiler (Docker-ready, ~480 lines)
├── lightweight_profiler.py       # Python API version (offline mode)
├── lw_auto_startup.py           # .pth auto-loader
├── lw_profiler.pth              # sys.path injector
├── results/
│   └── lw_profiler_out_pid318_auto.json  # Sample output
├── profiler_out_0.txt           # PyTorch Profiler reference data
└── README.md
```

## Supported Models

Any model using GPTQ quantization with Marlin kernel in vLLM. To extend to other quantization methods (AWQ, FP8, BitsAndBytes), add the corresponding `QuantMethod.apply` hook in `_patch_all()`.

## Limitations

- Currently only hooks Marlin GEMM (GPTQ). Does not cover attention, layer norm, or activation kernels.
- Hook point (`AutoGPTQLinearMethod.apply`) may break if vLLM refactors its quantization module.
- Requires vLLM 0.23.0+ multi-process architecture compatibility.

## License

Apache-2.0 (same as vLLM)
