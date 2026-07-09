#!/usr/bin/env python3
"""
Entrypoint wrapper for vLLM Docker containers with LightweightProfiler.

This script:
1. Imports and activates LightweightProfiler
2. Passes through all arguments to the original vLLM entrypoint

Usage (Docker):
    docker run --gpus all -it --rm -p 8000:8000 \
      -v ~/.cache/huggingface:/root/.cache/huggingface \
      -v $(pwd)/vllm_profile:/workspace/profiler \
      -e LW_PROFILER_ENABLE=1 \
      -e LW_PROFILER_OUTPUT=/workspace/profiler/lw_profiler_out.json \
      -e HF_ENDPOINT=https://hf-mirror.com \
      --entrypoint python \
      vllm/vllm-openai:latest \
      /workspace/profiler/entrypoint_lw.py \
      Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 \
      --quantization gptq --enforce-eager --gpu-memory-utilization 0.7
"""

import os
import sys

# ── Inject profiler module path ────────────────────────────────────────
_PROFILER_DIR = os.path.dirname(os.path.abspath(__file__))
if _PROFILER_DIR not in sys.path:
    sys.path.insert(0, _PROFILER_DIR)

# ── Check if profiling is enabled ──────────────────────────────────────
_ENABLE = os.environ.get("LW_PROFILER_ENABLE", "0") == "1"

if _ENABLE:
    # Import triggers the auto-start mechanism
    import lightweight_profiler_docker  # noqa: F401
    print(
        "[entrypoint_lw] LightweightProfiler loaded and active.",
        file=sys.stderr,
    )

# ── Forward to vLLM CLI ────────────────────────────────────────────────
# vLLM's entrypoint is `vllm.entrypoints.openai.api_server`
# or `vllm.entrypoints.cli.main`

# Remove this script from argv
sys.argv.pop(0)

# Add 'serve' command for vLLM openai server mode
# (the original docker entrypoint auto-prepends 'serve')
from vllm.entrypoints.openai.api_server import main

if __name__ == "__main__":
    main()
