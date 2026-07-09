#!/bin/bash
# LightweightProfiler Entrypoint for vLLM Docker Container
# 用法: 挂载此脚本作为容器 entrypoint

export PYTHONPATH=/workspace/profiler:$PYTHONPATH
export LW_PROFILER_ENABLE=1
export LW_PROFILER_OUTPUT=/root/.cache/huggingface/lw_profiler_out.json

exec python3 -c "
import sys
sys.path.insert(0, '/workspace/profiler')
import lw_profiler_integration

# 使用 vLLM 的 CLI 入口——它会正确解析命令行参数
from vllm.entrypoints.cli import main as cli_main
sys.argv[0] = 'vllm'
# 模拟 vllm serve 命令
sys.argv.insert(1, 'serve')
cli_main()
" "$@"
