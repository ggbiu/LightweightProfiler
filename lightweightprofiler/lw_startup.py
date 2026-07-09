"""
PYTHONSTARTUP 启动脚本 — 在 Python REPL 启动前执行。
对于 vLLM 的 python3 -m 方式，这个脚本会在模块加载前运行。

用法（在 Docker 中）：
  -e PYTHONSTARTUP=/workspace/profiler/lw_startup.py
  -e LW_PROFILER_ENABLE=1
"""

import os
import sys

if os.environ.get("LW_PROFILER_ENABLE") == "1":
    # 把 profiler 模块路径加入 sys.path
    profiler_dir = os.path.dirname(os.path.abspath(__file__))
    if profiler_dir not in sys.path:
        sys.path.insert(0, profiler_dir)

    # 导入 profiler 集成模块（会自动 patch torch 操作）
    import lw_profiler_integration  # noqa: F401
