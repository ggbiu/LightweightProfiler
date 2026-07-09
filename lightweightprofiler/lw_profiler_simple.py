"""
最简单的 LightweightProfiler 注入方案。

不依赖 sitecustomize / .pth 文件 —— 直接用 Python 的 -c 参数
在容器启动时注入 profiler patch。

用法：
  docker run ... --entrypoint python vllm/vllm-openai:latest \
    -c "$(cat lw_profiler_simple.py)" \
    --model Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 --quantization gptq ...
"""

import os
import sys
import atexit
import signal
import json
import time
import functools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch

# ─── 配置 ──────────────────────────────────────────────────────────
_ENABLE = os.environ.get("LW_PROFILER_ENABLE", "0") == "1"
_WARMUP = int(os.environ.get("LW_PROFILER_WARMUP", "1"))
_OUTPUT = os.environ.get("LW_PROFILER_OUTPUT", "/tmp/lw_profiler_out.json")

# ─── 数据结构 ──────────────────────────────────────────────────────

@dataclass
class _KS:
    name: str = ""
    count: int = 0
    total: float = 0.0
    lo: float = float("inf")
    hi: float = 0.0
    def record(self, us):
        self.count += 1; self.total += us
        if us < self.lo: self.lo = us
        if us > self.hi: self.hi = us
    @property
    def avg(self): return self.total / self.count if self.count else 0.0

# ─── 全局状态 ──────────────────────────────────────────────────────

class _S:
    def __init__(self):
        self.on = _ENABLE; self.warm = _WARMUP
        self.step = 0; self.active = True
        self.start = time.perf_counter()
        self.k: Dict[str, _KS] = defaultdict(lambda: _KS(name=""))
        self._orig = {}
    def ok(self): return self.on and self.active and self.step > self.warm

_state = _S()

# ─── CUDA 计时器 ──────────────────────────────────────────────────

class _T:
    __slots__ = ("s", "e", "t0")
    def __enter__(self):
        self.t0 = time.perf_counter_ns()
        self.s = torch.cuda.Event(enable_timing=True)
        self.e = torch.cuda.Event(enable_timing=True)
        self.s.record(); return self
    def __exit__(self, *a): self.e.record()
    def us(self): return self.s.elapsed_time(self.e) * 1000.0

# ─── Patch ────────────────────────────────────────────────────────

def _patch():
    _orig_lin = torch.nn.Linear.forward
    _state._orig["lin"] = _orig_lin

    @functools.wraps(_orig_lin)
    def _lin(self, inp):
        if not _state.ok() or not inp.is_cuda:
            return _orig_lin(self, inp)
        with _T() as t:
            ret = _orig_lin(self, inp)
        _state.k[f"linear_{self.weight.shape[1]}x{self.weight.shape[0]}"].record(t.us())
        return ret
    torch.nn.Linear.forward = _lin

def _restore():
    if "lin" in _state._orig:
        torch.nn.Linear.forward = _state._orig["lin"]

# ─── 保存 ──────────────────────────────────────────────────────────

def _save():
    if not _state.on: return
    torch.cuda.synchronize()
    _restore()
    wall = time.perf_counter() - _state.start
    ks = sorted(_state.k.values(), key=lambda x: x.total, reverse=True)
    stats = {
        "wall_s": round(wall, 3),
        "steps": max(0, _state.step - _state.warm),
        "gpu_mem_mb": torch.cuda.max_memory_allocated() // (1024 * 1024),
        "kernels": [{"name": k.name, "count": k.count,
                      "total_us": round(k.total, 2),
                      "avg_us": round(k.avg, 2),
                      "min_us": round(k.lo, 2) if k.count else 0,
                      "max_us": round(k.hi, 2)} for k in ks[:20]],
    }
    d = os.path.dirname(_OUTPUT)
    if d: os.makedirs(d, exist_ok=True)
    with open(_OUTPUT, "w") as f:
        json.dump(stats, f, indent=2)
    # 也打印到 stderr
    print(f"\n[LW] Saved: {_OUTPUT} ({os.path.getsize(_OUTPUT)//1024} KB)", file=sys.stderr)
    print(f"[LW] Kernels: {len(ks)} types, {sum(k.count for k in ks)} calls", file=sys.stderr)
    for k in ks[:8]:
        print(f"[LW]   {k.name:<40s} x{k.count:>4d}  total={k.total:>10.1f}us  avg={k.avg:>8.1f}us", file=sys.stderr)

atexit.register(_save)
for sig in [signal.SIGINT, signal.SIGTERM]:
    try: signal.signal(sig, lambda *a: (_save(), sys.exit(0)))
    except: pass

# ─── 启动 ──────────────────────────────────────────────────────────

if _ENABLE:
    _patch()
    print(f"[LightweightProfiler] ACTIVE | warmup={_WARMUP} | output={_OUTPUT}", file=sys.stderr)

# ─── 把控制权交还给 vLLM ──────────────────────────────────────────
# 这个脚本通过 -c 注入后, 接下来执行 vLLM 的 entrypoint
if __name__ == "__main__":
    # 被当作主脚本运行时，启动 vLLM server
    from vllm.entrypoints.openai.api_server import main
    main()
