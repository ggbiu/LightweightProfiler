#!/usr/bin/env python3
"""
Lightweight Profiler — Docker Integration for vLLM Serving.

使用方法（3 选 1）：
===============

方法 1 — 挂载为 sitecustomize（推荐，最透明）：
    docker run --gpus all -it --rm -p 8000:8000 \
      -v ~/.cache/huggingface:/root/.cache/huggingface \
      -v $(pwd)/vllm_profile/lw_profiler_integration.py:/usr/local/lib/python3.12/site-packages/sitecustomize.py \
      -e LW_PROFILER_ENABLE=1 \
      -e LW_PROFILER_OUTPUT=/root/.cache/huggingface/lw_profiler_out.json \
      -e LW_PROFILER_WARMUP=1 \
      -e HF_ENDPOINT=https://hf-mirror.com \
      vllm/vllm-openai:latest \
      Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 \
      --quantization gptq --enforce-eager --gpu-memory-utilization 0.7

方法 2 — 通过 --profiler-config 注册（需先挂载此文件）：
    # 挂载 + 设置环境变量 PYTHONPATH
    docker run ... \
      -v $(pwd)/vllm_profile:/workspace/profiler \
      -e PYTHONPATH=/workspace/profiler \
      -e LW_PROFILER_ENABLE=1 \
      ...
    # 然后在容器内 vLLM 启动时，--profiler-config 会被拦截
    # 但目前 vLLM 不支持 "lightweight" 类型，
    # 推荐直接用方法 1

方法 3 — 通过 HTTP API 控制（在线开关）：
    # 容器启动后，通过 HTTP 触发：
    curl -X POST http://localhost:8000/start_profile \
      -H "Content-Type: application/json" \
      -d '{"profiler": "lightweight"}'

与 PyTorch Profiler 的对比命令：
===============================

    # 原来的 PyTorch Profiler 方式：
    --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile","warmup_iterations":10}'

    # LightweightProfiler 方式（只需环境变量）：
    -e LW_PROFILER_ENABLE=1 -e LW_PROFILER_OUTPUT=/path/to/out.json
"""

from __future__ import annotations

import atexit
import functools
import json
import os
import signal
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

# ─── Configuration ──────────────────────────────────────────────────────
_ENABLE = os.environ.get("LW_PROFILER_ENABLE", "0") == "1"
_WARMUP_SEC = int(os.environ.get("LW_PROFILER_WARMUP_SEC", "30"))
_RESET_ON_WARMUP = os.environ.get("LW_PROFILER_RESET_ON_WARMUP", "1") == "1"
_OUTPUT_BASE = os.environ.get("LW_PROFILER_OUTPUT", "/tmp/lw_profiler_out.json")
# 每个进程写入独立文件，避免 fork 出的父/子进程互相覆盖
_OUTPUT = _OUTPUT_BASE.replace(".json", f"_pid{os.getpid()}.json")


# ─── Data Structures ────────────────────────────────────────────────────

@dataclass
class _KernelStats:
    name: str = ""
    count: int = 0
    total_us: float = 0.0
    min_us: float = float("inf")
    max_us: float = 0.0

    def record(self, us: float) -> None:
        self.count += 1
        self.total_us += us
        if us < self.min_us: self.min_us = us
        if us > self.max_us: self.max_us = us

    @property
    def avg_us(self) -> float:
        return self.total_us / self.count if self.count else 0.0

    def to_dict(self) -> dict:
        return {
            "name": self.name, "count": self.count,
            "total_cuda_us": round(self.total_us, 2),
            "avg_cuda_us": round(self.avg_us, 2),
            "min_cuda_us": round(self.min_us, 2) if self.count else 0,
            "max_cuda_us": round(self.max_us, 2),
        }


@dataclass
class _StageStats:
    name: str = ""
    count: int = 0
    total_us: float = 0.0
    _times: List[float] = field(default_factory=list)

    def record(self, us: float) -> None:
        self.count += 1
        self.total_us += us
        self._times.append(us)

    def pct(self, p: float) -> float:
        if not self._times: return 0.0
        return sorted(self._times)[int(p / 100.0 * (len(self._times) - 1))]

    def to_dict(self) -> dict:
        return {
            "name": self.name, "count": self.count,
            "total_cuda_us": round(self.total_us, 2),
            "avg_cuda_us": round(self.total_us / self.count, 2) if self.count else 0,
            "p50_cuda_us": round(self.pct(50), 2),
            "p95_cuda_us": round(self.pct(95), 2),
            "p99_cuda_us": round(self.pct(99), 2),
        }


# ─── Global State ───────────────────────────────────────────────────────

class _State:
    def __init__(self):
        self.enabled = _ENABLE
        self.warmup_sec = _WARMUP_SEC
        self.active = False
        self._start_time = 0.0
        self._warmed_up = False
        self._call_count = 0
        self._last_save = 0
        self._save_interval = 1000  # 每 1000 次调用自动保存一次
        self.kernels: Dict[str, _KernelStats] = defaultdict(lambda: _KernelStats(name=""))
        self.stages: Dict[str, _StageStats] = defaultdict(lambda: _StageStats(name=""))
        self._originals: Dict[str, Callable] = {}

    def should_profile(self) -> bool:
        if not self.enabled or not self.active:
            return False
        elapsed = time.perf_counter() - self._start_time
        if elapsed < self.warmup_sec:
            return False
        if not self._warmed_up and _RESET_ON_WARMUP:
            self._warmed_up = True
            self.kernels.clear()
            self.stages.clear()
            print(f"[LightweightProfiler] Warmup complete ({self.warmup_sec}s). Stats reset.",
                  file=sys.stderr)
        # 每 N 次调用自动保存（防止进程被杀时数据丢失）
        self._call_count += 1
        if self._call_count - self._last_save >= self._save_interval:
            self._last_save = self._call_count
            self._auto_save()
        return True

    def _auto_save(self):
        """自动保存：不依赖 atexit，防止被 SIGKILL 丢失数据"""
        try:
            torch.cuda.synchronize()
            k_sorted = sorted(self.kernels.values(), key=lambda k: k.total_us, reverse=True)
            s_sorted = sorted(self.stages.values(), key=lambda s: s.total_us, reverse=True)
            # 写入临时文件
            auto_path = _OUTPUT.replace(".json", f"_auto.json")
            data = {
                "pid": os.getpid(),
                "call_count": self._call_count,
                "wall_elapsed_s": round(time.perf_counter() - self._start_time, 3),
                "gpu_memory_mb": torch.cuda.max_memory_allocated() // (1024 * 1024),
                "kernels": {
                    "total_cuda_us": round(sum(k.total_us for k in k_sorted), 2),
                    "unique_types": len(k_sorted),
                    "total_invocations": sum(k.count for k in k_sorted),
                    "breakdown": [
                        {"name": k.name, "count": k.count,
                         "total_us": round(k.total_us, 2),
                         "avg_us": round(k.total_us / k.count, 2) if k.count else 0}
                        for k in k_sorted[:20]
                    ],
                },
            }
            with open(auto_path, "w") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

    def stats(self) -> dict:
        torch.cuda.synchronize()
        k_sorted = sorted(self.kernels.values(), key=lambda k: k.total_us, reverse=True)
        s_sorted = sorted(self.stages.values(), key=lambda s: s.total_us, reverse=True)
        return {
            "metadata": {
                "profiler": "LightweightProfiler", "version": "1.0",
                "warmup_sec": self.warmup_sec,
                "integration": "vllm-docker-serving",
            },
            "gpu_memory": {
                "peak_allocated_mb": torch.cuda.max_memory_allocated() // (1024 * 1024),
                "peak_reserved_mb": torch.cuda.max_memory_reserved() // (1024 * 1024),
            },
            "stages": {
                "total_cuda_us": round(sum(s.total_us for s in s_sorted), 2),
                "breakdown": [s.to_dict() for s in s_sorted],
            },
            "kernels": {
                "total_cuda_us": round(sum(k.total_us for k in k_sorted), 2),
                "unique_types": len(k_sorted),
                "total_invocations": sum(k.count for k in k_sorted),
                "breakdown": [k.to_dict() for k in k_sorted[:30]],
            },
        }


_state = _State()


# ─── CUDA Timer ─────────────────────────────────────────────────────────

class _Timer:
    __slots__ = ("s", "e", "t0")
    def __enter__(self):
        self.t0 = time.perf_counter_ns()
        self.s = torch.cuda.Event(enable_timing=True)
        self.e = torch.cuda.Event(enable_timing=True)
        self.s.record()
        return self
    def __exit__(self, *a):
        self.e.record()
        self.e.synchronize()  # 确保 GPU 完成 end event 的 record
    def elapsed(self) -> Tuple[float, float]:
        cpu = (time.perf_counter_ns() - self.t0) / 1000.0
        cuda = self.s.elapsed_time(self.e) * 1000.0
        return cpu, cuda


# ─── Operation Patching ─────────────────────────────────────────────────

def _patch_all():
    """Patch torch operations for profiling."""
    if not _state.enabled:
        return

    # ── torch.nn.Linear ──
    _orig_linear = torch.nn.Linear.forward
    _state._originals["linear"] = _orig_linear

    @functools.wraps(_orig_linear)
    def _patched_linear(self, inp):
        if not _state.should_profile() or not inp.is_cuda:
            return _orig_linear(self, inp)
        with _Timer() as t:
            ret = _orig_linear(self, inp)
        _, cuda_us = t.elapsed()
        name = f"linear_{self.weight.shape[1]}x{self.weight.shape[0]}"
        _state.kernels[name].name = name
        _state.kernels[name].record(cuda_us)
        return ret

    torch.nn.Linear.forward = _patched_linear

    # ── vLLM GPTQ/Marlin AutoGPTQLinearMethod.apply ──
    # vLLM 量化模型绕过 nn.Linear.forward，直接调用此方法
    try:
        import vllm.model_executor.layers.quantization.auto_gptq as _ag
        if hasattr(_ag, "AutoGPTQLinearMethod"):
            _ag_cls = _ag.AutoGPTQLinearMethod
            _orig_ag_apply = _ag_cls.apply
            _state._originals["auto_gptq_apply"] = _orig_ag_apply

            @functools.wraps(_orig_ag_apply)
            def _patched_ag_apply(self, layer, x, bias=None):
                # 调试：记录每次调用
                try:
                    with open("/root/.cache/huggingface/lw_call_log.txt", "a") as _f:
                        _f.write(f"pid={os.getpid()} layer={type(layer).__name__} x={x.shape}\n")
                except: pass
                if not _state.should_profile() or not x.is_cuda:
                    return _orig_ag_apply(self, layer, x, bias)
                try:
                    with _Timer() as t:
                        ret = _orig_ag_apply(self, layer, x, bias)
                    _, cuda_us = t.elapsed()
                except Exception as e:
                    # Timer 失败时静默降级：不记录但也不崩溃
                    try:
                        with open("/root/.cache/huggingface/lw_call_log.txt", "a") as _f:
                            _f.write(f"pid={os.getpid()} TIMER_FAIL: {e}\n")
                    except: pass
                    return _orig_ag_apply(self, layer, x, bias)
                w = getattr(layer, 'qweight', None)
                if w is None:
                    w = getattr(layer, 'weight', None)
                if w is not None:
                    name = f"marlin_{w.shape[1]}x{w.shape[0]}"
                else:
                    name = f"marlin_{type(layer).__name__}"
                _state.kernels[name].name = name
                _state.kernels[name].record(cuda_us)
                return ret

            _ag_cls.apply = _patched_ag_apply
            print("[LightweightProfiler] Patched AutoGPTQLinearMethod.apply for Marlin GEMM",
                  file=sys.stderr)
    except Exception as e:
        print(f"[LightweightProfiler] Could not patch AutoGPTQ: {e}", file=sys.stderr)

    # ── torch.mm ──
    _orig_mm = torch.mm
    _state._originals["mm"] = _orig_mm

    @functools.wraps(_orig_mm)
    def _patched_mm(a, b):
        if not _state.should_profile() or not a.is_cuda:
            return _orig_mm(a, b)
        with _Timer() as t:
            ret = _orig_mm(a, b)
        _, cuda_us = t.elapsed()
        _state.kernels["aten::mm"].name = "aten::mm"
        _state.kernels["aten::mm"].record(cuda_us)
        return ret

    torch.mm = _patched_mm

    # ── SDPA ──
    try:
        _orig_sdpa = torch.nn.functional.scaled_dot_product_attention
        _state._originals["sdpa"] = _orig_sdpa

        @functools.wraps(_orig_sdpa)
        def _patched_sdpa(q, k, v, **kw):
            if not _state.should_profile():
                return _orig_sdpa(q, k, v, **kw)
            with _Timer() as t:
                ret = _orig_sdpa(q, k, v, **kw)
            _, cuda_us = t.elapsed()
            _state.kernels["sdpa"].name = "sdpa"
            _state.kernels["sdpa"].record(cuda_us)
            return ret

        torch.nn.functional.scaled_dot_product_attention = _patched_sdpa
    except Exception:
        pass

    # ── torch.bmm ──
    _orig_bmm = torch.bmm
    _state._originals["bmm"] = _orig_bmm

    @functools.wraps(_orig_bmm)
    def _patched_bmm(a, b):
        if not _state.should_profile() or not a.is_cuda:
            return _orig_bmm(a, b)
        with _Timer() as t:
            ret = _orig_bmm(a, b)
        _, cuda_us = t.elapsed()
        _state.kernels["aten::bmm"].name = "aten::bmm"
        _state.kernels["aten::bmm"].record(cuda_us)
        return ret

    torch.bmm = _patched_bmm


def _restore_all():
    if "linear" in _state._originals:
        torch.nn.Linear.forward = _state._originals["linear"]
    if "auto_gptq_apply" in _state._originals:
        try:
            import vllm.model_executor.layers.quantization.auto_gptq as _ag
            _ag.AutoGPTQLinearMethod.apply = _state._originals["auto_gptq_apply"]
        except Exception:
            pass
    if "mm" in _state._originals:
        torch.mm = _state._originals["mm"]
    if "bmm" in _state._originals:
        torch.bmm = _state._originals["bmm"]
    if "sdpa" in _state._originals:
        torch.nn.functional.scaled_dot_product_attention = _state._originals["sdpa"]
    _state._originals.clear()


# ─── Lifecycle ──────────────────────────────────────────────────────────

def _start():
    if _state.active: return
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        gpu_name = "unknown (CUDA not yet init)"
    _state.active = True
    _state._start_time = time.perf_counter()
    _state.wall_start = time.perf_counter()
    _patch_all()

    print(f"\n[LightweightProfiler] ACTIVE pid={os.getpid()} — output: {_OUTPUT}", file=sys.stderr)
    print(f"[LightweightProfiler] warmup={_WARMUP_SEC}s, GPU={gpu_name}",
          file=sys.stderr)
    # 写确认文件
    try:
        out_dir = os.path.dirname(_OUTPUT)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        flag_path = os.path.join(out_dir, f"lw_active_pid{os.getpid()}.txt")
        with open(flag_path, "w") as f:
            f.write(f"pid={os.getpid()}\ngpu={gpu_name}\nwarmup={_WARMUP_SEC}s\n")
    except Exception:
        pass


def _stop():
    if not _state.active: return
    torch.cuda.synchronize()
    _state.active = False
    wall = time.perf_counter() - _state.wall_start

    _restore_all()

    stats = _state.stats()
    stats["metadata"]["wall_time_s"] = round(wall, 3)

    _save(stats)
    _summary(stats)


def _save(stats: dict):
    d = os.path.dirname(_OUTPUT)
    if d: os.makedirs(d, exist_ok=True)
    with open(_OUTPUT, "w") as f:
        json.dump(stats, f, indent=2)
    kb = os.path.getsize(_OUTPUT) / 1024
    print(f"[LightweightProfiler] Saved: {_OUTPUT} ({kb:.1f} KB)", file=sys.stderr)

    # Also save human-readable text
    txt_path = _OUTPUT.replace(".json", ".txt")
    with open(txt_path, "w") as f:
        for line in _format_summary_lines(stats):
            f.write(line + "\n")
    print(f"[LightweightProfiler] Summary: {txt_path}", file=sys.stderr)


def _format_summary_lines(stats: dict) -> List[str]:
    m, g, k = stats["metadata"], stats["gpu_memory"], stats["kernels"]
    lines = [
        f"{'='*60}",
        f"  LightweightProfiler Report",
        f"{'='*60}",
        f"  Warmup: {m.get('warmup_sec', 'N/A')}s  Wall: {m.get('wall_time_s', 0):.3f}s",
        f"  GPU Mem peak: {g['peak_allocated_mb']}MB allocated, {g['peak_reserved_mb']}MB reserved",
        f"  Kernels: {k['unique_types']} types, {k['total_invocations']} calls, {k['total_cuda_us']:.1f}us GPU",
        f"{'='*60}",
    ]
    if k["breakdown"]:
        lines.append(f"\n  Top 15 Kernels (GPU time):")
        for kb in k["breakdown"][:15]:
            lines.append(
                f"    {kb['name']:<45s} x{kb['count']:>5d}  "
                f"total={kb['total_cuda_us']:>10.1f}us  "
                f"avg={kb['avg_cuda_us']:>8.1f}us  "
                f"max={kb['max_cuda_us']:>8.1f}us"
            )
    if stats["stages"]["breakdown"]:
        lines.append(f"\n  Stages:")
        for s in stats["stages"]["breakdown"]:
            lines.append(
                f"    {s['name']:<35s} x{s['count']:>5d}  "
                f"total={s['total_cuda_us']:>10.1f}us  "
                f"avg={s['avg_cuda_us']:>8.1f}us  "
                f"p50={s['p50_cuda_us']:>8.1f}us  p99={s['p99_cuda_us']:>8.1f}us"
            )
    return lines


def _summary(stats: dict):
    for line in _format_summary_lines(stats):
        print(line, file=sys.stderr)


# ── Signal / Exit Handlers ──────────────────────────────────────────────

def _on_signal(signum, frame):
    _stop()
    signal.default_int_handler(signum, frame)


if _ENABLE:
    atexit.register(_stop)
    for sig in [signal.SIGINT, signal.SIGTERM]:
        try: signal.signal(sig, _on_signal)
        except Exception: pass
    try:
        _start()
    except Exception as e:
        print(f"[LightweightProfiler] Startup failed: {e}", file=sys.stderr)


# ── vLLM Profiler API Integration (for start_profile/stop_profile) ─────

# Intercept vLLM's start_profile/stop_profile calls
try:
    import vllm.config

    # Store original from_dict if exists
    _orig_profiler_from_dict = getattr(vllm.config.ProfilerConfig, "from_dict", None)

    if _orig_profiler_from_dict:
        @classmethod
        def _patched_profiler_from_dict(cls, data: dict):
            profiler_type = data.get("profiler", "torch")
            if profiler_type == "lightweight":
                _state.enabled = True
                _start()
                return cls(profiler="lightweight")
            return _orig_profiler_from_dict.__func__(cls, data)

        vllm.config.ProfilerConfig.from_dict = _patched_profiler_from_dict
except ImportError:
    pass


# ─── Module Public API ──────────────────────────────────────────────────

def get_stats() -> dict:
    return _state.stats()

def save_stats(path: str = None) -> None:
    p = path or _OUTPUT
    with open(p, "w") as f:
        json.dump(_state.stats(), f, indent=2)
    print(f"[LightweightProfiler] Saved: {p}", file=sys.stderr)


# ─── Self-Test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("LightweightProfiler Integration Module")
    print(f"  ENABLED={_ENABLE}  WARMUP={_WARMUP}")
    print(f"  OUTPUT={_OUTPUT}")

    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

        # Quick smoke test
        os.environ["LW_PROFILER_ENABLE"] = "1"
        _state.enabled = True
        _state.warmup = 0
        _start()

        for i in range(5):
            _state.step += 1
            x = torch.randn(128, 4096, device="cuda")
            lin = torch.nn.Linear(4096, 4096, bias=False).to("cuda")
            y = lin(x)
            torch.cuda.synchronize()

        _stop()
        print("  [OK] Smoke test passed.")
    else:
        print("  GPU: not available (CPU-only)")
        print("  Module works in CPU-only mode — no CUDA timing.")
