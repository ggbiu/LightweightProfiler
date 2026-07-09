"""
vLLM Profiling Toolkit — LightweightProfiler & Comparison Tools.

Provides:
- LightweightProfiler: Low-overhead GPU kernel profiler
- VLLMPipelineProfiler: vLLM engine integration
- Benchmark & comparison runners: Head-to-head vs PyTorch Profiler
"""

from lightweight_profiler import LightweightProfiler, create_profiler
from vllm_engine_hooks import VLLMPipelineProfiler, patch_vllm_model_runner

__all__ = [
    "LightweightProfiler",
    "create_profiler",
    "VLLMPipelineProfiler",
    "patch_vllm_model_runner",
]
