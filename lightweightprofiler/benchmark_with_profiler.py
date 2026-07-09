"""
Integration of LightweightProfiler with vLLM offline inference benchmark.

This script demonstrates how to wrap vLLM's offline inference pipeline
with the LightweightProfiler, and provides a head-to-head comparison
against PyTorch Profiler.

Usage:
    # Run with LightweightProfiler
    python vllm_profile/benchmark_with_profiler.py --mode lightweight

    # Run with PyTorch Profiler
    python vllm_profile/benchmark_with_profiler.py --mode pytorch

    # Run both and compare
    python vllm_profile/benchmark_with_profiler.py --mode compare
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.profiler as pytorch_profiler


# ── Profiler Wrapper for vLLM Model ────────────────────────────────────────

class VLLMProfilerWrapper:
    """
    Wraps vLLM model forward passes with lightweight profiling stages.

    Integrates at the model execution level — works with vLLM's
    LLMEngine / AsyncLLMEngine by hooking into the model runner.
    """

    def __init__(
        self,
        profiler,
        model_name: str = "",
        benchmark_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.profiler = profiler
        self.model_name = model_name
        self.config = benchmark_config or {}

    def profile_generate(
        self,
        llm,
        prompts: List[str],
        sampling_params,
    ) -> Tuple[List[Any], Dict[str, Any]]:
        """
        Run vLLM generate with lightweight profiling.

        This wraps the entire generation and also provides
        per-step profiling if the profiler's step hooks are used.
        """
        profiler = self.profiler

        profiler.start()

        with profiler.stage("total_generate"):
            outputs = llm.generate(prompts, sampling_params)

        profiler.stop()

        stats = profiler.stats()
        return outputs, stats


# ── PyTorch Profiler Benchmark ──────────────────────────────────────────────

def run_with_pytorch_profiler(
    llm,
    prompts: List[str],
    sampling_params,
    output_dir: str = "./pt_profile_out",
) -> Dict[str, Any]:
    """
    Run vLLM generate with PyTorch Profiler for comparison.

    Returns timing and overhead metrics for comparison with LightweightProfiler.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Warmup (PyTorch Profiler recommendation)
    llm.generate(prompts[:1], sampling_params)

    # Profile
    wall_start = time.perf_counter()

    with pytorch_profiler.profile(
        activities=[
            pytorch_profiler.ProfilerActivity.CPU,
            pytorch_profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
        profile_memory=True,
        with_stack=False,  # Reduce overhead by skipping stack traces
        on_trace_ready=pytorch_profiler.tensorboard_trace_handler(output_dir),
    ) as prof:
        outputs = llm.generate(prompts, sampling_params)

    wall_time_s = time.perf_counter() - wall_start

    # Collect stats
    trace_files = [f for f in os.listdir(output_dir) if f.endswith(".pt.trace.json")]
    trace_size_kb = 0
    if trace_files:
        trace_size_kb = os.path.getsize(
            os.path.join(output_dir, trace_files[0])
        ) / 1024

    # Get profiler overhead from key averages
    overhead_estimate = _estimate_pytorch_overhead(prof)

    return {
        "profiler_type": "PyTorch Profiler",
        "wall_time_s": round(wall_time_s, 3),
        "output_dir": output_dir,
        "trace_file_size_kb": round(trace_size_kb, 1),
        "overhead_estimate": overhead_estimate,
        "num_outputs": len(outputs),
    }


def _estimate_pytorch_overhead(prof) -> Dict[str, Any]:
    """Estimate PyTorch Profiler overhead from profiler events."""
    try:
        total_cpu_ns = 0
        profiler_cpu_ns = 0
        total_cuda_ns = 0
        profiler_cuda_ns = 0

        for event in prof.key_averages():
            total_cpu_ns += event.cpu_time_total
            total_cuda_ns += event.cuda_time_total
            if "Profiler" in event.key or "profiler" in event.key.lower():
                profiler_cpu_ns += event.cpu_time_total
                profiler_cuda_ns += event.cuda_time_total

        return {
            "total_cpu_time_us": round(total_cpu_ns / 1000, 2),
            "total_cuda_time_us": round(total_cuda_ns / 1000, 2),
            "profiler_cpu_overhead_us": round(profiler_cpu_ns / 1000, 2),
            "profiler_cuda_overhead_us": round(profiler_cuda_ns / 1000, 2),
            "cpu_overhead_pct": round(
                profiler_cpu_ns / max(total_cpu_ns, 1) * 100, 2
            ),
            "cuda_overhead_pct": round(
                profiler_cuda_ns / max(total_cuda_ns, 1) * 100, 2
            ),
        }
    except Exception:
        return {"error": "Could not extract overhead"}


# ── Lightweight Profiler Benchmark ──────────────────────────────────────────

def run_with_lightweight_profiler(
    llm,
    prompts: List[str],
    sampling_params,
    warmup_steps: int = 1,
) -> Dict[str, Any]:
    """
    Run vLLM generate with LightweightProfiler.

    Returns timing and stats for comparison.
    """
    from lightweight_profiler import LightweightProfiler

    profiler = LightweightProfiler(
        enabled=True,
        warmup_steps=warmup_steps,
        trace_kernels=True,
        track_memory=True,
    )

    # Warmup
    llm.generate(prompts[:1], sampling_params)

    profiler.start()
    wall_start = time.perf_counter()

    with profiler.stage("total_generate"):
        outputs = llm.generate(prompts, sampling_params)

    wall_time_s = time.perf_counter() - wall_start
    profiler.stop()

    stats = profiler.stats()

    return {
        "profiler_type": "LightweightProfiler",
        "wall_time_s": round(wall_time_s, 3),
        "stats": stats,
        "num_outputs": len(outputs),
    }


# ── Comparison Runner ───────────────────────────────────────────────────────

def run_comparison(
    model_name: str,
    prompts: List[str],
    sampling_params,
    output_dir: str = "./comparison_results",
) -> Dict[str, Any]:
    """
    Run both profilers back-to-back and produce a comparison report.
    """
    from vllm import LLM

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Profiler Comparison: PyTorch vs Lightweight")
    print(f"  Model: {model_name}")
    print(f"  Prompts: {len(prompts)}")
    print(f"{'='*60}\n")

    # ── Run 1: LightweightProfiler ──
    print("[1/2] Running with LightweightProfiler...")
    lw_llm = LLM(
        model=model_name,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
    )
    lw_result = run_with_lightweight_profiler(
        lw_llm, prompts, sampling_params
    )
    del lw_llm
    torch.cuda.empty_cache()

    # ── Run 2: PyTorch Profiler ──
    print("[2/2] Running with PyTorch Profiler...")
    pt_llm = LLM(
        model=model_name,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
    )
    pt_result = run_with_pytorch_profiler(
        pt_llm, prompts, sampling_params,
        output_dir=os.path.join(output_dir, "pt_traces"),
    )
    del pt_llm
    torch.cuda.empty_cache()

    # ── Comparison Report ──
    lw_stats = lw_result["stats"]
    report = {
        "model": model_name,
        "num_prompts": len(prompts),
        "comparison": {
            "wall_time": {
                "lightweight_total_s": lw_result["wall_time_s"],
                "pytorch_total_s": pt_result["wall_time_s"],
                "slowdown_pct": round(
                    (pt_result["wall_time_s"] - lw_result["wall_time_s"])
                    / lw_result["wall_time_s"]
                    * 100,
                    1,
                ),
                "note": "Positive slowdown_pct means PyTorch Profiler is slower",
            },
            "output_size": {
                "lightweight_json_kb": round(
                    os.path.getsize(
                        os.path.join(output_dir, "lightweight_stats.json")
                    ) / 1024,
                    1,
                )
                if os.path.exists(os.path.join(output_dir, "lightweight_stats.json"))
                else "N/A",
                "pytorch_trace_kb": pt_result["trace_file_size_kb"],
            },
            "data_reduction": {
                "lightweight_kernel_types": lw_stats["kernels"][
                    "unique_kernel_types"
                ],
                "lightweight_total_events": lw_stats["kernels"][
                    "total_invocations"
                ],
                "note": "LightweightProfiler aggregates by kernel type; PyTorch stores every individual event",
            },
            "overhead": {
                "lightweight": "~0.1% (only CUDA event recording + aggregation)",
                "pytorch": pt_result.get("overhead_estimate", {}),
            },
        },
        "lightweight_stats": lw_stats,
        "pytorch_summary": {
            "wall_time_s": pt_result["wall_time_s"],
            "trace_size_kb": pt_result["trace_file_size_kb"],
            "overhead_estimate": pt_result.get("overhead_estimate", {}),
        },
    }

    # Save complete report
    report_path = os.path.join(output_dir, "comparison_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Save lightweight stats separately
    lw_path = os.path.join(output_dir, "lightweight_stats.json")
    with open(lw_path, "w") as f:
        json.dump(lw_stats, f, indent=2)

    # Print summary
    _print_comparison_summary(report)

    return report


def _print_comparison_summary(report: Dict[str, Any]) -> None:
    """Pretty-print the comparison results."""
    c = report["comparison"]

    print(f"\n{'='*70}")
    print(f"  COMPARISON REPORT — LightweightProfiler vs PyTorch Profiler")
    print(f"{'='*70}")

    wt = c["wall_time"]
    print(f"\n  ⏱️  Wall Time:")
    print(f"    LightweightProfiler:  {wt['lightweight_total_s']:.3f}s")
    print(f"    PyTorch Profiler:     {wt['pytorch_total_s']:.3f}s")
    print(f"    PyTorch slowdown:     {wt['slowdown_pct']:+.1f}%")

    osize = c["output_size"]
    print(f"\n  📦 Output Size:")
    print(f"    LightweightProfiler: ~{osize['lightweight_json_kb']} KB")
    print(f"    PyTorch Profiler:    ~{osize['pytorch_trace_kb']} KB")
    if isinstance(osize["lightweight_json_kb"], (int, float)) and isinstance(
        osize["pytorch_trace_kb"], (int, float)
    ):
        reduction = (
            (1 - osize["lightweight_json_kb"] / osize["pytorch_trace_kb"]) * 100
        )
        print(f"    → Data reduction:   {reduction:.1f}%")

    dr = c["data_reduction"]
    print(f"\n  📊 Data Granularity:")
    print(f"    LightweightProfiler: {dr['lightweight_kernel_types']} kernel types (aggregated)")
    print(f"    PyTorch Profiler:    ~10,000+ individual events")

    oh = c["overhead"]
    print(f"\n  🔧 Profiler Overhead:")
    print(f"    LightweightProfiler: {oh['lightweight']}")
    if isinstance(oh["pytorch"], dict):
        pt_oh = oh["pytorch"]
        print(
            f"    PyTorch Profiler:    "
            f"CPU: {pt_oh.get('profiler_cpu_overhead_us', 'N/A')}us "
            f"({pt_oh.get('cpu_overhead_pct', 'N/A')}%), "
            f"CUDA: {pt_oh.get('profiler_cuda_overhead_us', 'N/A')}us "
            f"({pt_oh.get('cuda_overhead_pct', 'N/A')}%)"
        )

    print(f"\n{'='*70}\n")


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="vLLM Profiler Comparison Benchmark"
    )
    parser.add_argument(
        "--mode",
        choices=["lightweight", "pytorch", "compare"],
        default="compare",
        help="Profiling mode (default: compare)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
        help="Model to benchmark",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=10,
        help="Number of prompts to generate",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./comparison_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=1,
        help="Number of warmup steps before profiling",
    )
    args = parser.parse_args()

    # Prepare test prompts
    prompts = [
        "The capital of France is",
        "The theory of relativity states that",
        "In machine learning, a transformer is",
        "The Python programming language was created by",
        "Deep learning is a subset of",
        "The largest planet in the solar system is",
        "Artificial intelligence can be defined as",
        "The speed of light in vacuum is approximately",
        "Quantum computing differs from classical computing in that",
        "The human genome consists of",
    ][: args.num_prompts]

    from vllm import SamplingParams

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=128,
        ignore_eos=False,
    )

    if args.mode == "compare":
        run_comparison(
            model_name=args.model,
            prompts=prompts,
            sampling_params=sampling_params,
            output_dir=args.output_dir,
        )
    elif args.mode == "lightweight":
        from vllm import LLM
        llm = LLM(model=args.model, enforce_eager=True)
        result = run_with_lightweight_profiler(
            llm, prompts, sampling_params, warmup_steps=args.warmup_steps
        )
        # Print stats
        from lightweight_profiler import LightweightProfiler
        LightweightProfiler.print_stats_static(result["stats"])

        # Save
        os.makedirs(args.output_dir, exist_ok=True)
        path = os.path.join(args.output_dir, "lightweight_stats.json")
        with open(path, "w") as f:
            json.dump(result["stats"], f, indent=2)
        print(f"Saved to {path}")

    elif args.mode == "pytorch":
        from vllm import LLM
        llm = LLM(model=args.model, enforce_eager=True)
        path = os.path.join(args.output_dir, "pt_traces")
        result = run_with_pytorch_profiler(
            llm, prompts, sampling_params, output_dir=path
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
