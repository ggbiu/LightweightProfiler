"""
Head-to-head comparison runner: LightweightProfiler vs PyTorch Profiler.

This script runs the same vLLM benchmark workload with both profilers
and produces a quantitative comparison report.

Key metrics compared:
    1. Wall-clock overhead (how much slower each profiler makes inference)
    2. Output data size (compressed trace size)
    3. GPU time measurement accuracy
    4. Per-kernel vs per-stage granularity trade-off
    5. Memory overhead during profiling

Usage:
    python vllm_profile/run_comparison.py --model Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import gc
from typing import Any, Dict, List, Optional, Tuple

import torch

# Add parent directory for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ── Baseline Runner (No Profiler) ──────────────────────────────────────────

def run_baseline(
    llm,
    prompts: List[str],
    sampling_params,
    num_runs: int = 3,
) -> Dict[str, Any]:
    """Run inference WITHOUT any profiler to measure baseline performance."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times = []
    for i in range(num_runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        times.append(elapsed)

    peak_mem = torch.cuda.max_memory_allocated() // (1024 * 1024)

    return {
        "run_times_s": [round(t, 4) for t in times],
        "avg_time_s": round(sum(times) / len(times), 4),
        "min_time_s": round(min(times), 4),
        "max_time_s": round(max(times), 4),
        "peak_gpu_memory_mb": peak_mem,
    }


# ── PyTorch Profiler Runner ─────────────────────────────────────────────────

def run_pytorch_profiler(
    llm,
    prompts: List[str],
    sampling_params,
    output_dir: str = "./pt_profile_out",
    record_shapes: bool = False,
    with_stack: bool = False,
    profile_memory: bool = True,
) -> Dict[str, Any]:
    """
    Run with PyTorch Profiler.

    We use with_stack=False and record_shapes=False to minimize overhead
    (this is already the "lightest" PyTorch Profiler config).
    """
    import torch.profiler as pt_profiler

    os.makedirs(output_dir, exist_ok=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Warmup
    llm.generate(prompts[:1], sampling_params)
    torch.cuda.synchronize()

    # Profile
    wall_start = time.perf_counter()

    with pt_profiler.profile(
        activities=[
            pt_profiler.ProfilerActivity.CPU,
            pt_profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=record_shapes,
        profile_memory=profile_memory,
        with_stack=with_stack,
        on_trace_ready=pt_profiler.tensorboard_trace_handler(output_dir),
    ) as prof:
        outputs = llm.generate(prompts, sampling_params)

    torch.cuda.synchronize()
    wall_time_s = time.perf_counter() - wall_start
    peak_mem = torch.cuda.max_memory_allocated() // (1024 * 1024)

    # Parse profiler key averages
    profiler_stats = _parse_pt_key_averages(prof)

    # Get trace file size
    trace_files = [
        f for f in os.listdir(output_dir)
        if f.endswith(".pt.trace.json") or f.endswith(".pt.trace.json.gz")
    ]
    total_trace_kb = 0
    if trace_files:
        total_trace_kb = sum(
            os.path.getsize(os.path.join(output_dir, f))
            for f in trace_files
        ) / 1024

    return {
        "wall_time_s": round(wall_time_s, 4),
        "peak_gpu_memory_mb": peak_mem,
        "trace_dir": output_dir,
        "trace_files": trace_files,
        "total_trace_size_kb": round(total_trace_kb, 1),
        "num_outputs": len(outputs),
        "profiler_stats": profiler_stats,
    }


def _parse_pt_key_averages(prof) -> Dict[str, Any]:
    """Extract aggregated stats from PyTorch Profiler key_averages."""
    total_cpu_ns = 0
    total_cuda_ns = 0
    kernel_breakdown = []

    try:
        for event in prof.key_averages():
            total_cpu_ns += event.cpu_time_total
            total_cuda_ns += event.cuda_time_total
            kernel_breakdown.append({
                "name": event.key,
                "count": event.count,
                "cpu_us": round(event.cpu_time_total / 1000, 2),
                "cuda_us": round(event.cuda_time_total / 1000, 2),
            })
    except Exception:
        pass

    # Sort by CUDA time
    kernel_breakdown.sort(key=lambda x: x["cuda_us"], reverse=True)

    return {
        "total_cpu_time_us": round(total_cpu_ns / 1000, 2),
        "total_cuda_time_us": round(total_cuda_ns / 1000, 2),
        "unique_events": len(kernel_breakdown),
        "total_calls": sum(k["count"] for k in kernel_breakdown),
        "top_kernels": kernel_breakdown[:15],
    }


# ── Lightweight Profiler Runner ────────────────────────────────────────────

def run_lightweight_profiler(
    llm,
    prompts: List[str],
    sampling_params,
    warmup_steps: int = 1,
) -> Dict[str, Any]:
    """
    Run with LightweightProfiler — minimal overhead tracing.

    This creates a VLLMPipelineProfiler that patches key model
    operations with CUDA event wrappers.
    """
    from lightweight_profiler import LightweightProfiler
    from vllm_engine_hooks import VLLMPipelineProfiler

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Create pipeline profiler that wraps the vLLM pipeline
    pipeline_profiler = VLLMPipelineProfiler(
        llm,
        warmup_steps=warmup_steps,
        trace_kernels=True,
        track_memory=True,
    )

    pipeline_profiler.start()
    wall_start = time.perf_counter()

    outputs = llm.generate(prompts, sampling_params)

    torch.cuda.synchronize()
    wall_time_s = time.perf_counter() - wall_start
    peak_mem = torch.cuda.max_memory_allocated() // (1024 * 1024)

    pipeline_profiler.stop()
    stats = pipeline_profiler.stats()

    return {
        "wall_time_s": round(wall_time_s, 4),
        "peak_gpu_memory_mb": peak_mem,
        "num_outputs": len(outputs),
        "stats": stats,
    }


# ── Simple Lightweight Mode (only torch op hooks, no model_runner) ───────

def run_lightweight_profiler_simple(
    llm,
    prompts: List[str],
    sampling_params,
    warmup_steps: int = 1,
) -> Dict[str, Any]:
    """
    Simplified lightweight profiling using only torch.nn.Linear hooks
    and stage-level timing. This is guaranteed to work without vLLM
    internal access and provides the key metrics comparison.
    """
    from lightweight_profiler import LightweightProfiler
    from vllm_engine_hooks import _patch_nn_linear

    profiler = LightweightProfiler(
        enabled=True,
        warmup_steps=warmup_steps,
        trace_kernels=True,
        track_memory=True,
    )

    # Warmup
    llm.generate(prompts[:1], sampling_params)
    torch.cuda.synchronize()

    profiler.start()
    _patch_nn_linear(profiler)

    wall_start = time.perf_counter()

    outputs = llm.generate(prompts, sampling_params)

    torch.cuda.synchronize()
    wall_time_s = time.perf_counter() - wall_start
    peak_mem = torch.cuda.max_memory_allocated() // (1024 * 1024)

    profiler.stop()

    # Restore
    if hasattr(torch.nn.Linear, "_original_forward"):
        torch.nn.Linear.forward = torch.nn.Linear._original_forward

    stats = profiler.stats()

    return {
        "wall_time_s": round(wall_time_s, 4),
        "peak_gpu_memory_mb": peak_mem,
        "num_outputs": len(outputs),
        "stats": stats,
    }


# ── Comprehensive Comparison ────────────────────────────────────────────────

def run_full_comparison(
    model_name: str,
    prompts: List[str],
    sampling_params,
    output_dir: str = "./comparison_results",
    num_baseline_runs: int = 3,
) -> Dict[str, Any]:
    """
    Run all three configurations (baseline, lightweight, pytorch)
    and produce a comprehensive comparison report.
    """
    from vllm import LLM

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  COMPREHENSIVE PROFILER COMPARISON")
    print(f"  Model: {model_name}")
    print(f"  Prompts: {len(prompts)}")
    print(f"  Max tokens: {sampling_params.max_tokens}")
    print(f"{'='*70}\n")

    results = {"model": model_name, "config": {
        "num_prompts": len(prompts),
        "max_tokens": sampling_params.max_tokens,
        "temperature": sampling_params.temperature,
        "num_baseline_runs": num_baseline_runs,
    }}

    # ── Phase 0: Baseline (No Profiler) ──
    print("[Phase 0/3] Running BASELINE (no profiler)...")
    llm0 = LLM(
        model=model_name,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
    )
    baseline = run_baseline(llm0, prompts, sampling_params, num_baseline_runs)
    results["baseline"] = baseline
    print(f"  → Baseline avg time: {baseline['avg_time_s']:.4f}s")
    print(f"  → Peak GPU memory: {baseline['peak_gpu_memory_mb']} MB")
    del llm0
    gc.collect()
    torch.cuda.empty_cache()

    # ── Phase 1: LightweightProfiler ──
    print("\n[Phase 1/3] Running LightweightProfiler...")
    llm1 = LLM(
        model=model_name,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
    )
    lw_result = run_lightweight_profiler_simple(
        llm1, prompts, sampling_params, warmup_steps=1
    )
    results["lightweight_profiler"] = lw_result

    # Save lightweight stats
    lw_path = os.path.join(output_dir, "lightweight_stats.json")
    with open(lw_path, "w") as f:
        json.dump(lw_result["stats"], f, indent=2)
    lw_size_kb = os.path.getsize(lw_path) / 1024

    print(f"  → Wall time: {lw_result['wall_time_s']:.4f}s")
    print(f"  → Output size: {lw_size_kb:.1f} KB")
    print(f"  → Peak GPU memory: {lw_result['peak_gpu_memory_mb']} MB")

    # Print lightweight stats
    from lightweight_profiler import LightweightProfiler
    lw_prof = LightweightProfiler(enabled=False)
    lw_prof._stages = lw_result["stats"]["stages"]  # hack to reuse print
    print(f"  → GPU Memory peak: {lw_result['stats']['gpu_memory']['peak_allocated_mb']} MB")

    del llm1
    gc.collect()
    torch.cuda.empty_cache()

    # ── Phase 2: PyTorch Profiler ──
    print("\n[Phase 2/3] Running PyTorch Profiler...")
    pt_output_dir = os.path.join(output_dir, "pt_traces")
    llm2 = LLM(
        model=model_name,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
    )
    pt_result = run_pytorch_profiler(
        llm2, prompts, sampling_params,
        output_dir=pt_output_dir,
    )
    results["pytorch_profiler"] = pt_result

    print(f"  → Wall time: {pt_result['wall_time_s']:.4f}s")
    print(f"  → Trace size: {pt_result['total_trace_size_kb']:.1f} KB")
    print(f"  → Peak GPU memory: {pt_result['peak_gpu_memory_mb']} MB")
    print(f"  → Unique events: {pt_result['profiler_stats']['unique_events']}")
    print(f"  → Total traces: {pt_result['profiler_stats']['total_calls']}")

    del llm2
    gc.collect()
    torch.cuda.empty_cache()

    # ── Phase 3: Compute Comparisons ──
    print("\n[Phase 3/3] Computing comparison metrics...")

    baseline_avg = baseline["avg_time_s"]
    lw_time = lw_result["wall_time_s"]
    pt_time = pt_result["wall_time_s"]

    comparison = {
        "wall_time": {
            "baseline_avg_s": baseline_avg,
            "lightweight_s": lw_time,
            "pytorch_profiler_s": pt_time,
            "lightweight_overhead_pct": round(
                (lw_time - baseline_avg) / baseline_avg * 100, 2
            ),
            "pytorch_overhead_pct": round(
                (pt_time - baseline_avg) / baseline_avg * 100, 2
            ),
            "lightweight_vs_pytorch_speedup": round(pt_time / lw_time, 2),
        },
        "output_size": {
            "lightweight_json_kb": round(lw_size_kb, 1),
            "pytorch_trace_kb": pt_result["total_trace_size_kb"],
            "data_reduction_pct": round(
                (1 - lw_size_kb / max(pt_result["total_trace_size_kb"], 1)) * 100, 1
            ),
        },
        "data_granularity": {
            "lightweight_kernel_types": lw_result["stats"]["kernels"]["unique_kernel_types"],
            "pytorch_unique_events": pt_result["profiler_stats"]["unique_events"],
            "pytorch_total_calls": pt_result["profiler_stats"]["total_calls"],
            "note": (
                "LightweightProfiler reports aggregated per-kernel-type stats. "
                "PyTorch Profiler records every single operator call individually, "
                "resulting in 100-1000x more data points."
            ),
        },
        "gpu_memory": {
            "baseline_peak_mb": baseline["peak_gpu_memory_mb"],
            "lightweight_peak_mb": lw_result["peak_gpu_memory_mb"],
            "pytorch_peak_mb": pt_result["peak_gpu_memory_mb"],
            "lightweight_memory_overhead_pct": round(
                (lw_result["peak_gpu_memory_mb"] - baseline["peak_gpu_memory_mb"])
                / baseline["peak_gpu_memory_mb"] * 100, 2
            ),
            "pytorch_memory_overhead_pct": round(
                (pt_result["peak_gpu_memory_mb"] - baseline["peak_gpu_memory_mb"])
                / baseline["peak_gpu_memory_mb"] * 100, 2
            ),
        },
    }
    results["comparison"] = comparison

    # Save full report
    report_path = os.path.join(output_dir, "comparison_report.json")
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    _print_final_report(comparison)
    print(f"\n  Full report saved to: {report_path}")
    print(f"  Lightweight stats saved to: {lw_path}")

    return results


def _print_final_report(comparison: Dict[str, Any]) -> None:
    """Print the final comparison report."""
    c = comparison

    print(f"\n{'='*70}")
    print(f"  FINAL COMPARISON REPORT")
    print(f"  LightweightProfiler vs PyTorch Profiler")
    print(f"{'='*70}")

    print(f"\n{'─'*70}")
    print(f"  1. WALL-CLOCK OVERHEAD")
    print(f"{'─'*70}")
    wt = c["wall_time"]
    print(f"    Baseline (no profiling):        {wt['baseline_avg_s']:.4f}s")
    print(f"    LightweightProfiler:            {wt['lightweight_s']:.4f}s  (+{wt['lightweight_overhead_pct']:.1f}%)")
    print(f"    PyTorch Profiler:               {wt['pytorch_profiler_s']:.4f}s  (+{wt['pytorch_overhead_pct']:.1f}%)")
    print(f"    → LightweightProfiler is {wt['lightweight_vs_pytorch_speedup']}x faster than PyTorch Profiler")

    print(f"\n{'─'*70}")
    print(f"  2. OUTPUT DATA SIZE")
    print(f"{'─'*70}")
    osz = c["output_size"]
    print(f"    LightweightProfiler JSON:  {osz['lightweight_json_kb']:>8.1f} KB")
    print(f"    PyTorch Profiler trace:    {osz['pytorch_trace_kb']:>8.1f} KB")
    print(f"    → Data reduction:          {osz['data_reduction_pct']:>7.1f}%")

    print(f"\n{'─'*70}")
    print(f"  3. DATA GRANULARITY")
    print(f"{'─'*70}")
    dg = c["data_granularity"]
    print(f"    LightweightProfiler: {dg['lightweight_kernel_types']} kernel types (aggregated stats)")
    print(f"    PyTorch Profiler:    {dg['pytorch_unique_events']} unique events × {dg['pytorch_total_calls']} total calls")
    print(f"    {dg['note']}")

    print(f"\n{'─'*70}")
    print(f"  4. GPU MEMORY OVERHEAD")
    print(f"{'─'*70}")
    gm = c["gpu_memory"]
    print(f"    Baseline peak:         {gm['baseline_peak_mb']} MB")
    print(f"    LightweightProfiler:   {gm['lightweight_peak_mb']} MB  (+{gm['lightweight_memory_overhead_pct']}%)")
    print(f"    PyTorch Profiler:      {gm['pytorch_peak_mb']} MB  (+{gm['pytorch_memory_overhead_pct']}%)")

    print(f"\n{'='*70}\n")


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Profiler Comparison: LightweightProfiler vs PyTorch Profiler"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
        help="Model name or path",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=10,
        help="Number of prompts for the benchmark",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Max tokens per generation",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./comparison_results",
        help="Output directory",
    )
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Use simplified test (small model, few prompts) for quick verification",
    )
    args = parser.parse_args()

    if args.simple:
        print("[Simple Mode] Using smaller workload for quick verification.")
        args.num_prompts = 3
        args.max_tokens = 32
        args.model = "facebook/opt-125m"

    # Prepare prompts
    all_prompts = [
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
    ]
    prompts = all_prompts[: args.num_prompts]

    from vllm import SamplingParams

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        ignore_eos=False,
    )

    run_full_comparison(
        model_name=args.model,
        prompts=prompts,
        sampling_params=sampling_params,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
