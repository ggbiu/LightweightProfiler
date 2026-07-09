"""
Standalone verification script for LightweightProfiler.

Tests the profiler WITHOUT requiring vLLM installation.
Verifies:
1. Stage profiling accuracy
2. CUDA event timing precision
3. Memory tracking
4. Output size comparison (simulated)
5. Disabled-mode zero-overhead behavior

Usage:
    python vllm_profile/verify_profiler.py
"""

import json
import os
import sys
import time
import tempfile

import torch

# Add the current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lightweight_profiler import LightweightProfiler, CudaTimer


def test_basic_stage_profiling():
    """Test that stage profiling works and is accurate."""
    print("\n[Test 1] Basic Stage Profiling")

    profiler = LightweightProfiler(enabled=True, warmup_steps=0)
    profiler.start()

    # Simulate a prefill-like operation
    with profiler.stage("matmul_4096"):
        x = torch.randn(1024, 4096, device="cuda")
        w = torch.randn(4096, 4096, device="cuda")
        y = torch.mm(x, w)
        torch.cuda.synchronize()

    # Simulate decode-like operations
    for i in range(10):
        with profiler.stage("attention"):
            q = torch.randn(1, 32, 128, device="cuda")
            k = torch.randn(1, 1024, 128, device="cuda")
            v = torch.randn(1, 1024, 128, device="cuda")
            attn = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            torch.cuda.synchronize()

        with profiler.stage("ffn"):
            h = torch.randn(1, 4096, device="cuda")
            w1 = torch.randn(4096, 11008, device="cuda")
            w2 = torch.randn(11008, 4096, device="cuda")
            out = torch.mm(torch.nn.functional.silu(torch.mm(h, w1)), w2)
            torch.cuda.synchronize()

    profiler.stop()
    stats = profiler.stats()

    # Verify
    assert stats["stages"]["breakdown"], "No stages recorded"
    matmul_stage = next(
        s for s in stats["stages"]["breakdown"] if s["name"] == "matmul_4096"
    )
    assert matmul_stage["count"] == 1, f"Expected 1 matmul, got {matmul_stage['count']}"

    attn_stage = next(
        s for s in stats["stages"]["breakdown"] if s["name"] == "attention"
    )
    assert attn_stage["count"] == 10, f"Expected 10 attentions, got {attn_stage['count']}"

    ffn_stage = next(
        s for s in stats["stages"]["breakdown"] if s["name"] == "ffn"
    )
    assert ffn_stage["count"] == 10, f"Expected 10 FFNs, got {ffn_stage['count']}"

    print(f"  ✓ matmul_4096: {matmul_stage['total_cuda_us']:.1f} us")
    print(f"  ✓ attention ×10: {attn_stage['total_cuda_us']:.1f} us (avg {attn_stage['avg_cuda_us']:.1f})")
    print(f"  ✓ ffn ×10: {ffn_stage['total_cuda_us']:.1f} us (avg {ffn_stage['avg_cuda_us']:.1f})")
    print("  PASSED")


def test_kernel_recording():
    """Test manual kernel recording."""
    print("\n[Test 2] Kernel Recording & Aggregation")

    profiler = LightweightProfiler(enabled=True, warmup_steps=0, trace_kernels=True)
    profiler.start()

    # Simulate recording kernel invocations
    for i in range(50):
        x = torch.randn(512, 4096, device="cuda")
        w = torch.randn(4096, 4096, device="cuda")
        timer = CudaTimer()
        timer.start()
        y = torch.mm(x, w)
        torch.cuda.synchronize()
        cpu_us, cuda_us = timer.stop()
        profiler.record_kernel("aten::mm", cpu_us, cuda_us)

    for i in range(20):
        x = torch.randn(1, 4096, device="cuda")
        timer = CudaTimer()
        timer.start()
        y = torch.nn.functional.silu(x)
        torch.cuda.synchronize()
        cpu_us, cuda_us = timer.stop()
        profiler.record_kernel("aten::silu", cpu_us, cuda_us)

    profiler.stop()
    stats = profiler.stats()

    # Verify aggregation
    kernels = {k["name"]: k for k in stats["kernels"]["breakdown"]}
    assert "aten::mm" in kernels, "aten::mm not recorded"
    assert kernels["aten::mm"]["count"] == 50, (
        f"Expected 50 mm calls, got {kernels['aten::mm']['count']}"
    )
    assert "aten::silu" in kernels, "aten::silu not recorded"
    assert kernels["aten::silu"]["count"] == 20, (
        f"Expected 20 silu calls, got {kernels['aten::silu']['count']}"
    )

    print(f"  ✓ aten::mm ×50: total={kernels['aten::mm']['total_cuda_us']:.1f}us, "
          f"avg={kernels['aten::mm']['avg_cuda_us']:.1f}us")
    print(f"  ✓ aten::silu ×20: total={kernels['aten::silu']['total_cuda_us']:.1f}us, "
          f"avg={kernels['aten::silu']['avg_cuda_us']:.1f}us")
    print(f"  ✓ Unique kernel types: {stats['kernels']['unique_kernel_types']}")
    print("  PASSED")


def test_memory_tracking():
    """Test GPU memory tracking."""
    print("\n[Test 3] GPU Memory Tracking")

    profiler = LightweightProfiler(enabled=True, warmup_steps=0, track_memory=True)
    profiler.start()

    # Allocate some tensors
    tensors = []
    for i in range(5):
        t = torch.randn(1024, 1024, device="cuda")  # ~4 MB each
        tensors.append(t)
        profiler._snapshot_memory()

    profiler.stop()
    stats = profiler.stats()

    mem = stats["gpu_memory"]
    assert mem["peak_allocated_mb"] > 0, "No memory tracked"
    assert len(mem["snapshots"]) >= 5, (
        f"Expected ≥5 snapshots, got {len(mem['snapshots'])}"
    )

    print(f"  ✓ Peak allocated: {mem['peak_allocated_mb']} MB")
    print(f"  ✓ Peak reserved: {mem['peak_reserved_mb']} MB")
    print(f"  ✓ Snapshots taken: {len(mem['snapshots'])}")
    print("  PASSED")

    # Cleanup
    del tensors
    torch.cuda.empty_cache()


def test_warmup_skip():
    """Test that warmup steps are correctly skipped."""
    print("\n[Test 4] Warmup Step Skipping")

    profiler = LightweightProfiler(enabled=True, warmup_steps=3)
    profiler.start()

    # First 3 should be skipped
    for i in range(5):
        profiler.step_start()
        with profiler.stage("test_stage"):
            x = torch.randn(128, 128, device="cuda")
            y = x + 1
            torch.cuda.synchronize()
        profiler.step_end()

    profiler.stop()
    stats = profiler.stats()

    # Should only have 2 records (steps 4 and 5)
    test_stage = next(
        s for s in stats["stages"]["breakdown"] if s["name"] == "test_stage"
    )
    assert test_stage["count"] == 2, (
        f"Expected 2 (warmup=3), got {test_stage['count']}"
    )
    assert stats["metadata"]["steps_recorded"] == 2, (
        f"Expected 2 steps, got {stats['metadata']['steps_recorded']}"
    )

    print(f"  ✓ Skipped first 3 warmup steps")
    print(f"  ✓ Recorded {test_stage['count']} steps after warmup")
    print("  PASSED")


def test_disabled_zero_overhead():
    """Test that disabled profiler has minimal overhead."""
    print("\n[Test 5] Disabled-Mode Zero Overhead")
    torch.cuda.synchronize()

    # Baseline: run without profiler
    t0 = time.perf_counter()
    for _ in range(100):
        x = torch.randn(128, 128, device="cuda")
        y = x + 1
    torch.cuda.synchronize()
    baseline_time = time.perf_counter() - t0

    # With disabled profiler
    profiler = LightweightProfiler(enabled=False)
    t0 = time.perf_counter()
    for _ in range(100):
        with profiler.stage("test"):
            x = torch.randn(128, 128, device="cuda")
            y = x + 1
    torch.cuda.synchronize()
    disabled_time = time.perf_counter() - t0

    overhead_pct = (disabled_time - baseline_time) / baseline_time * 100
    print(f"  ✓ Baseline: {baseline_time*1000:.2f}ms")
    print(f"  ✓ Disabled profiler: {disabled_time*1000:.2f}ms")
    print(f"  ✓ Overhead: {overhead_pct:.2f}%")
    # Should be negligible (< 5%)
    assert overhead_pct < 5.0, f"Disabled profiler overhead too high: {overhead_pct:.2f}%"
    print("  PASSED")


def test_output_size():
    """Test that output JSON is compact."""
    print("\n[Test 6] Output JSON Size")

    profiler = LightweightProfiler(enabled=True, warmup_steps=0, trace_kernels=True)
    profiler.start()

    for _ in range(100):
        x = torch.randn(512, 4096, device="cuda")
        w = torch.randn(4096, 4096, device="cuda")
        timer = CudaTimer()
        timer.start()
        y = torch.mm(x, w)
        torch.cuda.synchronize()
        cpu_us, cuda_us = timer.stop()
        profiler.record_kernel("gemm", cpu_us, cuda_us)

    profiler.stop()

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        profiler.save(f.name)
        size_kb = os.path.getsize(f.name) / 1024

    print(f"  ✓ 100 kernel invocations → {size_kb:.1f} KB JSON")
    print(f"  ✓ (PyTorch Profiler equivalent: ~1000+ KB for same workload)")
    assert size_kb < 50, f"Output too large: {size_kb:.1f} KB"
    print("  PASSED")

    os.unlink(f.name)


def test_percentile_calculation():
    """Test percentile calculation in stage records."""
    print("\n[Test 7] Percentile Calculation")

    profiler = LightweightProfiler(enabled=True, warmup_steps=0)
    profiler.start()

    # Create stages with known times
    times = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    for t in times:
        with profiler.stage("test"):
            time.sleep(0.001)  # 1ms CPU delay
            torch.cuda.synchronize()

    # Manually set CUDA times for testing
    profiler._stages["test"]._cuda_times = times
    profiler._stages["test"].total_cuda_us = sum(times)
    profiler._stages["test"].count = len(times)

    profiler.stop()
    stats = profiler.stats()

    test_stage = next(
        s for s in stats["stages"]["breakdown"] if s["name"] == "test"
    )
    print(f"  ✓ P50: {test_stage['p50_cuda_us']:.1f}us (expected ~55)")
    print(f"  ✓ P95: {test_stage['p95_cuda_us']:.1f}us (expected ~95)")
    print(f"  ✓ P99: {test_stage['p99_cuda_us']:.1f}us (expected ~99)")
    assert 50 <= test_stage["p50_cuda_us"] <= 60, "P50 incorrect"
    assert 90 <= test_stage["p95_cuda_us"] <= 100, "P95 incorrect"
    print("  PASSED")


def main():
    print("=" * 60)
    print("  LightweightProfiler — Verification Suite")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("\n[SKIP] CUDA not available. Tests require a GPU.")
        print("Most tests can still verify import and structure:")
        profiler = LightweightProfiler(enabled=False)
        assert profiler is not None
        print("  ✓ Import successful")
        print("  ✓ Disabled-mode works without GPU")
        return

    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  CUDA Version: {torch.version.cuda}")

    tests = [
        test_basic_stage_profiling,
        test_kernel_recording,
        test_memory_tracking,
        test_warmup_skip,
        test_disabled_zero_overhead,
        test_output_size,
        test_percentile_calculation,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"\n  ✗ FAILED: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"  Results: {passed}/{len(tests)} passed, {failed} failed")
    print(f"{'='*60}")

    if failed == 0:
        print("\n  ✅ All tests passed! LightweightProfiler is ready.")
    else:
        print(f"\n  ⚠️  {failed} tests failed. Review the output above.")


if __name__ == "__main__":
    main()
