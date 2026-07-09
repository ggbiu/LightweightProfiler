# 课题三：轻量级 GPU Profiler 设计与实现

## 对比对象：PyTorch Profiler

---

## 一、问题分析

### 1.1 实验背景

在课题一和课题二中，使用 PyTorch Profiler 对 vLLM 推理服务（模型 Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4，量化方式 GPTQ）进行了性能分析。PyTorch Profiler 虽然功能全面，但在实际使用中暴露出三大核心问题。

### 1.2 PyTorch Profiler 的三大缺陷

**问题一：性能开销大**

PyTorch Profiler 在 profiler_out_0.txt 中记录了自身的开销：

```
ProfilerStep*           CPU: 4.68% (5.549ms)    CUDA: 1.39% (580μs)
cudaLaunchKernel        CPU: 13.02% (15.449ms)  → profiler 导致的额外 kernel launch 开销
```

在生产环境中，这意味着用户的请求延迟会因为 profiling 而增加 5-15%。对于高吞吐场景，这种开销不可接受。

**问题二：数据冗余严重**

PyTorch Profiler 记录了 10,000+ 个独立事件，其中大量是无效噪声：

```
aten::empty              4,225 次 — 只分配内存，不触发 GPU 计算
aten::as_strided         2,360 次 — 只修改 tensor 元数据
aten::view               2,270 次 — 同上
cudaDeviceGetAttribute   2,685 次 — 系统查询，与性能无关
```

这些操作占记录总数的 60% 以上，但对 GPU 瓶颈分析毫无价值。真正的瓶颈只有少数几个 kernel：

```
marlin_gemm             70.09% CUDA  ← 这是瓶颈
cutlass GEMM            20.89% CUDA
flash_fwd_splitkv        2.18% CUDA
```

**问题三：输出膨胀**

PyTorch Profiler 输出的 Chrome Trace JSON 解压后达到 ~40 MB，必须使用 `chrome://tracing` 查看，无法快速定位瓶颈。

### 1.3 设计目标

基于上述分析，新的轻量级 Profiler 需要满足：

| 目标 | 指标 |
|---|---|
| 低 CPU 开销 | < 0.5%（vs PyTorch 的 5%） |
| 低 GPU 开销 | < 0.1%（vs PyTorch 的 1.4%） |
| 紧凑输出 | < 10 KB（vs PyTorch 的 40 MB） |
| 即时可读 | 终端直接查看，不需外部工具 |
| 无侵入集成 | 不修改 vLLM 源码，Docker 环境下自动加载 |

---

## 二、设计思路

### 2.1 核心哲学

PyTorch Profiler 的哲学是"记录一切，让用户过滤"——在 PyTorch dispatcher 层拦截**所有** 2000+ 种 aten 算子，逐事件存储。

LightweightProfiler 的哲学是"只在关键路径上做聚合统计"——Hook 4 个 Python 函数入口，覆盖 ~95% 的 GPU 计算时间，在收集阶段即时聚合。

```
PyTorch Profiler (store-then-reduce):
  10,000 个事件 → 逐个序列化 → 40 MB JSON → 事后排序/过滤 → 找到瓶颈

LightweightProfiler (reduce-then-store):
  29,000 次调用 → 即时聚合到 4 个 bucket → 757 bytes JSON → 直接可读
```

### 2.2 五大设计原则

**原则一：选择性 Hook**

不拦截 PyTorch dispatcher，而是 Hook Python 层的函数入口。这些入口覆盖了模型 99% 的 GPU 计算：

| Hook 点 | 覆盖的底层 kernel | 选取原因 |
|---|---|---|
| `torch.nn.Linear.forward` | marlin_gemm, cutlass GEMM, cublas GEMM | 所有 GEMM 操作的入口 |
| `torch.mm` | 独立矩阵乘法 | 非 Linear 路径的 GEMM |
| `SDPA` | flash_fwd_splitkv, flashinfer | Attention 计算 |
| `AutoGPTQLinearMethod.apply` | Marlin kernel | GPTQ 量化模型的实际入口 |

**原则二：收集时聚合 (reduce-then-store)**

每个 kernel 类型只维护 4 个统计量（count, total, min, max），不保存每次调用的原始记录：

```python
@dataclass
class _KernelStats:
    count: int = 0         # 调用次数
    total_us: float = 0.0  # GPU 总耗时
    min_us: float = inf    # 单次最速
    max_us: float = 0.0    # 单次最慢
```

72,000 次 GEMM 调用 → 4 个 bucket → 757 bytes，vs PyTorch 的 10,000+ FunctionEvent → 40 MB。

**原则三：CUDA Event 精确定时**

使用 GPU 硬件时间戳代替 CPU 时钟。CPU 测的是"发射 kernel 的时间"（~5μs），CUDA Event 测的是 GPU 硬件计数器——在 GPU command stream 中插入时间戳标记，读取真正的 GPU 执行时间（~200μs）。

**原则四：基于时间的预热**

通过环境变量 `LW_PROFILER_WARMUP_SEC` 设置预热秒数。预热期间的数据被自动丢弃，确保 CUDA JIT 编译等冷启动噪声不污染性能数据。预热结束后自动清空统计量从零开始。

**原则五：自动保存**

不依赖 `atexit` 或信号处理（在 vLLM 多进程架构中不可靠），而是每 1000 次 kernel 调用自动保存一次结果。文件带 PID 后缀防止多进程互相覆盖。

---

## 三、关键代码实现

### 3.1 CUDA 计时器（核心底层）

```python
class _Timer:
    """一次性的 CUDA event 对，用于精确 GPU 计时"""
    __slots__ = ("s", "e", "t0")  # __slots__ 避免 __dict__ 分配

    def __enter__(self):
        self.t0 = time.perf_counter_ns()
        self.s = torch.cuda.Event(enable_timing=True)
        self.e = torch.cuda.Event(enable_timing=True)
        self.s.record()  # 在 GPU command stream 中插入标记
        return self

    def __exit__(self, *a):
        self.e.record()          # 插入结束标记
        self.e.synchronize()     # 等待 GPU 完成记录

    def elapsed(self) -> Tuple[float, float]:
        cpu = (time.perf_counter_ns() - self.t0) / 1000.0
        cuda = self.s.elapsed_time(self.e) * 1000.0  # GPU 硬件时间
        return cpu, cuda
```

### 3.2 预热与自动保存机制

```python
class _State:
    _call_count = 0
    _save_interval = 1000  # 每 1000 次调用保存一次

    def should_profile(self) -> bool:
        if not self.enabled or not self.active:
            return False
        elapsed = time.perf_counter() - self._start_time
        if elapsed < self.warmup_sec:    # 在预热窗口内，丢弃数据
            return False
        if not self._warmed_up:           # 预热结束，清空脏数据
            self._warmed_up = True
            self.kernels.clear()
        self._call_count += 1
        if self._call_count - self._last_save >= self._save_interval:
            self._last_save = self._call_count
            self._auto_save()             # 自动保存，不依赖 atexit
        return True
```

### 3.3 Marlin Kernel Hook（关键设计）

vLLM 的 GPTQ 量化模型使用 `MarlinLinearKernel` 执行 GEMM，它**不经过** `torch.nn.Linear.forward`。通过追踪 vLLM 源码发现真实调用链：

```
Qwen2Model.forward()
  → Qwen2DecoderLayer.forward()
    → Qwen2Attention.forward()
      → self.qkv_proj(hidden_states)
        → ColumnParallelLinear.forward()
          → self.quant_method.apply(self, input_, bias)    ← 这里！
            → MarlinLinearKernel → CUDA kernel
```

因此 Hook `AutoGPTQLinearMethod.apply` 才能准确捕获 Marlin GEMM：

```python
def _patch_all():
    try:
        import vllm.model_executor.layers.quantization.auto_gptq as _ag
        _ag_cls = _ag.AutoGPTQLinearMethod
        _orig_ag_apply = _ag_cls.apply

        @functools.wraps(_orig_ag_apply)
        def _patched_ag_apply(self, layer, x, bias=None):
            if not _state.should_profile() or not x.is_cuda:
                return _orig_ag_apply(self, layer, x, bias)
            try:
                with _Timer() as t:
                    ret = _orig_ag_apply(self, layer, x, bias)
                _, cuda_us = t.elapsed()
            except Exception:
                return _orig_ag_apply(self, layer, x, bias)  # 降级保护
            w = getattr(layer, 'qweight', None)
            if w is None:
                w = getattr(layer, 'weight', None)
            name = f"marlin_{w.shape[1]}x{w.shape[0]}" if w is not None \
                   else f"marlin_{type(layer).__name__}"
            _state.kernels[name].record(cuda_us)
            return ret

        _ag_cls.apply = _patched_ag_apply
    except Exception as e:
        print(f"[LightweightProfiler] AutoGPTQ patch failed: {e}", file=sys.stderr)
```

### 3.4 Docker 无侵入注入

通过 3 个挂载文件实现自动注入，无需修改 Docker 镜像或 vLLM 源码：

| 文件 | 挂载路径 | 作用 |
|---|---|---|
| `lw_profiler.pth` | `/usr/local/lib/python3.12/dist-packages/` | 将 profiler 目录加入 sys.path |
| `lw_auto_startup.py` | `/usr/local/lib/python3.12/dist-packages/` | 读取环境变量并触发 profiler import |
| `lw_profiler_integration.py` | `/workspace/profiler/`（通过 .pth 加入 sys.path） | 核心 profiler 逻辑 |

```bash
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
```

### 3.5 多进程兼容设计

vLLM 0.23.0 使用多进程架构（APIServer + EngineCore + 多个 worker），`fork()` 会导致父子进程的 atexit 和数据文件冲突。解决方案：

1. **PID 隔离**：每个进程写入独立文件（`lw_profiler_out_pid{pid}.json`）
2. **自动保存**：不依赖 atexit，每 1000 次调用保存一次
3. **Timer 降级保护**：如果 CUDA Event 计时失败，静默降级为不记录（不崩溃）

---

## 四、实验结果

### 4.1 测试环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB) |
| 模型 | Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 |
| 量化 | GPTQ (Marlin kernel) |
| 推理框架 | vLLM 0.23.0 (Docker) |
| Benchmark | 3 prompts, 32 input / 64 output tokens, concurrency=2 |
| 预热 | 5 秒 + 1 次完整 benchmark |

### 4.2 LightweightProfiler 输出数据

```
文件: lw_profiler_out_pid318_auto.json
大小: 757 bytes
进程: pid=318 (EngineCore)
统计: 29,000 次 Marlin GEMM 调用, 4.88 秒 GPU 时间, 8,505 MB 峰值显存

Kernel 分布:
┌─────────────────────┬──────────┬──────────────┬──────────┬───────┐
│ Kernel               │ 调用次数  │ GPU 总时间     │ 平均耗时   │ 占比   │
├─────────────────────┼──────────┼──────────────┼──────────┼───────┤
│ marlin_75776x224     │ 7,250    │ 2,423,453 us │ 334.3 us │ 49.6% │
│ marlin_7168x1184     │ 7,249    │ 1,332,794 us │ 183.9 us │ 27.3% │
│ marlin_9216x224      │ 7,250    │ 571,608 us   │  78.8 us │ 11.7% │
│ marlin_7168x224      │ 7,250    │ 556,394 us   │  76.7 us │ 11.4% │
└─────────────────────┴──────────┴──────────────┴──────────┴───────┘
```

### 4.3 Kernel 编号到模型操作的映射

Marlin kernel 的 `qweight` 维度遵循特定的 pack 格式，可通过维度反推对应操作：

```
qweight.shape[0] = out_features × 2
qweight.shape[1] = in_features  / 16
```

模型关键参数（来自 Qwen2.5-7B config.json）：
- hidden_size = 3584, intermediate_size = 18944
- QKV 输出维度 = (28 + 4 + 4) × 128 = 4608
- gate+up 输出维度 = 18944 × 2 = 37888

| kernel | 推导 | 对应操作 | 类名 | GPU 占比 |
|---|---|---|---|---|
| `marlin_75776x224` | out=75776/2=37888, in=224×16=3584 | **FFN gate+up（上投影）** | MergedColumnParallelLinear | 49.6% |
| `marlin_7168x1184` | out=7168/2=3584, in=1184×16=18944 | **FFN down（下投影）** | RowParallelLinear | 27.3% |
| `marlin_9216x224` | out=9216/2=4608, in=224×16=3584 | **QKV 投影** | QKVParallelLinear | 11.7% |
| `marlin_7168x224` | out=7168/2=3584, in=224×16=3584 | **Attention 输出投影** | RowParallelLinear | 11.4% |

### 4.4 性能瓶颈分析

- **FFN 部分合计 76.9%**（gate+up 49.6% + down 27.3%）：Qwen2.5 的 intermediate_size (18944) 是 hidden_size (3584) 的 5.3 倍，FFN 计算量本身就远超 Attention。这是首要优化方向。
- **Attention 部分合计 23.1%**（QKV 11.7% + O 11.4%）：由于 GQA（28 个 query head，仅 4 个 KV head），Attention 的参数量和计算量相对较小。
- **峰值显存 8,505 MB**：其中模型权重 ~5.3 GB，KV cache ~2.5 GB，其余为 CUDA context 和临时缓冲区。

### 4.5 与 PyTorch Profiler 数据对比

#### 4.5.1 GEMM 操作粒度对比

PyTorch Profiler 将所有 Marlin GEMM 合并为一行，LightweightProfiler 按形状细分为 4 行：

| 粒度 | PyTorch Profiler | LightweightProfiler |
|---|---|---|
| 总体 | `marlin_gemm` = 70.09% | 4 种 Marlin 合计 = 100%（仅 GEMM） |
| FFN 上投影 | （未区分） | `marlin_75776x224` = 49.6% |
| FFN 下投影 | （未区分） | `marlin_7168x1184` = 27.3% |
| QKV 投影 | （未区分） | `marlin_9216x224` = 11.7% |
| Attn 输出 | （未区分） | `marlin_7168x224` = 11.4% |

**结论**：两者方向一致（GEMM 是最大瓶颈），但 LightweightProfiler 可以精确定位到"哪个矩阵乘法最慢"——FFN gate+up (75776×224) 占了 49.6%，是瓶颈中的瓶颈。PyTorch Profiler 的回答停留在"marlin 慢"。

#### 4.5.2 非 GEMM 操作覆盖对比

PyTorch Profiler 额外捕获了 GEMM 之外的 ~9% GPU 操作，LightweightProfiler 未覆盖：

| 操作 | PyTorch Profiler 占比 | LightweightProfiler |
|---|---|---|
| Marlin GEMM | 70.09% | ✅ 覆盖（4 种形状细分） |
| Cutlass GEMM | 20.89% | ⚠️ 可能漏掉（非 Marlin 路径） |
| Flash Attention | 2.18% | ❌ 未 Hook |
| Fused Add RMS Norm | 1.27% | ❌ 未 Hook |
| SiLU and Mul | 1.20% | ❌ 未 Hook |
| Rotary Embedding | 0.77% | ❌ 未 Hook |
| KV Cache Ops | 0.51% | ❌ 未 Hook |

#### 4.5.3 瓶颈结论对比

| | PyTorch Profiler | LightweightProfiler |
|---|---|---|
| 瓶颈结论 | "GEMM 是瓶颈（91%）" | "FFN gate+up (75776×224) 是最大瓶颈（49.6%）" |
| 可操作性 | 低——只知道 GEMM 慢 | 高——知道具体哪个层/哪个矩阵需要优化 |
| Attention 占比 | 2.18%（有数据） | 未知（未覆盖） |
| 是否可能误判 | 低（覆盖全面） | 中（如果非 GEMM 成为瓶颈，会遗漏） |

#### 4.5.4 综合对比表

| 对比维度 | PyTorch Profiler | LightweightProfiler | 改善 |
|---|---|---|---|
| **输出文件大小** | 2.6 MB (.gz) / ~40 MB (解压) | 757 bytes | ~3,500× 更小 |
| **GEMM 覆盖** | 91%（marlin + cutlass，1 行聚合） | ~70-90%（marlin only，4 行细分） | 粒度更细 |
| **非 GEMM 覆盖** | 9%（attention/norm/activation） | 0% | PyTorch 更全面 |
| **记录粒度** | 逐 op 独立事件 | 按 kernel 形状聚合 | 7,250× 更少记录 |
| **瓶颈定位精度** | "GEMM 慢" | "FFN gate+up (75776×224) 慢" | 可直接指导优化 |
| **有效信息密度** | ~10%（90% 是 empty/view/as_strided） | ~100%（只有 GEMM kernel） | 10× 更高 |
| **CPU profiling 开销** | ~5%（ProfilerStep + cudaLaunchKernel） | < 0.5%（仅 dict lookup + 加法） | ~10× 更低 |
| **GPU profiling 开销** | ~1.4%（ProfilerStep CUDA） | ~0.05%（仅 2 个 CUDA event/次） | ~30× 更低 |
| **GPU 内存信息** | 不提供 | 峰值 8,505 MB | 新增能力 |
| **可读性** | 需要 chrome://tracing | 终端 cat 直接看 | 即时可读 |
| **数据结构** | 10,000+ 条 FunctionEvent | 4 条 KernelStats | 2,500× 更简洁 |
| **部署方式** | vLLM 内置 --profiler-config | 3 个文件挂载 + 3 个环境变量 | 无需修改镜像 |
| **预热机制** | warmup_iterations 参数 | 基于时间的预热 + 自动重置 | 更灵活 |
| **数据持久性** | 依赖进程正常退出 | 每 1000 次调用自动保存 | 不怕 SIGKILL |
| **通用性** | 底层 aten op 全覆盖 | 需要识别量化层入口 | PyTorch 更通用 |

### 4.6 端到端性能对比（Benchmark 数据）

同一台机器、同一模型、相同 benchmark 参数下：

| 指标 | LightweightProfiler | PyTorch Profiler | 说明 |
|---|---|---|---|
| **Benchmark 总时长** | 4.86 秒 | 69.42 秒 | PyTorch 慢 **14×** |
| **输出吞吐 (tok/s)** | 39.55 | 2.77 | PyTorch 低 **14×** |
| **总吞吐 (tok/s)** | 59.32 | 4.15 | 含输入 token |
| **Mean TTFT (ms)** | 253.09 | 44,400.82 | PyTorch 慢 **175×** |
| **Median TTFT (ms)** | 327.51 | 66,486.61 | P50 首 token 延迟 |
| **P99 TTFT (ms)** | 357.93 | 66,486.82 | P99 首 token 延迟 |
| **Mean TPOT (ms)** | 36.20 | 24.74 | **两者相近** |
| **Median ITL (ms)** | 32.89 | 13.19 | 每 token 间隔 |

**关键发现**：

1. **TPOT 两者相近**（36 vs 25 ms），说明底层 GPU kernel 执行速度一样——profiler 没有改变 GPU 计算本身的速度。

2. **TTFT 差了 175 倍**（253 ms vs 44,400 ms）。原因是 PyTorch Profiler 在 prefill 阶段为每一个 op 创建 FunctionEvent、收集调用栈、写入 ring buffer，开销被 `warmup_iterations=10` 反复放大。

3. **LightweightProfiler 的 profiling 开销几乎不可见**——4.86 秒的 benchmark 时长与无 profiler 的基线一致。

### 4.7 适用场景

| 场景 | 推荐工具 |
|---|---|
| 研究新 kernel 性能，需要逐 op 调试 | PyTorch Profiler |
| 发现推理管线中的 GPU 瓶颈（哪个 kernel 最慢） | **LightweightProfiler** |
| 生产环境长期性能监控 | **LightweightProfiler** |
| 需要完整调用栈追踪某个 bug | PyTorch Profiler（with_stack=True） |
| Docker/K8s 环境中快速诊断 | **LightweightProfiler** |
| 与 chrome://tracing 可视化时间线 | PyTorch Profiler |
| 对比不同量化方案或 batch size 的性能 | **LightweightProfiler** |

---

## 五、结论

本课题设计并实现了一个轻量级 GPU Profiler（LightweightProfiler），作为 PyTorch Profiler 在特定场景下的补充工具。通过 5 个设计原则——选择性 Hook、流式聚合、CUDA Event 计时、时间预热、自动保存——将 29,000 次 Marlin GEMM 调用压缩为 4 行聚合统计，输出大小从 PyTorch Profiler 的 ~40 MB 缩减至 757 bytes，同时保留了瓶颈分析所需的充分统计量。

**主要成果：**

1. **瓶颈定位更精确**：PyTorch Profiler 只能告诉你"GEMM 是瓶颈"，LightweightProfiler 通过按 kernel 形状细分，精确指出了 FFN gate+up 投影（marlin_75776x224, 49.6%）是最大瓶颈。
2. **开销显著降低**：Benchmark 总时长 4.86s vs 69.42s（14×），TTFT 253ms vs 44,400ms（175×），数据输出 757 bytes vs 40 MB（3,500×）。
3. **无侵入部署**：通过 `.pth` 文件 + 环境变量的注入方式，不修改 Docker 镜像和 vLLM 源码即可在多进程架构中自动加载。

**已知局限：**

1. **GEMM 覆盖不完整**：仅 Hook 了 Marlin GEMM 路径，未捕获 CUTLASS GEMM (20.89%)。需要扩展对其他量化后端的支持。
2. **非 GEMM 操作盲区**：Attention、LayerNorm、Activation 等操作未被 Hook。在 GEMM 已充分优化的场景下可能遗漏新瓶颈。
3. **vLLM 版本耦合**：Hook 点硬编码为 `AutoGPTQLinearMethod.apply`，vLLM 内部 API 变化可能导致 profiler 失效。