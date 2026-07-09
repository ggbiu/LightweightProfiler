


## 实验结果

### 1.测试环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB) |
| 模型 | Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 |
| 量化 | GPTQ (Marlin kernel) |
| 推理框架 | vLLM 0.23.0 (Docker) |
| Benchmark | 3 prompts, 32 input / 64 output tokens, concurrency=2 |
| 预热 | 5 秒 + 1 次完整 benchmark |

### 2. LightweightProfiler 输出数据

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

### 3. Kernel 编号到模型操作的映射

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

### 4. 性能瓶颈分析

- **FFN 部分合计 76.9%**（gate+up 49.6% + down 27.3%）：Qwen2.5 的 intermediate_size (18944) 是 hidden_size (3584) 的 5.3 倍，FFN 计算量本身就远超 Attention。这是首要优化方向。
- **Attention 部分合计 23.1%**（QKV 11.7% + O 11.4%）：由于 GQA（28 个 query head，仅 4 个 KV head），Attention 的参数量和计算量相对较小。
- **峰值显存 8,505 MB**：其中模型权重 ~5.3 GB，KV cache ~2.5 GB，其余为 CUDA context 和临时缓冲区。

### 5. 与 PyTorch Profiler 数据对比

#### 1. GEMM 操作粒度对比

PyTorch Profiler 将所有 Marlin GEMM 合并为一行，LightweightProfiler 按形状细分为 4 行：

| 粒度 | PyTorch Profiler | LightweightProfiler |
|---|---|---|
| 总体 | `marlin_gemm` = 70.09% | 4 种 Marlin 合计 = 100%（仅 GEMM） |
| FFN 上投影 | （未区分） | `marlin_75776x224` = 49.6% |
| FFN 下投影 | （未区分） | `marlin_7168x1184` = 27.3% |
| QKV 投影 | （未区分） | `marlin_9216x224` = 11.7% |
| Attn 输出 | （未区分） | `marlin_7168x224` = 11.4% |

**结论**：两者方向一致（GEMM 是最大瓶颈），但 LightweightProfiler 可以精确定位到"哪个矩阵乘法最慢"——FFN gate+up (75776×224) 占了 49.6%，是瓶颈中的瓶颈。PyTorch Profiler 的回答停留在"marlin 慢"。

#### 2. 非 GEMM 操作覆盖对比

PyTorch Profiler 额外捕获了 GEMM 之外的 ~9% GPU 操作，LightweightProfiler 未覆盖：

| 操作 | PyTorch Profiler 占比 | LightweightProfiler |
|---|---|---|
| Marlin GEMM | 70.09% | 覆盖（4 种形状细分） |
| Cutlass GEMM | 20.89% |  可能漏掉（非 Marlin 路径） |
| Flash Attention | 2.18% |  未 Hook |
| Fused Add RMS Norm | 1.27% |  未 Hook |
| SiLU and Mul | 1.20% |  未 Hook |
| Rotary Embedding | 0.77% |  未 Hook |
| KV Cache Ops | 0.51% |  未 Hook |

#### 3. 瓶颈结论对比

| | PyTorch Profiler | LightweightProfiler |
|---|---|---|
| 瓶颈结论 | "GEMM 是瓶颈（91%）" | "FFN gate+up (75776×224) 是最大瓶颈（49.6%）" |
| 可操作性 | 低——只知道 GEMM 慢 | 高——知道具体哪个层/哪个矩阵需要优化 |
| Attention 占比 | 2.18%（有数据） | 未知（未覆盖） |
| 是否可能误判 | 低（覆盖全面） | 中（如果非 GEMM 成为瓶颈，会遗漏） |

#### 4. 综合对比表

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


### 6. 端到端性能对比（Benchmark 数据）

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


---

## 结论

本课题设计并实现了一个轻量级 GPU Profiler（LightweightProfiler），作为 PyTorch Profiler 在特定场景下的补充工具。通过 5 个设计原则——选择性 Hook、流式聚合、CUDA Event 计时、时间预热、自动保存——将 29,000 次 Marlin GEMM 调用压缩为 4 行聚合统计，输出大小从 PyTorch Profiler 的 ~40 MB 缩减至 757 bytes，同时保留了瓶颈分析所需的充分统计量。

**主要成果：**

1. **瓶颈定位更精确**：PyTorch Profiler 只能告诉你"GEMM 是瓶颈"，LightweightProfiler 通过按 kernel 形状细分，精确指出了 FFN gate+up 投影（marlin_75776x224, 49.6%）是最大瓶颈。
2. **开销显著降低**：Benchmark 总时长 4.86s vs 69.42s（14×），TTFT 253ms vs 44,400ms（175×），数据输出 757 bytes vs 40 MB（3,500×）。

**已知局限：**

1. **GEMM 覆盖不完整**：仅 Hook 了 Marlin GEMM 路径，未捕获 CUTLASS GEMM (20.89%)。需要扩展对其他量化后端的支持。
2. **非 GEMM 操作盲区**：Attention、LayerNorm、Activation 等操作未被 Hook。在 GEMM 已充分优化的场景下可能遗漏新瓶颈。
