---
title: 推理运行时：动态步数、图缓存与形状分桶
date: 2026-11-26 14:10:00
tags: [CUDA, PyTorch, Inference]
mathjax: true
categories: [系统, 推理与算子]
description: 这次给两层 MLP 做分桶。batch size 从 130 补到 256，只慢了 5%。从 300 补到 512，慢了 40%。
cover: /img/MLsysCover2.webp
series: 推理与算子
---

## 前言

把一段推理循环录成 CUDA Graph，在小 batch 下靠省掉 CPU 提交开销能拿到接近 4 倍加速，但这里藏着一个前提：batch size（`B`）和迭代步数（`T`）都是写死的。

线上请求的 `(B, T)` 不会乖乖落在 benchmark 测过的那几个点上。手工捕获的 CUDA Graph 在 capture 时就已经锁死了节点数量与依赖关系（由 `T` 决定）、每个节点选中的 kernel（不同 `B` 可能触发不同的 cuBLAS GEMM 实现）、读写的显存地址，以及每个 kernel 的 `gridDim`、`blockDim` 与维度参数。replay 时能变的只有这些地址里的数值。CUDA 虽然提供原地更新节点参数的接口，但只能改已有节点参数，没法改图结构，这里暂不讨论。

如果给每个 `(B, T)` 都单独录一张图，capture 本身耗时，每张实例化后的图和绑定的静态 buffer 也会持续占显存（`torch.cuda.graph` 支持通过 `pool` 参数共享内存池来缓解）。组合一多，显存里就会囤积大量低频图。工程上的常规做法是只常驻少数固定形状的图：动态 `T` 靠外层循环拆步，动态 `B` 靠 padding 落到最近的 bucket。这两种折中各自会引入额外开销，下面分两组实验量化。

## 实验设定

测试模型是一个两层迭代 MLP，循环执行 `T` 次：

$$
x_{t+1} = \operatorname{ReLU}(x_t W_1) W_2 + 0.01, \qquad x_t \in \mathbb{R}^{B \times 256}, \quad W_1 \in \mathbb{R}^{256 \times 512}, \quad W_2 \in \mathbb{R}^{512 \times 256}
$$

`B` 决定矩阵形状，`T` 决定循环步数。下面分别固定一个变量：先固定 `B=1` 测动态 `T`，再固定 `T=8` 测动态 `B`。

测试环境为 **NVIDIA GeForce RTX 5080（Blackwell / sm_120，显存超频至 33 Gbps），PyTorch 2.15.0+cu132，CUDA 13.2，FP32（关闭 TF32）**。输入张量预先在显存中，下文 `wall_us` 包含设备端输入拷贝、提交与同步等待，不含首次 capture；每组预热 10 次后取 60 次中位数。

基础的模型与计时函数（`step_`、`make_buffers`、`make_eager`、`bench`）直接复用同系列的固定形状实验，这里只列出新增和修改的两个辅助函数：`capture()` 增加可选参数 `capture_ms_out`，单独记录捕获上下文加同步的耗时（不含前期 buffer 分配与预热）；`make_replay()` 支持连续 replay 多次。

```python
import time
import numpy as np
import pandas as pd
import torch

# W1, W2, step_, make_buffers, make_eager, bench 沿用《推理运行时：图执行下的提交开销、隐式同步与显存管理》中的实现

def capture(B, T, capture_ms_out=None):
    state, act = make_buffers(B)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            step_(state, act)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    t0 = time.perf_counter()
    with torch.cuda.graph(graph):
        for _ in range(T):
            step_(state, act)
    if capture_ms_out is not None:
        torch.cuda.synchronize()
        capture_ms_out.append((time.perf_counter() - t0) * 1e3)
    return graph, state, act

def make_replay(plan, repeats=1):
    def run(src):
        plan[1].copy_(src)
        for _ in range(repeats):
            plan[0].replay()
    return run, plan[1]
```

## 动态步数：Step Graph 与 Full Graph

处理动态 `T` 有两种直接写法：

- **Full Graph**：按具体 `T` 录完整循环（`T=4` 录 4 步，`T=16` 录 16 步）。每次请求只需一次 `replay()`，代价是每种 `T` 都要常驻一张图。
- **Step Graph**：只录单步计算，把循环留在 Python 里，每次请求连续 `replay()` `T` 次。图只需要一张，代价是每步都要付一次 graph launch 开销。

对比 Eager、Step Graph 和 Full Graph 三种提交粒度：

```python
B = 1
STEP_COUNTS = [1, 2, 4, 8, 16, 32]
src = torch.randn(B, D, device="cuda")

one_step = capture(B, 1)
full_by_T, capture_ms, rows = {}, {}, []

for T in STEP_COUNTS:
    elapsed = []
    full_by_T[T] = capture(B, T, capture_ms_out=elapsed)
    capture_ms[T] = elapsed[0]
    modes = {
        "eager": make_eager(B, T),
        "step graph": make_replay(one_step, repeats=T),
        "full graph": make_replay(full_by_T[T]),
    }
    outs = []
    for mode, (run, out) in modes.items():
        run(src); torch.cuda.synchronize()
        outs.append(out.clone())
        rows.append({"T": T, "mode": mode, "wall_us": bench(run, src)[2]})
    assert all(torch.allclose(outs[0], x, rtol=1e-4, atol=1e-4) for x in outs[1:])

results = pd.DataFrame(rows)
for mode, group in results.groupby("mode"):
    slope, fixed = np.polyfit(group["T"], group["wall_us"], 1)
    print(f"{mode:11s}: +{slope:.1f} us/step, intercept={fixed:.1f} us")
```

对六个 `T` 的 wall time 做线性拟合：

| 模式       | 每增加一步的 wall time |   需要常驻的 Graph |
| ---------- | ---------------------: | -----------------: |
| Eager      |    $27.6\ \mu\text{s}$ |                  0 |
| Step Graph |     $8.7\ \mu\text{s}$ |                  1 |
| Full Graph |     $5.7\ \mu\text{s}$ | 6（各个 `T` 一张） |

斜率反映的是每多跑一步带来的端到端耗时增量（含发射和间隙，非纯 GEMM 计算时间）。Step Graph 已经把每步耗时从 `27.6 µs` 压到 `8.7 µs`，吃掉了绝大部分收益；Full Graph 进一步省出的 `3.0 µs/step`，来自把 `T` 次 graph launch 合并成一次。

## Capture 成本与回本阈值

为了这 `3.0 µs/step`，值不值得为每种 `T` 单独录 Full Graph？设某个 `T` 下 Full Graph 单次比 Step Graph 省下 $\Delta t(T)$，首次 capture 耗时 $C_{\mathrm{capture}}(T)$，命中 $N$ 次后的净收益为：

$$
G(N, T) = N\,\Delta t(T) - C_{\mathrm{capture}}(T)
$$

收回 capture 成本至少需要：

$$
N_{\mathrm{break\text{-}even}}(T) = \frac{C_{\mathrm{capture}}(T)}{\Delta t(T)}, \qquad \Delta t(T) > 0
$$

这里还没计入 capture 前的 warmup、静态 buffer 分配耗时，以及常驻显存和并发 buffer slot 的占用，因此只是一个偏乐观的下界。

```python
pivot = results.pivot(index="T", columns="mode", values="wall_us")
saved_us = pivot["step graph"] - pivot["full graph"]
cap_ms = pd.Series(capture_ms)
payback = (cap_ms * 1000 / saved_us).where(saved_us > 0, np.inf)
```

| $T$ | Full Graph 捕获 (ms) | 单次比 Step Graph 省 ($\mu\text{s}$) | 回本请求数 |
| --: | -------------------: | -----------------------------------: | ---------: |
|   1 |                  0.9 |                                    — |          — |
|   2 |                  1.9 |                                  6.4 |        290 |
|   4 |                  1.7 |                                  8.4 |        196 |
|   8 |                  1.6 |                                 27.9 |         59 |
|  16 |                  1.8 |                                 55.1 |         33 |
|  32 |                  1.9 |                                 93.6 |         21 |

回本请求数按原始未舍入值计算（`T=1` 时两者同为单步图，差值落入计时抖动量级，记为 `—`）。`T=32` 时，Full Graph 单次省 `93.6 µs`，捕获花 `1.9 ms`，跑满二十几次请求就能回本；到了 `T=2`，单次只省 `6.4 µs`，需要近三百次命中。真实大模型的图节点远多于这个两层 MLP，capture 耗时通常在数十到数百毫秒，具体回本线需要在目标模型上重新测算。

此外，上面数据是在 `B=1` 的 launch-bound 区间测出来的。一旦 batch size 涨进 compute-bound 区间，Step Graph 每步一次 `replay()` 的 host 延迟会被 GPU 计算盖住，$\Delta t(T)$ 趋近于 0，为不同 `T` 分别养 Full Graph 就失去了意义。

## 动态 Batch 与 Shape Bucketing

`T` 可以挪到图外循环，`B` 却直接写死在矩阵维度和 kernel 参数里：把 `B=9` 的输入送进 `B=16` 的图，GPU 照样按 16 行算完。为避免每个 `B` 都精确录图导致缓存膨胀，常见折中是 **shape bucketing**——预先定好少量档位，请求落到第一个不小于它的 bucket，有效行拷进去，多余行作为 padding。

随机生成 400 个请求（`B` 在 1–16 均匀抽样，`T` 从 `{4, 8, 16}` 抽样）。当前 MLP 的主要计算量与 $B \times T$ 成正比，padding 带来的理论额外工作量比例为：

$$
W_{\mathrm{padding}} = \frac{\sum_i B_{\mathrm{bucket}, i} T_i}{\sum_i B_i T_i} - 1
$$

```python
rng = np.random.default_rng(0)
requests = [(int(rng.integers(1, 17)), int(rng.choice([4, 8, 16]))) for _ in range(400)]
schemes = {
    "exact":       list(range(1, 17)),
    "every 2":     list(range(2, 17, 2)),
    "powers of 2": [1, 2, 4, 8, 16],
    "every 4":     [4, 8, 12, 16],
    "only 16":     [16],
}
bucket_for = lambda B, buckets: next(cap for cap in buckets if cap >= B)
useful = sum(B * T for B, T in requests)

for name, buckets in schemes.items():
    keys_step = {bucket_for(B, buckets) for B, _ in requests}
    keys_full = {(bucket_for(B, buckets), T) for B, T in requests}
    work = sum(bucket_for(B, buckets) * T for B, T in requests)
    print(f"{name:12s} step={len(keys_step):2d} full={len(keys_full):2d} "
          f"padding_work={work / useful - 1:.1%}")
```

| Bucketing 策略    | Step Graph 数 | Full Graph 数 | 理论额外计算量 |
| ----------------- | ------------: | ------------: | -------------: |
| 每个 `B` 精确一张 |            16 |            48 |           0.0% |
| 每 2 一档         |             8 |            24 |           6.7% |
| 2 的幂            |             5 |            15 |          29.2% |
| 每 4 一档         |             4 |            12 |          19.4% |
| 只保留 `B=16`     |             1 |             3 |          89.2% |

至少在均匀分布下，“每 4 一档”比“2 的幂”图更少、理论浪费也更低（19.4% vs 29.2%），可见 2 的幂未必是默认最优。只保留 `B=16` 虽然只需要养一张 Step Graph，理论计算量却多出了近九成。

不过，多算出来的 padding 行真的会等比例变成真实延迟吗？

## Padding 的实际延迟代价

下面固定 `T=8`，从 `B=3` 一路扫到 `B=2100`，对比按真实 `B` 捕获的精确图与按 `next_pow2(B)` 捕获的 padding 图。padding 路径只在初始化时把无效行清零，每次请求只拷贝有效行：

```python
next_pow2 = lambda B: 1 << (B - 1).bit_length()
T = 8

for B in [3, 5, 9, 17, 33, 65, 130, 300, 600, 1100, 2100]:
    bucket = next_pow2(B)
    src = torch.randn(B, D, device="cuda")
    exact = capture(B, T)
    padded_graph, padded_state, _ = capture(bucket, T)
    padded_state[B:].zero_()
    valid = padded_state[:B]

    run_exact, exact_out = make_replay(exact)
    def run_padded(src, graph=padded_graph, view=valid):
        view.copy_(src)
        graph.replay()

    run_exact(src); run_padded(src); torch.cuda.synchronize()
    assert torch.allclose(exact_out, padded_state[:B], rtol=1e-4, atol=1e-4)

    exact_us, padded_us = bench(run_exact, src)[2], bench(run_padded, src)[2]
    print(f"{B:4d} -> {bucket:4d} | work={bucket / B:.2f}x | "
          f"exact={exact_us:6.2f} us | padded={padded_us:6.2f} us | ratio={padded_us / exact_us:.2f}x")
```

| $B \to \text{Bucket}$ | 理论工作量比 | Exact `wall` ($\mu\text{s}$) | Padded `wall` ($\mu\text{s}$) | 实际耗时比 |
| --------------------- | -----------: | ---------------------------: | ----------------------------: | ---------: |
| 3 $\to$ 4             |        1.33× |                        91.73 |                         93.66 |      1.02× |
| 9 $\to$ 16            |        1.78× |                        94.70 |                         92.71 |      0.98× |
| 33 $\to$ 64           |        1.94× |                       106.89 |                        103.97 |      0.97× |
| 65 $\to$ 128          |        1.97× |                       106.93 |                        108.90 |      1.02× |
| 130 $\to$ 256         |        1.97× |                       162.40 |                        169.86 |      1.05× |
| 300 $\to$ 512         |        1.71× |                       176.18 |                        246.05 |  **1.40×** |
| 600 $\to$ 1024        |        1.71× |                       254.78 |                        289.24 |      1.14× |
| 1100 $\to$ 2048       |        1.86× |                       300.48 |                        466.43 |  **1.55×** |
| 2100 $\to$ 4096       |        1.95× |                       468.83 |                        712.45 |  **1.52×** |

把中间档位补齐后，区间边界变得很清楚：

- **小到中等 batch（$B \le 130$，launch-bound / 未打满 SM 区间）**：一直到 `130 -> 256`，理论计算量几乎翻倍（1.97×），实际耗时比却稳定落在 `0.97×–1.05×` 之间。GPU 算力本就没吃满，多出来的 padding 行几乎被固定发射开销和空闲 SM 吞掉了。这也修正了上一节单看 FLOPs 浪费率的直觉：在 launch-bound 区间，分桶完全可以放粗，优先省图数量和显存。
- **大 batch（$B \ge 300$，compute-bound 区间）**：从 `300 -> 512` 开始，理论浪费明显兑现到延迟上，耗时比跳到 `1.40×`；到 `1100 -> 2048` 和 `2100 -> 4096`，实打实慢了 `1.52×–1.55×`。因为存在不随 `B` 增长的固定开销，实测耗时比始终略低于理论工作量比，`bucket / B` 可以作为延迟惩罚的上界。顺带一提，`600 -> 1024` 耗时比回落到 `1.14×`，说明非对齐的 `B=600` 在 cuBLAS tile 切分或 wave quantization 上本身吃了亏，实际分桶定档时硬件实测比纯公式靠谱得多。

还要注意两个数值边界：上述零改动 padding 成立的前提是这个 MLP 各行完全独立；如果模型含跨 batch 归约，或者沿 sequence length 补齐，就必须加 mask 或改写 kernel 先保正确性。另外，上面代码只在初始化时清零无效行，后续每次 replay 它们都会继续参与迭代；对各行独立的算子这不影响有效行，但如果迭代本身发散，无效行里可能攒出 `inf` 或 `NaN`。

## Graph Cache 策略

结合上面的实测结论，一套基础的推理图缓存策略可以按四条规则搭起来：

1. **分离动态维度**：`T` 留在图外，用 Step Graph 覆盖任意步数；`B` 走精确形状或 shape bucketing。
2. **Step Graph 兜底**：每个 bucket 先常驻一张 Step Graph，用很低的 capture 和显存成本拿走主要收益，避免提前为所有 `(B, T)` 组合买单。
3. **只对小 bucket 热点提拔 Full Graph**：统计线上 `(B, T)` 分布，仅在小 bucket（launch-bound）且高频的组合上，按 `预计累计收益 > capture 成本` 提拔 Full Graph；已经进入 compute-bound 的大 bucket 直接复用 Step Graph 即可。
4. **分区分桶**：launch-bound 区间放粗档位省图和显存，compute-bound 区间结合理论浪费和目标卡实测收紧档位，分界点必须在目标硬件上实测确定。

最简化的 cache key 写法如下：

```python
# cache key 只包含决定执行计划兼容性的结构参数，不含张量数值
def plan_key(bucket, T, use_full):
    return (bucket, T, "full") if use_full else (bucket, "step")

assert plan_key(16, 4, False) == plan_key(16, 32, False)
assert plan_key(16, 4, True) != plan_key(16, 32, True)
```

真实推理框架里，cache key 还会带上 dtype、layout、kernel variant 等兼容性维度，并由运行时自行管理淘汰策略和并发 buffer slot——手工 `CUDAGraph` 不会像 `torch.compile` 那样感知形状变化并自动重编。

除了在“Python 循环控制 `T`（Step Graph）”和“capture 时写死 `T`（Full Graph）”之间二选一，CUDA Graph 自身还支持 `IF`、`WHILE`、`SWITCH` 条件节点，PyTorch 也已提供 `torch.cond` 和 `torch.while_loop` 对接这类设备端控制流，让循环次数在 replay 时动态决定，这是动态 `T` 的第三条路线。

单条动态请求的图复用与分桶基本就到这里。真实的在线服务面对的是并发到达的请求流，接下来要处理的是排队等待、dynamic batching 与固定图分桶之间的延迟吞吐权衡。
