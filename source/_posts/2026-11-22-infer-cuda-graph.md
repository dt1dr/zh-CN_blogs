---
title: 推理运行时：图执行下的提交开销、隐式同步与显存管理
date: 2026-11-22 11:30:00
tags: [CUDA, PyTorch, Inference]
mathjax: true
categories: [系统, 推理与算子]
description: 同一段推理代码，B=1 时 CUDA Graph 加速了 3.92 倍，B=4096 时只剩下 1.07 倍。记录一下实验过程和踩到的坑。
cover: /img/MLsysCover2.webp
series: 推理与算子
---

## 前言

在同一个推理循环里引入 CUDA Graph，当 batch size 为 `B=1` 时，wall time 缩短到原来的 1/3.9；而到了 `B=4096`，加速比却掉到了 **1.07×**。

从高层 API 看起来，CUDA Graph 像是把一串算子打包就能自动变快的魔法。可是CUDA Graph 没有少算一次乘加，也没有把多个 GEMM 融合成一个 kernel，它省掉的是 CPU 反复向队列提交 kernel 的发射开销。

那我要问了：**一段推理循环的时间，到底花在 GPU 计算上，还是花在等 CPU 提交指令上？**

## 实验设定与指标

构造一个两层 MLP 迭代模型，每一步包含两次 `torch.mm`、一次原地 `relu_` 和一次常数加法 `add_`：

$$
x_{t+1} = \operatorname{ReLU}(x_t W_1) W_2 + 0.01, \qquad x \in \mathbb{R}^{B \times 256}, \quad W_1 \in \mathbb{R}^{256 \times 512}, \quad W_2 \in \mathbb{R}^{512 \times 256}
$$

实验中固定迭代步数 `T=8`，只改变 `B`：算子数量与依赖拓扑不变，唯一变化的是每步的数据量。

测试环境为 **NVIDIA GeForce RTX 5080（Blackwell / sm_120，显存超频至 33 Gbps），PyTorch 2.15.0+cu132，CUDA 13.2，FP32（关闭 TF32）**。输入张量 `src` 预先放在显存中，因此测量的是设备端输入拷贝、推理执行与等待完成的耗时，不含网络传输和 host 侧预处理。

以下是全文共用的模型定义、eager / graph 实现与计时脚本：

```python
import math
import time
import numpy as np
import torch

torch.manual_seed(0)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
assert torch.cuda.is_available()

D, H = 256, 512
W1 = torch.randn(D, H, device="cuda") * (0.95 * math.sqrt(2 / D))
W2 = torch.randn(H, D, device="cuda") * (0.95 * math.sqrt(1 / H))

def step_(state, act):
    torch.mm(state, W1, out=act)
    act.relu_()
    torch.mm(act, W2, out=state)
    state.add_(0.01)

def make_buffers(B):
    return (torch.zeros(B, D, device="cuda"),
            torch.empty(B, H, device="cuda"))

def make_eager(B, T):
    state, act = make_buffers(B)
    def run(src):
        state.copy_(src)
        for _ in range(T):
            step_(state, act)
    return run, state

def capture(B, T):
    state, act = make_buffers(B)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            step_(state, act)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(T):
            step_(state, act)
    return graph, state, act

def make_graph(B, T):
    graph, state, act = capture(B, T)
    # 闭包同时持有 act，避免 graph 存活期间中间 buffer 被回收
    context = (graph, state, act)
    def run(src):
        context[1].copy_(src)
        context[0].replay()
    return run, state

def bench(run, src, reps=60, warmup=10):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(warmup):
        run(src)
    torch.cuda.synchronize()

    submit, device_span, wall = [], [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        start.record()
        run(src)
        end.record()
        t1 = time.perf_counter()
        end.synchronize()
        t2 = time.perf_counter()
        submit.append((t1 - t0) * 1e6)
        device_span.append(start.elapsed_time(end) * 1e3)
        wall.append((t2 - t0) * 1e6)
    return (np.median(submit), np.median(device_span), np.median(wall))
```

只看端到端耗时无法判断瓶颈在哪一侧，这里同时记录三个在时间线上彼此重叠的指标（不能直接相加）：

- `submit`：CPU 提交耗时。从 `t0` 到 `start.record()`、整个 `run(src)` 和 `end.record()` 全部入队返回为止，此时 GPU 通常还在跑。
- `device_span`：`start` 与 `end` 两个 CUDA event 之间的 GPU 跨度，等于各 kernel / 拷贝执行时间之和加上它们之间的空隙（包括 launch 延迟，以及 CPU 喂不够快时 GPU 的空转）。
- `wall`：从 `t0` 到 `end.synchronize()` 返回的端到端耗时。

因为 `start.record()` 紧跟在 `t0` 之后，三者大致满足 `wall ≈ device_span + 少量事件与同步开销`，同时也等于 `submit + 提交结束后仍在等 GPU 的时间`。据此可以直接定位瓶颈：

- `submit` 接近 `wall`：CPU 提交卡住了进度，`device_span` 里塞满了空隙（典型如小 `B` 下的 eager 模式）。
- `submit` 远小于 `wall`：CPU 早早提交完毕，剩下全是 GPU 在算（典型如 graph 模式或大 `B`）。

多嘴一句，如果想把 `device_span` 进一步分成“纯 kernel 计算”和“空隙”，可以直接上 Nsight：

- **nsys**：`nsys profile -t cuda,nvtx --cuda-graph-trace=node -o report python bench.py`（不加 `--cuda-graph-trace=node` 看不到图内单个节点），再用 `nsys stats -r cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum report.nsys-rep`。前两张表之和是纯执行时间，GUI 时间线里 CUDA HW 行 kernel 之间的空白就是空隙。
- **ncu**：`ncu --metrics gpu__time_duration.sum python bench.py` 测单个 kernel 的纯 GPU 耗时，不含 launch 间隙；注意 ncu 默认串行化执行并锁定 base clock，需要贴近真实频率时加 `--clock-control none`。

下文所有数据均取 10 次 warmup 后 60 次运行的中位数，不含 capture 阶段的一次性开销。

## 提交开销与计算时间

eager 模式下，每轮循环都要经 Python 依次派发 2 次 `mm`、1 次 `relu_` 和 1 次 `add_`，`T=8` 就是 32 次独立 launch。单次 kernel 耗时极短时，GPU 算完一个就得停下来等 CPU 把下一条指令塞进队列。CUDA Graph 把整段固定算子序列提前录下来，运行时只需把新输入拷进静态地址，然后调一次 `replay()`。

测不同 `B` 下的对比结果：

```python
T = 8
for B in [1, 4, 16, 64, 256, 1024, 4096]:
    src = torch.randn(B, D, device="cuda")
    eager, eager_out = make_eager(B, T)
    graphed, graph_out = make_graph(B, T)
    eager(src); graphed(src)
    torch.cuda.synchronize()
    assert torch.allclose(eager_out, graph_out, rtol=1e-4, atol=1e-4)

    e_submit, _, e_wall = bench(eager, src)
    _, g_span, g_wall = bench(graphed, src)
    print(f"B={B:4d} | eager submit={e_submit:6.1f} us | graph span={g_span:6.1f} us | "
          f"wall={e_wall:6.1f}/{g_wall:6.1f} us | speedup={e_wall / g_wall:.2f}x")
```

| Batch Size | Eager `submit` (µs) | Graph `device_span` (µs) | Eager `wall` (µs) | Graph `wall` (µs) | 加速比 |
| ---------: | ------------------: | -----------------------: | ----------------: | ----------------: | -----: |
|          1 |               201.3 |                     48.4 |             254.9 |              65.1 |  3.92× |
|         64 |               262.5 |                     89.3 |             347.5 |             110.1 |  3.15× |
|        256 |               326.0 |                    134.8 |             395.9 |             172.4 |  2.30× |
|       1024 |               297.3 |                    257.1 |             449.9 |             292.6 |  1.54× |
|       4096 |               292.4 |                    670.8 |             760.5 |             712.0 |  1.07× |

从 `B=1` 扫到 `B=4096`，瓶颈的迁移非常清楚：

`B=1` 时，eager 仅 CPU 提交就花掉 `201.3 µs`，逼近整次请求的 `254.9 µs`；换成 CUDA Graph 后，GPU 实际跨度只要 `48.4 µs`，端到端耗时落到 `65.1 µs`，加速接近 4 倍。计算细碎时，CPU 派发速度卡在关键路径上。

随着 `B` 增大，eager 的 CPU 提交开销一直停在 `200–320 µs` 附近，GPU 侧计算跨度却一路涨到 `670.8 µs`（`B=4096`）。当 GPU 计算时间远长于 CPU 提交时间后，异步执行队列已经把绝大部分提交延迟藏在了计算背后，两者端到端耗时收敛到 `760.5 µs` 对 `712.0 µs`，加速比只剩 **1.07×**。

这里的转折点具体落在 `B=1024` 还是 `4096`，取决于显卡算力、矩阵形状与宿主 CPU 速度。通用的判断只有一条：削减提交开销，唯有在它处于关键路径上时才能兑现成端到端加速。面对一条慢的推理循环，应当先确认 GPU 是在满载计算，还是在等 CPU 派发任务。

## `.item()` 引发的隐式同步

写课程作业时我曾经遇到过：同样的代码在 CPU 上跑得好好的，搬到 GPU 上反而变慢，很多 PyTorch 用户都撞过类似的墙。

正常情况下，CPU 往 CUDA stream 里提交完 kernel 就会立刻返回，继续准备下一轮任务，靠异步流水线让提交和计算重叠。下面不改模型和计算量，只在每步末尾加一行 `state[0, 0].item()`，从显存读一个标量回 CPU：

```python
B, T = 1, 16
src = torch.randn(B, D, device="cuda")
eager, _ = make_eager(B, T)
graphed, _ = make_graph(B, T)

state, act = make_buffers(B)
def eager_with_item(src):
    state.copy_(src)
    for _ in range(T):
        step_(state, act)
        state[0, 0].item()

for name, run in [("eager", eager), ("eager + item", eager_with_item), ("graph", graphed)]:
    s, sp, w = bench(run, src)
    print(f"{name:14s} submit={s:.1f} us, span={sp:.1f} us, wall={w:.1f} us")
```

| 实现方式               | `submit` (µs) | `device_span` (µs) | `wall` (µs) |
| ---------------------- | ------------: | -----------------: | ----------: |
| Eager                  |         419.3 |              460.8 |       489.7 |
| Eager + 每步 `.item()` |         831.1 |              827.6 |       855.0 |
| CUDA Graph             |          20.2 |               87.1 |       104.4 |

仅仅多读一个标量，耗时就从 `489.7 µs` 涨到 `855.0 µs`，凭空多出 `365 µs`（增幅 **75%**）。

4 字节数据的 PCIe 拷贝量可以忽略，真正的开销是隐式同步（implicit synchronization）：Python 必须等 GPU 算完当前步并把标量拷回 host，才能开启下一次循环。原本连续提交的异步流水线退化成逐轮串行往复——提交一步、等 GPU 算完、读回标量、再提交下一步。

这也划清了手工 CUDA Graph 的适用边界：如果下一轮进哪条 Python `if` 分支必须由 CPU 读 GPU 数值才能决定，capture 就没法把这类 host 控制流录进图里，要么把同步点拆到图外，要么把判断改写成纯设备端算子（或借助 CUDA Graph 的条件节点）。排查推理延迟时，只数 kernel launch 次数远远不够，`.item()`、`.cpu()`、依赖 GPU 张量值的 Python 条件分支都得逐一清理。

## 显存地址与生命周期

CUDA Graph 省掉提交开销的代价，是把显存管理权交还给了运行时代码：capture 阶段碰过的每一块地址都会被写死在图里。

### 固定地址约束

eager 模式下，每次传入新张量，算子直接读它的指针即可；手工 `CUDAGraph` 在 capture 时把输入张量和中间 buffer 的显存地址固化了下来。下面构造一个数值正确的新张量直接 `replay()`，再对照把同样的数据 `copy_` 进图绑定的 `static_state` 后 `replay()`：

```python
B, T = 4, 8
graph, static_state, _ = capture(B, T)
new_input = torch.randn(B, D, device="cuda")
ref_run, ref_out = make_eager(B, T)
ref_run(new_input)
torch.cuda.synchronize()
expected = ref_out.clone()

new_state = new_input.clone()  # 独立的新张量，不在 graph 绑定的地址上
graph.replay()
torch.cuda.synchronize()
print("new tensor:", torch.allclose(static_state, expected, rtol=1e-4, atol=1e-4))

static_state.copy_(new_input)
graph.replay()
torch.cuda.synchronize()
print("copy to static:", torch.allclose(static_state, expected, rtol=1e-4, atol=1e-4))
```

```text
new tensor: False
copy to static: True
```

数据内容完全一致，第一次却得到 `False`，因为图只认 capture 时记录的那块显存地址；只有把新输入写入 `static_state`，`replay()` 才会处理新请求。中间激活 buffer `act` 同样如此，在整张图的生命周期内既不能被 GC 提前释放，也不能被其他任务覆写。

### 缓存分配与覆写风险

聊到静态 buffer，工程里容易把两件开销完全不同量级的事混为一谈：向 PyTorch caching allocator 申请已池化的显存块，与向底层 CUDA 申请新的显存段（segment）。下面在 `B=1024, T=8` 下对比三种写法——每步动态新建张量、`out=` 复用 buffer，以及图重放：

```python
B, T = 1024, 8
src = torch.randn(B, D, device="cuda")

def new_tensors(src):
    x = src
    for _ in range(T):
        x = torch.relu(x @ W1) @ W2 + 0.01
    return x

reuse, _ = make_eager(B, T)
graphed, _ = make_graph(B, T)

def allocator_probe(run, reps=20):
    run(src); torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_stats()
    for _ in range(reps):
        run(src)
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()
    allocations = (after["allocation.all.allocated"] - before["allocation.all.allocated"]) / reps
    segments = (after["segment.all.allocated"] - before["segment.all.allocated"]) / reps
    peak_mib = (torch.cuda.max_memory_allocated() - baseline) / 2**20
    return allocations, segments, peak_mib, bench(run, src)[2]

for name, run in [("new tensors", new_tensors), ("out= reuse", reuse), ("graph replay", graphed)]:
    a, s, peak, wall = allocator_probe(run)
    print(f"{name:12s} allocations={a:.0f}, new segments={s:.0f}, peak={peak:.1f} MiB, wall={wall:.1f} us")
```

| 实现方式     | 分配次数 / 请求 | 新增显存段 / 请求 | 额外峰值显存 | `wall` (µs) |
| ------------ | --------------: | ----------------: | -----------: | ----------: |
| 每步新建张量 |              48 |                 0 |     36.0 MiB |       449.8 |
| `out=` 复用  |              16 |                 0 |     32.0 MiB |       449.1 |
| Graph replay |               0 |                 0 |      0.0 MiB |       291.7 |

两个细节值得留意。首先，`out=` 复用把用户侧 32 次中间张量分配消掉了，但每次请求仍剩下 16 次分配、32.0 MiB 峰值——`T=8` 步里共有 16 次 `torch.mm`，在当前 CUDA 13 / cuBLAS 实现下，每次 GEMM 都会从 caching allocator 临时借用一块 32 MiB 的 cuBLAS workspace，跑完归还；CUDA Graph 则在 capture 时将 workspace 纳入图的私有内存池，replay 时分配次数彻底归零。其次，无论 48 次还是 16 次，新增底层显存段都是 `0`，说明全部命中内存池复用。消掉用户张量分配后，eager 的 `wall` 从 `449.8 µs` 变成 `449.1 µs`，几乎原地踏步；真正压低耗时到 `291.7 µs` 的依然是图重放。消除临时分配的好处在于显存占用稳定、峰值不抖动，本身不在关键路径上时换不来提速。

固定地址还带来另一个隐蔽问题——静默覆写。连续对两个输入做 replay，保留第一次输出的引用并对比原始快照：

```python
B = 4
graphed, output = make_graph(B, 1)
a = torch.full((B, D), 0.1, device="cuda")
b = torch.full((B, D), 2.0, device="cuda")

graphed(a); torch.cuda.synchronize()
first_ref = output
first_snapshot = output.clone()
graphed(b); torch.cuda.synchronize()
print("max changed:", round((first_ref - first_snapshot).abs().max().item(), 3))
```

```text
max changed: 3.840
```

第二次 replay 结束后，`first_ref` 里的数据已经变样，与快照最大偏差 `3.840`。`first_ref = output` 拿到的只是固定输出 buffer 的引用，下一次重放照旧往这块地址写结果，前一条请求的数据就被直接冲掉了。落到真实的推理运行时，这就变成一套显式的 buffer 所有权协议：输出需要下游异步消费时必须拷贝出来，或者为并发 in-flight 请求准备多套独立的 buffer slot，并用 CUDA event 明确何时可以安全覆写。

## 排查清单

回到开头的对比：同一套计算，`B=1` 时 CUDA Graph 快了 **3.92×**，`B=4096` 时只快了 **1.07×**。接手一条新的推理循环，排查顺序可以固定成四步：

1. **同时量三个时间**：记录 `submit`、`device_span` 和 `wall`。别把 `device_span` 当纯计算时间，也别把 `graph.replay()` 返回误认为 GPU 已经算完。
2. **先判断瓶颈在 CPU 还是 GPU**：算子细碎、`submit` 贴近 `wall` 时优先消发射开销；GPU 已进入 compute-bound 时应回头看算子实现和访存布局。
3. **清掉隐式同步点**：排查循环里的 `.item()`、device-to-host 同步拷贝和依赖 GPU 数值的 Python 分支。
4. **定好 buffer 所有权**：引入静态地址或 CUDA Graph 前，把输入写入位置、中间激活生命周期和输出防覆写规则先定清楚。

这时候面试官就要问了：上面的实验全都建立在**固定 `B`、固定 `T`** 的前提上。线上请求的 batch size 和迭代步数都是动态的——到时候是给每种 `(B, T)` 组合各录一张图，还是拆成单步图循环，抑或 padding 到少数固定分桶？这些动态形状与图缓存的权衡，留到后面再展开测。
