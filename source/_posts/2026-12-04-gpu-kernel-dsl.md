---
title: GPU 算子：CUDA C、Triton 与 TileLang 对照
date: 2026-12-04 10:45:00
tags: [CUDA, Triton, TileLang]
mathjax: true
categories: [系统, 推理与算子]
description: 在 RTX 5080 上跑 4096 阶方阵乘法，朴素版 CUDA C 只跑到 cuBLAS 的 4%，Triton 和 TileLang 都跑到了九成以上。
cover: /img/MLsysCover2.webp
series: 推理与算子
---

## 前言

GPU 上跑快一个 GEMM，靠的是把大矩阵切块搬进片上存储、拉高算术强度，再避开共享内存上限与 bank conflict。原理几行公式就能说清，真落到代码上，真正的分歧在于：**人和编译器各自接管哪一层细节？**

写 GPU 算子通常有几档抽象：PyTorch 调现成库最省事，但自定义融合受限；CUDA C 把线程索引、共享内存、异步拷贝和 Tensor Core 指令全交给你，可控但样板极多；Triton 把思考粒度抬到 block 级张量，共享内存分配、软件流水和 swizzle 交给编译器；TileLang（基于 TVM 的 Python DSL）则在 Triton 和 CUDA C 之间切了一刀——让你显式声明数据放共享内存还是寄存器、循环流水几级、每个 block 开多少线程，同时把线程映射、向量化、越界判断和硬件指令生成留给编译器。

下面用三个逐级加难的算子——向量加法、FP16 GEMM 和按行 Softmax——把 PyTorch、CUDA C、Triton、TileLang 放在同一张卡上对照实测，并直接看 TileLang 编译器到底生成了什么 CUDA 代码。

> 测试环境：**NVIDIA GeForce RTX 5080（Blackwell / sm_120，64 MB L2；本地显存 Afterburner +1500 MHz，CUDA 负载下实测 16301 MHz，理论 GDDR7 带宽约 1043 GB/s），PyTorch 2.15.0+cu132，Triton 3.9.0，TileLang 0.1.16**。本文 TileLang 代码采用 0.1.16 的 eager 写法（`@tilelang.jit` 直接装饰 kernel 函数）；早期教程里的 `@T.prim_func` + `out_idx` 工厂写法目前仍兼容。耗时统一用 `tilelang.profiler.do_bench` 测得。

## 控制权切分

一个 TileLang kernel 的核心原语很少，把它们和 CUDA C、Triton 摆在一起能很快看清三者的边界：

| TileLang 原语                         | 作用                                       | CUDA C 大致对应                   | Triton 大致对应                            |
| ------------------------------------- | ------------------------------------------ | --------------------------------- | ------------------------------------------ |
| `@tilelang.jit`                       | 按输入形状 JIT 编译并缓存                  | `nvcc` 编译 + `<<<grid, block>>>` | `@triton.jit` + `kernel[grid](...)`        |
| `T.Kernel(gx, gy, threads=128)`       | 声明 grid 与 block 线程数，取 `bx, by`     | `blockIdx.x/y` + `blockDim`       | `tl.program_id`，线程数由 `num_warps` 决定 |
| `T.alloc_shared` / `T.alloc_fragment` | 在共享内存 / 寄存器开 tile                 | `__shared__` 数组 / 线程局部数组  | 无显式声明，编译器自动放置                 |
| `T.copy(src, dst)`                    | 整块搬运（自动合并访存、向量化、异步拷贝） | 手写搬运循环 + `cp.async` / TMA   | `tl.load` / `tl.store`                     |
| `T.gemm(A_s, B_s, C_f)`               | tile 级矩阵乘，映射到 Tensor Core          | 手写 MMA / WGMMA PTX 或 CUTLASS   | `tl.dot`                                   |
| `T.Pipelined(n, num_stages=3)`        | 多级软件流水循环                           | 手写多缓冲 + 同步屏障             | `num_stages` 参数或 `tl.range`             |
| `T.Parallel(M, N)`                    | tile 级逐元素计算，编译器分配线程          | `for` + `threadIdx` 下标          | 直接对块张量做逐元素运算                   |
| `T.reduce_max` / `T.reduce_sum`       | tile 内沿指定维归约                        | warp shuffle + 共享内存两级归约   | `tl.max` / `tl.sum`                        |

调试时 `kernel.get_kernel_source(*args)` 可以直接打印生成的 CUDA 源码，非常适合拿来核对编译器到底干了什么。

## 向量加法：访存瓶颈下的四种粒度

向量加法 $C = A + B$ 不考算力，只看编程粒度的差异：单元素、偏移段、还是一整块 tile。PyTorch 一行 `a + b` 即可；下面对比其余三种写法（CUDA C 通过 `torch.utils.cpp_extension.load_inline` 编译调用）。

CUDA C——一个线程管一个元素，手动做越界检查：

```cuda
__global__ void add_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
// 启动：add_kernel<<<(n + 255) / 256, 256>>>(a, b, c, n);
```

Triton——一个 program 处理一段连续偏移，用 `mask` 表达边界：

```python
@triton.jit
def add_kernel(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(c_ptr + offs, a + b, mask=mask)
```

TileLang——一个 block 搬一块 tile 进寄存器，再逐元素相加写回：

```python
@tilelang.jit
def vec_add(A, B, block: int = 1024):
    N = T.const("N")
    A: T.Tensor((N,), T.float32)
    B: T.Tensor((N,), T.float32)
    C = T.empty((N,), T.float32)

    with T.Kernel(T.ceildiv(N, block), threads=256) as bx:
        a_frag = T.alloc_fragment((block,), T.float32)
        b_frag = T.alloc_fragment((block,), T.float32)
        T.copy(A[bx * block], a_frag)
        T.copy(B[bx * block], b_frag)
        for i in T.Parallel(block):
            a_frag[i] = a_frag[i] + b_frag[i]
        T.copy(a_frag, C[bx * block])
    return C
```

在 RTX 5080 上测 $N = 2^{24}$（16,777,216 个 FP32，读写总量约 201 MB，足以打穿 64 MB L2）：

| 实现                                 | 耗时 (ms) | 有效带宽 (GB/s) |
| ------------------------------------ | --------: | --------------: |
| PyTorch (`a + b`)                    |    0.2005 |          1004.1 |
| CUDA C                               |    0.2023 |           995.3 |
| Triton (`BLOCK=1024`)                |    0.2033 |           990.1 |
| TileLang (`block=1024, threads=256`) |    0.2034 |           989.6 |

四种实现全部跑在 ~990–1004 GB/s，已经打到超频后 GDDR7 理论带宽（1043 GB/s）的 95% 以上，速度拉不开差距。差异体现在代码与生成结果上：TileLang 里没写任何越界判断和向量化类型，查看 `vec_add.get_kernel_source(a, b)` 得到的 30 行 CUDA 代码，编译器已经把每个线程负责的 4 个元素自动合并成 `float4` 读写并补齐了边界判断。

## FP16 GEMM：分块、流水与跨架构代码生成

到了 $C = AB$（FP16 输入、FP32 累加、FP16 输出），差距才会真正拉开：跑满算力必须同时满足共享内存分块、多级异步流水、Tensor Core 指令和共享内存 swizzle。

先看经典的 32×32 共享内存分块 CUDA C 写法：

```cuda
#include <cuda_fp16.h>
#define TILE 32

__global__ void matmul_kernel(const half* A, const half* B, half* C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.f;

    for (int k0 = 0; k0 < K; k0 += TILE) {
        As[threadIdx.y][threadIdx.x] = (row < M && k0 + threadIdx.x < K)
            ? __half2float(A[row * K + k0 + threadIdx.x]) : 0.f;
        Bs[threadIdx.y][threadIdx.x] = (k0 + threadIdx.y < K && col < N)
            ? __half2float(B[(k0 + threadIdx.y) * N + col]) : 0.f;
        __syncthreads();
        for (int kk = 0; kk < TILE; ++kk)
            acc += As[threadIdx.y][kk] * Bs[kk][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = __float2half(acc);
}
```

这份代码跑的是普通标量 FMA，没有 Tensor Core，没有异步预取流水，每线程也只算单个输出元素；要把这些全部手工补齐，代码量会迅速膨胀到几百行。

Triton 把 Tensor Core、软件流水和 swizzle 交给编译器，开发者主要负责指针广播与边界 mask：

```python
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_K), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_K) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
```

TileLang 省掉了指针算术和 mask，`T.copy` 只需给定 tile 左上角坐标，形状从目标 buffer 推导；同时把共享内存、寄存器累加器和流水级数显式写进主体逻辑：

```python
@tilelang.jit
def matmul(A, B, block_M: int = 128, block_N: int = 128, block_K: int = 64):
    M, N, K = T.const("M, N, K")
    A: T.Tensor((M, K), T.float16)
    B: T.Tensor((K, N), T.float16)
    C = T.empty((M, N), T.float16)

    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
        A_shared = T.alloc_shared((block_M, block_K), T.float16)
        B_shared = T.alloc_shared((block_K, block_N), T.float16)
        C_local = T.alloc_fragment((block_M, block_N), T.float32)

        T.clear(C_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
            T.copy(A[by * block_M, k * block_K], A_shared)
            T.copy(B[k * block_K, bx * block_N], B_shared)
            T.gemm(A_shared, B_shared, C_local)

        T.copy(C_local, C[by * block_M, bx * block_N])
    return C
```

在 RTX 5080 上实测 $M = N = K = 4096$（均通过 `rtol=1e-2, atol=1e-2` 对照 `a @ b`）：

| 实现与配置                                     | 耗时 (ms) | 吞吐 (TFLOPS) | 相对 cuBLAS |
| ---------------------------------------------- | --------: | ------------: | ----------: |
| PyTorch (`a @ b`, cuBLAS)                      |    1.1088 |         124.0 |      100.0% |
| Triton (`128×128×32`, 4 warps, 3 stages)       |    1.1492 |         119.6 |       96.5% |
| TileLang (`128×128×64`, 128 threads, 3 stages) |    1.2025 |         114.3 |       92.2% |
| TileLang (`128×128×32`, 128 threads, 3 stages) |    1.2496 |         110.0 |       88.7% |
| CUDA C（32×32 朴素分块，无 Tensor Core）       |   27.1379 |           5.1 |        4.1% |

朴素手写 CUDA C 只有 cuBLAS 的 4%；Triton 和 TileLang 二三十行 Python 没加复杂调度就能跑到 cuBLAS 的九成以上。实测中如果把 TileLang 分块继续放大到 `128×256×64, stages=3`，运行期会直接报错 `Failed to set the allowed dynamic shared memory size to 147456`——直接撞上了单 SM 共享内存容量上限，显式声明内存层级的好处是这类硬件限制会直接暴露给你。

更有意思的是用 `get_kernel_source` 对比同一份 20 行 TileLang GEMM 在三个不同架构下生成的 CUDA 源码（TileLang 0.1.16 实际编译输出）：

| 目标架构                                | 生成 CUDA 行数 | 异步搬运与同步                    | 矩阵计算指令            |
| --------------------------------------- | -------------: | --------------------------------- | ----------------------- |
| Ampere（`sm_80`）                       |         135 行 | `cp.async` + 3 缓冲轮转 + swizzle | `ldmatrix` + `mma.sync` |
| Hopper（`sm_90a`）                      |         100 行 | TMA（`tma_load`）+ `mbarrier`     | WGMMA（`wgmma_ss`）     |
| Blackwell GeForce（`sm_120`, RTX 5080） |         100 行 | TMA（`tma_load`）+ `mbarrier`     | `ldmatrix` + `mma.sync` |

消费级 Blackwell（`sm_120`）支持 TMA 与 `mbarrier`，但没有 Hopper / B200 的 warpgroup 级 WGMMA / `tcgen05` 路径，TileLang 编译器会自动拼出“TMA 搬运 + `ldmatrix`/`mma.sync` 计算”的组合。同样 20 行 Python，针对三代架构分别生成了三套截然不同的指令序列。

## 按行 Softmax：归约与寄存器上限

Softmax（$y_{ij} = \exp(x_{ij} - \max_k x_{ik}) / \sum_k \exp(x_{ik} - \max_k x_{ik})$）的难点在于跨线程归约。

CUDA C 写法里，近一半代码用来实现 warp shuffle 加共享内存的两级 `block_reduce`，而且 `smem` 复用前必须放对 `__syncthreads()` 防止下一轮归约踩踏上一轮读数：

```cuda
__device__ float warp_reduce_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ float warp_reduce_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

template <bool IS_MAX>
__device__ float block_reduce(float v, float* smem) {
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = blockDim.x / 32;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : (IS_MAX ? -INFINITY : 0.f);
    if (wid == 0) v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    v = smem[0];
    __syncthreads();
    return v;
}

__global__ void softmax_kernel(const float* x, float* y, int N) {
    __shared__ float smem[32];
    const float* xr = x + blockIdx.x * N;
    float* yr = y + blockIdx.x * N;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < N; i += blockDim.x) m = fmaxf(m, xr[i]);
    m = block_reduce<true>(m, smem);
    float s = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) s += __expf(xr[i] - m);
    s = block_reduce<false>(s, smem);
    for (int i = threadIdx.x; i < N; i += blockDim.x) yr[i] = __expf(xr[i] - m) / s;
}
```

Triton 里一个 program 处理一行，`tl.max` 和 `tl.sum` 一句完成：

```python
@triton.jit
def softmax_kernel(x_ptr, y_ptr, n_cols, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    tl.store(y_ptr + row * stride + offs, num / tl.sum(num, axis=0), mask=mask)
```

TileLang 里可以让一个 block 同时管 `block_M` 行，归约调用 `T.reduce_max` / `T.reduce_sum`：

```python
@tilelang.jit
def softmax(X, block_M: int = 4):
    M, N = T.const("M, N")
    X: T.Tensor((M, N), T.float32)
    Y = T.empty((M, N), T.float32)

    with T.Kernel(T.ceildiv(M, block_M), threads=128) as bx:
        x = T.alloc_fragment((block_M, N), T.float32)
        row_max = T.alloc_fragment((block_M,), T.float32)
        row_sum = T.alloc_fragment((block_M,), T.float32)
        T.copy(X[bx * block_M, 0], x)
        T.reduce_max(x, row_max, dim=1)
        for i, j in T.Parallel(block_M, N):
            x[i, j] = T.exp(x[i, j] - row_max[i])
        T.reduce_sum(x, row_sum, dim=1)
        for i, j in T.Parallel(block_M, N):
            x[i, j] = x[i, j] / row_sum[i]
        T.copy(x, Y[bx * block_M, 0])
    return Y
```

在 RTX 5080 上测 `32768 × 1024` FP32（读写共 268 MB，特意选大于 64 MB L2 缓存的规模，避免 `4096 × 1024` 全部命中 L2 测出虚高带宽）：

| 实现                                | 耗时 (ms) | 有效带宽 (GB/s) |
| ----------------------------------- | --------: | --------------: |
| Triton（1 row / program）           |    0.2818 |           952.4 |
| CUDA C（256 threads / row）         |    0.2825 |           950.2 |
| PyTorch (`torch.softmax`)           |    0.2859 |           938.9 |
| TileLang (`block_M=4, threads=128`) |    0.2875 |           933.7 |

同样受限于显存带宽，四者几乎打平（934–952 GB/s）。看 TileLang 生成的 87 行 CUDA 源码，`T.reduce_max` 会被降成“线程内先局部归约，再调用 `tl::AllReduce` 做 warp shuffle + 共享内存汇总”，和上面手写的 CUDA C 是同一套思路。

这里也有一个明确的容量边界：上面把一整行放进了 `T.alloc_fragment`。在 `N=1024, block_M=4, threads=128` 下每线程只存 32 个 float，寄存器很宽松；行长涨到几万时寄存器肯定装不下，必须改写成沿列分块循环的 online softmax（结合 `T.Pipelined`），这也是 FlashAttention 里的标准做法。

## 选型与现实坑点

三个例子对照下来，四者的差别集中在谁来接管哪一层细节：

| 维度             | PyTorch  | CUDA C                           | Triton                          | TileLang                                 |
| ---------------- | -------- | -------------------------------- | ------------------------------- | ---------------------------------------- |
| 思考粒度         | 整张张量 | 单个线程                         | 一个 program 的偏移段           | 一个 block 的 tile                       |
| 开发者控制       | 算子组合 | 下标、同步、共享内存、流水、指令 | 指针算术、mask、分块大小        | 分块、存储层级、流水级数、线程数         |
| 编译器接管       | 全部     | 几乎没有                         | 共享内存放置、流水、swizzle、TC | 线程映射、向量化、越界、swizzle、TC、TMA |
| 4096 GEMM 代码量 | 1 行     | 约 25 行（无 TC），跑满需数百行  | 约 25 行                        | 约 20 行                                 |
| 生态与调试       | 最成熟   | 最成熟（Nsight / cuda-gdb）      | 成熟，Inductor 默认 GPU 后端    | 较新，`get_kernel_source` 可读性强       |

实际用下来，TileLang 吸引人的地方很明确：写 FlashAttention、MLA 解码、反量化 GEMM 这类需要精细安排共享内存与流水的算子时，比 Triton 多出一层抓手，又不用为 Ampere、Hopper、Blackwell 各写一套 PTX。

工程上也有几处明显的短板：第一，API 迭代快，老教程里的 lazy 工厂写法和新的 eager 写法混在网上，升级前得翻 release notes；第二，报错有时落在 TVM 内部 pass 上，定位不如 PyTorch 直观；第三，编译链对环境一致性敏感——这次在 RTX 5080 上搭环境时，一旦 `nvcc` 版本（13.5）和 PyTorch 附带的 CUDA 头文件版本（13.2）错开，扩展编译会直接报 `CUDA compiler and CUDA toolkit headers are incompatible`，对齐到同一小版本后才通过；第四，社区问答少，很多用法得直接去读官方仓库的 `examples/`。

## 参考与延伸阅读

- [TileLang GitHub 仓库](https://github.com/tile-ai/tilelang)：支持的后端（CUDA / ROCm / Metal / 昇腾）及 `examples/` 目录（FlashAttention、MLA、反量化 GEMM 等）
- [TileLang 文档](https://tilelang.com)：eager JIT 语法与原语说明
- [Triton 官方教程](https://triton-lang.org/main/getting-started/tutorials/)：对照阅读 Fused Softmax 与 Matrix Multiplication
