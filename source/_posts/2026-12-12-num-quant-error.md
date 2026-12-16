---
title: 数值计算：量化误差度量与分组量化
date: 2026-12-12 11:15:00
tags: [Quantization, Mixed Precision]
mathjax: true
categories: [数学, 数值计算]
description: 作业里碰到了，赶紧学一下。试着把 1% 的通道留在 FP16，按激活大小挑和按权重大小挑，结果差得还挺远。
cover: /img/NumCover.webp
series: 数值计算
---

## 前言

作业里面写到了就赶紧学习一下。

把大模型权重压到 INT4 甚至 INT3，最容易掉进的直觉陷阱是盯着权重本身的误差不放，觉得把 $\widehat W$ 和 $W$ 的差压到最小就行。其实线性层最终交给下一层的是输出 $Y = XW^\top$，权重量化到底造成了多大破坏，得放到输入激活 $X$ 诱导出的度量下去看。

## 输出误差与 $X^\top X$ 加权

先说结论，权重本身在量化的时候变化了多少并不是重点，重点是输出结果,也就是产出的那个激活值的变化。同样大小的权重误差，落在不同位置，对输出的影响可能差很多：

- 如果某个输入维度的激活值通常很大，它对应的权重哪怕只差一点，乘出来的输出误差也会被放大；
- 如果某个维度的激活几乎总是接近 0，它的权重量化得粗一点也没什么影响；
- 如果两个输入维度总是同涨同落，它们的权重误差同号时会叠加，异号时会互相抵消。

考虑线性层 $Y = XW^\top$，其中 $X \in \mathbb{R}^{N \times H}$ 是 $N$ 个 token 的激活输入，$W \in \mathbb{R}^{O \times H}$ 是权重。将 $W$ 量化为 $\widehat W$，记 $\Delta W = \widehat W - W$，输出偏差为 $\widehat Y - Y = X\Delta W^\top$。将 $\Delta W$ 的第 $o$ 行记作 $\delta_o$，按输出通道（$Y$ 的各列）把平方误差展开：

$$
\lVert X\Delta W^\top \rVert_F^2 = \sum_{o=1}^{O} \delta_o^\top (X^\top X) \delta_o
$$

衡量权重扰动对输出的影响时，真正起作用的度量矩阵是 $X^\top X$。如果只用 $\lVert \delta_o \rVert^2$ 衡量误差，相当于把 $X^\top X$ 换成单位矩阵，默认所有输入维度同样重要、互不相关。这与实际激活的分布不符，真正该压低的是用 $X^\top X$ 加权后的误差。

按 $X^\top X$ 的矩阵结构对应，对角元 $(X^\top X)\_{jj} = \lVert x_{:,j} \rVert^2$ 对应上面第一、二条（每个通道的激活能量），非对角元 $(X^\top X)\_{jk} = x_{:,j}^\top x_{:,k}$ 对应第三条（通道间的相关性）。如果进一步假设各通道的舍入误差近似零均值且相互独立、方差记为 $\sigma_{oj}^2$，交叉项在期望里消去，上式简化为：

$$
\mathbb{E}\thinspace\lVert X\Delta W^\top \rVert_F^2 \approx \sum_{j=1}^{H} \lVert x_{:,j} \rVert^2 \sum_{o=1}^{O} \sigma_{oj}^2
$$

这和数值分析里后向稳定性的逻辑一致：扰动本身有多大固然重要，它最终造成多少输出偏差，取决于前面乘着多大的放大系数，在这里放大系数就是输入通道的激活能量 $\lVert x_{:,j} \rVert^2$。顺带一提，这也是几种主流量化方法的分水岭——GPTQ 保留完整的 $X^\top X$（包括非对角相关性）做二阶逐列误差补偿，AWQ 只保留对角信息（各通道的平均激活幅值），换来更简单的流程和免反向传播的特性。

## 分组量化与比特开销

在实际的 weight-only 量化里，权重存成低比特整数，激活保持 FP16。如果整个权重矩阵共用一个缩放步长，极少数大权重会把刻度撑得很粗，因此通常会把权重按输入维度切成长度为 $G$ 的组（常用 $G=128$），每组共享一个步长 $\Delta$ 和零点 $z$（非对称量化）：

$$
\begin{aligned}
\Delta &= \frac{\max(w) - \min(w)}{2^b - 1} \cr
q' &= \operatorname{round}(w/\Delta) + z \cr
q &= \operatorname{clamp}(q', 0, 2^b - 1) \cr
\widehat w &= \Delta(q - z)
\end{aligned}
$$

落在范围内的权重舍入误差不超过 $\Delta / 2$，均匀分布假设下的均方误差约 $\Delta^2 / 12$。这里最关键的结构约束在于：$\Delta$ 由组内最大值和最小值共同决定，同组 $G$ 个权重绑在同一个刻度上，只要组里有一个元素幅值拉大，其余 $G-1$ 个元素的量化步长都会一起变粗。

更小的组长 $G$ 能把局部范围压得更窄，代价是每组都要多存一份元数据。以 INT4 为例，每组存一个 16-bit scale 和一个 4-bit zero-point，均摊到每个权重上是 $4 + 20/G$ bit：

| 组大小 $G$ | 平均 bit / 权重 | RTN 测试集相对输出误差 |
| ---------: | --------------: | ---------------------: |
|         32 |           4.625 |                 0.647% |
|         64 |           4.312 |                 0.832% |
|        128 |           4.156 |                 1.003% |
|        256 |           4.078 |                 1.207% |
|       1024 |           4.020 |                 1.606% |

常用的 $G=128$ 均摊约 4.16 bit/权重，与 NVFP4（每 16 个元素配一个 FP8 scale，均摊 4.5 bit）思路相同，都是拿少量额外比特换更细的缩放粒度。不过从表里也能看出，单靠切小组大小，把每权重开销从 4.02 bit 涨到 4.625 bit，RTN 的相对输出误差也只是从 1.606% 降到 0.647%。

## 只保护 1% 的高激活通道

既然输出误差被各通道的 $\lVert x_{:,j} \rVert^2$ 严重拉偏，而 LLM 的激活分布里往往存在少量幅值远超平均水平的通道离群值，一个很自然的测试是：只挑出 1% 的输入通道保留 FP16，其余 99% 照常做分组 RTN 量化，看输出误差会降多少。

AWQ 原论文（Table 1）在 OPT 上按三种方式挑这 1% 的通道（INT3、$G=128$）：按激活幅值挑、按权重 L2 范数挑、随机挑。以 OPT-6.7B 为例，FP16 基线困惑度为 10.86，全量 RTN 会恶化到 23.54；按权重范数挑 1% 或随机挑 1% 几乎原地踏步，按激活幅值挑 1% 却能直接拉回到 11.39。

在一个合成线性层（$H=1024, O=512$，独立高斯权重，其中 1% 的输入通道激活幅值放大 30 倍）上可以直接复现这一现象，测量测试集上的相对输出误差 $\lVert \widehat Y - Y \rVert_F^2 / \lVert Y \rVert_F^2$：

| 配置          | 全部量化（RTN） | 按激活挑 1% | 按权重范数挑 1% | 随机挑 1% |
| ------------- | --------------: | ----------: | --------------: | --------: |
| INT3, $G=128$ |          4.833% |  **0.393%** |          4.740% |    4.745% |
| INT4, $G=128$ |          1.003% |  **0.085%** |          0.985% |    0.986% |

只把 1% 的通道留在 FP16，INT3 和 INT4 的输出误差都直接降了一个数量级；而按权重自身范数挑选，表现几乎和随机挑选没有差别，直接印证了主导误差放大的是激活分布，权重自身幅值几乎不起作用。

不过这种“99% 低比特 + 1% FP16”的混合列排布很难在 GPU 上高效执行：同一个权重矩阵里混排不同位宽的列，访存对齐、反量化解包和 Tensor Core 分块都会变得非常别扭。如何在所有权重维持统一低比特格式的前提下，依然把精度倾斜给这 1% 的高激活通道，就是对角缩放类方法（如 AWQ）要解决的问题。

## 小实验

合成线性层上复现“保护 1% 通道”和“不同组大小 $G$”的 RTN 误差对照（CPU 运行约 1 秒）：

```python
import torch

torch.set_default_dtype(torch.float64)

def fake_quant(w, bits=4, group=128):
    rows, cols = w.shape
    g = w.reshape(rows, cols // group, group)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    levels = 2**bits - 1
    step = (hi - lo).clamp_min(1e-5) / levels
    zero = (-lo / step).round().clamp(0, levels)
    code = (g / step).round().add(zero).clamp(0, levels)
    return ((code - zero) * step).reshape(rows, cols)

g = torch.Generator().manual_seed(0)
H, O, n = 1024, 512, 256
W = torch.randn(O, H, generator=g) / H**0.5
mag = torch.exp(0.5 * torch.randn(H, generator=g))
mag[torch.randperm(H, generator=g)[: H // 100]] *= 30.0
Xc = torch.randn(n, H, generator=g) * mag
Xt = torch.randn(n, H, generator=g) * mag

ref = (Xt @ W.T).pow(2).mean().item()
rel = lambda Wq: (Xt @ (Wq - W).T).pow(2).mean().item() / ref * 100

k = H // 100
for bits in (3, 4):
    Wq = fake_quant(W, bits, 128)
    def keep(cols):
        Wk = Wq.clone(); Wk[:, cols] = W[:, cols]; return Wk
    r_gen = torch.Generator().manual_seed(1)
    rnd = sum(rel(keep(torch.randperm(H, generator=r_gen)[:k])) for _ in range(5)) / 5
    print(f"INT{bits}: RTN={rel(Wq):.3f}% | act={rel(keep(Xc.abs().mean(0).topk(k).indices)):.3f}% "
          f"| wnorm={rel(keep(W.norm(dim=0).topk(k).indices)):.3f}% | rand={rnd:.3f}%")

for G in (32, 64, 128, 256, 1024):
    print(f"G={G:<4} bits={4 + 20 / G:.3f} | INT4 RTN={rel(fake_quant(W, 4, G)):.3f}%")
```

验证 $X^\top X$ 非对角项的影响：构造两个高度正相关的输入通道，分别给权重加上同号与异号、但 $\lVert \Delta W \rVert_F$ 完全相同的扰动，对比输出误差：

```python
import torch

torch.manual_seed(0)
z = torch.randn(1024, 1)
X = torch.cat([z + 0.05 * torch.randn(1024, 1), z + 0.05 * torch.randn(1024, 1)], dim=1)
dw_same = torch.tensor([[0.01,  0.01]])   # 同号误差：叠加
dw_opp  = torch.tensor([[0.01, -0.01]])   # 异号误差：抵消
print("same sign out MSE:", (X @ dw_same.T).pow(2).mean().item())
print("opp  sign out MSE:", (X @ dw_opp.T).pow(2).mean().item())
```

## 参考与延伸阅读

- Ji Lin 等：[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)（3.1 节的 1% 显著权重实验）
- Elias Frantar 等：[GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)（利用完整 $X^\top X$ 二阶信息的逐列误差补偿）
- NVIDIA 技术博客：NVFP4 推理与微缩放格式说明
