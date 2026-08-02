# 原始 pBasex 论文为何采用 polar 表示与采样

## 研究问题与证据范围

本文核验 García、Nahon 和 Powis 于 2004 年发表的原始 pBasex 论文，
重点回答三个容易混淆的问题：

1. 论文为何用 polar 坐标表达待重建分布与基函数。
2. 原始算法是否把 Cartesian 探测器图像重采样到 polar 网格。
3. 前向投影基函数是在什么坐标和离散网格上计算及拟合的。

主要证据是原始论文全文的第 4990 至 4996 页、公式 (1) 至 (14)、
图 2 至图 6和表 IV。[原始 pBasex 论文][pbasex-paper]

为区分原始算法与后续实现，本文还核验了 CPBASEX 作者仓库的说明。
该仓库自称在 Cartesian 网格直接采样基函数且不做 polar rebinning，
因此它代表一种后续实现选择，不能反推原始论文没有重采样。
[CPBASEX 作者仓库][cpbasex]

## 核心结论

原始 pBasex 选择 polar 表示，首要原因是模型自由度与光致碎裂问题的物理对称性一致。
径向自由度用 Gaussian 表示，角向自由度用少量 Legendre 多项式表示。
这种结构减少基函数数量，把径向谱和角向参数直接编码在系数中，
并把传统 Cartesian 反演的中心线噪声集中到通常不参与角分布分析的中心点。

原始算法确实把输入的 Cartesian 探测器图像转换到 polar 网格后再拟合。
论文明确说 (P_{ij}) 的 (i,j) 分别是探测器的径向像素和角向像素，
并通过逆坐标变换与双三次插值取得 (P_{ij})。
模拟实验又明确把 (512\times512) 的初始 Cartesian 图像
重分箱为 (256\times256) 的 polar 图像。

投影基函数也以探测器 polar 坐标 (g_{kl}(R',\theta')) 定义。
论文先用公式 (4) 做连续数值积分，再把这些函数采样成
(g_{ij;kl})，形成用于公式 (6) 和 (7) 的离散矩阵 (G)。
因此原始论文中的拟合矩阵行对应 polar 的径向与角向采样点，
并非原始 CCD 的 Cartesian 像素点。

## 一、polar 首先是物理模型与基函数坐标

论文在第 4990 页把 pBasex 相对 BASEX 的主要修改归结为坐标系选择。
BASEX 在 Cartesian 坐标上反演，作者认为 polar 坐标更符合
气相光与物质相互作用的对称性。[原始 pBasex 论文，第 4990 页][pbasex-paper]

在唯一圆柱对称轴成立时，原始三维分布写为

\[
F(R,\theta)=\sum_{k=0}^{k_{\max}}\sum_{l=0}^{l_{\max}}
c_{kl}f_{kl}(R,\theta),
\]

\[
f_{kl}(R,\theta)=
\exp\!\left[-\frac{(R-R_k)^2}{\sigma}\right]P_l(\cos\theta).
\]

这里 (R) 是径向坐标，(\theta) 从光的传播方向或偏振方向量起，
(R_k) 是第 (k) 个 Gaussian 中心，(P_l) 是 Legendre 多项式。
这是论文公式 (1) 和 (2)。[原始 pBasex 论文，第 4990 至 4991 页][pbasex-paper]

这个坐标选择带来可量化的自由度缩减。
论文以随机取向靶的一光子线偏振电离为例，只需 (l=0,2) 两个角项。
对 (n) 光子过程，论文给出 (l_{\max}=2n)。
角向阶数由过程物理限制后，基函数数量远少于 Cartesian BASEX。
[原始 pBasex 论文，第 4991 页][pbasex-paper]

这说明论文所谓 polar 的第一层含义是表示法。
待求分布由半径与极角两个代数量参数化，
角向函数族直接对应实验关心的各阶各向异性。

## 二、论文明确把输入图像重采样到 polar 网格

论文并未把探测器本身说成 polar 探测器。
第 4991 页首先指出实际图像总是 Cartesian 像素的离散矩阵，
随后把连续拟合式改写为

\[
P_{ij}=\sum_k\sum_l c_{kl}g_{ij;kl}.
\]

紧接着，论文定义 (i,j) 分别为探测器的径向像素和角向像素，
并说明 (P_{ij}) 是通过把初始 Cartesian 探测器坐标转换成 polar 坐标取得的。
所用方法是逆变换和双三次插值。
论文还报告，多项式与三次样条插值在其测试图像上优于最近邻和线性插值。
[原始 pBasex 论文，第 4991 至 4992 页][pbasex-paper]

模拟实验提供了无歧义的尺寸证据。
用于测试的探测器图像为 (512\times512) Cartesian 图像，
pBasex 反演前把它重分箱为 (256\times256) polar 图像。
该例使用 128 个径向 Gaussian、(\sigma=2) 像素，
并按光电离过程选择角向 Legendre 阶数。
[原始 pBasex 论文，第 4992 页][pbasex-paper]

因此应区分下列三个对象：

| 对象 | 原始数据或函数 | 原始论文中的离散表示 |
| --- | --- | --- |
| 探测器原始图像 | CCD 或位置敏感探测器的 Cartesian 像素矩阵 | 先存在于 Cartesian 网格 |
| 拟合输入 (P_{ij}) | 原始图像的 polar 表示 | 径向像素 (i) 与角向像素 (j)，由双三次插值得到 |
| 拟合矩阵 (G) | 投影基函数 (g_{kl}) 的采样 | 与 (P_{ij}) 对齐的 radial by angular 行网格 |

这里的重采样并非仅为画图。
它发生在系数求解之前，(P) 随后进入 (P=GC) 的 SVD 最小二乘问题。

## 三、投影基函数的连续坐标与计算网格

原始三维基函数 (f_{kl}(R,\theta)) 通过 Abel 线积分投影为
探测器平面上的 (g_{kl}(R',\theta'))。
论文公式 (4) 把 (g_{kl}) 定义成连续积分，
公式 (5) 再写出连续探测器图像

\[
P(R',\theta')=\sum_k\sum_l c_{kl}g_{kl}(R',\theta').
\]

其中 (R',\theta') 是探测器平面的 polar 坐标。
[原始 pBasex 论文，第 4991 页，公式 (3) 至 (5)][pbasex-paper]

第 4992 页说明矩阵 (G) 的元素通过公式 (4) 的数值积分获得。
结合公式 (6) 的 (g_{ij;kl}) 记号可知，计算分成两层：

1. 数学层把每个三维 polar 基函数投影成连续的探测器 polar 函数。
2. 数值层在与 (P_{ij}) 一致的径向与角向像素上采样这些投影函数。

论文还用 (\sigma\) 处理连续函数与离散采样的尺度匹配。
作者建议把公式 (1) 的 Gaussian 宽度设在约一个像素的量级，
以缓解连续公式面对离散 Cartesian 探测器像素时的采样问题。
[原始 pBasex 论文，第 4991 页][pbasex-paper]

这里不能把“投影积分用 Cartesian 线积分变量”与
“拟合矩阵在 Cartesian 探测器像素上采样”混为一谈。
公式 (3) 和 (4) 的积分几何涉及探测器轴与视线方向，
但结果函数明确写成 (g_{kl}(R',\theta'))，
离散下标又明确对应 radial 与 angular pixels。

## 四、论文给出的数学与数值动机

### 4.1 减少基函数数量

Gaussian 径向基乘 Legendre 角向基匹配圆柱对称光致过程。
物理上允许的少量 Legendre 阶数取代了 Cartesian BASEX
沿两个轴铺设的大量二维自由度。
论文把较低 CPU 时间直接联系到这种对称性匹配。

### 4.2 直接得到径向谱和角向参数

系数 (c_{kl}) 按径向中心 (k) 和 Legendre 阶 (l) 编号。
论文公式 (9) 和 (10) 直接从 (c_{k0}) 构造径向分布，
公式 (12) 和 (13) 直接从 (c_{k1})、(c_{k2}) 构造角向参数。
BASEX 和 Fourier Hankel 对照方法则要把重建图再分箱到 polar 坐标，
然后对角向部分另做 Legendre 拟合。
[原始 pBasex 论文，第 4992 至 4994 页][pbasex-paper]

### 4.3 改变反演噪声的空间集中位置

论文认为 Cartesian BASEX 与逆 Abel 方法把噪声累积到对称轴中心线，
会破坏所有能量上的一段角范围，尤其是 (0^\circ) 与 (180^\circ) 附近。
pBasex 的 polar 基函数把噪声集中到 (R=0) 的中心点，
主要影响接近零能量的区域。
[原始 pBasex 论文，第 4990、4992、4994 页][pbasex-paper]

论文还提出一个更具体的重采样动机。
当探测器噪声沿 Cartesian 网格组织时，
反演前转换到 polar 坐标会平滑这种 Cartesian 噪声，
从而降低 pBasex 对此类探测器噪声的敏感性。
这是作者陈述的预期机制，论文没有把它表述为对所有噪声模型成立的定理。
[原始 pBasex 论文，第 4990 页][pbasex-paper]

### 4.4 降低当时实现的计算时间

论文表 IV 对同一实验图像给出 1.7 GHz Pentium IV 上的时间：

| 方法 | 时间 |
| --- | ---: |
| Cartesian BASEX | 64.0 s |
| Fourier Hankel Abel | 7.0 s |
| pBasex | 1.3 s |
| unpeeling | 0.7 s |

作者把 pBasex 相对 Cartesian BASEX 的速度优势归因于
基函数对称性与光致碎裂过程对称性的匹配。
这些数值只说明论文中的特定算法、硬件与测试图像，
不应作为现代实现的通用速度比。[原始 pBasex 论文，第 4995 至 4996 页][pbasex-paper]

## 五、输出重采样与输入重采样是两个阶段

论文第 4994 页讨论重建图像的显示时，再次出现 binning，
但此处发生在系数求解之后。
作者把由系数和公式 (1) 得到的连续重建强度放回方形 Cartesian 像素，
以兼容常见图像文件格式。

论文还比较等面积方形像素与等概率 polar 像素的视觉表达，
后者可用对 Cartesian 像素乘 (R^2) 权重来模拟。
这属于重建结果的显示和强度表达，
不能用来否定公式 (6) 之前已经发生的输入 polar 重采样。
[原始 pBasex 论文，第 4994 至 4995 页][pbasex-paper]

完整数据流可以写成

\[
\text{Cartesian detector image}
\xrightarrow{\text{inverse coordinate map and bicubic interpolation}}
P_{ij}^{\text{polar}}
\xrightarrow{\text{SVD fit to }g_{ij;kl}}
c_{kl}
\xrightarrow{\text{evaluate }f_{kl}}
F(R,\theta)
\xrightarrow{\text{optional display binning}}
\text{Cartesian display image}.
\]

## 六、与 CPBASEX 和本仓库的边界

CPBASEX 的官方仓库标题与功能说明明确写出
“without polar rebinning”，并说明它在 Cartesian 网格直接采样基函数，
避免把数据重分箱到 polar 坐标所引入的误差。
[CPBASEX 作者仓库][cpbasex]

这与原始论文并不矛盾。
两者保留 Gaussian radial by Legendre angular 的 pBasex 模型思想，
但选择了不同的观测网格：

| 实现 | 模型坐标 | 拟合输入网格 |
| --- | --- | --- |
| García 等人 2004 原始论文 | (R,\theta) polar 展开 | 由 Cartesian 图像插值得到的 radial by angular 网格 |
| CPBASEX 后续实现 | 同类 polar 对称基函数 | 直接 Cartesian 像素网格 |
| 本仓库当前设计 | Gaussian 与 Legendre 模型 | 可选 polar 或 Cartesian 采样后端 |

本仓库设计文档已把 polar 与 Cartesian 视为同一连续模型的不同采样后端，
并明确记录 Gaussian、Legendre 与数值前向投影约定。
[本仓库核心设计][local-core-design]

当前 `PBasex` 的拟合输出设计也区分 native sampling grid
与完整探测器上的直接前向评估，避免把模型表示、求解采样和显示数组混成一个概念。
[本仓库拟合输出设计][local-output-design]

## 可直接用于设计决策的判断

1. 若目标是忠实复现 2004 年论文的计算流程，应保留反演前的 polar 重采样。
2. 若目标是保留 pBasex 基函数模型，同时避免插值误差，直接 Cartesian 拟合有作者后续 CPBASEX 实现依据。
3. “pBasex 使用 polar basis”本身不能推出“输入必须 polar 重采样”。这是原始论文的具体实现选择，后续实现已经把两者解耦。
4. 比较两个后端时，应分别记录基函数模型、观测采样点、像素权重与插值步骤，不能只比较输出数组的坐标形式。
5. 论文的速度和噪声结论依赖其 2004 年算法、插值、测试图像与硬件，现代后端选择仍需独立基准和误差测试。

## 七、本仓库 polar 与 Cartesian 后端的数值基准

### 7.1 比较方法

本地基准使用同一组 Gaussian radial by Legendre angular 系数，通过
`build_calc_projection()` 在实际 Cartesian 探测器像素坐标上直接生成
无噪投影。随后用参数相同、仅 `sampling` 不同的两个模型反演，并把
`result.sliced` 与已知系数直接构造的连续模型切片比较。

该设置对 Cartesian 后端构成无噪同模型测试。polar 后端还必须先通过
三次插值把 Cartesian 图像采样到原生 `(theta, radius)` 网格，因此两者的
主要差异是输入 polar 重采样误差及其经最小二乘求解后的传播。

公共参数为 `float64`、`fwhm=2`、`radial_step=2`、
`projection_step=0.1`、`projection_cutoff=10` 和 `n_theta=180`。
测试系数包含一个平滑正的零阶径向包络及幅度逐阶减小的各向异性项。
[直接投影实现][local-forward]、[输入采样实现][local-sampling]、
[切片构造实现][local-result]

### 7.2 无噪结果

误差定义为圆内像素上的相对 L2 误差，最大误差用真值切片峰值归一化。

| 图像与阶数 | 后端 | `sliced` 相对 L2 | 最大误差/峰值 |
| --- | --- | ---: | ---: |
| 65 by 65，`rmax=30`，`l=0,2,4,6,8,10` | polar | 2.623e-3 | 1.121e-2 |
| 同上 | Cartesian | 1.37e-13 | 2.55e-12 |
| 129 by 129，`rmax=60`，`l=0,2` | polar | 1.678e-3 | 4.436e-3 |
| 同上 | Cartesian | 1.44e-14 | 5.56e-13 |
| 129 by 129，`rmax=60`，`l=0,2,4,6,8,10` | polar | 1.650e-3 | 6.657e-3 |
| 同上 | Cartesian | 1.76e-12 | 6.20e-11 |

因此在这组默认宽度、平滑、无噪同模型测试中，polar 与 Cartesian
`sliced` 的差异为约 1.6e-3 至 2.6e-3 相对 L2，局部最大差异约为峰值的
4.4e-3 至 1.1e-2。Cartesian 的近机器精度结果来自无噪同模型设置，
不能解释为实验数据上的普遍精度保证。

直接比较 polar 网格上的精确连续投影与从 Cartesian 图像三次插值得到的
polar 输入，在 65 by 65 测试中得到 2.813e-3 相对 L2 和 1.068e-2
最大误差/峰值。这与最终 `sliced` 的 2.623e-3 同量级，表明主误差源是
输入重采样。

### 7.3 角度点数检查

在 65 by 65、最高 Legendre 阶为 10 的同一测试中，polar `sliced`
相对 L2 误差为：

| `n_theta` | 相对 L2 |
| ---: | ---: |
| 90 | 2.62412e-3 |
| 180 | 2.62269e-3 |
| 360 | 2.62271e-3 |

180 与 360 点的结果已无实质变化。增加角度点数无法消除约 1e-3 的
Cartesian 到 polar 径向和二维插值误差。

### 7.4 噪声与条件数

上述数值范围只适用于无噪同模型输入。65 by 65、六个偶数阶测试的
设计矩阵条件数约为 polar 1.10e3、Cartesian 2.17e6。对加入独立
Gaussian 像素噪声的 20 次重复测试，未额外截断奇异值时，Cartesian
高阶模型明显放大噪声。使用 `rcond=1e-4` 后，当噪声标准差分别为投影
峰值的 1e-4、1e-3 和 1e-2，两个 `sliced` 之间相对真值 L2 差异的中位数
分别为 2.63e-3、3.19e-3 和 2.79e-2。

这些结果说明带噪差异没有单一固定量级。它还取决于 Legendre 阶数、
径向基宽、中心间距、权重、拟合半径、中心坐标和 `rcond`。polar 网格在
此高阶配置中条件更好，但同时存在不可消除的重采样偏差；Cartesian
后端避免该偏差，但需要与噪声水平匹配的奇异值截断或其他正则化。

## 来源

[pbasex-paper]: https://doi.org/10.1063/1.1807578
[cpbasex]: https://github.com/e-champenois/CPBASEX
[local-core-design]: ../superpowers/specs/2026-07-21-pbasex-core-design.md
[local-output-design]: ../superpowers/specs/2026-07-30-transform-fitted-outputs-design.md
[local-forward]: ../../src/pypbasex/forward.py
[local-sampling]: ../../src/pypbasex/sampling.py
[local-result]: ../../src/pypbasex/result.py
