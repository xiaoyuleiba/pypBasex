# pypBasex 更快前向投影方法调研

调查日期：2026 年 8 月 2 日

资料范围：本仓库源码、原始论文、作者项目、PyAbel、SciPy、Numba 和 CuPy
官方资料。博客和问答未作为事实依据。

## 结论

有明显更快的方法。针对本仓库当前的 Gaussian 径向基与 Legendre 角向基，
首选方案是：

1. 将每个 Legendre 多项式精确展开为同奇偶次的余弦幂。
2. 把视线积分分解成只依赖探测器半径的径向核。
3. 只在探测器实际出现的不同半径上计算一次径向核。
4. 将核缓存在模型中，后续投影只执行小矩阵乘法和逐像素多项式求值。

该方案保留现有 Gaussian 基、Legendre 系数、`projection_cutoff`、
`projection_step` 和梯形积分端点规则。在本轮临时原型中，`float64` 结果与当前
直接路径的差异处于浮点舍入量级。

本项目不应先用 GPU、FFT 或 Hansen Law 替换当前路径。它们可以提供其他后端，
但解析角向分离先消除了主要的重复计算，工程风险和硬件要求也更低。

## 当前热点

`build_calc_projection()` 为探测器内每个像素构造半径

$$
r=\sqrt{x^2+y^2}
$$

和角向余弦

$$
\mu=\frac{y}{r},
$$

随后按 Legendre 阶和坐标块调用 `project_cartesian_block()`，生成临时形状为
`(n_points, n_centers)` 的投影基矩阵，再乘以该阶系数。
[本仓库完整探测器前向路径][local-forward]

真正的积分热点位于 `_project_point_centers_kernel()`。对每个探测器点、每组
径向中心和每个 Legendre 阶，它建立长度由半径与中心决定的视线网格，计算
Gaussian、Legendre 多项式和梯形积分。[本仓库积分核][local-kernel]

若用下列符号：

* $M$：圆内探测器像素数
* $C$：径向中心数
* $L$：Legendre 阶数
* $Q$：平均视线采样数

当前慢路径的主导工作量可写为

$$
O(MCLQ).
$$

进程并行降低墙钟时间，但没有消除不同角度处反复计算同一径向积分的问题。
仓库已有基准中，240×240 的 4 进程直接投影中位数仍约为 14 至 15 秒。
[现有并行基准][local-parallel-report]

## 首选方法：Legendre 角向分离与径向核缓存

### 代数推导

令三维半径为

$$
\rho=\sqrt{r^2+u^2},
$$

其中 $u$ 是视线坐标。探测器角向余弦为 $\mu=\cos\theta$，三维分布角向
余弦为 $\mu'=\cos\theta'$。两者满足

$$
\mu'=\frac{r}{\rho}\mu.
$$

这是 PyAbel rBasex 数学说明给出的坐标关系。[rBasex 坐标关系][rbasex-math]

每个 Legendre 多项式都是有限多项式：

$$
P_l(t)=\sum_n a_{ln}t^n,
$$

其中只有与 $l$ 同奇偶的 $n$ 非零。对 Gaussian 径向基 $g_c(\rho)$
定义

$$
K_{n,c}(r)=2\int_0^{u_{\max}(r,c)}
g_c(\rho)\left(\frac{r}{\rho}\right)^n\,du.
$$

将 Legendre 系数 $c_{l,c}$ 变换为余弦幂系数

$$
d_{n,c}=\sum_l a_{ln}c_{l,c},
$$

则完整投影为

$$
Q(r,\mu)=\sum_n \mu^n\sum_c K_{n,c}(r)d_{n,c}.
$$

PyAbel rBasex 对单个余弦幂给出了相同的径向和角向可分结构：

$$
p_{R,n}(r,\theta)=p_{r;n}(r)\cos^n\theta.
$$

[rBasex 基投影分离公式][rbasex-math]

本项目的推论是：Legendre 项本身虽然不是单个可分项，却能精确写成有限个
余弦幂可分项之和。因此无需切换到 rBasex 的三角径向基，也无需改变已经拟合的
pBasex 系数。

### 复用当前积分核

第一版原型甚至无需新写单项式积分器。令当前投影基在 $\mu=1$ 处为

$$
B_l(r,1,c)=\sum_n a_{ln}K_{n,c}(r).
$$

因为 Legendre 多项式的最高次系数 $a_{ll}$ 非零，这是一组按阶数排列的三角
关系，可以从低阶到高阶恢复全部 $K_{n,c}$。生产实现可以继续这样复用当前核，
也可以直接实现 $K_{n,c}$ 的稳定递推。

若请求的 Legendre 阶集合有缺口，恢复路径仍需构造从 0 至最高阶所需的同奇偶
辅助阶。另一种做法是直接计算各 $K_n$，避免这一限制。

### 唯一半径缓存

固定探测器几何后，多个像素通常共享同一半径。例如默认居中的正方形探测器具有
符号交换和坐标交换产生的重复半径。可预先计算：

* 圆内像素到唯一半径索引的映射
* 每个唯一半径的 $\mu$
* 每个余弦幂、唯一半径和径向中心的 $K_{n,c}$
* Legendre 系数到余弦幂系数的固定变换

令 $U$ 为唯一半径数，$N$ 为实际使用的余弦幂数。一次性核生成成本为

$$
O(UCNQ),
$$

缓存存储为

$$
O(UCN).
$$

每组新系数的投影成本变为

$$
O(UCN+MN).
$$

当几何、基参数和积分参数不变时，缓存可与当前模型 artifact 一起保存。

## 本轮原型结果

以下数据由本轮临时 Python 脚本在当前工作环境测得。它们验证算法方向和数值
等价性，还不是提交到仓库的生产基准。每个计时为一次运行，不应作为跨机器的
绝对性能承诺。

| 配置 | 当前路径 | 唯一半径核预计算 | 缓存后单次 | 相对二范数误差 | 核内存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 120×120，4 偶阶，30 中心，932 半径 | 串行 3.593 s | 0.310 s | 0.000754 s | 2.88e-16 | 0.882 MiB |
| 240×240，4 偶阶，60 中心，3488 半径 | 4 进程 16.392 s | 2.500 s | 0.001868 s | 3.48e-16 | 6.493 MiB |

120×120 案例即使把核预计算计入第一次调用，也约比当前串行路径快 11.6 倍。
240×240 案例把核预计算计入第一次调用后，约比本轮 4 进程直接路径快 6.6 倍。
缓存后的加速比很大，主要因为视线积分已经完全移出逐结果路径。

额外验证包括：

* 任意子像素原点 `(20.2, 21.1)` 与阶集合 `[0, 1, 2, 3]`：`float64`
  相对二范数误差为 2.79e-16，`float32` 为 1.32e-7。
* 偶阶最高到 $l=16$ 时，`float64` 相对二范数误差约为 6.83e-14。
  高阶幂基转换会放大消减误差，生产实现必须覆盖高阶稳定性测试。
* 120×120 的完整稠密 Cartesian 投影算子约占 10.0 MiB，240×240 约占
  81.5 MiB。唯一半径核分别只占 0.882 MiB 和 6.493 MiB。

## 可选近似：规则半径网格与三次插值

当原点完全任意而导致大多数像素半径互不相同时，可以在规则半径网格上预计算
$K_{n,c}(r)$，再对径向结果作三次插值。120×120 原型结果为：

| 径向步长 | 核预计算 | 缓存后单次 | 相对二范数误差 | 核内存 |
| ---: | ---: | ---: | ---: | ---: |
| 0.25 px | 0.098 s | 约 0.0013 s | 1.30e-5 | 0.224 MiB |
| 0.10 px | 0.243 s | 约 0.0011 s | 6.54e-7 | 0.559 MiB |

PyAbel rBasex 官方说明指出，投影径向基在特征半径附近可能有很大曲率，整数半径
上的分段线性近似可能不足。[rBasex 曲率说明][rbasex-math]
本原型也观察到整数半径三次插值约有 0.98% 相对二范数误差。因此默认后端应先
采用唯一半径精确缓存，规则网格插值应显式暴露精度参数并保留直接路径作参照。

## 其他候选

### 完整 Cartesian 预投影矩阵

pBasex 原始论文以极坐标基函数展开三维分布，并用这些基函数的二维投影拟合
探测器图像。[pBasex 原始论文][pbasex-paper]
pBasex 与 CPBASEX 的标准工程模式是先生成投影基矩阵，再对多张图重复使用。
CPBASEX 作者项目明确将投影基生成与图像处理分为两个阶段，并将主要计算写成
矩阵运算。[CPBASEX 官方项目][cpbasex]

这条路线最容易理解，且固定几何下可用稀疏矩阵乘法或批量 GEMM。它保持当前
数值语义，但存储为 $O(MCL)$，明显大于径向分离缓存。建议保留为参考实现或
批量系数组后端，不作为首选存储格式。

### rBasex

rBasex 使用三角径向基和余弦幂角向基。径向基只有相邻函数重叠，投影具有解析式，
并且可分结构避免大矩阵。PyAbel 官方资料给出的前向变换各阶段为二次复杂度，
前向方向不需要矩阵求逆。[rBasex 方法说明][rbasex-doc]
[rBasex 复杂度][rbasex-math]

它是成熟的快速替代算法，但会改变径向基、投影矩阵、拟合系数和重建结果，不能
作为现有 pypBasex Gaussian Legendre 模型的透明优化。适合新增独立后端或进行
算法交叉验证。

### Hansen Law

Hansen 与 Law 的递归方法基于空间变状态模型。[原始论文][hansen-paper]
PyAbel 官方实现支持前向方向，使用固定 9 个状态，并沿半径方向递推。
[PyAbel Hansen Law 源码][hansen-source]

本轮 121×121 原型中，一阶保持前向计算约需 0.000574 秒，而当前直接积分约需
2.417 秒，但相对二范数误差为 1.79%。横向采样细化后误差仍受保持近似、边界和
网格约定影响。因此它适合快速预览或允许离散模型改变的后端，不宜替换默认高精度
路径。

### Fourier slice、Hankel 与 FFTLog

频域方法可以降低规则大网格的渐近复杂度。SciPy 的 `fht` 实现 FFTLog，但要求
输入为均匀对数间隔的周期序列，输出也在对数网格上，并需要处理偏移和偏置。
[SciPy `fht` 官方文档][scipy-fht]

pypBasex 当前使用包含原点的均匀像素坐标和多个 Legendre 角阶。频域方案还需要
逐角阶的 Hankel 阶映射、原点处理、有限支撑延拓和 Cartesian 重采样。对于本项目，
这些误差源和实现复杂度高于径向核分离，优先级较低。

### CPU JIT 与 GPU

Numba 的 nopython 模式能编译显式循环，`parallel=True` 和 `prange` 可并行独立
循环。[Numba 官方性能说明][numba-performance]
JIT 可以减少 Python 调度和临时数组成本，但直接积分仍为 $O(MCLQ)$。

GPU 能并行像素、中心和批次，也适合批量 GEMM。仓库已有单独的 GPU 可行性报告，
结论是可选 CuPy 融合核最贴近当前数值栈，但需处理动态积分长度、数据传输和
Legendre 实现。[本仓库 GPU 调研][local-gpu]

这些优化应作用于分离后的径向核生成或超大批量矩阵乘法。先迁移当前重复积分
会把不必要的算术原样搬到更复杂的硬件后端。

## 实施优先级

1. 新增只读的探测器唯一半径、逆映射和角向余弦缓存。
2. 新增 Legendre 到余弦幂的变换，并用现有核构造 $K_{n,c}$ 原型。
3. 将径向核放入模型生命周期和 artifact，提供 schema 迁移或延迟缓存策略。
4. 让 `PBasex.project()` 默认使用精确分离路径，同时保留 `direct` 参照路径。
5. 增加单次与批量系数 API，批量路径将同一 $K_n$ 与多列系数交给 BLAS。
6. 仅在唯一半径退化或内存受限时增加规则半径插值模式。
7. 完成 CPU 算法后，再评估 Numba 或 GPU 对核预计算和大批量投影的增益。

数值验收应覆盖 `float32`、`float64`、奇偶混合阶、缺失中间阶、最高支持阶、
整数与子像素原点、$r=0$、截止边界、不同 `projection_step`、不同
`projection_cutoff`，并与当前直接路径逐项比较。

[local-forward]: ../../src/pypbasex/forward.py#L103-L196
[local-kernel]: ../../src/pypbasex/projection.py#L118-L240
[local-parallel-report]: ../superpowers/reports/2026-07-30-calc-projection-parallel.md
[local-gpu]: gpu-feasibility-primary-sources.md
[pbasex-paper]: https://doi.org/10.1063/1.1807578
[cpbasex]: https://github.com/e-champenois/CPBASEX
[rbasex-doc]: https://pyabel.readthedocs.io/en/latest/transform_methods/rbasex.html
[rbasex-math]: https://pyabel.readthedocs.io/en/latest/transform_methods/rbasex-math.html
[hansen-paper]: https://doi.org/10.1364/JOSAA.2.000510
[hansen-source]: https://github.com/PyAbel/PyAbel/blob/master/abel/hansenlaw.py
[scipy-fht]: https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.fft.fht.html
[numba-performance]: https://numba.readthedocs.io/en/stable/user/performance-tips.html
