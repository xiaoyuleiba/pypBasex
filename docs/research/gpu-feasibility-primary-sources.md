# pypBasex 基函数构建与前向投影的 GPU 可行性

调查日期：2026 年 8 月 1 日

资料范围：本仓库源码，以及 SciPy、CuPy、JAX、PyTorch、Numba CUDA 的
官方文档和上游项目页面。第三方博客和问答未作为依据。

## 结论

这两个任务都可以改造成 GPU 计算，且全探测器前向投影的工程收益预期最好。
但现有实现不能通过把 `numpy` 改名为 `cupy`，或打开 SciPy Array API 开关
直接迁移。核心视线积分具有按输出元素变化的积分长度，代码还包含 Python
逐点循环、GPU 标量回读，以及 GPU 后端没有直接覆盖的
`scipy.special.eval_legendre`。

建议的第一条实现路线是 NVIDIA CUDA 上的可选 CuPy 后端，核心投影使用
`cupy.RawKernel` 或 `cupy.RawModule` 写成融合核。CPU NumPy 和 SciPy 路径继续
作为基准与无 GPU 回退。CuPy 官方提供自定义 CUDA 核、常用 NumPy 数学函数、
CSR 稀疏矩阵和 `cupy.linalg.svd`，与本项目现有数值栈的距离最短。[CuPy 自定义
核][cupy-kernels] [CuPy NumPy 与 SciPy 对照表][cupy-comparison]

实现优先级建议如下：

1. 先 GPU 化 `build_calc_projection()`，把投影积分、Legendre 计算、中心系数
   加权和融合到同一个核。输出只有一张探测器图像，主机与设备传输量很小。
2. 再 GPU 化 `PBasexBasis.prepare()` 的 projected basis 构建。计算并行性充分，
   但最终基矩阵很大，而且当前持久化格式是 CPU 侧 SciPy `csr_array`，需要一次
   明确的设备到主机边界。
3. 最后考虑让模型常驻 GPU。`build_fitted_input()` 本质上是每个 Legendre 阶的
   CSR 矩阵向量乘，CuPy 能执行；只有在重复投影或重复变换时，常驻设备才容易
   抵消 CSR 和系数的传输成本。

这里的“可行”是算法和官方算子覆盖层面的判断。仓库没有 GPU 基准数据，不能在
现阶段给出可信的加速倍数或尺寸阈值。

## 当前计算路径

### 小型解析基函数

`gaussian_radial_basis()` 计算形状为 `(n_centers, n_radii)` 的广播 Gaussian，
只使用减法、平方和 `exp`。这部分可以直接用 CuPy、JAX 或 PyTorch 张量算子。
`legendre_angular_basis()` 对每个阶调用 `scipy.special.eval_legendre`，这是直接
替换的第一个缺口。[本仓库解析基函数][local-basis]

这两个函数单独的运算量通常小于 projected basis 的视线积分。只迁移它们很可能
得到较低收益，且一次主机到设备再回主机的传输可能占主导。

### Projected basis 构建

`PBasexBasis.prepare()` 对每个 Legendre 阶和每 64 个径向中心调用
`project_polar_block()` 或 `project_cartesian_block()`，先形成稠密矩阵，再转为
SciPy CSR。并行 CPU 路径把中心列任务分配给 joblib 进程，并通过磁盘 memmap
汇总。[本仓库串行 prepare][local-prepare] [本仓库并行 prepare][local-prepare-parallel]

真正的热点在 `_project_point_centers_kernel()`。对探测器点
\((R',\mu')\)、中心 \(c\) 和阶 \(l\)，令

\[
\alpha=4\log 2,
\qquad
r_c=c+w\sqrt{q/\alpha}.
\]

若 \(R'\ge r_c\)，输出为零。否则

\[
u_{\max}=\sqrt{r_c^2-R'^2},
\qquad
n=\left\lceil u_{\max}/h\right\rceil,
\]

其中 \(w\) 是 FWHM，\(q\) 是截断参数，\(h\) 是 `projection_step`。现有实现
在 \(u_j=jh\) 上计算

\[
r_j=\sqrt{R'^2+u_j^2},
\qquad
\mu_j=\frac{R'\mu'}{r_j},
\qquad
f_j=\exp\!\left[-\alpha\left(\frac{r_j-c}{w}\right)^2\right]P_l(\mu_j),
\]

再用规则网格梯形和最后一个精确端点区间计算 \(2\int_0^{u_{\max}} f(u)\,du\)。
每个 `(point, center, order)` 输出互相独立，所以具备大量 GPU 并行性。限制来自
不同中心的 \(u_{\max}\) 不同，这会造成线程分支和不同循环次数。
[本仓库投影核][local-projection-kernel]

### 前向投影

原生采样网格上的 `build_fitted_input()` 对每阶执行

\[
y \mathrel{+}=A_l c_l,
\]

其中 \(A_l\) 是 SciPy CSR。这是标准 GPU 稀疏矩阵向量乘。
[本仓库原生网格前向][local-fitted]

全探测器 `build_calc_projection()` 先构造每个像素的 \(R'\) 和 \(\mu'\)，然后按
阶和像素块重新构造临时稠密投影块 \(B_l\)，再执行 \(B_lc_l\)。GPU 版本没有
必要写出 \(B_l\)。可以在一个融合核中直接计算

\[
y_p=\sum_l\sum_c c_{lc}\,B_l(R'_p,\mu'_p,c),
\]

只保留每个像素的部分和与最终图像。这会同时减少 GPU 显存和全局内存流量。
[本仓库全探测器前向][local-calc-projection]

## 推荐 GPU 核布局

### Projected basis 核

建议把 polar 网格也展平成点坐标，使 polar 与 Cartesian 共用一个内部 GPU 核。
核函数的逻辑索引为 `(point_index, center_index)`，Legendre 阶可以作为编译期
特化值或单独的批次维度。每个线程按现有端点规则顺序累加梯形积分，并把一个
标量写入稠密输出 tile。

Legendre 多项式可在核内使用三项递推计算。这样可避开 CuPy 缺少
`eval_legendre` 的问题，也能把 Legendre 计算与 Gaussian、梯形积分融合。若高阶
数值稳定性成为问题，应针对本项目允许的最大阶单独验证，并考虑 Clenshaw 型
实现。不能假定递推结果与 SciPy 按位一致。

为了降低线程分歧，可以按中心半径区间分组，使同一个 thread block 内的
`u_max` 和循环次数接近。输出应按行和中心分 tile，防止一次分配整个稠密阶矩阵。
每个 tile 可以在 GPU 上转为 CuPy CSR，或传回 CPU 后沿用当前 SciPy CSR 构造。
哪种方式更快需要实测稀疏率和传输字节数。

### 全探测器前向核

对每个像素分配一个 block，或让一个 block 处理一小组像素。线程沿中心维度
并行，先计算视线积分乘以 `coefficients[l, c]`，再在 block 内归约。Legendre 阶
较少时可在同一个核中循环所有阶。该方案不生成形状为
`(n_points, n_centers)` 的临时矩阵。

如果一次要投影多组系数，另一种方案是先构建并缓存 projected basis，再执行
批量矩阵乘。单组或少量系数更适合融合核，多组系数更适合缓存算子。两者应以
`batch_size` 为基准维度分别测量。

## SciPy 与 GPU 后端的兼容边界

SciPy 1.17 的 Array API 支持仍是实验功能，需要在导入 SciPy 前设置
`SCIPY_ARRAY_API=1`，而且只覆盖部分公开函数。
[SciPy Array API 总览][scipy-array-api]

| 组件 | 本仓库用法 | 官方 GPU 状态 | 对实现的影响 |
| --- | --- | --- | --- |
| `scipy.special` | `eval_legendre` | SciPy 1.17 的逐函数 GPU 和 JIT 表没有登记 `eval_legendre`；CuPy 14.1.1 对照表也将其标为无对应实现 | CuPy 路线需要核内递推或自定义函数 |
| `scipy.interpolate` | 请求范围内没有使用 | SciPy 1.17 Array API 的 GPU 覆盖为 0；CuPy 自己实现了部分 `cupyx.scipy.interpolate` API | 不能把 SciPy 插值器视为透明 GPU API |
| `scipy.ndimage` | `map_coordinates(order=3)` 用于图像采样 | CuPy 提供 `cupyx.scipy.ndimage.map_coordinates`，支持 0 到 5 阶 | 若以后迁移完整 transform 采样，这一项有直接替代路径 |
| `scipy.sparse` | `csr_array`、`save_npz`、`load_npz`、CSR 乘向量 | SciPy Array API 的 sparse GPU 覆盖为 0；CuPy 有 `csr_matrix`，但稳定版对照表没有 `csr_array`、`save_npz`、`load_npz` | 计算可在 GPU，现有类型检查和 artifact I/O 仍需 CPU 边界 |
| `scipy.linalg` | `svd` 用于 factorize | SciPy Array API 的 linalg GPU 覆盖很低；CuPy 对照表没有 `cupyx.scipy.linalg.svd`，但另有 `cupy.linalg.svd` | 若迁移 factorize，需要改调用，不是机械替换 |

SciPy `special` 的逐函数表把空白定义为“当前未记录”。因此对
`eval_legendre` 的严谨表述是没有官方登记的 Array API GPU 或 JIT 支持。CuPy 的
对照表进一步明确，`scipy.special.eval_legendre` 没有 `cupyx.scipy.special`
对应项。[SciPy special 后端表][scipy-special-table] [CuPy `eval_legendre`
缺口][cupy-comparison]

SciPy Array API 不应作为当前迁移主路径。它没有覆盖 sparse，interpolate 的
GPU 覆盖也不足，而且本项目的核心投影核仍需解决动态积分长度与融合问题。

## 稀疏矩阵与 artifact 边界

CuPy 的 `cupyx.scipy.sparse.csr_matrix` 可以由 GPU 稠密数组构造，并支持在设备
上转稠密和执行算术。CuPy 官方同时说明，CuPy 稀疏矩阵与 SciPy 稀疏矩阵不能
隐式互换，二者转换会发生代价较高的主机与设备数据传输。
[CuPy CSR][cupy-csr] [CuPy 稀疏转换][cupy-sparse]

当前仓库要求对象是 SciPy `csr_array`，保存格式也调用 SciPy `save_npz`。保持
现有公开语义的最小改造是：

1. GPU 生成 projected basis。
2. 可选地在 GPU 上压缩为 CuPy CSR。
3. 在 `prepare()` 完成时把 `data`、`indices`、`indptr` 或完整矩阵传回主机。
4. 在 CPU 上构造并验证 SciPy `csr_array`，继续使用现有 artifact 格式。

这条路径只在任务边界传输一次，不要求先改变模型持久化协议。若目标是重复
transform 和 project，应另建 GPU 常驻模型对象，避免每次把同一 CSR 在 CPU
和 GPU 之间往返。

## 数据传输、同步与首次编译

CuPy 官方说明，NumPy 与 CuPy 数组需要显式移动到相同设备。`cupy.asarray()`
在需要时执行主机到设备复制，`cupy.ndarray.get()` 或 `cupy.asnumpy()` 执行设备
到主机复制。[CuPy 基础与数据移动][cupy-basics]
[CuPy `asarray`][cupy-asarray]

实现中应遵守以下约束：

* 坐标、中心、阶和系数在一次任务开始时传入设备，任务结束时只取回最终结果
  或最终 CSR。禁止在逐点、逐中心循环中来回复制。
* 禁止在热点中对 GPU 零维数组调用 `float()`、`bool()` 或 `.item()`。这会要求
  主机取得设备值。当前 CPU 代码中的 `float(np.max(endpoints))`、`np.any()` 和
  `np.flatnonzero()` 需要留在主机验证阶段，或融合进 GPU 核。
* CuPy GPU 执行相对 CPU 是异步的。正式基准应使用 CUDA event 或
  `cupyx.profiler.benchmark()`，而且应分别报告首次 CUDA context、首次 JIT、
  稳态核执行、主机到设备、设备到主机时间。[CuPy 性能基准][cupy-performance]
* CuPy 首次调用可能花数秒建立 CUDA context，并会即时编译和缓存核。小尺寸
  单次调用可能因此慢于 CPU，不能只测一次冷启动。
* 框架间若需要互操作，CuPy、PyTorch 和 JAX 可以通过 DLPack 交换设备数组。
  这能避免设备内的额外复制，但不能让 CPU SciPy 接受 GPU 数组，也不能消除
  最终 artifact 的主机边界。[CuPy DLPack][cupy-interop]

## 显存估算

polar projected basis 的单阶稠密矩阵元素数为

\[
N_{\mathrm{dense}}
=n_\theta(r_{\max}+1)n_c,
\]

其中默认 `radial_step=2` 且 `rmax` 可整除时，
\(n_c=r_{\max}/2+1\)。取 `n_theta=180`：

| `rmax` | 单阶形状 `(rows, centers)` | `float32` | `float64` |
| ---: | ---: | ---: | ---: |
| 256 | `(46,260, 129)` | 22.8 MiB | 45.5 MiB |
| 512 | `(92,340, 257)` | 90.5 MiB | 181.1 MiB |
| 1024 | `(184,500, 513)` | 361.1 MiB | 722.1 MiB |

这些数字尚未包含积分临时量、多个 Legendre 阶、CSR 工作区和内存池缓存。GPU
版本必须保留 tile 或 chunk 机制。CuPy 默认使用设备和 pinned host 内存池，
池会缓存已分配块，因此进程观测到的显存不会在数组离开作用域后立即下降。
[CuPy 内存管理][cupy-memory]

## JAX、PyTorch 与 Numba CUDA 的比较

### Apple M1 与 Metal

当前开发机是 Apple M1，具有 8 核 Metal GPU 和 16 GB 统一内存。CuPy 的稳定
安装路线面向 NVIDIA CUDA，ROCm 支持仍属实验性质，不能用于 Apple GPU。
[CuPy 安装与支持平台][cupy-install]

Apple 官方把 JAX Metal 插件标为实验功能，并明确列出 `np.float64` 为不支持
的数据类型。PyTorch 官方提供 MPS 后端，也支持开发者添加自定义 Metal 核，
但 PyTorch 上游测试也明确标注 MPS 不支持 `torch.float64`。因此本机可以做
`float32` GPU 原型；本项目默认 `float64`，不能把这条路线作为保持默认精度
语义的生产后端。[Apple JAX Metal][apple-jax-metal]
[Apple PyTorch Metal][apple-pytorch-metal]
[PyTorch MPS float64 限制][pytorch-mps-float64]

此外，当前 CPU `float32` 投影仍使用 `float64` 计算 cutoff radius 和积分端点。
如果 M1 GPU 核全部采用 `float32`，端点附近会出现额外差异，必须通过端到端
误差和反演条件数测试决定是否接受。

### CuPy

优点是 NumPy 语义接近、现成 CSR 和 SVD、可用 RawKernel 写精确融合核，且与
当前依赖栈最接近。主要缺口是 `eval_legendre`、新式 `csr_array` 和 SciPy
artifact I/O。CuPy 稳定版的 ROCm 构建仍不支持 `cupyx.scipy.sparse`，所以这条
完整路线应明确标为 CUDA 后端。[CuPy 安装与 ROCm 限制][cupy-install]

### PyTorch

PyTorch 提供 `torch.special.legendre_polynomial_p`、CUDA SVD 和 CSR 稀疏矩阵。
因此它在现成 Legendre 算子上比 CuPy 完整。
[PyTorch Legendre][torch-legendre] [PyTorch CUDA SVD][torch-svd]
[PyTorch CSR][torch-csr]

限制在于当前包没有 PyTorch 依赖或张量抽象，迁移会引入较大的类型和部署面。
PyTorch 官方仍将 sparse `matmul` 支持标为 beta，并说明部分 layout、dtype、device
组合可能不支持。[PyTorch sparse matmul][torch-matmul] `torch.compile` 默认先按
静态形状编译；尺寸变化可能触发重编译，动态形状也可能因数据相关控制流产生
graph break 或进一步特化。[PyTorch compile][torch-compile]

PyTorch 适合作为第二个原型，尤其可用于验证官方 Legendre GPU 算子的精度和
性能。对当前项目而言，它不是最小改动路径。

### JAX

JAX 适合静态形状的稠密数组程序，但当前投影核按数据值决定 `u_max`、有效中心
和积分长度。JAX 官方要求 `jax.jit` 中的中间数组和输出具有静态形状，数据相关
布尔索引会产生 `NonConcreteBooleanIndexError`。
[JAX 动态形状限制][jax-dynamic-shapes]

可行改写是统一填充到全局最大视线长度，再用 mask 消除超出各端点的项，或写
Pallas 自定义核。前者会增加大量无效计算与显存，后者的改造规模接近 CUDA
自定义核。JAX 默认禁止创建 64 位数组，若要保留本项目默认 `float64`，必须在
程序启动阶段启用 `jax_enable_x64`。[JAX 64 位配置][jax-x64]

JAX sparse 官方将其标为实验性参考实现，不建议用于性能关键应用，而且该模块
不再积极开发。[JAX sparse 状态][jax-sparse] 因此 JAX 不适合作为第一条迁移
路径。

### Numba CUDA

Numba CUDA 可以直接把 `(point, center, order)` 积分写成自定义 SIMT 核，也能
接受实现 CUDA Array Interface 的 CuPy 数组。
[Numba CUDA 核 API][numba-kernel-api]

但 Numba 内置 CUDA target 已弃用，功能开发已转移到 NVIDIA `numba-cuda`。
当前 Numba CUDA 项目又进入维护模式，新功能转向 Numba CUDA MLIR。
[Numba 内置 target 弃用][numba-deprecation]
[Numba CUDA 维护状态][numba-maintenance] 官方还说明 CUDA 核内不允许会分配
内存的 NumPy API，主机 NumPy 数组直接作为核参数会隐式往返复制且效率低。
[Numba CUDA 支持范围][numba-supported]

它可以用于专用核，但从新项目依赖和长期维护看，不优先于 CuPy RawKernel。

## 数值一致性风险

GPU 实现需要逐项保持以下语义：

* 截断条件是 `radius_prime < cutoff_radius`，边界相等时输出零。
* 规则视线网格不包含 `u_max`，随后追加精确端点，并单独计算最后一个部分区间。
* 当前 `float32` 路径仍先把中心转成 `float64` 计算 cutoff radius 和 endpoints。
  若 GPU 核全部改为 `float32`，结果会改变。
* Legendre 算法、梯形和、中心归约的运算顺序会改变。GPU 与 CPU 不应要求按位
  相等，应按 dtype、阶数和积分长度定义误差阈值。
* CuPy、PyTorch 和 JAX 的 SVD 可能选择不同驱动，奇异向量本身还有符号不唯一
  性。若以后迁移 factorize，应比较重构与残差，不应只逐元素比较 `u`、`vh`。

## 建议的验证与决策门槛

先做不改变公开 API 的内部原型，并固定以下验证：

1. 对 `float32` 和 `float64` 分别比较 `project_basis_point()`、polar block、
   Cartesian block 和完整 `build_calc_projection()`。
2. 覆盖 \(R'=0\)、`R' == cutoff_radius`、端点恰好为 `projection_step` 整数倍、
   很小的最后部分区间、奇偶 Legendre 阶和项目允许的最大阶。
3. 尺寸至少覆盖 `rmax` 为 128、256、512、1024，`projection_step` 为 0.2、0.1、
   0.05，并同时测单阶和多阶。
4. CPU 基线分别测 `n_jobs=1` 与当前多进程实现。GPU 报告冷启动、暖启动、传输
   和纯核时间，并记录 GPU 型号、显存、CUDA、驱动、CuPy 版本。
5. 对 prepare 报告输出 CSR 的 `nnz`、压缩后传输字节和峰值显存。对前向投影
   报告单组系数与批量系数的交叉点。

若融合的完整前向投影在代表性大尺寸上明显快于当前多进程 CPU，且端到端时间
包含最终设备到主机复制后仍有收益，就可以先发布可选 GPU 前向后端。Projected
basis prepare 只有在包含 CSR 构造和 artifact 主机边界后仍有稳定收益时才应
进入产品路径。

[local-basis]: ../../src/pypbasex/basis.py#L55-L115
[local-projection-kernel]: ../../src/pypbasex/projection.py#L118-L240
[local-prepare]: ../../src/pypbasex/basis_model.py#L578-L640
[local-prepare-parallel]: ../../src/pypbasex/basis_model.py#L642-L744
[local-fitted]: ../../src/pypbasex/forward.py#L24-L68
[local-calc-projection]: ../../src/pypbasex/forward.py#L103-L196
[scipy-array-api]: https://docs.scipy.org/doc/scipy-1.17.0/dev/api-dev/array_api.html
[scipy-special-table]: https://docs.scipy.org/doc/scipy-1.17.0/dev/api-dev/array_api_modules_tables/special.html
[cupy-comparison]: https://docs.cupy.dev/en/stable/reference/comparison.html
[cupy-kernels]: https://docs.cupy.dev/en/stable/reference/kernel.html
[cupy-csr]: https://docs.cupy.dev/en/stable/reference/generated/cupyx.scipy.sparse.csr_matrix.html
[cupy-sparse]: https://docs.cupy.dev/en/stable/reference/scipy_sparse.html
[cupy-basics]: https://docs.cupy.dev/en/stable/user_guide/basic.html
[cupy-asarray]: https://docs.cupy.dev/en/stable/reference/generated/cupy.asarray.html
[cupy-performance]: https://docs.cupy.dev/en/stable/user_guide/performance.html
[cupy-interop]: https://docs.cupy.dev/en/stable/user_guide/interoperability.html
[cupy-memory]: https://docs.cupy.dev/en/stable/user_guide/memory.html
[cupy-install]: https://docs.cupy.dev/en/stable/install.html
[apple-jax-metal]: https://developer.apple.com/metal/jax/
[apple-pytorch-metal]: https://developer.apple.com/metal/pytorch/
[pytorch-mps-float64]: https://github.com/pytorch/pytorch/blob/main/test/test_optim.py
[torch-legendre]: https://docs.pytorch.org/docs/stable/special.html#torch.special.legendre_polynomial_p
[torch-svd]: https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd.html
[torch-csr]: https://docs.pytorch.org/docs/stable/generated/torch.sparse_csr_tensor
[torch-matmul]: https://docs.pytorch.org/docs/stable/generated/torch.matmul.html
[torch-compile]: https://docs.pytorch.org/docs/stable/generated/torch.compile.html
[jax-dynamic-shapes]: https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html#dynamic-shapes
[jax-x64]: https://docs.jax.dev/en/latest/default_dtypes.html
[jax-sparse]: https://docs.jax.dev/en/latest/jax.experimental.sparse.html
[numba-kernel-api]: https://nvidia.github.io/numba-cuda/reference/kernel.html
[numba-deprecation]: https://numba.readthedocs.io/en/stable/cuda/bindings.html
[numba-maintenance]: https://nvidia.github.io/numba-cuda/
[numba-supported]: https://nvidia.github.io/numba-cuda/user/cudapysupported.html
