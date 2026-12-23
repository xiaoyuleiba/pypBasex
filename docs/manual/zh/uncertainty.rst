不确定度传播与数值优化
======================

在固定采样几何、基函数、半径掩码、残差权重与奇异值截断阈值后，pBasex 反演是从探测器像素到各阶径向谐波的确定线性映射。
这一线性结构使得独立像素方差能够解析地传播至任意线性观测量与比值观测量，同时允许在不改变离散反演问题的前提下引入多项代数等价的数值优化。
本章前半部分介绍解析不确定度传播的接口与用法，后半部分给出各项数值优化的数学恒等式、适用条件及浮点等价性说明。

像素不确定度传播
----------------

对于相互独立的原始计数图像，调用 ``transform(variance=True)`` 会以每个非负像素值作为泊松方差估计，并将传播结果写入 ``result.uncertainty``；默认设置 ``variance=False`` 跳过误差传播，此时 ``result.uncertainty`` 为 ``None``。
该选项仅指定统计噪声的传播模型，既不改变拟合得到的谐波系数，也不影响 ``factorize()`` 中的最小二乘残差权重。
在列数为奇数且原点居中的探测器上，逐点协方差传播会对镜像列作解析折叠，与完整探测器计算在双精度浮点舍入误差内等价（详见 :ref:`opt-mirror-covariance`）。

径向区间积分产额与跨半径协方差
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

由于同一探测器像素通常会同时影响多个重建半径，直接将区间内 ``intensity_std`` 的平方相加会遗漏跨半径协方差，从而低估或高估积分产额的不确定度。
对任意与 ``result.harmonics`` 同形的权重数组 :math:`A`，记 :math:`T` 为从展平探测器图像到展平谐波数组的固定线性反演算子，则对应的线性泛函、其在探测器空间中的灵敏度梯度以及与另一线性泛函 :math:`Y_B` 之间的协方差分别为：

.. math::

   Y_A = \sum_{\ell,r} A_{\ell r} H_\ell(r), \qquad
   G_A = T^\mathsf{T}\operatorname{vec}(A), \qquad
   \operatorname{Cov}(Y_A, Y_B) = \sum_i v_i G_{A,i} G_{B,i}.

其中 ``u.adjoint(a)`` 返回探测器坐标下的灵敏度分布 :math:`G_A`，``u.linear_variance(a)`` 返回包含全部跨半径协方差的 :math:`\operatorname{Var}(Y_A)`，``u.linear_covariance(a, b)`` 则返回 :math:`\operatorname{Cov}(Y_A, Y_B)`。
相比之下，``harmonics_cov[:, :, r]`` 仅记录单个半径 :math:`r` 处不同阶次之间的协方差。

以下 :download:`示例脚本 <../_shared/uncertainty.py>` 构造一幅以 ``(10, 10)`` 为中心的 21 × 21 原始计数图像，拟合 0 至 4 阶勒让德谐波，并计算半径 4 至 8 px 区间（切片 ``4:9``）的积分产额及其跨半径传播标准差：

.. literalinclude:: ../_shared/uncertainty.py
   :language: python

运行该脚本可得到如下参考输出：

.. code-block:: text

   Yield [4, 8] px = 266246.1, SD = 648.8
   Q(6) = -0.03759, SD = 0.02406

带符号数据与外部方差（背景扣除）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``variance=True`` 仅适用于独立的非负原始泊松计数。
对于经背景扣除、曝光归一化、差分处理或服从高斯噪声的带符号图像，可使用 ``variance=False`` 求取名义反演结果，再借助 :py:meth:`pypbasex.PBasexResult.adjoint` 提取目标线性统计量在探测器像素空间中的梯度 :math:`g = T^\mathsf{T}w`，在外部按任意已知探测器协方差矩阵 :math:`C_x` 进行传播：

.. math::

   \operatorname{Var}(g^\mathsf{T}x) = g^\mathsf{T} C_x g, \qquad
   C_{S - aB} = C_S + a^2 C_B \quad (S \perp B,\ a = \mathrm{const}).

对于独立的配对偏振曝光，建议优先使用 :py:func:`pypbasex.tools.pecd.paired_process` 处理，而非先在探测器空间直接作差。

下面的 :download:`背景扣除示例 <../examples/background.py>` 取固定曝光比例 :math:`a = 0.5`，对含负值的差分图像 :math:`S - aB` 执行反演，并按 1 px 步长累加半径 2 至 5 px 的产额。
假定信号与背景两次曝光相互独立且各像素统计独立，逐像素加权求和自然计入了不同重建半径之间的相关性；若已知其他逐像素方差图，可将 ``pixel_variance`` 替换为按探测器行列排列的对应数组。
在未启用内置误差传播时调用 ``result.adjoint(weights)``，须确保原 ``model`` 实例仍在内存中。

.. literalinclude:: ../examples/background.py
   :language: python

预期输出如下：

.. code-block:: text

   Yield [2, 5] px = 227.595300, SD = 74.157782

归一化谐波组合与低信噪比处理
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

针对单幅图像的归一化线性组合，``result.normalized_combination()`` 接受从已拟合勒让德阶次到实数权重的映射，并在各半径处返回比值及其一阶近似标准差。
上述泊松示例计算的物理量为：

.. math::

   Q(r) = \frac{2 H_1(r) - H_3(r) / 2}{H_0(r)}.

计算该组合要求拟合同时包含 0 阶及字典中指定的全部阶次。
在 ``beta_valid`` 为 ``False`` 的半径处，比值与标准差均为 ``NaN``；可结合 ``beta_snr`` 按实际分析需要设定信噪比阈值。
在低信噪比区域，一阶比值近似可能低估真实不确定度，此时建议通过重复模拟曝光并执行完整反演来检验置信区间的覆盖率。

处理配对 PECD 数据时，应先对未经归一化的奇数阶谐波作差、对各向同性谐波求和后再求比值，而不应组合单幅图像的比值（详见 :ref:`example-pecd`）。
若两种螺旋度曝光共用同一背景测量，应保持采集块的配对关系进行重采样，并在每次重复中重新执行背景扣除。
不确定度数组结构与有效性掩码的完整定义请参阅 :doc:`api-result`。

连续扫描中的协方差核缓存
~~~~~~~~~~~~~~~~~~~~~~~~

设输出半径数为 :math:`R`，拟合阶数为 :math:`L`，经镜像折叠后的有效像素数为 :math:`P`。
在连续反演多帧同几何图像时，模型可缓存由探测器灵敏度两两乘积构成的紧凑协方差核，并在每帧反演时直接与新图像的像素方差缩并。
该协方差核占用的内存大小为：

.. math::

   M = 8 R P \frac{L(L + 1)}{2}\ \mathrm{bytes}.

如需启用缓存，须在每次调用 ``transform()`` 时传入内存上限 ``variance_cache_bytes``\ （单位为字节）。
当预算为 0 或不足以容纳该核时，单次调用自动回退至流式计算，且不会释放已有的缓存核；当预算充足且 ``rcond`` 发生变化时，模型会按新阈值重建缓存核。
调用 ``model.clear_variance_cache()`` 可显式释放协方差核，同时保留复用的采样插值算子。
除协方差核本身外，采样插值算子、SVD 因子、结果对象及临时工作数组仍需占用额外内存。

数值优化与浮点等价性
--------------------

为降低大尺寸探测器上的重复数值求积、矩阵分解与协方差计算开销，pypBasex 在 ``float64`` 精度下引入了四项代数等价的数值重构：极坐标基组准备中的移位径向矩共享、极坐标角向 QR 压缩、直接正向投影中的等半径复用，以及逐点协方差传播中的镜像列折叠。

这四项优化均在同一离散网格上求解与直接计算在精确算术下完全等价的问题，既不引入额外的径向插值，也不改变求积节点与截断区间。
由于有限求和次序、正交变换及插值坐标求值次序的差异，优化路径与直接路径的结果之间可能存在浮点舍入量级的微小偏差（在 ``float64`` 下通常为 :math:`10^{-14}` 至 :math:`10^{-12}`）。
下文逐一给出这四项优化的数学恒等式、启用条件与数值边界。

.. _opt-polar-moments:

极坐标投影中的移位径向矩共享
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

对于 0 至 4 阶勒让德多项式，若逐阶独立计算投影基函数，会在视线方向上重复求值相同的三维半径与高斯核。
在默认参数 ``prepare(acceleration=True)`` 下，只要满足 ``sampling="polar"``、``n_theta >= 16`` 且所有请求阶数均在 0 至 4 之间，pypBasex 便自动启用移位径向矩共享路径；其余情形（笛卡尔采样、角度数少于 16、包含高于 4 阶的项或显式设置 ``acceleration=False``）则使用常规逐阶求积路径。
由于已准备的基组会缓存计算结果，对比两条路径时需构造两个独立的基组实例：

.. code-block:: python

   from pypbasex import PBasexBasis

   options = dict(
       image_shape=(101, 101),
       sampling="polar",
       n_theta=180,
       legendre_orders=[0, 1, 2, 3, 4],
   )
   accelerated = PBasexBasis(**options).prepare(acceleration=True)
   standard = PBasexBasis(**options).prepare(acceleration=False)

沿用 :doc:`principle` 的记号，设 :math:`w` 为视线坐标，:math:`c = \cos\theta` 为探测器方向余弦，:math:`W_k` 为径向中心 :math:`R_k` 在探测器半径 :math:`\rho` 处的有限视线截断长度：

.. math::

   r = \sqrt{\rho^2 + w^2}, \qquad a = \rho / r, \qquad
   Q_{\ell k}(\rho, \theta) = 2 \int_0^{W_k} G_k(r)\, P_\ell(a c)\,\mathrm{d}w,

其中在 :math:`r = 0` 处约定 :math:`a = 0`。
需要指出的是，一般极角下的投影不能简单通过将单一轴向投影乘以 :math:`P_\ell(c)` 得到，因为 :math:`a` 随视线坐标 :math:`w` 递减。
例如在 :math:`c = 1/\sqrt{3}` 处有 :math:`P_2(c) = 0`，但对一切 :math:`w > 0` 均有 :math:`P_2(a c) = (a^2 - 1)/2 < 0`，因此真实的二阶投影严格为负。

为此，令 :math:`t = c^2` 与 :math:`q = a^2 - 1`\ （在 :math:`a \approx 1` 时直接对小量 :math:`q` 积分可避免相近大数相减造成的有效数字损失），定义五个与极角无关的移位径向矩（略去下标 :math:`\rho, k`）：

.. math::

   \begin{pmatrix} S_0 \\ S_1 \\ S_2 \\ S_3 \\ S_4 \end{pmatrix}
   = 2 \int_0^{W_k} G_k(r)
   \begin{pmatrix} 1 \\ a \\ q \\ a q \\ q^2 \end{pmatrix}\,\mathrm{d}w.

将 :math:`a^2 = 1 + q` 代入各阶勒让德多项式并逐项积分，即可由同一组径向矩在任意极角处恢复全部五阶投影：

.. math::

   \begin{aligned}
   Q_0 &= S_0, \qquad Q_1 = c S_1, \\
   Q_2 &= P_2(c) S_0 + \tfrac{3}{2} t S_2, \\
   Q_3 &= P_3(c) S_1 + \tfrac{5}{2} c t S_3, \\
   Q_4 &= P_4(c) S_0 + \frac{35 t^2 - 15 t}{4} S_2 + \frac{35}{8} t^2 S_4.
   \end{aligned}

由于复合梯形求积满足线性性，上述多项式恒等式在相同的等距节点、截断长度 :math:`W_k` 以及末尾部分子区间上对离散求积和严格成立。
仅拟合偶数阶时只需计算 :math:`S_0, S_2, S_4`，仅拟合奇数阶时只需计算 :math:`S_1, S_3`。
与 ``acceleration=False`` 相比，数值差异仅来自浮点求和次序（以及 ``n_jobs`` 并行归约次序），通常处于 :math:`10^{-14}` 至 :math:`10^{-13}` 量级，不改变由 ``projection_step`` 与 ``projection_cutoff`` 决定的求积离散误差。

.. _opt-polar-qr:

极坐标角向 QR 压缩
~~~~~~~~~~~~~~~~~~

在移位径向矩展开中，0 至 4 阶投影对方向余弦 :math:`c = \cos\theta` 的依赖完全落入低维多项式子空间。
在首次调用 ``prepare(compressed=True)`` 时（要求启用加速极坐标采样、``n_theta >= 16`` 且所有请求阶数均在 0 至 4 之间），pypBasex 利用薄 QR 分解对该角向基作正交归一化，从而大幅缩减设计矩阵与 SVD 分解的行数。

设参与拟合的半径数为 :math:`R`，采样角度数为 :math:`T`，独立角向模式数为 :math:`q`，基函数总系数数为 :math:`C`。
以角度为外层索引，对角向多项式矩阵作薄 QR 分解得到列正交矩阵 :math:`Q \in \mathbb{R}^{T \times q}`\ （满足 :math:`Q^\mathsf{T}Q = I_q`），并构造正交张量算子 :math:`U = Q \otimes I_R`，则原设计矩阵满足精确分解 :math:`A_{TR \times C} = U\widetilde{A}_{qR \times C}`。
由正交投影的勾股分解可得：

.. math::

   \|Ax - y\|_2^2 = \|\widetilde{A}x - U^\mathsf{T}y\|_2^2
   + \|(I - UU^\mathsf{T})y\|_2^2.

由于第二项与待求系数 :math:`x` 无关，压缩后的最小二乘问题与原始问题具有完全相同的解集与最小范数解。
仅随半径变化的残差权重与角向投影算子可交换，因此可在压缩空间中保持等价；若传入随角度变化的权重，``factorize()`` 会自动展开至原始采样行再施加权重。
执行奇异值截断时，机器精度秩下限仍沿用压缩前的原始矩阵维度，以确保在浮点舍入误差范围内保留相同的奇异方向。
将压缩基组或模型写入磁盘时，``save()`` 会自动展开为原始采样行以保证持久化表示的统一性；重新加载后保持展开形式，若需继续使用角向压缩可重新准备压缩基组。

.. _opt-project-radii:

正向投影中的等半径复用
~~~~~~~~~~~~~~~~~~~~~~

当 :py:meth:`pypbasex.PBasex.project_cartesian` 在完整笛卡尔探测器网格上计算拟合分布的正向投影时，基函数系数 :math:`C_{\ell k}` 已经确定。
笛卡尔模型直接复用原生半幅拟合图像并作水平镜像（非整数镜像列作线性插值；如需对非整数镜像执行直接积分，可调用 :py:meth:`pypbasex.PBasex.project`）。
对于极坐标模型，在默认的直接积分模式（``use_fitting=False``）下，只要 ``rmax`` 圆内至少包含 64 个像素且所有拟合阶数均在 0 至 4 之间，``project_cartesian()`` 会按相同半径对像素分组，先对径向中心求和再施加各像素的角向权重，避免逐像素重复求积。

对像素行列索引 :math:`(i, j)` 与原点 :math:`(i_0, j_0)`，探测器坐标为 :math:`x = j - j_0`、:math:`y = i_0 - i`、:math:`\rho = \sqrt{x^2 + y^2}`，方向余弦为 :math:`c = y / \rho`\ （:math:`\rho = 0` 时取 :math:`c = 0`）。
例如 :math:`(3, 4)`、:math:`(4, 3)` 与 :math:`(3, -4)` 具有完全相同的半径 :math:`\rho = 5`，而带符号方向余弦分别为 :math:`4/5`、:math:`3/5` 与 :math:`-4/5`；保留 :math:`c` 的符号可严格维持奇数阶项的奇偶性。
圆内像素严格按照 ``float64`` 半径 :math:`\rho` 的精确相等性分组，不作任何半径舍入或插值，得到互异半径 :math:`u_s` 与分组索引 :math:`\rho_p = u_{s(p)}`。

记移位矩 :math:`S_{nk}` 在 :math:`Q_{\ell k}` 展开中的角向权重为 :math:`A_{\ell n}(c)`\ （与径向中心 :math:`k` 无关），交换有限求和次序即可得：

.. math::

   \begin{aligned}
   I_p &= \sum_\ell \sum_k C_{\ell k}
          \sum_{n \in N_\ell} A_{\ell n}(c_p)\, S_{nk}(\rho_p)
        = \sum_\ell \sum_{n \in N_\ell}
          A_{\ell n}(c_p)\, D_{\ell n}\bigl(u_{s(p)}\bigr), \\
   D_{\ell n}(u_s) &= \sum_k C_{\ell k}\, S_{nk}(u_s),
   \end{aligned}

其中 :math:`N_\ell = \{\ell - 2j \mid j = 0, \ldots, \lfloor \ell / 2 \rfloor\}`。
每个径向中心均保留原有的梯形求积节点、截断长度与末尾部分子区间。
包含高于 4 阶的项或圆内像素数较少时自动回退至逐像素直接求积，``rmax`` 之外的像素置零。
交换对 :math:`k` 与 :math:`n` 的求和次序在精确算术下完全等价，相对逐像素直接求积仅引入浮点舍入级别的微小差异（通常 :math:`\lesssim 10^{-12}`）。

此外，极坐标模型还提供 ``use_fitting=True`` 的快速预览选项：该模式从 ``result.fitted_input`` 在整数半径处提取勒让德展开系数，再沿半径作三次样条插值。
由于其在非整数半径处属于近似插值，仅适合快速目视检查，定量评估残差时应使用默认的直接积分模式。

.. _opt-mirror-covariance:

镜像列的协方差折叠
~~~~~~~~~~~~~~~~~~

在固定几何、基组、掩码、权重与奇异值截断后，展平的探测器图像 :math:`X` 到半径 :math:`r` 处各阶谐波 :math:`H(r)` 的映射为线性算子 :math:`T_r`。
记像素单位向量为 :math:`e_p`，灵敏度向量为 :math:`g_p(r) = T_r e_p`，独立像素方差为 :math:`v_p`，则同半径协方差矩阵为：

.. math::

   H(r) = T_r X, \qquad
   C(r) = T_r \operatorname{diag}(v) T_r^{\mathsf{T}}
        = \sum_p v_p\, g_p(r) g_p(r)^{\mathsf{T}}.

当探测器列数为奇数 :math:`2m + 1`\ （:math:`m \ge 1`）且原点列坐标严格为 :math:`m`\ （原点行坐标可为小数）时，左右镜像平均使映射在水平反射 :math:`(RX)_{i,j} = X_{i, 2m - j}` 下保持不变。
记 :math:`B_r` 为对左右平均后图像的采样与拟合算子，由 :math:`R^2 = I` 可得：

.. math::

   T_r = B_r \frac{I + R}{2}, \qquad T_r R = T_r, \qquad
   g_{i, m - d}(r) = g_{i, m + d}(r).

由于水平反射不改变行坐标，上述等式对偶数阶与奇数阶勒让德项均严格成立。
令 :math:`u_{id} = g_{i, m + d}(r)`，即便左右两侧的像素计数或方差不同，同半径协方差仍可精确折叠至探测器的右半侧计算：

.. math::

   C(r) = \sum_i \left[
      v_{i, m}\, u_{i0} u_{i0}^{\mathsf{T}}
      + \sum_{d=1}^{m} (v_{i, m - d} + v_{i, m + d})\, u_{id} u_{id}^{\mathsf{T}}
   \right].

因为平均因子 :math:`1/2` 已包含在灵敏度 :math:`u_{id}` 中，每对镜像像素的独立方差直接相加，中轴列仅计入一次。

为保证沿行的三次 B 样条预滤波 :math:`F` 的伴随算子满足精确等价性，注意其逆滤波 :math:`A = F^{-1}` 在内部点的系数为 :math:`(1, 4, 1)/6`，在镜像端点处向内为 :math:`(4, 2)/6`。
将两端点行乘以 :math:`1/2` 可使 :math:`A` 对称，即对 :math:`D = \operatorname{diag}(1/2, 1, \ldots, 1, 1/2)` 有：

.. math::

   A^{\mathsf{T}} D = D A \quad \Longrightarrow \quad F^{\mathsf{T}} = D F D^{-1}.

在左右对称的行上，中轴列 :math:`m` 的左右邻点相等，其内部模板自然退化为半行 :math:`m, \ldots, 2m` 上的镜像端点模板。
对折叠后的半行施加转置滤波时，新端点 :math:`m` 会由 :math:`D^{-1}` 引入额外的输入因子 2，并由 :math:`D` 引入输出因子 :math:`1/2`，pypBasex 在滤波前后对此予以解析抵消。

对于偶数宽度探测器、单列探测器、原点列偏离中轴的配置，以及所有全探测器查询（``adjoint()``、``linear_variance()`` 与 ``linear_covariance()``），均采用未折叠的完整探测器算子。
由于镜像插值坐标在 ``float64`` 下的舍入可能存在微小差别，折叠路径与完整路径的协方差在机器精度量级上可能略有差异（归一化差异约 :math:`10^{-14}`），远小于统计计数不确定度。

与原始 pBasex 参数的对应关系
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

与 García、Nahon 和 Powis（2004）原始文献中的径向高斯基函数 :math:`\exp[-(r - R_k)^2 / \sigma]` 相比，pypBasex 使用半高全宽 ``fwhm`` 参数化，二者的精确换算关系为：

.. math::

   \mathrm{FWHM} = 2\sqrt{\sigma \ln 2}.

在相同的采样网格、有限投影截断、求积步长及奇异值截断规则下，极坐标路径与直接离散化求解同一反演问题；由于 ``result.intensity`` 按全立体角计入 :math:`4\pi r^2` 因子，与峰值归一化谱对照时应在统一归一化口径下进行比较。
