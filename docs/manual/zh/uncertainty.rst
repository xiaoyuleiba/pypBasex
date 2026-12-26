不确定度传播与精确数值重构
============================

当采样几何、基函数、半径掩码、残差权重及奇异值截断阈值固定后，pBasex 反演便是从探测器像素到各阶径向谐波的确定线性映射。
这一线性结构具有两方面的重要价值：一方面可将独立的像素方差解析传播至任意线性观测量或比值观测量，另一方面允许在不改变离散反演问题的前提下引入代数等价的数值重构以降低计算开销。
本章前半部分介绍解析不确定度传播，后半部分给出四项精确数值重构及其与原版 pBasex 参数的对应关系。

像素不确定度传播
----------------

对于独立的原始泊松计数图像，在保持原 ``model`` 存活的前提下调用 ``u = result.compute_uncertainty(block_size=1)``；``block_size`` 指定每批处理的半径数，并返回独立的 :py:class:`~pypbasex.uncertainty.Uncertainty` 误差报告，既不改变名义拟合结果，也不影响最小二乘残差权重。
在列数为奇数且原点列居中的探测器上，逐点协方差传播会对镜像列作解析折叠（详见 :ref:`opt-mirror-covariance`）。

径向区间积分产额与跨半径协方差
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

由于单个探测器像素同时贡献于多个重建半径，直接将区间内 ``intensity_std`` 的平方相加会遗漏跨半径协方差。
对任意与 ``result.harmonics`` 同形的权重数组 :math:`A`，记 :math:`T` 为从展平探测器图像到展平谐波数组的固定线性算子，则对应的线性观测量、探测器空间灵敏度梯度以及与另一线性观测量 :math:`Y_B` 的协方差分别为：

.. math::

   Y_A = \sum_{\ell,r} A_{\ell r} H_\ell(r), \qquad
   G_A = T^\mathsf{T}\operatorname{vec}(A), \qquad
   \operatorname{Cov}(Y_A, Y_B) = \sum_i v_i G_{A,i} G_{B,i}.

在误差报告 ``u`` 上，``u.adjoint(a)`` 返回探测器空间灵敏度分布 :math:`G_A`，``u.linear_variance(a)`` 计算包含全部跨半径协方差的 :math:`\operatorname{Var}(Y_A)`，``u.linear_covariance(a, b)`` 计算 :math:`\operatorname{Cov}(Y_A, Y_B)`。
相比之下，``harmonics_cov[:, :, r]`` 仅记录单个半径 :math:`r` 处的阶间协方差。

下例模拟一幅以 ``(10, 10)`` 为中心的 21 × 21 原始计数图像，拟合 0 至 4 阶勒让德谐波，在计入全部跨半径协方差的情况下积分半径 4 至 8 px（切片 ``4:9``）的径向产额，并计算半径 6 px 处的归一化谐波组合：

.. literalinclude:: ../_shared/uncertainty.py
   :language: python

输出：

.. code-block:: text

   Yield [4, 8] px = 266246.1, SD = 648.8
   Q(6) = -0.03759, SD = 0.02406

带符号数据与外部方差（背景扣除）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``result.compute_uncertainty()`` 仅适用于独立的非负原始泊松计数。
对于经背景扣除、归一化、差分或含高斯噪声的带符号图像，可使用 ``model.transform(image)`` 执行名义反演，在保持原 ``model`` 存活的前提下通过 :py:meth:`pypbasex.PBasexResult.adjoint` 提取目标线性统计量在探测器像素空间的梯度 :math:`g = T^\mathsf{T}w`，再按任意已知探测器协方差矩阵 :math:`C_x` 在外部传播方差：

.. math::

   \operatorname{Var}(g^\mathsf{T}x) = g^\mathsf{T} C_x g, \qquad
   C_{S - aB} = C_S + a^2 C_B \quad (S \perp B,\ a = \mathrm{const}).

处理独立的配对螺旋度曝光时，建议优先使用 :py:func:`pypbasex.tools.pecd.paired_process`，而非先在探测器空间直接作差。

下面的背景扣除示例取固定曝光比例 :math:`a = 0.5`，对含负值的差分图像 :math:`S - aB` 执行反演，并累加半径 2 至 5 px 的径向产额。
假设两次曝光相互独立且各像素统计独立，像素空间加权求和自然包含全部重建半径间的相关性；若采用其他对角方差模型，只需将 ``pixel_variance`` 替换为对应探测器形状的方差数组：

.. literalinclude:: ../examples/background.py
   :language: python

输出：

.. code-block:: text

   Yield [2, 5] px = 227.595300, SD = 74.157782

归一化谐波组合与低信噪比处理
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

针对单幅图像的归一化线性组合，``u.normalized_combination()`` 接受从已拟合勒让德阶次到实数权重的字典，在各半径处返回比值及其一阶近似标准差。
在前述计数示例中，该函数计算的是：

.. math::

   Q(r) = \frac{2 H_1(r) - H_3(r) / 2}{H_0(r)}.

拟合须同时包含 0 阶及字典中指定的全部阶次。
在 ``beta_valid`` 为 ``False`` 的半径处，比值与标准差均为 ``NaN``；可结合 ``beta_snr`` 按分析需求设定信噪比阈值。
在低信噪比区域，一阶比值近似可能低估不确定度，建议通过重复模拟曝光并执行完整反演来检验区间覆盖率。

处理配对 PECD 数据时，应先对未经归一化的奇数阶谐波作差、对各向同性谐波求和后再求比值，而不应组合单幅图像的比值（详见 :ref:`example-pecd`）。
若两种螺旋度曝光共用同一背景测量，应将配对采集块一并重采样，并在每次重复中重新执行背景扣除。
不确定度数组与有效性掩码的完整定义请参阅 :doc:`api-result`。

精确数值重构
------------

为消除大尺寸探测器上的重复求积、矩阵分解与灵敏度计算，pypBasex 在 ``float64`` 精度下采用四项代数等价的数值重构：极坐标基组准备中的移位径向矩共享、极坐标角向 QR 压缩、直接正向投影中的等半径复用，以及逐点协方差传播中的镜像列折叠。
这四项重构均在同一离散网格上求解完全相同的离散反演问题，不引入额外径向近似，也不改变求积节点或截断区间。

.. _opt-polar-moments:

极坐标投影中的移位径向矩共享
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

若对 0 至 4 阶勒让德多项式逐阶独立求积，会在视线方向上重复计算相同的三维半径与径向高斯值。
在默认参数 ``prepare(acceleration=True)`` 下，只要满足 ``sampling="polar"``、``n_theta >= 16`` 且所有请求阶数均在 0 至 4 之间，pypBasex 即共享移位径向矩；笛卡尔采样、角度数少于 16、包含高于 4 阶的项或设置 ``acceleration=False`` 时则使用逐阶求积。
如需对比两种路径，可分别准备两个独立的基组实例：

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
由于 :math:`a` 沿视线方向递减，一般极角下的投影不能简单由轴向投影乘以 :math:`P_\ell(c)` 得到：例如在 :math:`c = 1/\sqrt{3}` 处有 :math:`P_2(c) = 0`，但对一切 :math:`w > 0` 均有 :math:`P_2(a c) = (a^2 - 1)/2 < 0`，真实的二阶投影严格为负。

令 :math:`t = c^2` 与 :math:`q = a^2 - 1`\ （直接对 :math:`q` 积分可在 :math:`a \approx 1` 附近保持精度），定义五个与极角无关的移位径向矩（略去下标 :math:`\rho, k`）：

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

由复合梯形求积的线性性可知，上述恒等式在相同的等距节点、截断长度 :math:`W_k` 与末尾部分子区间上对离散求积和严格成立。
仅拟合偶数阶时只需计算 :math:`S_0, S_2, S_4`，仅拟合奇数阶时只需计算 :math:`S_1, S_3`。

.. _opt-polar-qr:

极坐标角向 QR 压缩
~~~~~~~~~~~~~~~~~~

在上述移位径向矩展开中，0 至 4 阶投影对 :math:`c = \cos\theta` 的依赖完全落入低维多项式子空间。
在默认参数 ``prepare(compressed="auto")`` 下，启用加速且满足 ``n_theta >= 16``、阶数在 0 至 4 之间的极坐标基组会利用薄 QR 分解将该角向基正交归一化，从而大幅缩减设计矩阵与 SVD 分解的行数。

设参与拟合的半径数为 :math:`R`，采样角度数为 :math:`T`，独立角向模式数为 :math:`q`，基函数系数总数为 :math:`C`。
以角度为外层索引，对角向多项式矩阵作薄 QR 分解得到列正交矩阵 :math:`Q \in \mathbb{R}^{T \times q}`\ （满足 :math:`Q^\mathsf{T}Q = I_q`），并构造正交算子 :math:`U = Q \otimes I_R`，则设计矩阵满足分解 :math:`A_{TR \times C} = U\widetilde{A}_{qR \times C}`，由正交性可得：

.. math::

   \|Ax - y\|_2^2 = \|\widetilde{A}x - U^\mathsf{T}y\|_2^2
   + \|(I - UU^\mathsf{T})y\|_2^2.

由于第二项与待求系数 :math:`x` 无关，压缩后的最小二乘问题保持与原问题完全一致的解集与最小范数解。
仅随半径变化的残差权重与角向投影可交换，因此可在压缩空间中直接求解；若传入随角度变化的权重，``factorize()`` 会自动展开至原生采样行再施加权重。
奇异值截断沿用压缩前的原始矩阵维度计算数值秩下限，以确保保留相同的奇异模式。
保存极坐标基组与模型时会一并保留该压缩表示。

.. _opt-project-radii:

正向投影中的等半径复用
~~~~~~~~~~~~~~~~~~~~~~

当 :py:meth:`pypbasex.PBasex.project` 在笛卡尔探测器网格（``mode="cartesian"``）上计算拟合分布的正向投影时，基函数系数 :math:`C_{\ell k}` 已完全确定。
对具有精确水平镜像（即 ``2 * origin[1]`` 为整数）的笛卡尔模型，直接将右半拟合图像作水平镜像；若镜像列为非整数，默认 ``use_fitting=False`` 执行直接积分，``use_fitting=True`` 则对原生拟合值作线性插值。
对于极坐标模型，在默认直接积分模式（``use_fitting=False``）下，只要 ``rmax`` 圆内至少包含 64 个像素且拟合阶数均在 0 至 4 之间，``project()`` 会将具有精确相同半径的像素分组，先对径向中心求和再施加各像素的角向权重。

对像素索引 :math:`(i, j)` 与原点 :math:`(i_0, j_0)`，探测器坐标为 :math:`x = j - j_0`、:math:`y = i_0 - i`、:math:`\rho = \sqrt{x^2 + y^2}`，方向余弦为 :math:`c = y / \rho`\ （:math:`\rho = 0` 时取 :math:`c = 0`）。
例如 :math:`(3, 4)`、:math:`(4, 3)` 与 :math:`(3, -4)` 共享精确相同的半径 :math:`\rho = 5`，而带符号方向余弦分别为 :math:`4/5`、:math:`3/5` 与 :math:`-4/5`；保留 :math:`c` 的符号可严格维持奇数阶的奇偶性。
按精确半径分组即可得到互异半径 :math:`u_s` 与分组索引 :math:`\rho_p = u_{s(p)}`。

记移位矩 :math:`S_{nk}` 在 :math:`Q_{\ell k}` 展开中的角向权重为 :math:`A_{\ell n}(c)`\ （与中心 :math:`k` 无关），交换有限求和次序可得：

.. math::

   \begin{aligned}
   I_p &= \sum_\ell \sum_k C_{\ell k}
          \sum_{n \in N_\ell} A_{\ell n}(c_p)\, S_{nk}(\rho_p)
        = \sum_\ell \sum_{n \in N_\ell}
          A_{\ell n}(c_p)\, D_{\ell n}\bigl(u_{s(p)}\bigr), \\
   D_{\ell n}(u_s) &= \sum_k C_{\ell k}\, S_{nk}(u_s),
   \end{aligned}

其中 :math:`N_\ell = \{\ell - 2j \mid j = 0, \ldots, \lfloor \ell / 2 \rfloor\}`。
每个径向中心均保留原有的求积节点、截断长度与末尾部分子区间。
包含高于 4 阶的项或圆内像素较少时使用逐像素直接积分，``rmax`` 之外的像素置零。

极坐标模型还支持通过 ``use_fitting=True`` 执行快速预览：先从原生拟合值在整数半径处提取勒让德展开系数，再沿半径作三次样条插值。
由于该模式在非整数半径处采用插值近似，定量评估残差时应使用默认的直接积分模式。

.. _opt-mirror-covariance:

镜像列的协方差折叠
~~~~~~~~~~~~~~~~~~

当几何、基组、掩码、权重与奇异值截断固定时，展平探测器图像 :math:`X` 到半径 :math:`r` 处谐波向量 :math:`H(r)` 的映射为线性算子 :math:`T_r`。
记像素单位向量为 :math:`e_p`，灵敏度向量为 :math:`g_p(r) = T_r e_p`，独立像素方差为 :math:`v_p`，则同半径协方差矩阵为：

.. math::

   H(r) = T_r X, \qquad
   C(r) = T_r \operatorname{diag}(v) T_r^{\mathsf{T}}
        = \sum_p v_p\, g_p(r) g_p(r)^{\mathsf{T}}.

当探测器列数为奇数 :math:`2m + 1`\ （:math:`m \ge 1`）且原点列坐标严格为 :math:`m`\ （原点行坐标可为小数）时，左右镜像平均使算子在水平反射 :math:`(RX)_{i,j} = X_{i, 2m - j}` 下保持不变。
记 :math:`B_r` 为对左右平均后图像的采样与拟合算子，由 :math:`R^2 = I` 可得：

.. math::

   T_r = B_r \frac{I + R}{2}, \qquad T_r R = T_r, \qquad
   g_{i, m - d}(r) = g_{i, m + d}(r).

由于水平反射不改变行索引，该等式对偶数阶与奇数阶勒让德项均严格成立。
令 :math:`u_{id} = g_{i, m + d}(r)`，即使左右两侧像素计数或方差不同，同半径协方差仍可精确折叠至探测器右半侧计算：

.. math::

   C(r) = \sum_i \left[
      v_{i, m}\, u_{i0} u_{i0}^{\mathsf{T}}
      + \sum_{d=1}^{m} (v_{i, m - d} + v_{i, m + d})\, u_{id} u_{id}^{\mathsf{T}}
   \right].

由于平均因子 :math:`1/2` 已包含在 :math:`u_{id}` 中，每对镜像像素的独立方差直接相加，中轴列仅计入一次。

为保证行方向三次 B 样条预滤波 :math:`F` 的伴随算子满足精确等价性，注意其逆滤波 :math:`A = F^{-1}` 的内部模板为 :math:`(1, 4, 1)/6`，镜像端点向内模板为 :math:`(4, 2)/6`。
将两端点行乘以 :math:`1/2` 可使 :math:`A` 对称，即对 :math:`D = \operatorname{diag}(1/2, 1, \ldots, 1, 1/2)` 有：

.. math::

   A^{\mathsf{T}} D = D A \quad \Longrightarrow \quad F^{\mathsf{T}} = D F D^{-1}.

在左右对称的行上，中轴列 :math:`m` 的左右邻点相等，其内部模板自然退化为半行 :math:`m, \ldots, 2m` 上的镜像端点模板。
对折叠后的半行施加转置滤波时，新端点 :math:`m` 会由 :math:`D^{-1}` 引入输入因子 2、由 :math:`D` 引入输出因子 :math:`1/2`，pypBasex 在滤波前后对此作解析抵消。
偶数宽度探测器、单列探测器、原点列偏离中轴的配置，以及所有全探测器线性查询（``adjoint()``、``linear_variance()`` 与 ``linear_covariance()``）均使用未折叠的完整探测器算子。

与原始 pBasex 参数的对应关系
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

与 García、Nahon 和 Powis（2004）原始文献中的径向高斯基函数 :math:`\exp[-(r - R_k)^2 / \sigma]` 相比，pypBasex 使用半高全宽 ``fwhm`` 参数化，二者满足：

.. math::

   \mathrm{FWHM} = 2\sqrt{\sigma \ln 2}.

在匹配的采样网格、有限投影截断、求积步长与奇异值截断规则下，极坐标路径求解同一离散反演问题。
由于 ``result.intensity`` 已包含全立体角因子 :math:`4\pi r^2`，与其他谱结果对比时请在一致的归一化口径下比较。
