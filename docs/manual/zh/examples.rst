示例与数值演练
==============

本章通过合成数据演示 pypBasex 的典型分析流程，依次涵盖普通 VMI 反演与计数不确定度、配对螺旋度 PECD 反演与不等曝光归一化、动能谱综合分析，以及从单个亚像素采样点到完整设计矩阵的逐步数值演练。

.. _example-vmi:

普通 VMI：从图像到径向谱与计数不确定度
--------------------------------------

本示例采用 199 × 199 像素的合成探测器图像，包含中心分别位于 45 px 与 80 px 的两个径向壳层，并叠加 :math:`P_2` 角向各向异性。
输入探测器图像通过独立的 Gauss–Legendre 视线积分生成，与 pypBasex 自身的投影基组相互独立。

.. figure:: ../figures/vmi.svg
   :alt: 六幅子图依次展示探测器图像与采样射线、极坐标采样图、径向曲线与拟合曲线、拟合极坐标图、重建中心切片及径向产额谱。

   **1** 合成探测器图像与四条采样射线；**2** 极坐标采样图（每行对应一条径向曲线）；**3** 从探测器图像提取的径向曲线（实线）与拟合曲线（虚线）；**4** 拟合得到的极坐标图；**5** 重建的中心切片；**6** 恢复的径向产额（实线）与解析参考（虚线）。图 3 横轴为探测器投影半径 :math:`\rho`，图 6 横轴为三维重建半径 :math:`r`。

当物理体系满足前后反射对称时，建议从 ``legendre_orders=[0, 2]`` 开始，仅在实验条件与拟合残差支持时再引入更高偶数阶。
在该无噪声合成算例中，恢复的径向产额与解析参考的相对 L2 误差约为 0.004%（:math:`\|s - s_{\mathrm{ref}}\|_2 / \|s_{\mathrm{ref}}\|_2`）；该数值仅反映无噪声合成检验的结果，不能代表实际实验的不确定度。

核心反演代码
~~~~~~~~~~~~

下方代码摘自可下载的 :download:`完整示例脚本 <../examples/workflows.py>`，演示如何准备一套包含 0 至 3 阶的基组，并分别分解出用于普通 VMI（偶数阶）与 PECD（全阶）的反演模型：

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-analysis
   :end-before: # end-analysis

产额与各向异性的计数不确定度
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

将上述无噪声探测器图像视作逐像素期望计数，抽取一次独立的泊松实现并调用 ``transform(variance=True)`` 进行反演，即可直接从 ``intensity_std`` 与 ``beta_std[0]`` 读取径向产额与二阶各向异性的逐点标准差。

.. figure:: ../figures/vmi-errors.svg
   :alt: 普通 VMI 产额与二阶各向异性的计数不确定度对比图。
   :width: 100%

   两列分别覆盖 45 px 与 80 px 壳层中心前后各 8 px 范围。数据点为单次含噪反演结果并附 :math:`\pm 1\sigma` 误差棒，虚线为解析参考曲线；下排灰线标示零基线，上排产额误差棒小于数据点尺寸。

在 45 px 处，该次抽样给出的径向产额为 :math:`509819 \pm 1570`，二阶各向异性比值为 :math:`0.453 \pm 0.006`\ （解析参考值约 0.450）。
此类逐点误差棒仅反映独立的像素计数涨落，不包含基组近似误差或定心偏差；计算径向区间积分产额的不确定度时须保留跨半径协方差，详见 :doc:`uncertainty`。

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-poisson
   :end-before: # end-poisson

.. _example-pecd:

PECD：配对螺旋度反演与实验检验
------------------------------

分析配对螺旋度测量时，基组必须同时包含偶数阶与奇数阶勒让德项。
在本合成算例中，两幅输入图像具有相同的曝光量与偶数阶结构，分别记作 :math:`h = +1` 与 :math:`h = -1`\ （二者仅为区分标签，不对应具体的 LCP 或 RCP 物理约定；实际实验分析时务必明确记录带符号的对称轴方向与偏振定义）。
在理想螺旋度反转下，三维分布表示为：

.. math::

   F_h(r, u) = H_0(r) + H_2(r) P_2(u)
       + h\left[H_1(r) P_1(u) + H_3(r) P_3(u)\right].

使用同一个已分解模型分别反演两幅图像，将奇数阶谐波作差、各向同性谐波求和。
记两幅图像各自的拟合结果为 :math:`H_\ell^{(\pm)}`，则配对奇数阶系数定义为：

.. math::

   b_\ell(r) =
   \frac{H_\ell^{(+)}(r) - H_\ell^{(-)}(r)}
        {H_0^{(+)}(r) + H_0^{(-)}(r)}, \qquad \ell = 1, 3.

该比值必须由 **未经归一化的谐波之差** 计算，而不应先分别计算单幅图像的比值再作平均。
对有限径向谱带积分时，应先以球壳权重 :math:`r^2\,\mathrm{d}r` 分别积分分子与分母再相除，并对两种螺旋度保持一致的背景扣除与曝光处理。
对于理想全角接收分布，:math:`h = +1` 单螺旋度的归一化前后半球差为 :math:`b_1 / 2 - b_3 / 8`；鉴于文献中百分比 PECD 的定义不尽相同，报告结果时应明确说明观测量定义、归一化方式、符号约定与积分区间。

.. figure:: ../figures/pecd.svg
   :alt: 六幅子图展示两种螺旋度图像、极坐标半差、带符号径向拟合、奇数阶重建切片以及 b1 与 b3 曲线。

   **1–2** 两种螺旋度标签下的探测器图像（共用色标）；**3** 采样后的极坐标半差图；**4** 标注射线处的带符号径向曲线（实线）与拟合曲线（虚线）；**5** 重建的半差中心切片（红色为正，蓝色为负）；**6** 恢复的 :math:`b_1` 与 :math:`b_3`\ （实线，各向同性密度低于峰值 5% 的区域予以遮蔽）及解析参考（虚线）。在 45 px 与 80 px 附近，恢复的 :math:`(b_1, b_3)` 分别约为 :math:`(+0.120, -0.050)` 与 :math:`(-0.080, +0.070)`。

配对螺旋度曝光的计数不确定度
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

对 :math:`h = +1` 与 :math:`h = -1` 两次曝光分别独立抽取泊松计数。
记 :math:`D = H_0^{(+)} + H_0^{(-)}`，并记 :math:`C^{(s)}` 为螺旋度 :math:`s \in \{+1, -1\}` 在半径 :math:`r` 处的 ``harmonics_cov``，则一阶误差传播给出：

.. math::

   \sigma^2(b_\ell) \simeq \frac{1}{D^2}
   \sum_{s=\pm 1}\left(C^{(s)}_{\ell\ell}
   + b_\ell^2 C^{(s)}_{00} - 2s\, b_\ell C^{(s)}_{\ell 0}\right).

.. figure:: ../figures/pecd-errors.svg
   :alt: 配对螺旋度曝光下 b1 与 b3 的计数不确定度对比图。
   :width: 100%

   两列分别覆盖 45 px 与 80 px 壳层中心前后各 8 px 范围。数据点为单次配对反演结果并附 :math:`\pm 1\sigma` 误差棒，虚线为解析参考曲线；同一行共用纵轴范围，灰线标示零基线。

在 45 px 处，该次抽样给出 :math:`b_1 = 0.119 \pm 0.004` 与 :math:`b_3 = -0.055 \pm 0.005`。
公式中的交叉项保留了同一次拟合内奇数阶与各向同性阶之间的协方差；若两次曝光共用同一背景，还需额外计入曝光间的协方差。
当分母 :math:`D` 趋近于零时，一阶比值展开会退化，因此绘图时沿用相同的 5% 强度遮蔽阈值。

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-paired-error
   :end-before: # end-paired-error

曝光量不等时的归一化与 LPECD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

实际测量中左右旋曝光总计数往往不等。
针对两次独立曝光，:py:func:`pypbasex.tools.pecd.paired_process` 会先将两幅原图分别除以各自的全探测器实测总计数 :math:`N_L` 与 :math:`N_R`，再计算半和与半差反演，从而得到归一化后的奇数阶系数与线性 PECD（LPECD）组合：

.. math::

   \beta_\ell = \frac{H_\ell^L / N_L - H_\ell^R / N_R}{H_0^L / N_L + H_0^R / N_R}, \qquad
   \mathrm{LPECD}_{1,3} = 2\beta_1 - \frac{1}{2}\beta_3.

当两幅图像总计数相等时，该定义与未经归一化的比值完全一致；交换左旋与右旋输入会严格反转奇数阶信号符号。
记归一化像素向量为 :math:`p`、总计数为 :math:`N`、归一化谐波协方差为 :math:`C`，内置的一阶误差传播同时计入了曝光总计数涨落以及半和 :math:`A` 与半差 :math:`D` 之间的交叉协方差：

.. math::

   C_p = \frac{\operatorname{diag}(p) - p p^\mathsf{T}}{N}, \qquad
   C_{AD} = \frac{C_L - C_R}{4}.

实验数据检查建议
~~~~~~~~~~~~~~~~

- 保留两种螺旋度的原始采集图像与配对时间块，并基于校准参考或螺旋度求和图像确定共同中心；分别以各幅图像的强度质心作为中心可能人为抵消真实的奇数阶矩。
- 保持上下半球独立，并在模型中显式包含奇数阶勒让德项。
- 核查偶数阶角分布、探测器有效接收范围、偏振纯度及背景稳定性，并在条件允许时与非手性或外消旋参考样品比对；仅互换螺旋度标签只能检验符号约定，不足以独立证明分子手性。
- 由于极坐标插值点之间存在相关性，条件允许时应通过对配对采集时间块重采样来验证实验误差估计。
- 在为相互重叠的谱带分别指定符号之前，可注入独立的奇对称测试壳层，检验所选积分窗口之间的信号串扰。

.. _example-spectra:

动能谱与不等曝光配对综合示例
----------------------------

以下自包含的 :download:`综合示例脚本 <../examples/spectra.py>` 演示如何在单套流程中组合使用角向 QR 压缩（``compressed=True``）、延迟图像求值（``output="spectra"``）、协方差核缓存（``variance_cache_bytes``）、不等曝光配对处理（``paired_process``）以及动能谱换算（``energy_spectrum``）。

算例在 25 × 25 探测器上构造中心位于 6 px、曝光强度比为 2:1 的一对独立泊松曝光，标定系数取 :math:`k = 0.01\,\mathrm{eV/px}^2`\ （6 px 峰位对应 0.36 eV）。
在单位像素半径步长下，能谱密度沿能量轴的梯形积分 :math:`T_E[S]` 与径向产额沿半径轴的梯形积分 :math:`T_r[Y]` 满足精确端点修正关系：

.. math::

   T_E[S] + \frac{k}{2} S(E_{\max}) = T_r[Y].

在 6 px 峰位处，理论 LPECD 组合值为 0.44，示例中的单次泊松实现恢复约 :math:`0.4384 \pm 0.0056`。
在分母 :math:`H_0` 较弱的区域，一阶比值标准差会失去代表性，解读各向异性比值前应先检查各向同性信号及其信噪比。

.. literalinclude:: ../examples/spectra.py
   :language: python

.. _matrix-walkthrough:

数值演练：从像素、矩阵到曲线
----------------------------

为直观展示线性反演的内部机制，本节从单个亚像素采样点出发，逐项追踪像素值进入设计矩阵、经奇异值分解求得基函数系数并完成重建与全探测器重投影验证的完整数值过程。
演练同样采用 199 × 199 探测器图像，包含标称半径 45 px 与 80 px 的双壳层，并覆盖普通 VMI 与配对 PECD 两种情形。

双壳层模型与正向投影
~~~~~~~~~~~~~~~~~~~~

沿用 :doc:`principle` 的坐标约定：像素 :math:`(a, b)` 对应 :math:`x = b - 99` 与 :math:`y = 99 - a`，令 :math:`r = \sqrt{x^2 + y^2 + w^2}` 且 :math:`u = y / r`，定义两个壳层轮廓：

.. math::

   A(r) = \exp\!\left[-((r - 45) / 7.5)^2\right], \qquad
   B(r) = 0.8 \exp\!\left[-((r - 80) / 10)^2\right].

参考径向谐波设为 :math:`H_0 = A + B`、:math:`H_2 = 0.30A - 0.15B`，以及：

.. math::

   H_1^{(h)} = h(0.20A - 0.14B), \qquad H_3^{(h)} = h(-0.06A + 0.10B).

其中 :math:`h = 0` 表示前后对称的普通 VMI，:math:`h = \pm 1` 标记两种合成 PECD 螺旋度状态。
对 :math:`x` 作反射不改变 :math:`F_h = \sum_\ell H_\ell^{(h)} P_\ell(u)` 的任何一项，而对 :math:`y` 作反射仅反转奇数阶项的符号。
在 :math:`[-180, 180]\,\mathrm{px}` 区间上以 192 点 Gauss–Legendre 求积沿视线方向积分 :math:`F_h`，即得无噪声输入探测器图像。

亚像素采样与径向曲线
~~~~~~~~~~~~~~~~~~~~

选取 50 个探测器半径（0 至 98 px，步长 2 px）与 41 个角度（0° 至 180°，步长 4.5°，含两端）。
在网格索引 :math:`(j, i) = (12, 22)` 处，射线极角为 54°、半径为 44 px，右侧采样坐标为：

.. math::

   x = \rho_i \sin\theta_j = 35.5967, \qquad
   y = \rho_i \cos\theta_j = 25.8626, \qquad
   (a, b) = (73.1374, 134.5967).

在普通 VMI 图像中，包围该点的四个相邻像素（第 73、74 行与第 134、135 列）数值为：

.. math::

   \begin{bmatrix} 89.18721 & 86.81011 \\ 89.96084 & 88.08016 \end{bmatrix}.

记小数偏移 :math:`f = a - 73` 与 :math:`g = b - 134`，按行分别以双线性权重 :math:`(1 - f)(1 - g)`、:math:`(1 - f)g`、:math:`f(1 - g)` 与 :math:`fg` 加权求和即得右侧采样值；在该无噪声左右对称图像中，左侧镜像点 :math:`(73.1374, 63.4033)` 的插值结果相同，左右平均得 :math:`S_{12,22} = 87.91573`。

遍历全部半径与角度构成采样矩阵 :math:`S \in \mathbb{R}^{41 \times 50}`，按行优先顺序展平后的索引为 :math:`q = 50j + i`，因此 :math:`S_{12,22}` 位于 :math:`p_{622}`。
126° 射线位于第 :math:`j = 28` 行，与 54° 行保持分离，从而完整保留奇数阶 PECD 信号。
此处采用双线性插值以便手算核对；pypBasex 内部极坐标采样器则使用三次样条插值。

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-sample
   :end-before: # end-sample

.. figure:: ../figures/matrix-sampling.svg
   :alt: 普通 VMI 与 PECD 的探测器像素、采样矩阵及四条径向曲线示意图。

   上排为普通 VMI 信号，下排为带符号的 PECD 半差。相同颜色标识探测器射线与对应径向曲线的映射关系；曲线横轴为探测器半径 :math:`\rho`，区别于重建速度半径 :math:`r`。

逐列构造设计矩阵
~~~~~~~~~~~~~~~~

设置 20 个高斯中心 :math:`R_k = 5k\,\mathrm{px}`\ （:math:`k = 0, \ldots, 19`），径向基函数取 :math:`G_k(r) = \exp[-((r - R_k)/7)^2]`\ （对应 ``fwhm`` 约 :math:`2\sqrt{\ln 2}\,(7\,\mathrm{px}) \simeq 11.66\,\mathrm{px}`）。
先以 128 点 Gauss–Legendre 求积将各基函数 :math:`G_k(r)P_\ell(u)` 投影至探测器整数网格，再施加与输入图像完全相同的采样及左右平均算子 :math:`S`：

.. math::

   B_{ab,m} = 180 \sum_n \omega_n G_k(r_{ab}(180 t_n))
       P_\ell(y_a / r_{ab}(180 t_n)), \qquad m = Lk + a_\ell,

.. math::

   \mathcal{G}_{:,m} = \operatorname{vec}_C(S B_{:,:,m}), \qquad
   p = \operatorname{vec}_C(S I).

对输入图像与投影基函数施加一致的算子 :math:`S`，确保拟合方程两侧的插值方式完全匹配。
其中 :math:`L` 为所选阶数个数，:math:`a_\ell` 为 :math:`\ell` 在阶数列表中的位置。
普通 VMI 选取 :math:`[0, 2]`，得到 :math:`\mathcal{G}_{2050 \times 40}`；PECD 选取 :math:`[0, 1, 2, 3]`，两幅螺旋度图像共用 :math:`\mathcal{G}_{2050 \times 80}`。
在采样点 :math:`q = 622` 处，:math:`(R_k, \ell) = (45, 0)` 的投影值为 50.87515，分别位于普通矩阵的 :math:`(622, 18)` 与配对矩阵的 :math:`(622, 36)`。

.. figure:: ../figures/matrix-operators.svg
   :alt: 投影基函数列、完整设计矩阵、正规方程矩阵与归一化奇异值谱。

   **1–3** 中心位于 45 px 的三列投影基函数，其中 :math:`\ell = 1` 关于上下反射为奇函数；**4** 完整配对设计矩阵；**5** 对应的正规方程矩阵；**6** 相对最大奇异值归一化的奇异值谱，点线标示下文所用的截断阈值。

奇异值分解与最小二乘求解
~~~~~~~~~~~~~~~~~~~~~~~~

等权拟合的目标为最小化 :math:`\|\mathcal{G}c - p\|_2^2`。
直接构造并求逆正规方程矩阵 :math:`N = \mathcal{G}^\mathsf{T}\mathcal{G}` 会使条件数平方：本例中满列秩普通设计矩阵 :math:`\mathcal{G}` 与 :math:`N` 的 2-范数条件数分别约为 2,062 与 425 万。
若存在非均匀残差乘子 :math:`W`，只需在分解前将 :math:`\mathcal{G}` 与 :math:`p` 分别替换为 :math:`W\mathcal{G}` 与 :math:`Wp`。

因此采用经济型奇异值分解 :math:`\mathcal{G} = U\Sigma V^\mathsf{T}`。
对 :math:`n = 40` 或 :math:`80`，各因子形状为 :math:`U_{2050 \times n}`、:math:`\Sigma_{n \times n}` 与 :math:`V^\mathsf{T}_{n \times n}`；计算 :math:`U^\mathsf{T}p`，将保留分量除以相应奇异值（截断分量置零），再左乘 :math:`V` 即得 :math:`\hat{c} = \mathcal{G}^+ p`，其中伪逆 :math:`\mathcal{G}^+ = V\Sigma^+ U^\mathsf{T}`。

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-solve
   :end-before: # end-solve

取相对截断阈值 :math:`10^{-8}`\ （结合双精度机器精度下限），两组算例分别保留全部 40 与 80 个奇异方向，在数值精度内满足 :math:`U\Sigma V^\mathsf{T} \simeq \mathcal{G}`、:math:`\mathcal{G}\mathcal{G}^+\mathcal{G} \simeq \mathcal{G}` 与 :math:`\mathcal{G}^+\mathcal{G} \simeq I`\ （截断发生时，:math:`\mathcal{G}^+\mathcal{G}` 退化为向保留子空间的投影算子）。
若将阈值提高至 0.01，保留方向数分别降至 27 与 52，相对采样残差由约 0.0036% 升至 0.280%（普通 VMI）与 0.292%（:math:`h = +1`）；对于含噪数据，残差更小并不自动代表重建结果更准确。
在未截断普通算例中，采样点 :math:`q = 622` 处拟合值 :math:`\hat{p}_{622} = 87.91959`、残差 :math:`e_{622} = -0.00385`，且 :math:`\mathcal{G}^\mathsf{T}e` 在机器精度内为零。

重建切片、径向谱与全探测器重投影验证
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

将 :math:`\hat{c}` 重排为 :math:`C_{20 \times L}`，在 0 至 99 px 的 199 个半径点上构造 :math:`D_{ik} = G_k(r_i)`，即可得各阶谐波 :math:`(DC)_{i, a_\ell} = H_\ell(r_i)`。
重建的三维密度与径向产额为：

.. math::

   \hat{F}(r, u) = \sum_\ell H_\ell(r) P_\ell(u), \qquad
   \frac{\mathrm{d}N}{\mathrm{d}r} = 4\pi r^2 H_0(r).

取 :math:`w = 0` 即得中心切片；将 :math:`\hat{F}` 沿 :math:`w` 积分即可得到完整 199 × 199 探测器预测图像，用于与原始输入在相同单位下逐像素比较。
普通 VMI 算例的相对采样残差为 0.0036%，全探测器相对 L2 残差为 0.0049%，199 点径向网格上 :math:`H_0(r)` 的相对误差为 0.033%。

.. figure:: ../figures/matrix-vmi.svg
   :alt: 普通 VMI 的采样与拟合图、残差、重建切片及径向谱对照。

   普通 VMI。**(c)** 为拟合采样网格上的残差，**(f)** 为完整探测器网格上的残差；**(h–i)** 中实线为重建结果，虚线为解析参考。

对于 PECD 图像对，由于固定线性算子对减法满足分配律，探测器半差满足 :math:`\mathcal{G}^+(p_+ - p_-)/2 = (\hat{c}_+ - \hat{c}_-)/2`。
按 :math:`b_\ell = (H_\ell^{(+)} - H_\ell^{(-)}) / (H_0^{(+)} + H_0^{(-)})` 归一化后，在 :math:`r = 45` 与 :math:`80\,\mathrm{px}` 处重建的 :math:`(b_1, b_3)` 分别为 :math:`(+0.2000, -0.0600)` 与 :math:`(-0.1400, +0.1000)`，与参考值一致。

.. figure:: ../figures/matrix-pecd.svg
   :alt: PECD 的带符号采样图、残差、奇数阶切片、径向谐波与系数比对照。

   PECD。**(a–h)** 展示半差结果，**(i)** 展示经各向同性平均值归一化后的奇数阶系数（实线为重建值，虚线为解析参考，在各向同性平均值低于最大值 5% 的区域予以遮蔽）。

在完整 199 × 199 探测器上，普通 VMI 与 PECD 半差（以带符号半差自身范数归一化）的全像素相对 L2 误差分别为 **0.0049%** 与 **0.0069%**。
固定其他参数并将采样角度数从 11 增至 161 时，两项误差几乎不变，说明探测器像素分辨率而非插值角度密度决定了信息上限。

.. figure:: ../figures/matrix-projection.svg
   :alt: 199×199 普通 VMI 与 PECD 半差的输入、重投影与残差图像。

   每行输入与重投影共用同一色标，残差按该行输入峰值绝对值的 ±0.05% 固定范围显示。极小残差仅对应无噪声合成检验，不代表实际实验测量精度。

如需在本地独立复算并检查完整矩阵与中间数组，可下载独立的 :download:`数值演练脚本 <../examples/matrix_walkthrough.py>`\ （仅依赖 NumPy、SciPy 与 Matplotlib）。
