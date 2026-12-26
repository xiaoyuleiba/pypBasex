PBasexResult
============

.. py:class:: pypbasex.PBasexResult

   由 :py:meth:`pypbasex.PBasex.transform` 返回的不可变结果对象。
   所有返回的 NumPy 数组均为只读。``coefficients`` 与 ``harmonics`` 的第 0 轴按 ``legendre_orders`` 中的位置索引，而非直接以勒让德阶数整数作为行号。

.. py:attribute:: pypbasex.PBasexResult.original

   采样前的输入探测器图像只读副本，数据类型为 ``float64``，形状为 ``image_shape``。

.. py:attribute:: pypbasex.PBasexResult.radii

   求值半径 ``0...rmax``\ （像素）；形状为 ``(rmax + 1,)``。

.. py:attribute:: pypbasex.PBasexResult.radial_centers

   选定的径向基函数中心位置（像素）；形状为 ``(n_centers,)``。

.. py:attribute:: pypbasex.PBasexResult.legendre_orders

   拟合的勒让德阶数；形状为 ``(n_orders,)``。

.. py:attribute:: pypbasex.PBasexResult.coefficients

   拟合的基函数系数；形状为 ``(n_orders, n_centers)``。

.. py:attribute:: pypbasex.PBasexResult.harmonics

   重建的径向谐波；形状为 ``(n_orders, rmax + 1)``。

.. py:attribute:: pypbasex.PBasexResult.intensity

   径向产额 :math:`4\pi r^2 H_0(r)`；未拟合 0 阶时访问抛出 ``ValueError``。

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   ``beta`` 各行对应的阶次标签，拟合包含 0 阶时与 ``legendre_orders`` 一致。0 阶比值恒为 1，其方差与协方差恒为 0；未拟合 0 阶时访问抛出 ``ValueError``。

.. py:attribute:: pypbasex.PBasexResult.beta

   各向异性比值 :math:`H_\ell / H_0`，形状为 ``(n_orders, rmax + 1)``；未拟合 0 阶时访问抛出 ``ValueError``。非零阶在 :math:`H_0(r) = 0` 处填充 0，不抛出除零错误。

.. py:attribute:: pypbasex.PBasexResult.sampled_input

   原生网格上探测器坐标 :math:`(x, y)` 与 :math:`(-x, y)` 采样值的无权平均，保留 ``fit_radius`` 范围之外的采样点。笛卡尔网格中 :math:`r > \mathrm{rmax}` 的位置填零。

.. py:attribute:: pypbasex.PBasexResult.sliced_polar

   极坐标中心切片，形状为 ``(n_theta, rmax + 1)``。在包含零在内的全部整数半径上直接求值如下展开，不经笛卡尔插值或径向加权：

   .. math::

      S_{ij} = \sum_{\ell} H_\ell(j) P_\ell(\cos\theta_i),
      \qquad \theta_i = i\pi/n_\theta,\quad 0 \le i < n_\theta.

   极坐标模型沿用配置的采样角度数，笛卡尔模型使用 180 个角度。

.. py:attribute:: pypbasex.PBasexResult.sliced

   重建的笛卡尔中心切片，形状与输入探测器图像一致，``rmax`` 之外置零。

.. py:attribute:: pypbasex.PBasexResult.sampling

   原生求解网格名称。

.. py:attribute:: pypbasex.PBasexResult.image_shape

   原始探测器图像形状。

.. py:attribute:: pypbasex.PBasexResult.origin

   探测器原点，从 0 开始的 ``(行, 列)`` 像素坐标。

.. py:attribute:: pypbasex.PBasexResult.rmax

   设定的最大半径（像素）。

.. py:attribute:: pypbasex.PBasexResult.axis_convention

   探测器坐标轴约定标识：``x`` 向右为正，``y`` 向上为正，极角自 ``+y`` 起算。

.. automethod:: pypbasex.PBasexResult.adjoint

   对与 ``harmonics`` 同形的权重数组 ``weights``，计算 ``sum(weights * result.harmonics)`` 关于探测器像素空间的灵敏度梯度。支持带符号数据与外部方差模型，调用时须保持原模型存活。

.. automethod:: pypbasex.PBasexResult.compute_uncertainty

   将独立的非负原始泊松像素计数传播为独立的 :py:class:`pypbasex.uncertainty.Uncertainty` 误差报告。调用时须保持原模型存活。

   :param block_size: 每批处理的半径数（正整数）。
   :param progress: ``"auto"``、``True`` 或 ``False``。
   :return: :py:class:`pypbasex.uncertainty.Uncertainty`。

.. _uncertainty:

不确定度
--------

.. py:class:: pypbasex.uncertainty.Uncertainty

   由 :py:meth:`pypbasex.PBasexResult.compute_uncertainty` 返回的独立误差报告。

   .. py:attribute:: harmonics_std

      ``harmonics`` 的逐点标准差；形状 ``(n_orders, rmax + 1)``，按 ``legendre_orders`` 排列。

   .. py:attribute:: harmonics_cov

      ``harmonics`` 在同一半径处的阶间协方差矩阵；形状 ``(n_orders, n_orders, rmax + 1)``，按 ``legendre_orders`` 排列。

   .. py:attribute:: intensity_std

      径向产额 ``intensity`` 的逐点标准差；未拟合 0 阶时访问抛出 ``ValueError``。

   .. py:attribute:: beta_std

      ``beta`` 的一阶近似标准差；形状 ``(n_orders, rmax + 1)``，按 ``beta_orders`` 排列；未拟合 0 阶时访问抛出 ``ValueError``。非零阶在 ``beta_valid`` 为 ``False`` 处为 ``NaN``。

   .. py:attribute:: beta_cov

      ``beta`` 在同一半径处的一阶协方差矩阵；形状 ``(n_orders, n_orders, rmax + 1)``；未拟合 0 阶时访问抛出 ``ValueError``。

   .. py:attribute:: beta_valid

      形状 ``(rmax + 1,)`` 的布尔掩码，标记 :math:`H_0(r)` 有限且非零的半径；未拟合 0 阶时访问抛出 ``ValueError``。

   .. py:attribute:: beta_snr

      按半径给出的分母信噪比 :math:`|H_0(r)| / \sigma_0(r)`；未拟合 0 阶时访问抛出 ``ValueError``。当 :math:`\sigma_0(r) = 0` 时，非零 :math:`H_0(r)` 对应 ``+inf``，零 :math:`H_0(r)` 对应 ``NaN``。可据此设置分析阈值，例如 ``keep = u.beta_valid & (u.beta_snr > 5)``。

   .. py:method:: adjoint(weights)

      对与 ``harmonics`` 同形的权重数组 ``weights``，返回探测器空间灵敏度分布 :math:`T^\mathsf{T}\operatorname{vec}(A)`。

   .. py:method:: linear_variance(weights)

      以浮点数返回线性泛函 :math:`\sum_{\ell,r} A_{\ell r} H_\ell(r)` 的传播方差，包含全部跨半径协方差。

   .. py:method:: linear_covariance(weights_a, weights_b)

      以浮点数返回两个关于 ``harmonics`` 的线性泛函之间的传播协方差，包含全部跨半径协方差。

   .. py:method:: normalized_combination(weights)

      计算已拟合谐波的归一化线性组合 :math:`Q(r) = \bigl(\sum_\ell w_\ell H_\ell(r)\bigr) / H_0(r)` 及其在各半径处的一阶近似标准差。

不确定度传播假设各探测器像素统计独立，且仅针对固定线性反演算子本身；外部平滑引入的像素相关性、基组近似偏差以及定心不确定度需要单独评估。
在低信噪比区域，一阶比值近似可能低估不确定度，建议按计数模型重复模拟曝光并执行完整反演以检验区间覆盖率。
完整示例与跨半径统计量请参阅 :doc:`uncertainty`。

按需计算与模型生命周期
----------------------

径向物理量与中心切片在首次访问时计算并缓存于结果对象上。
调用 :py:meth:`PBasexResult.compute_uncertainty`、:py:meth:`PBasexResult.adjoint` 或配对 PECD 辅助函数时，应保持所属的 :py:class:`pypbasex.PBasex` 模型存活。
误差报告生成后即自包含，可独立执行自身的伴随与线性方差查询。
请按属性名访问结果与误差报告的字段，并按拟合阶次顺序沿第 0 轴解包各个数组：

.. code-block:: python

   u = result.compute_uncertainty()
   intensity_std = u.intensity_std
   beta_std = u.beta_std
   harmonics_std = u.harmonics_std
