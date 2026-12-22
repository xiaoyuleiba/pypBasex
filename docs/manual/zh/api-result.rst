PBasexResult
============

.. py:class:: pypbasex.PBasexResult

   由 :py:meth:`pypbasex.PBasex.transform` 返回的不可变结果对象. 所有返回
   的 NumPy 数组均为只读. ``coefficients`` 与 ``harmonics`` 的第一维按
   ``legendre_orders`` 中的位置索引, 而非直接对应勒让德阶数整数本身.

.. py:attribute:: pypbasex.PBasexResult.radii

   求值半径 ``0...rmax``, 单位为像素; 形状为 ``(rmax + 1,)``.

.. py:attribute:: pypbasex.PBasexResult.radial_centers

   选定的径向基函数中心位置, 单位为像素; 形状为 ``(n_centers,)``.

.. py:attribute:: pypbasex.PBasexResult.legendre_orders

   拟合的勒让德阶数; 形状为 ``(n_orders,)``.

.. py:attribute:: pypbasex.PBasexResult.coefficients

   拟合的基函数系数; 形状为 ``(n_orders, n_centers)``.

.. py:attribute:: pypbasex.PBasexResult.harmonics

   重建的径向谐波; 形状为 ``(n_orders, rmax + 1)``.

.. py:attribute:: pypbasex.PBasexResult.intensity

   径向产额 :math:`4\pi r^2 H_0(r)`; 若未包含 0 阶则为 ``None``.

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   对应 ``beta`` 各行的非零勒让德阶数; 若未包含 0 阶则为 ``None``.

.. py:attribute:: pypbasex.PBasexResult.beta

   比值 :math:`H_\ell / H_0`, 形状为 ``(n_nonzero_orders, rmax + 1)``; 若未包含 0 阶则为 ``None``. 分母严格为零的点以 0 填充, 不会抛出除零错误.

.. py:attribute:: pypbasex.PBasexResult.fitted_input

   原生求解网格上的拟合正向信号. ``"polar"`` 采样下形状为 ``(n_theta, rmax + 1)``; ``"cartesian"`` 采样下为按有效半径掩码筛选的右半侧矩形.

.. py:attribute:: pypbasex.PBasexResult.sliced

   重建的笛卡尔中心切片, 形状与输入探测器图像相同, ``rmax`` 之外为零; 当 ``reconstruct=False`` 时为 ``None``.

.. py:attribute:: pypbasex.PBasexResult.sampling

   原生求解网格名称.

.. py:attribute:: pypbasex.PBasexResult.image_shape

   原始探测器图像形状.

.. py:attribute:: pypbasex.PBasexResult.origin

   探测器原点, 从 0 开始的 ``(行, 列)`` 像素坐标.

.. py:attribute:: pypbasex.PBasexResult.rmax

   设定的最大半径, 单位为像素.

.. py:attribute:: pypbasex.PBasexResult.axis_convention

   探测器坐标轴约定标识: ``x`` 向右为正, ``y`` 向上为正, 极角自 ``+y`` 起算.


.. py:attribute:: pypbasex.PBasexResult.uncertainty

   向 :py:meth:`pypbasex.PBasex.transform` 传入 ``variance`` 时返回的 :py:class:`pypbasex.uncertainty.Uncertainty` 对象; 否则为 ``None``.

.. py:method:: pypbasex.PBasexResult.normalized_combination(weights)

   计算已拟合谐波的归一化线性组合 :math:`Q(r) = \bigl(\sum_\ell w_\ell H_\ell(r)\bigr) / H_0(r)` 及其在各半径处的一阶近似标准差.

   :param weights: 从已拟合勒让德阶数到有限实数权重的映射. 要求存在 ``uncertainty`` 且拟合包含 0 阶.
   :return: 二元组 ``(values, std)``, 均为形状 ``(rmax + 1,)`` 的只读 ``float64`` 数组; 在 ``uncertainty.beta_valid`` 为 ``False`` 处填充 ``NaN``.

Uncertainty
-----------

.. py:class:: pypbasex.uncertainty.Uncertainty

   附着于 :py:attr:`PBasexResult.uncertainty` 的计数或像素方差传播结果. 所有返回数组均为只读 ``float64`` 数组; 标准差与对应输出同单位, 协方差单位为其平方.

   .. py:attribute:: harmonics_std

      ``harmonics`` 的逐点标准差; 形状 ``(n_orders, rmax + 1)``, 按 ``legendre_orders`` 排列.

   .. py:attribute:: harmonics_cov

      ``harmonics`` 在同一半径处的阶间协方差矩阵; 形状 ``(n_orders, n_orders, rmax + 1)``, 按 ``legendre_orders`` 排列.

   .. py:attribute:: intensity_std

      径向产额 ``intensity`` 的逐点标准差; 若未包含 0 阶则为 ``None``.

   .. py:attribute:: beta_std

      ``beta`` 的一阶近似标准差; 形状 ``(n_nonzero_orders, rmax + 1)``, 按 ``beta_orders`` 排列; 若未包含 0 阶则为 ``None``. 在 ``beta_valid`` 为 ``False`` 处为 ``NaN``.

   .. py:attribute:: beta_cov

      ``beta`` 在同一半径处的一阶协方差矩阵; 形状 ``(n_nonzero_orders, n_nonzero_orders, rmax + 1)``; 若未包含 0 阶则为 ``None``.

   .. py:attribute:: beta_valid

      形状 ``(rmax + 1,)`` 的布尔掩码, 标记 :math:`H_0(r)` 有限且非零的半径; 若未包含 0 阶则为 ``None``.

   .. py:attribute:: beta_snr

      按半径给出的分母信噪比 :math:`|H_0(r)| / \sigma_0(r)`; 若未包含 0 阶则为 ``None``. 当 :math:`\sigma_0(r) = 0` 时, 非零 :math:`H_0(r)` 对应 ``+inf``, 零 :math:`H_0(r)` 对应 ``NaN``. 可据此设置分析阈值, 例如 ``keep = u.beta_valid & (u.beta_snr > 5)``.

   .. py:method:: adjoint(weights)

      对与 ``harmonics`` 同形的权重数组 ``weights``, 返回探测器空间灵敏度分布 :math:`T^\mathsf{T}\operatorname{vec}(A)`.

   .. py:method:: linear_variance(weights)

      以浮点数返回线性泛函 :math:`\sum_{\ell,r} A_{\ell r} H_\ell(r)` 的传播方差, 包含所有跨半径协方差.

   .. py:method:: linear_covariance(weights_a, weights_b)

      以浮点数返回两个关于 ``harmonics`` 的线性泛函之间的传播协方差, 包含所有跨半径协方差.

   .. py:method:: normalized_combination(weights)

      同 :py:meth:`pypbasex.PBasexResult.normalized_combination`.

不确定度传播假设各探测器像素相互独立, 且仅针对固定线性反演本身; 外部平滑引入的像素相关性, 反演偏差以及定心不确定度需要单独评估. 在低信噪比区域, 一阶比值近似可能低估不确定度, 建议按计数模型重复模拟探测器图像并执行完整反演以检验区间覆盖率. 完整示例与跨半径统计量请参阅 :doc:`uncertainty`.
