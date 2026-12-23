PBasexResult
============

.. py:class:: pypbasex.PBasexResult

   由 :py:meth:`pypbasex.PBasex.transform` 返回的不可变结果对象。
   所有返回的 NumPy 数组均为只读。``coefficients`` 与 ``harmonics`` 的第 0 轴按 ``legendre_orders`` 中的位置索引，而非直接对应勒让德阶数整数本身。

.. py:attribute:: pypbasex.PBasexResult.original

   采样前的输入探测器图像只读副本，数据类型为 ``float64``，形状为 ``image_shape``。

.. py:attribute:: pypbasex.PBasexResult.radii

   求值半径 ``0...rmax``，单位为像素；形状为 ``(rmax + 1,)``。

.. py:attribute:: pypbasex.PBasexResult.radial_centers

   选定的径向基函数中心位置，单位为像素；形状为 ``(n_centers,)``。

.. py:attribute:: pypbasex.PBasexResult.legendre_orders

   拟合的勒让德阶数；形状为 ``(n_orders,)``。

.. py:attribute:: pypbasex.PBasexResult.coefficients

   拟合的基函数系数；形状为 ``(n_orders, n_centers)``。

.. py:attribute:: pypbasex.PBasexResult.harmonics

   重建的径向谐波；形状为 ``(n_orders, rmax + 1)``。

.. py:attribute:: pypbasex.PBasexResult.intensity

   径向产额 :math:`4\pi r^2 H_0(r)`；若未包含 0 阶则为 ``None``。

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   对应 ``beta`` 各行的非零勒让德阶数；若未包含 0 阶则为 ``None``。

.. py:attribute:: pypbasex.PBasexResult.beta

   比值 :math:`H_\ell / H_0`，形状为 ``(n_nonzero_orders, rmax + 1)``；若未包含 0 阶则为 ``None``。分母严格为零的位置填充 0，不抛出除零错误。

.. py:attribute:: pypbasex.PBasexResult.sampled_input

   与 ``fitted_input`` 同网格的采样图像，为探测器坐标 :math:`(x, y)` 与 :math:`(-x, y)` 处采样值的等权平均，未施加拟合残差权重，且保留 ``fit_radius`` 范围之外的采样点。笛卡尔网格中 :math:`r > \mathrm{rmax}` 的位置填零。

.. py:attribute:: pypbasex.PBasexResult.fitted_input

   原生求解网格上的拟合正向信号。``"polar"`` 采样下形状为 ``(n_theta, rmax + 1)``；``"cartesian"`` 采样下为按有效半径掩码筛选的右半侧矩形。

.. py:attribute:: pypbasex.PBasexResult.sliced_polar

   极坐标中心切片，形状为 ``(n_theta, rmax + 1)``。在含零在内的全部整数半径上直接求值如下展开，不经笛卡尔插值或径向加权：

   .. math::

      S_{ij} = \sum_{\ell} H_\ell(j) P_\ell(\cos\theta_i),
      \qquad \theta_i = i\pi/n_\theta,\quad 0 \le i < n_\theta.

   极坐标模型沿用采样角度数，笛卡尔模型默认采用 180 个角度；当 ``reconstruct=False`` 时为 ``None``。

.. py:attribute:: pypbasex.PBasexResult.sliced

   重建的笛卡尔中心切片，形状与输入探测器图像相同，``rmax`` 之外置零；当 ``reconstruct=False`` 时为 ``None``。

.. py:attribute:: pypbasex.PBasexResult.sampling

   原生求解网格名称。

.. py:attribute:: pypbasex.PBasexResult.image_shape

   原始探测器图像形状。

.. py:attribute:: pypbasex.PBasexResult.origin

   探测器原点，从 0 开始的 ``(行, 列)`` 像素坐标。

.. py:attribute:: pypbasex.PBasexResult.rmax

   设定的最大半径，单位为像素。

.. py:attribute:: pypbasex.PBasexResult.axis_convention

   探测器坐标轴约定标识：``x`` 向右为正，``y`` 向上为正，极角自 ``+y`` 起算。

.. py:attribute:: pypbasex.PBasexResult.uncertainty

   向 :py:meth:`pypbasex.PBasex.transform` 传入 ``variance=True`` 时返回的 :py:class:`pypbasex.uncertainty.Uncertainty` 对象；否则为 ``None``。

.. py:method:: pypbasex.PBasexResult.normalized_combination(weights)

   计算已拟合谐波的归一化线性组合 :math:`Q(r) = \bigl(\sum_\ell w_\ell H_\ell(r)\bigr) / H_0(r)` 及其在各半径处的一阶近似标准差。

   :param weights: 从已拟合勒让德阶数到有限实数权重的映射。要求存在 ``uncertainty`` 且拟合包含 0 阶。
   :return: 二元组 ``(values, std)``，均为形状 ``(rmax + 1,)`` 的只读 ``float64`` 数组；在 ``uncertainty.beta_valid`` 为 ``False`` 处填充 ``NaN``。

.. py:method:: pypbasex.PBasexResult.adjoint(weights)

   计算线性统计量相对于输入探测器像素的灵敏度梯度。传入与 ``harmonics`` 同形的有限实数权重数组 ``weights``\ （两轴依次为拟合阶次行号与像素半径），对固定反演算子 :math:`H = Tx` 返回形状为 ``image_shape``、按探测器 ``(行, 列)`` 排列的只读 ``float64`` 梯度 :math:`g = T^\mathsf{T}w`，满足 :math:`\sum wH = \sum gx`。该方法在 ``variance=False`` 时同样适用于含负值的带符号图像（且保持 ``uncertainty`` 为 ``None``）；在 ``variance=True`` 时则直接复用 ``uncertainty`` 中的算子。

.. _uncertainty:

不确定度
--------

.. py:class:: pypbasex.uncertainty.Uncertainty

   附着于 :py:attr:`PBasexResult.uncertainty` 的计数方差传播结果。所有返回数组均为只读 ``float64`` 数组；标准差与对应输出同单位，协方差单位为其平方。

   .. py:attribute:: harmonics_std

      ``harmonics`` 的逐点标准差；形状 ``(n_orders, rmax + 1)``，按 ``legendre_orders`` 排列。

   .. py:attribute:: harmonics_cov

      ``harmonics`` 在同一半径处的阶间协方差矩阵；形状 ``(n_orders, n_orders, rmax + 1)``，按 ``legendre_orders`` 排列。

   .. py:attribute:: intensity_std

      径向产额 ``intensity`` 的逐点标准差；若未包含 0 阶则为 ``None``。

   .. py:attribute:: beta_std

      ``beta`` 的一阶近似标准差；形状 ``(n_nonzero_orders, rmax + 1)``，按 ``beta_orders`` 排列；若未包含 0 阶则为 ``None``。在 ``beta_valid`` 为 ``False`` 处为 ``NaN``。

   .. py:attribute:: beta_cov

      ``beta`` 在同一半径处的一阶协方差矩阵；形状 ``(n_nonzero_orders, n_nonzero_orders, rmax + 1)``；若未包含 0 阶则为 ``None``。

   .. py:attribute:: beta_valid

      形状 ``(rmax + 1,)`` 的布尔掩码，标记 :math:`H_0(r)` 有限且非零的半径；若未包含 0 阶则为 ``None``。

   .. py:attribute:: beta_snr

      按半径给出的分母信噪比 :math:`|H_0(r)| / \sigma_0(r)`；若未包含 0 阶则为 ``None``。当 :math:`\sigma_0(r) = 0` 时，非零 :math:`H_0(r)` 对应 ``+inf``，零 :math:`H_0(r)` 对应 ``NaN``。可据此设置分析阈值，例如 ``keep = u.beta_valid & (u.beta_snr > 5)``。

   .. py:method:: adjoint(weights)

      对与 ``harmonics`` 同形的权重数组 ``weights``，返回探测器空间灵敏度分布 :math:`T^\mathsf{T}\operatorname{vec}(A)`。

   .. py:method:: linear_variance(weights)

      以浮点数返回线性泛函 :math:`\sum_{\ell,r} A_{\ell r} H_\ell(r)` 的传播方差，包含全部跨半径协方差。

   .. py:method:: linear_covariance(weights_a, weights_b)

      以浮点数返回两个关于 ``harmonics`` 的线性泛函之间的传播协方差，包含全部跨半径协方差。

   .. py:method:: normalized_combination(weights)

      同 :py:meth:`pypbasex.PBasexResult.normalized_combination`。

不确定度传播假设各探测器像素统计独立，且仅针对固定线性反演算子本身；外部平滑引入的像素相关性、基组近似偏差以及定心不确定度需要单独评估。
在低信噪比区域，一阶比值近似可能低估不确定度，建议按计数模型重复模拟探测器图像并执行完整反演以检验区间覆盖率。
完整示例与跨半径统计量请参阅 :doc:`uncertainty`。

延迟求值与对象生命周期
----------------------

采用 ``output="spectra"`` 时，图像类属性在首次访问时才执行计算并缓存结果；当 ``reconstruct=False`` 时，两个中心切片属性始终为 ``None``。
尚未求值的 ``fitted_input`` 会持有对应模型引用，若模型基于延迟加载的磁盘文件构建，应在求值完成前保留对应目录。
一旦拟合图像完成求值，结果对象仅保留指向模型的弱引用；开启不确定度传播后，``uncertainty`` 会独立持有执行伴随查询所需的 SVD 因子与插值算子。

调用 :py:func:`pypbasex.tools.pecd.paired_process` 或对不带不确定度的结果调用 :py:meth:`adjoint` 时，须确保原模型仍在内存中，否则抛出 ``ValueError``。
执行 ``pickle`` 序列化、深拷贝或 ``dataclasses.asdict()`` 时会先触发所有待求值图像的计算。
深拷贝保留指向原模型的弱引用；``pickle`` 仅保存结果数据而不包含模型及其缓存，因此反序列化后的结果须重新拟合后方可配对，且仅当结果包含已保存的 ``uncertainty`` 时支持调用 ``adjoint()``。
