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
