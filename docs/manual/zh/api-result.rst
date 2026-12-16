PBasexResult
============

.. py:class:: pypbasex.PBasexResult

   由 :py:meth:`pypbasex.PBasex.transform` 返回的不可变结果. 模型生成的数组为只读; 系数和径向谐波的首轴是阶数表的位置, 不是阶数本身.

.. py:attribute:: pypbasex.PBasexResult.radii

   以像素为单位的 ``0...rmax``, 形状为 ``(rmax + 1,)``.

.. py:attribute:: pypbasex.PBasexResult.radial_centers

   选中的基中心半径, 单位像素, 形状为 ``(n_centers,)``.

.. py:attribute:: pypbasex.PBasexResult.legendre_orders

   拟合的勒让德阶数, 形状为 ``(n_orders,)``.

.. py:attribute:: pypbasex.PBasexResult.coefficients

   拟合基函数系数, 形状为 ``(n_orders, n_centers)``.

.. py:attribute:: pypbasex.PBasexResult.harmonics

   重建的径向谐波, 形状为 ``(n_orders, rmax + 1)``.

.. py:attribute:: pypbasex.PBasexResult.intensity

   径向产额 :math:`4\pi r^2 H_0(r)`; 未拟合零阶时为 ``None``.

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   ``beta`` 各行的非零阶数; 未拟合零阶时为 ``None``.

.. py:attribute:: pypbasex.PBasexResult.beta

   各非零阶与零阶之比 :math:`H_\ell/H_0`, 形状为 ``(n_nonzero_orders, rmax+1)``. 无零阶时是 ``None``. 分母恰为零时实现记作零, 并不代表测得零各向异性.

.. py:attribute:: pypbasex.PBasexResult.fitted_input

   原生网格上的拟合值而非原图. 极坐标为 ``(n_theta, rmax + 1)``; 笛卡尔为右半边矩形, 有效点由半径掩码决定.

.. py:attribute:: pypbasex.PBasexResult.sliced

   反演出的笛卡尔中心切片, 形状与探测器图像相同, ``rmax`` 外为零; 跳过重建时为 ``None``.

.. py:attribute:: pypbasex.PBasexResult.sampling

   原生求解网格名称.

.. py:attribute:: pypbasex.PBasexResult.image_shape

   原探测器图像形状.

.. py:attribute:: pypbasex.PBasexResult.origin

   像素坐标原点, 从零开始的 ``(行, 列)``.

.. py:attribute:: pypbasex.PBasexResult.rmax

   设定的最大半径, 单位像素.

.. py:attribute:: pypbasex.PBasexResult.axis_convention

   坐标轴约定标识: ``x`` 向右, ``y`` 向上, 极角由 ``+y`` 起算.
