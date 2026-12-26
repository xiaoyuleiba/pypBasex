PBasexBasis
===========

配置并一次性准备投影径向–角向基组。
已准备或从磁盘载入的基组可分解为任意多个相互独立的 :py:class:`pypbasex.PBasex` 模型。

.. autoclass:: pypbasex.PBasexBasis

   校验探测器几何与基组配置，不执行投影计算。请调用 :py:meth:`prepare` 生成投影基组。

   :param image_shape: 正方形探测器尺寸 ``(行数, 列数)``，须为正整数。
   :param legendre_orders: 非空的非负整数勒让德阶数序列，自动排序并去重。``None`` 选用 ``[0, 2]``。分析 PECD 时请显式包含奇数阶。
   :param sampling: 原生求解网格，可选 ``"polar"`` 或 ``"cartesian"``。两种模式均对关于竖直轴的左右镜像点取平均，同时保持上下半球独立。
   :param dtype: 浮点精度，仅支持 ``float64``。
   :param fwhm: 径向高斯基函数的半高全宽（像素），须为有限正数。
   :param radial_step: 径向基函数中心的间距（正整数像素）。即使不能整除，最后一个中心仍会包含 ``rmax``。
   :param n_theta: 极坐标角度采样数（正整数），从探测器 ``+y`` 起覆盖 ``[0, π)``。仅适用于 ``"polar"`` 采样。
   :param projection_step: 视线方向数值求积步长（像素），须为有限正数。
   :param projection_cutoff: 高斯指数绝对值的无量纲截断阈值，须为有限正数。
   :param origin: 图像内从 0 开始的有限 ``(行, 列)`` 像素坐标（允许非整数）。``None`` 选用几何中心。
   :param rmax: 非负整数最大半径（像素）。默认取以 ``origin`` 为圆心且内接于图像的最大整数半径。
   :raises TypeError: 当配置参数类型无效时抛出。
   :raises ValueError: 当取值、范围、几何、阶数列表或采样模式无效时抛出。

方法
----

.. automethod:: pypbasex.PBasexBasis.prepare

   计算投影基函数列并返回可供分解的当前实例。后续调用仅校验参数并复用已准备的基组。

   :param n_jobs: 并行工作数。``None`` 或 ``1`` 表示串行执行；``-1`` 使用全部可用 CPU。
   :param acceleration: 在 ``n_theta >= 16`` 且阶数均在 0 至 4 之间的极坐标网格上启用移位径向矩共享（默认 ``True``，详见 :ref:`opt-polar-moments`）。设为 ``False`` 时采用逐阶求积。
   :param compressed: 控制首次准备时的极坐标角向 QR 压缩（详见 :ref:`opt-polar-qr`）。默认值 ``"auto"`` 在启用加速且满足 ``n_theta >= 16``、阶数均在 0 至 4 之间的极坐标网格上自动启用 QR 压缩，其余情形保留原生采样行；设为 ``True`` 强制要求 QR 压缩，设为 ``False`` 保留原生行。
   :param progress: ``"auto"`` 在交互式会话中显示进度，``True`` 强制显示，``False`` 禁用。
   :return: 当前实例。若调用失败，基组保持未准备状态。
   :raises TypeError: 当参数类型无效时抛出。
   :raises ValueError: 当 ``n_jobs``、``progress`` 或压缩条件无效时抛出。

.. automethod:: pypbasex.PBasexBasis.factorize

   将选定的投影列组装为加权设计矩阵，并执行经济型 SVD 分解。

   :param legendre_orders: 已准备勒让德阶数的子集；``None`` 选用全部已准备阶数。
   :param radial_center_range: 筛选基函数中心列的闭区间（像素）；``None`` 选用全部中心。
   :param fit_radius: 筛选探测器采样行的闭区间（像素）；``None`` 选用全部几何有效行。
   :param weights: 应用 ``fit_radius`` 之前在完整原生网格上指定的有限非负残差乘子。``"polar"`` 下形状为 ``(n_theta, rmax + 1)``，``"cartesian"`` 下形状为 ``(n_rows, n_right_columns)``。``None`` 对全部有效行赋予单位权重。权重为 0 的行不计入目标函数；至少须有一条选中行具有正权重。
   :param progress: 进度显示设置，同 :py:meth:`prepare`。
   :return: 独立的 :py:class:`pypbasex.PBasex` 模型。
   :raises pypbasex.errors.PBasexBasisNotPreparedError: 当基组尚未准备时抛出。
   :raises ValueError: 当选集为空，或形状、阶数子集、区间、权重无效时抛出。

.. automethod:: pypbasex.PBasexBasis.save

   将已准备基组（包含启用的角向 QR 压缩表示）保存到尚不存在的新目录，不覆盖已有路径。

   :param path: 目标目录路径，其父目录必须已存在。
   :return: ``None``。
   :raises pypbasex.errors.PBasexBasisNotPreparedError: 当基组尚未准备时抛出。
   :raises FileExistsError: 当 ``path`` 已存在时抛出。
   :raises FileNotFoundError: 当父目录不存在时抛出。

.. automethod:: pypbasex.PBasexBasis.load

   从磁盘恢复已保存的 ``float64`` 基组，无需重新计算投影。

   :param path: 现有基组保存目录的路径。
   :return: 独立且已就绪的基组实例。
   :raises FileNotFoundError: 当 ``path`` 不存在时抛出。
   :raises pypbasex.errors.PBasexArtifactError: 当格式、完整性或版本校验失败时抛出。

属性
----

.. py:attribute:: pypbasex.PBasexBasis.geometry

   已校验的 :py:class:`pypbasex.geometry.DetectorGeometry`，包含图像形状、原点与最大半径。

.. py:attribute:: pypbasex.PBasexBasis.image_shape

   已校验的正方形图像形状 ``(行数, 列数)``。

.. py:attribute:: pypbasex.PBasexBasis.legendre_orders

   升序排列的只读 ``int64`` 勒让德阶数数组。

.. py:attribute:: pypbasex.PBasexBasis.radial_centers

   只读的径向基函数中心位置数组（像素）。

.. py:attribute:: pypbasex.PBasexBasis.sampling

   原生求解网格名称（``"polar"`` 或 ``"cartesian"``）。

.. py:attribute:: pypbasex.PBasexBasis.dtype

   解析后的 NumPy 浮点类型。

.. py:attribute:: pypbasex.PBasexBasis.fwhm

   径向高斯基函数的半高全宽（像素）。

.. py:attribute:: pypbasex.PBasexBasis.radial_step

   标称径向基函数中心间距（像素）。

.. py:attribute:: pypbasex.PBasexBasis.n_theta

   极坐标采样所用的角度采样数。

.. py:attribute:: pypbasex.PBasexBasis.projection_step

   视线方向积分步长（像素）。

.. py:attribute:: pypbasex.PBasexBasis.projection_cutoff

   高斯指数的无量纲截断阈值。
