PBasex
======

.. py:class:: pypbasex.PBasex

   不可变的已分解反演模型。请通过 :py:meth:`pypbasex.PBasexBasis.factorize` 或 :py:meth:`load` 获取实例，不要直接调用内部构造器。

方法
----

.. automethod:: pypbasex.PBasex.transform

   径向结果和切片在首次访问时计算并复用。对独立泊松计数调用 ``u = result.compute_uncertainty(block_size=1)``。参数指定每批半径数。

   :param image: 有限实数二维类数组输入，形状须与 ``geometry.image_shape`` 一致；内部转换为 ``float64``。
   :param rcond: 有限非负的相对奇异值截断阈值。小于等于 ``max(rcond, eps(dtype) * max(m, n)) * s_max`` 的奇异值将被舍弃，其中 ``(m, n)`` 为掩码后原始设计矩阵的形状。
   :param progress: ``"auto"``、``True`` 或 ``False``。
   :return: :py:class:`pypbasex.PBasexResult`。
   :raises TypeError: 当参数类型无效时抛出。
   :raises ValueError: 当图像形状不匹配、包含非有限值，或 ``rcond``、``progress`` 无效时抛出。


.. automethod:: pypbasex.PBasex.project

   默认 ``mode="cartesian"`` 返回探测器数组。``mode="polared"`` 按角度和整数半径排列，笛卡尔模型使用 180 个角度。默认按系数计算投影。``use_fitting=True`` 从原生拟合值重采样，极坐标转笛卡尔采用径向三次样条，反向采用双线性插值。相同极坐标网格直接复用投影基。

   非整数镜像位置仅在 ``use_fitting=True`` 时做线性插值。

.. automethod:: pypbasex.PBasex.save

   保存时保留 QR 压缩行和角向矩阵，加载时也支持原有的未压缩行格式。

   :param path: 目标目录路径；其父目录必须存在，且目标目录尚不存在。
   :param compression: ``"uncompressed"`` 写入可内存映射的 ``.npy`` 因子；``"compressed"`` 写入 ``.npz`` 压缩归档。
   :return: ``None``。
   :raises ValueError: 当 ``compression`` 选项不受支持时抛出。
   :raises FileExistsError: 当 ``path`` 已存在时抛出。
   :raises FileNotFoundError: 当父目录不存在时抛出。

.. automethod:: pypbasex.PBasex.load

   恢复已保存的 ``float64`` 模型及其 SVD 因子，无需重新分解。

   :param path: 现有模型保存目录的路径。
   :return: 可直接使用的 :py:class:`PBasex` 模型。
   :raises FileNotFoundError: 当 ``path`` 不存在时抛出。
   :raises pypbasex.errors.PBasexArtifactError: 当格式、完整性或存储格式版本校验失败时抛出。

属性
----

.. py:attribute:: pypbasex.PBasex.geometry

   已校验的探测器几何。

.. py:attribute:: pypbasex.PBasex.legendre_orders

   升序排列的选定勒让德阶数数组。

.. py:attribute:: pypbasex.PBasex.radial_centers

   选定的径向基函数中心位置，单位为像素。

.. py:attribute:: pypbasex.PBasex.sampling

   原生求解网格名称。

.. py:attribute:: pypbasex.PBasex.dtype

   计算使用的浮点类型。

.. py:attribute:: pypbasex.PBasex.fwhm

   径向高斯基函数的半高全宽，单位为像素。

.. py:attribute:: pypbasex.PBasex.projection_step

   视线方向积分步长，单位为像素。

.. py:attribute:: pypbasex.PBasex.projection_cutoff

   高斯指数的无量纲截断阈值。

.. py:attribute:: pypbasex.PBasex.weights

   对应选定求解行的残差乘子一维数组。

.. py:attribute:: pypbasex.PBasex.factors

   加权 SVD 因子；参见 :py:class:`pypbasex.solver.SVDFactors`。
