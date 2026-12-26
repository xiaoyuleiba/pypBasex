PBasex
======

.. py:class:: pypbasex.PBasex

   不可变的已分解反演模型。请通过 :py:meth:`pypbasex.PBasexBasis.factorize` 或 :py:meth:`load` 获取实例，勿直接实例化该类。

方法
----

.. automethod:: pypbasex.PBasex.transform

   将探测器图像反演为基函数系数并返回不可变的 :py:class:`pypbasex.PBasexResult`。
   径向物理量与中心切片在首次访问时计算并缓存于结果对象上。
   如需对独立泊松计数传播不确定度，请在保持本模型存活的前提下调用返回结果上的 :py:meth:`pypbasex.PBasexResult.compute_uncertainty`。

   :param image: 与 ``geometry.image_shape`` 匹配的有限实数二维数组；内部转换为 ``float64``。
   :param rcond: 有限非负的相对奇异值截断阈值。小于等于 ``max(rcond, eps(dtype) * max(m, n)) * s_max`` 的奇异值将被截断，其中 ``(m, n)`` 为掩码后原生设计矩阵的形状。
   :param progress: ``"auto"``、``True`` 或 ``False``。
   :return: :py:class:`pypbasex.PBasexResult`。
   :raises TypeError: 当参数类型无效时抛出。
   :raises ValueError: 当图像形状不匹配、包含非有限值，或 ``rcond``、``progress`` 无效时抛出。

.. automethod:: pypbasex.PBasex.project

   在笛卡尔探测器网格或极坐标网格上计算拟合结果 :py:class:`pypbasex.PBasexResult` 的视线正向投影。``rmax`` 之外的像素置零。

   :param result: 由兼容模型生成的反演结果。
   :param mode: ``"cartesian"``\ （默认）返回与探测器图像同形的数组；``"polared"`` 返回按角度与整数半径排列的数组（笛卡尔模型使用 180 个角度）。
   :param use_fitting: 设为 ``False``\ （默认）时直接由投影基函数计算，适合定量残差检验；设为 ``True`` 时对原生拟合值重采样以加快目视预览（极坐标转笛卡尔采用径向三次样条，非整数笛卡尔镜像位置采用线性插值，笛卡尔转极坐标采用双线性插值）。
   :param n_jobs: 并行工作数（``None`` 或 ``1`` 为串行，``-1`` 使用全部可用 CPU）。
   :param progress: ``"auto"``、``True`` 或 ``False``。
   :return: 目标网格上的 ``float64`` 投影数组。

.. automethod:: pypbasex.PBasex.save

   将已分解模型（包含启用的角向 QR 压缩表示）保存到尚不存在的新目录，不覆盖已有路径。

   :param path: 目标目录路径，其父目录必须已存在。
   :param compression: ``"uncompressed"`` 写入 ``.npy`` 因子数组；``"compressed"`` 写入 ``.npz`` 压缩归档。
   :return: ``None``。
   :raises ValueError: 当 ``compression`` 选项不受支持时抛出。
   :raises FileExistsError: 当 ``path`` 已存在时抛出。
   :raises FileNotFoundError: 当父目录不存在时抛出。

.. automethod:: pypbasex.PBasex.load

   从磁盘恢复已保存的 ``float64`` 模型及其 SVD 因子，无需重新分解。

   :param path: 现有模型保存目录的路径。
   :return: 可直接使用的 :py:class:`PBasex` 模型。
   :raises FileNotFoundError: 当 ``path`` 不存在时抛出。
   :raises pypbasex.errors.PBasexArtifactError: 当格式、完整性或版本校验失败时抛出。

属性
----

.. py:attribute:: pypbasex.PBasex.geometry

   已校验的探测器几何。

.. py:attribute:: pypbasex.PBasex.legendre_orders

   升序排列的选定勒让德阶数数组。

.. py:attribute:: pypbasex.PBasex.radial_centers

   选定的径向基函数中心位置（像素）。

.. py:attribute:: pypbasex.PBasex.sampling

   原生求解网格名称。

.. py:attribute:: pypbasex.PBasex.dtype

   计算使用的浮点类型。

.. py:attribute:: pypbasex.PBasex.fwhm

   径向高斯基函数的半高全宽（像素）。

.. py:attribute:: pypbasex.PBasex.projection_step

   视线方向积分步长（像素）。

.. py:attribute:: pypbasex.PBasex.projection_cutoff

   高斯指数的无量纲截断阈值。

.. py:attribute:: pypbasex.PBasex.weights

   对应选定求解行的残差乘子一维数组。

.. py:attribute:: pypbasex.PBasex.factors

   加权 SVD 因子；参见 :py:class:`pypbasex.solver.SVDFactors`。
