PBasex
======

.. py:class:: pypbasex.PBasex

   不可变的已分解模型. 用 :py:meth:`pypbasex.PBasexBasis.factorize` 或 :py:meth:`load` 取得, 不直接调用内部构造器.

方法
----

.. automethod:: pypbasex.PBasex.transform

   反演一张图像, 不修改模型.

   :param image: 有限实数二维数组, 形状等于 ``geometry.image_shape``; 转为模型的浮点类型.
   :param rcond: 有限非负的相对截断值. 小于等于 ``max(rcond, eps(dtype) * max(m, n)) * s_max`` 的奇异值被舍弃; ``m, n`` 为掩码后的矩阵尺寸.
   :param reconstruct: 布尔值; ``False`` 不生成反演中心切片, 仍返回 ``fitted_input`` 及径向结果.
   :param progress: ``"auto"``, ``True`` 或 ``False``.
   :return: :py:class:`pypbasex.PBasexResult`.
   :raises TypeError: 参数类型无效.
   :raises ValueError: 图像形状错误, 存在非有限值, 或截断值, 进度设置无效.

.. automethod:: pypbasex.PBasex.project

   在整个笛卡尔探测器网格上计算拟合结果的正向投影, 并非反演切片; ``rmax`` 外为零.

   :param result: 几何, 采样, 基组阶数与中心半径, 数组形状和数据类型均兼容的 :py:class:`pypbasex.PBasexResult`.
   :param n_jobs: 同 :py:meth:`pypbasex.PBasexBasis.prepare`; 笛卡尔整数镜像快速路径可能不并行.
   :param progress: ``"auto"``, ``True`` 或 ``False``.
   :return: 与探测器图像形状相同的浮点数组.
   :raises TypeError: 参数类型无效.
   :raises ValueError: 结果不兼容, 或工作进程数, 进度设置无效.

.. automethod:: pypbasex.PBasex.save

   将模型以原子操作写入目录, 不保存最近输入图像或反演结果.

   :param path: 目标目录, 父目录须存在; 不能覆盖现有目标.
   :param compression: ``"uncompressed"`` 存成可内存映射的 ``.npy``; ``"compressed"`` 存成 ``.npz``.
   :return: ``None``.
   :raises ValueError: 不支持的压缩选项.
   :raises FileExistsError: 目标已存在.
   :raises FileNotFoundError: 父目录不存在.

.. automethod:: pypbasex.PBasex.load

   恢复模型及因子, 不需重新分解.

   :param path: 现有模型工件目录.
   :return: 可直接使用的模型.
   :raises FileNotFoundError: 工件目录不存在.
   :raises pypbasex.errors.PBasexArtifactError: 格式, 完整性或版本校验失败.

属性
----

.. py:attribute:: pypbasex.PBasex.geometry

   已验证的探测器几何.

.. py:attribute:: pypbasex.PBasex.legendre_orders

   升序的选定勒让德阶数.

.. py:attribute:: pypbasex.PBasex.radial_centers

   选定的基中心半径, 单位像素.

.. py:attribute:: pypbasex.PBasex.sampling

   原生求解网格名称.

.. py:attribute:: pypbasex.PBasex.dtype

   计算使用的浮点类型.

.. py:attribute:: pypbasex.PBasex.fwhm

   径向高斯半高全宽, 单位像素.

.. py:attribute:: pypbasex.PBasex.projection_step

   投影积分步长, 单位像素.

.. py:attribute:: pypbasex.PBasex.projection_cutoff

   高斯指数的无量纲截断阈值.

.. py:attribute:: pypbasex.PBasex.weights

   选定求解行的残差乘数, 一维数组.

.. py:attribute:: pypbasex.PBasex.factors

   加权 SVD 因子, 见 :py:class:`pypbasex.solver.SVDFactors`.
