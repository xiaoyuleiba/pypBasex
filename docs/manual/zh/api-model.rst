PBasex
======

.. py:class:: pypbasex.PBasex

   不可变的已分解反演模型. 请通过 :py:meth:`pypbasex.PBasexBasis.factorize`
   或 :py:meth:`load` 获取实例, 不要直接调用内部构造器.

方法
----

.. automethod:: pypbasex.PBasex.transform

   反演单幅探测器图像, 不修改模型本身. 传入 ``variance`` 时, 将独立的探测器
   像素方差传播至 ``result.uncertainty``, 不改变拟合得到的谐波系数.

   :param image: 有限实数二维类数组输入, 形状须与 ``geometry.image_shape`` 一致; 内部会转换为 ``float64``.
   :param variance: 以图像单位的平方表示的独立像素方差数组, 或对非负观测计数使用 ``"poisson"`` 模式 (直接以像素值作为方差, 不检查是否为整数; 经增益缩放或背景扣除的数据请显式传入方差数组). 默认 ``None`` 不执行不确定度传播.
   :param uncertainty_block_size: 不确定度传播时每批处理的输出半径数, 须为正整数 (默认 ``1``).
   :param rcond: 有限非负的相对奇异值截断阈值. 小于等于 ``max(rcond, eps(dtype) * max(m, n)) * s_max`` 的奇异值将被舍弃, 其中 ``(m, n)`` 为掩码后设计矩阵的形状.
   :param reconstruct: 布尔值, 控制是否计算重建的笛卡尔中心切片. 设为 ``False`` 时跳过 ``sliced``, 仍返回径向输出与 ``fitted_input``.
   :param progress: ``"auto"``, ``True`` 或 ``False``.
   :return: :py:class:`pypbasex.PBasexResult`.
   :raises TypeError: 当参数类型无效时抛出.
   :raises ValueError: 当图像形状不匹配, 包含非有限值, 或 ``variance``, ``uncertainty_block_size``, ``rcond``, ``progress`` 无效时抛出.

.. automethod:: pypbasex.PBasex.project

   在完整笛卡尔探测器网格上计算拟合结果的正向投影. ``rmax`` 之外的像素为零. 当使用直接投影且阶数在 0 至 4 之间时, ``float64`` 半径完全相同的像素会先共享径向积分再施加角向权重, 与逐像素直接求积在浮点舍入精度内一致 (详见 :ref:`opt-project-radii`).

   :param result: 几何, 采样模式, 勒让德阶数, 径向中心, 数组形状与数据类型均匹配的 :py:class:`pypbasex.PBasexResult`.
   :param n_jobs: 工作进程设置, 同 :py:meth:`pypbasex.PBasexBasis.prepare`.
   :param progress: ``"auto"``, ``True`` 或 ``False``.
   :return: 与探测器图像形状相同的浮点数组.
   :raises TypeError: 当参数类型无效时抛出.
   :raises ValueError: 当 ``result`` 不兼容, 或 ``n_jobs``, ``progress`` 无效时抛出.

.. automethod:: pypbasex.PBasex.save

   将已分解的模型以原子方式写入新目录. 不会保存输入图像或反演结果.

   :param path: 目标目录路径; 其父目录必须存在, 且目标目录尚不存在.
   :param compression: ``"uncompressed"`` 写入可内存映射的 ``.npy`` 因子; ``"compressed"`` 写入 ``.npz`` 压缩归档.
   :return: ``None``.
   :raises ValueError: 当 ``compression`` 选项不受支持时抛出.
   :raises FileExistsError: 当 ``path`` 已存在时抛出.
   :raises FileNotFoundError: 当父目录不存在时抛出.

.. automethod:: pypbasex.PBasex.load

   恢复已保存的 ``float64`` 模型及其 SVD 因子, 无需重新分解.

   :param path: 现有模型保存目录的路径.
   :return: 可直接使用的 :py:class:`PBasex` 模型.
   :raises FileNotFoundError: 当 ``path`` 不存在时抛出.
   :raises pypbasex.errors.PBasexArtifactError: 当格式, 完整性或存储格式版本校验失败时抛出.

属性
----

.. py:attribute:: pypbasex.PBasex.geometry

   已校验的探测器几何.

.. py:attribute:: pypbasex.PBasex.legendre_orders

   升序排列的选定勒让德阶数数组.

.. py:attribute:: pypbasex.PBasex.radial_centers

   选定的径向基函数中心位置, 单位为像素.

.. py:attribute:: pypbasex.PBasex.sampling

   原生求解网格名称.

.. py:attribute:: pypbasex.PBasex.dtype

   计算使用的浮点类型.

.. py:attribute:: pypbasex.PBasex.fwhm

   径向高斯基函数的半高全宽, 单位为像素.

.. py:attribute:: pypbasex.PBasex.projection_step

   视线方向积分步长, 单位为像素.

.. py:attribute:: pypbasex.PBasex.projection_cutoff

   高斯指数的无量纲截断阈值.

.. py:attribute:: pypbasex.PBasex.weights

   对应选定求解行的残差乘子一维数组.

.. py:attribute:: pypbasex.PBasex.factors

   加权 SVD 因子; 参见 :py:class:`pypbasex.solver.SVDFactors`.
