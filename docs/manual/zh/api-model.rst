PBasex
======

.. py:class:: pypbasex.PBasex

   不可变的已分解反演模型。请通过 :py:meth:`pypbasex.PBasexBasis.factorize` 或 :py:meth:`load` 获取实例，不要直接调用内部构造器。

方法
----

.. automethod:: pypbasex.PBasex.transform

   反演单幅探测器图像，不修改模型状态。传入 ``variance=True`` 时，将独立的非负原始计数作为泊松方差传播至 ``result.uncertainty``，不改变拟合得到的谐波系数。

   :param image: 有限实数二维类数组输入，形状须与 ``geometry.image_shape`` 一致；内部转换为 ``float64``。
   :param output: 默认 ``"full"`` 立即计算全部图像输出；``"spectra"`` 将图像类属性延迟至首次访问时计算。
   :param variance_cache_bytes: 协方差核内存预算（字节），须为非负整数；设为 0 时使用流式计算。
   :param variance: 设为 ``True`` 时将非负原始像素计数作为独立泊松方差传播；默认 ``False`` 跳过误差传播。
   :param uncertainty_block_size: 不确定度传播时每批处理的输出半径数，须为正整数（默认 ``1``）。
   :param rcond: 有限非负的相对奇异值截断阈值。小于等于 ``max(rcond, eps(dtype) * max(m, n)) * s_max`` 的奇异值将被舍弃，其中 ``(m, n)`` 为掩码后原始设计矩阵的形状。
   :param reconstruct: 控制是否重建笛卡尔与极坐标中心切片。设为 ``False`` 时跳过 ``sliced`` 与 ``sliced_polar``，同时保留径向输出、``sampled_input`` 与 ``fitted_input``。
   :param progress: ``"auto"``、``True`` 或 ``False``。
   :return: :py:class:`pypbasex.PBasexResult`。
   :raises TypeError: 当参数类型无效时抛出。
   :raises ValueError: 当图像形状不匹配、包含非有限值，或 ``uncertainty_block_size``、``rcond``、``progress`` 无效时抛出。

.. automethod:: pypbasex.PBasex.clear_variance_cache

   释放缓存的协方差核，同时保留复用的采样插值算子。

.. automethod:: pypbasex.PBasex.project

   按拟合系数在完整笛卡尔探测器网格上执行直接正向投影。接受与 :py:meth:`project_cartesian` 相同的参数（不含 ``use_fitting``）；对极坐标模型及笛卡尔模型中的非整数镜像列均采用直接视线积分。

.. automethod:: pypbasex.PBasex.project_cartesian

   在完整笛卡尔探测器网格上计算拟合结果的正向投影，``rmax`` 之外的像素置零。当极坐标模型采用直接投影且阶数在 0 至 4 之间时，``float64`` 半径完全相同的像素会先共享径向积分再施加角向权重，与逐像素直接求积在浮点舍入精度内一致（详见 :ref:`opt-project-radii`）。

   极坐标模型默认按拟合系数执行直接视线积分。设置 ``use_fitting=True`` 时，从 ``result.fitted_input`` 在整数半径处提取勒让德展开系数，再沿半径作三次样条插值预览；该模式在非整数半径处为近似值，若角向采样矩阵秩不足则抛出 ``ValueError``。定量评估拟合残差时建议使用默认值。

   笛卡尔模型直接复用已拟合的右半幅图像，并将缺失列 :math:`j` 映射至镜像列 :math:`2j_0 - j`：非整数位置作线性插值并钳位至有效端点，无有效样本的行采用最近的有效行。如需对非整数镜像列执行直接积分，请使用 :py:meth:`project`。

   :param result: 几何、采样模式、勒让德阶数、径向中心、数组形状与数据类型均匹配的 :py:class:`pypbasex.PBasexResult`。
   :param use_fitting: 是否复用极坐标拟合图像生成样条预览，默认 ``False``；笛卡尔模型始终复用原生拟合。
   :param n_jobs: Joblib 并行工作数。直接积分使用进程池，插值预览使用线程池，整数镜像直接复制数据。
   :param progress: ``"auto"``、``True`` 或 ``False``。
   :return: 与探测器图像形状相同的 ``float64`` 数组。
   :raises TypeError: 当参数类型无效时抛出。
   :raises ValueError: 当 ``result`` 不兼容，或 ``n_jobs``、``progress`` 无效时抛出。

.. automethod:: pypbasex.PBasex.save

   将已分解的模型以原子方式写入新目录，不保存输入图像或反演结果。若模型基于角向 QR 压缩构建，保存时会展开为原始采样行以便持久化存储；重新加载后保持展开形式。磁盘文件压缩（``.npz``）与角向压缩彼此独立。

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
