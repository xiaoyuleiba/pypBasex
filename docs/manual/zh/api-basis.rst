PBasexBasis
===========

先配置, 再准备投影基组; 同一准备完毕或载入的基组可分解成多个独立模型.

.. autoclass:: pypbasex.PBasexBasis

   构造器只校验配置; 调用 :py:meth:`prepare` 才计算各投影列.

   :param image_shape: 正方形探测器图像的 ``(行数, 列数)``, 均为 Python 正整数.
   :param legendre_orders: 非空的非负 Python 整数阶数序列, 自动排序去重; ``None`` 选 ``[0, 2]``. PECD 要显式指定奇数阶.
   :param sampling: 原生求解网格, ``"polar"`` 或 ``"cartesian"``. 两者均平均纵轴两侧的镜像采样点, 不会平均上下半球.
   :param dtype: NumPy ``float64`` 或 ``float32``, 默认双精度.
   :param fwhm: 径向高斯基函数的半高全宽, 单位像素, 必须为有限正数.
   :param radial_step: 径向基中心间距, 以正整数像素指定. 即使不能整除, 末尾仍含 ``rmax``.
   :param n_theta: 极坐标角采样数, 取正整数, 从探测器 ``+y`` 起覆盖 ``[0, π)``, 不主导笛卡尔网格.
   :param projection_step: 视线方向积分步长, 单位像素, 须为有限正数.
   :param projection_cutoff: 高斯指数绝对值的无量纲截断阈值, 须为有限正数.
   :param origin: 图像内从零开始的像素坐标 ``(行, 列)``, 可含小数; ``None`` 取几何中心.
   :param rmax: 最大半径, 取非负整数像素; 默认取以原点为圆心内接于图像的最大整数半径.
   :raises TypeError: 参数类型无效.
   :raises ValueError: 取值, 范围, 几何, 阶数或采样方式无效.

方法
----

.. automethod:: pypbasex.PBasexBasis.prepare

   计算投影列并令基组就绪, 返回自身. 重复调用只验证参数; 并发调用共享同一次准备. 失败时不会留下半就绪对象.

   :param n_jobs: ``None`` 或 ``1`` 表示串行; 其余非零 Python 整数遵循 Joblib 约定, ``-1`` 使用可用 CPU.
   :param progress: ``"auto"`` 在交互环境显示, ``True`` 强制显示, ``False`` 禁用.
   :return: 准备就绪的当前实例.
   :raises TypeError: 参数类型无效.
   :raises ValueError: 工作进程数或进度设置无效.

.. automethod:: pypbasex.PBasexBasis.factorize

   对选定列组装加权设计矩阵并进行 SVD.

   :param legendre_orders: 已准备阶数的子集; ``None`` 选全部.
   :param radial_center_range: 选择基函数中心列的闭区间, 单位像素; ``None`` 选全部.
   :param fit_radius: 选择探测器采样行的闭区间, 单位像素; ``None`` 选所有几何有效行.
   :param weights: 全原生网格的有限非负残差乘数, 在半径筛选前指定. 极坐标形状是 ``(n_theta, rmax + 1)``; 笛卡尔是 ``(n_rows, n_right_columns)``. ``None`` 对有效点用单位权重. 零权不进入拟合目标; 至少一条选中行须为正权.
   :param progress: 同 :py:meth:`prepare`.
   :return: 独立的 :py:class:`pypbasex.PBasex` 模型.
   :raises pypbasex.errors.PBasexBasisNotPreparedError: 基组未就绪.
   :raises ValueError: 选集为空, 形状不匹配, 或阶数子集, 范围, 权重无效.

.. automethod:: pypbasex.PBasexBasis.save

   将就绪基组原子写入目录.

   :param path: 目标目录, 父目录必须存在, 不能覆盖现有目标.
   :return: ``None``.
   :raises pypbasex.errors.PBasexBasisNotPreparedError: 基组未就绪.
   :raises FileExistsError: 目标已经存在.
   :raises FileNotFoundError: 父目录不存在.

.. automethod:: pypbasex.PBasexBasis.load

   恢复就绪基组, 不重新积分; 各阶投影数组到需要时才加载.

   :param path: 现有基组工件目录.
   :return: 独立的就绪基组.
   :raises FileNotFoundError: 工件目录不存在.
   :raises pypbasex.errors.PBasexArtifactError: 工件格式, 完整性或版本校验失败; 按需读取某阶时也可能报文件错误.

属性
----

.. py:attribute:: pypbasex.PBasexBasis.geometry

   已验证的 :py:class:`pypbasex.geometry.DetectorGeometry`, 包括图像形状, 原点和半径.

.. py:attribute:: pypbasex.PBasexBasis.image_shape

   已验证的方形图像形状二元组.

.. py:attribute:: pypbasex.PBasexBasis.legendre_orders

   升序, 只读的 ``int64`` 阶数数组.

.. py:attribute:: pypbasex.PBasexBasis.radial_centers

   以像素为单位的只读基中心半径.

.. py:attribute:: pypbasex.PBasexBasis.sampling

   原生求解网格名称.

.. py:attribute:: pypbasex.PBasexBasis.dtype

   实际 NumPy 浮点类型.

.. py:attribute:: pypbasex.PBasexBasis.fwhm

   径向高斯半高全宽, 单位像素.

.. py:attribute:: pypbasex.PBasexBasis.radial_step

   标称基中心间距, 单位像素.

.. py:attribute:: pypbasex.PBasexBasis.n_theta

   极坐标准备所用角采样数.

.. py:attribute:: pypbasex.PBasexBasis.projection_step

   视线方向积分步长, 单位像素.

.. py:attribute:: pypbasex.PBasexBasis.projection_cutoff

   高斯指数的无量纲截断阈值.
