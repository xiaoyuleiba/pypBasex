底层数值模块
============

常规分析可直接使用 :doc:`api-basis` 和 :doc:`api-model`。以下接口可单独调用，便于检查各个计算步骤。

探测器几何与极坐标网格
--------------------------------------------------

.. index:: pair: 模块; pypbasex.geometry

.. py:module:: pypbasex.geometry
   :no-index-entry:

.. autoclass:: pypbasex.geometry.DetectorGeometry

   保存正方形探测器的几何参数。请用 ``create()`` 校验并创建实例。

   :ivar image_shape: 图像形状 ``(行数, 列数)``，两者相等且为正。
   :ivar origin: 从 0 开始的原点坐标 ``(行, 列)``，以像素为单位，允许小数。
   :ivar rmax: 模型采用的最大内接半径，单位为像素。

.. automethod:: pypbasex.geometry.DetectorGeometry.create

   校验几何参数并创建不可变的探测器几何对象。

   :param image_shape: 按行、列排列的两个相等的 Python 正整数 ``(N, N)``。
   :param origin: 图像内从 0 开始的行列坐标。默认取几何中心 ``((N-1)/2, (N-1)/2)``。
   :param rmax: 非负整数，最大值为原点到最近边界距离的向下取整值。传入 ``None`` 时取该上限。
   :return: 形状、原点和半径均已规范化的 ``DetectorGeometry`` 实例。

.. autoclass:: pypbasex.geometry.PolarSamplingGrid

   保存关于竖直轴对称的两组采样坐标。坐标矩阵的形状均为 ``(n_theta, n_radius)``。

   :ivar radii: 包含零的一维半径数组，单位为像素。
   :ivar theta: 从物理坐标的 ``+y`` 轴起算的一维角度数组，单位为弧度。
   :ivar rows: 每对镜像采样点共用的行坐标，允许小数。
   :ivar columns_positive: 原点列加上 ``r sin(θ)``。
   :ivar columns_negative: 原点列减去 ``r sin(θ)``。

.. autofunction:: pypbasex.geometry.detector_coordinates

   将数组行列坐标转换为以像素为单位的物理坐标。

   :param rows: 从 0 开始的行坐标，允许小数。
   :param columns: 从 0 开始的列坐标，允许小数。
   :param origin: 原点 ``(i0, j0)``，按行、列排列。
   :return: 两个数组 ``x = columns - j0`` 和 ``y = i0 - rows``。

.. autofunction:: pypbasex.geometry.polar_sampling_grid

   构造角度为第一轴、半径为第二轴的极坐标网格及其镜像。

   :param geometry: 已校验的探测器形状、原点和最大半径。
   :param n_theta: 从 ``+y`` 轴起在 ``[0, π)`` 内等距采样的角度数，默认为 180。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 半径从 0 到 ``rmax``、步长为 1 像素的 ``PolarSamplingGrid``，含镜像列坐标。

笛卡尔网格与图像采样
--------------------------------------------------

.. index:: pair: 模块; pypbasex.sampling

.. py:module:: pypbasex.sampling
   :no-index-entry:

.. autoclass:: pypbasex.sampling.CartesianSamplingGrid

   保存探测器右半区及其镜像的坐标。各数组形状均为 ``(n_rows, n_right_columns)``。

   :ivar rows: 像素行号。
   :ivar columns: 从原点列坐标向上取整所得的整数开始的列号。
   :ivar reflected_columns: 镜像列坐标 ``2*j0 - columns``，其中 ``j0`` 为原点列坐标，结果可为小数。
   :ivar radii: 到原点的距离，单位为像素。
   :ivar detector_cosine: 相对物理 ``+y`` 轴的方向余弦，原点处约定为 0。
   :ivar valid: 标记 ``radii <= rmax`` 的布尔掩码。

.. autofunction:: pypbasex.sampling.cartesian_sampling_grid

   构造右半区矩形网格及有效半径掩码。

   :param geometry: 已校验的探测器形状、原点和最大半径。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 包含像素坐标、镜像坐标和有效掩码的 ``CartesianSamplingGrid``。

.. autofunction:: pypbasex.sampling.sample_polar_image

   对关于竖直轴对称的两点作三次样条插值并等权平均，保留上下半区的差异。

   :param image: 所有元素均有限的二维探测器图像。
   :param grid: 两侧采样坐标均须位于图像内。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 形状为 ``(n_theta, n_radius)`` 的平均值数组。

.. autofunction:: pypbasex.sampling.sample_cartesian_image

   对关于竖直轴对称的两点作三次样条插值并等权平均，保留上下半区的差异。

   :param image: 所有元素均有限的二维探测器图像。
   :param grid: 右侧采样点须在图像内。镜像点越界时以常量 0 取样。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 形状为 ``(n_rows, n_right_columns)`` 的平均值数组。

径向与角向基函数
--------------------------------------------------

.. index:: pair: 模块; pypbasex.basis

.. py:module:: pypbasex.basis
   :no-index-entry:

.. autofunction:: pypbasex.basis.canonicalize_legendre_orders

   校验勒让德阶数，去重并按升序排列。

   :param legendre_orders: 由非负 Python 整数组成的非空勒让德阶数序列。传入 ``None`` 时使用 ``(0, 2)``。
   :return: 严格递增的只读一维 ``int64`` 数组。

.. autofunction:: pypbasex.basis.radial_centers

   生成径向高斯基函数的中心位置，单位为像素。

   :param rmax: 最大中心半径，须为非负 Python 整数。
   :param radial_step: 中心间距，须为 Python 正整数。本函数默认为 1。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 从 0 开始的中心数组。若步长不能整除最大半径，则在末尾追加 ``rmax``。

.. autofunction:: pypbasex.basis.gaussian_radial_basis

   计算各中心处峰值为 1 的径向高斯基函数。

   :param radii: 有限非负的一维半径数组，单位为像素。
   :param centers: 有限非负的一维高斯中心数组，单位为像素。
   :param fwhm: 高斯函数的半高全宽，须为正数，单位为像素。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 形状为 ``(n_centers, n_radii)`` 的基函数值数组。

.. autofunction:: pypbasex.basis.legendre_angular_basis

   在指定的角余弦上计算勒让德多项式。

   :param cosine: 取值在 ``[-1, 1]`` 内的有限一维余弦数组。
   :param legendre_orders: 由非负 Python 整数组成的非空勒让德阶数序列。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 形状为 ``(n_distinct_orders, n_points)`` 的数组，按去重后的阶数升序排列。

基函数的视线积分
--------------------------------------------------

.. index:: pair: 模块; pypbasex.projection

.. py:module:: pypbasex.projection
   :no-index-entry:

设高斯中心为 ``c``，半高全宽为 ``w``，截断阈值为 ``q``。以下三个函数的积分外半径为

.. math::

   R_{\max}=c+w\sqrt{q/(4\ln 2)}.

.. autofunction:: pypbasex.projection.project_basis_point

   沿视线对单个高斯径向基函数与勒让德多项式的乘积积分。

   :param detector_radius: 非负的探测器半径，单位为像素。
   :param detector_cosine: 相对 ``+y`` 轴的方向余弦，范围为 ``[-1, 1]``。
   :param radial_center: 非负的高斯中心半径，单位为像素。
   :param legendre_order: 单个勒让德阶数，须为非负 Python 整数。
   :param fwhm: 高斯函数的半高全宽，须为正数，单位为像素。
   :param projection_step: 沿视线方向的正积分步长，单位为像素。
   :param projection_cutoff: 高斯指数绝对值的无量纲正截断阈值。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 该探测点的投影值，类型为浮点数。

.. autofunction:: pypbasex.projection.project_polar_block

   对每个角度与每个半径的全部组合计算视线积分。

   :param radii: 有限非负的一维半径数组，单位为像素。
   :param detector_cosine: 相对 ``+y`` 轴的一维方向余弦数组，范围为 ``[-1, 1]``。长度与半径数组相互独立。
   :param centers: 有限非负的一维高斯中心数组，单位为像素。
   :param legendre_order: 单个勒让德阶数，须为非负 Python 整数。
   :param fwhm: 高斯函数的半高全宽，须为正数，单位为像素。
   :param projection_step: 沿视线方向的正积分步长，单位为像素。
   :param projection_cutoff: 高斯指数绝对值的无量纲正截断阈值。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 形状为 ``(n_theta, n_radius, n_centers)`` 的投影矩阵块。

.. autofunction:: pypbasex.projection.project_cartesian_block

   将半径与方向余弦按相同下标配对，逐点计算视线积分。

   :param radii: 有限非负的一维半径数组，单位为像素。
   :param detector_cosine: 相对 ``+y`` 轴的一维方向余弦数组，范围为 ``[-1, 1]``。长度须与半径数组相同。
   :param centers: 有限非负的一维高斯中心数组，单位为像素。
   :param legendre_order: 单个勒让德阶数，须为非负 Python 整数。
   :param fwhm: 高斯函数的半高全宽，须为正数，单位为像素。
   :param projection_step: 沿视线方向的正积分步长，单位为像素。
   :param projection_cutoff: 高斯指数绝对值的无量纲正截断阈值。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 形状为 ``(n_points, n_centers)`` 的投影矩阵块。

拟合信号与正向投影
--------------------------------------------------

.. index:: pair: 模块; pypbasex.forward

.. py:module:: pypbasex.forward
   :no-index-entry:

.. autofunction:: pypbasex.forward.build_fitted_input

   在未施加拟合掩码的原始采样网格上计算拟合信号。

   :param grid: 极坐标或笛卡尔采样网格。
   :param projected: 以整数阶数为键的字典。各值为未加掩码的 CSR 稀疏矩阵，行对应采样点，列对应基函数中心。
   :param legendre_orders: 与系数矩阵各行依次对应的非空一维阶数数组。
   :param coefficients: 有限的基函数系数矩阵，形状为 ``(n_orders, n_centers)``。
   :param dtype: 计算精度，仅支持 ``float64``。
   :param advance: 可选的进度回调，接收每阶已计算的采样行数。
   :return: 极坐标下形状为 ``(n_theta, rmax + 1)``。笛卡尔坐标下返回右半区矩形数组，无效像素填 0。

.. autofunction:: pypbasex.forward.build_calc_projection

   在完整探测器的像素坐标上直接计算拟合结果的正向投影。

   :param geometry: 已校验的探测器形状、原点和最大半径。
   :param radial_centers: 非空的一维高斯中心数组，单位为像素。
   :param legendre_orders: 与系数矩阵各行依次对应的非空一维阶数数组。
   :param coefficients: 有限的基函数系数矩阵，形状为 ``(n_orders, n_centers)``。
   :param fwhm: 高斯函数的半高全宽，须为正数，单位为像素。
   :param projection_step: 沿视线方向的正积分步长，单位为像素。
   :param projection_cutoff: 高斯指数绝对值的无量纲正截断阈值。
   :param dtype: 计算精度，仅支持 ``float64``。
   :param n_jobs: ``None`` 和 ``1`` 表示串行计算，其他非零整数遵循 Joblib 的并行任务设置。
   :param acceleration: 启用后，大网格上的 0 至 4 阶投影可复用移位径向矩。
   :param advance: 可选的进度回调，接收已计算的像素与阶数组合数。
   :return: 按行、列排列的完整投影图像，半径超过 ``geometry.rmax`` 的位置填 0。

加权奇异值分解与求解
--------------------------------------------------

.. index:: pair: 模块; pypbasex.solver

.. py:module:: pypbasex.solver
   :no-index-entry:

.. autoclass:: pypbasex.solver.SVDFactors

   保存按残差权重缩放的设计矩阵的经济型奇异值分解。令 ``k = min(m, n_basis)``。``factorize_weighted()`` 返回的数组均为只读。

   :ivar u: 左奇异向量矩阵，形状为 ``(m, k)``。原始行数为 ``n_samples``，角向压缩后为 ``n_modes * n_fit_radii``。
   :ivar s: 按降序排列的 ``k`` 个奇异值。
   :ivar vh: 右奇异向量矩阵的转置，形状为 ``(k, n_basis)``。
   :ivar weights: 长度为 ``n_samples`` 的残差乘子，始终对应原始采样行，同时作用于设计矩阵和观测数据。
   :ivar angular: 原始角度网格上的列正交归一矩阵，形状为 ``(n_theta, n_modes)``。未压缩时为 ``None``。

.. automethod:: pypbasex.solver.SVDFactors.expand

   将角向压缩后的数据展开到原始采样行。

   :param rows: 压缩时形状为 ``(n_modes * n_fit_radii, batch)``，每列对应一组数据。
   :return: 形状为 ``(n_samples, batch)`` 的数组。未压缩时原样返回。

.. autofunction:: pypbasex.solver.assemble_polar_design

   将极坐标投影块排列为二维设计矩阵。

   :param projected: 有限非空数组，形状为 ``(n_orders, n_theta, n_radius, n_centers)``。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 形状为 ``(n_theta*n_radius, n_orders*n_centers)`` 的矩阵。行下标中半径变化最快，列下标中中心变化最快。

.. autofunction:: pypbasex.solver.factorize_weighted

   按残差权重缩放设计矩阵的各行，再执行经济型奇异值分解。

   :param design_matrix: 形状为 ``(n_samples, n_basis)`` 的有限非空矩阵。
   :param weights: 每个采样点对应一个有限非负乘子，至少一个为正。``None`` 表示全部取 1。
   :param dtype: 计算精度，仅支持 ``float64``。
   :return: 供 ``solve_weighted()`` 使用的只读分解因子和权重，封装为 ``SVDFactors``。

.. autofunction:: pypbasex.solver.validate_rcond

   校验相对截断阈值并转换为浮点数。

   :param rcond: 有限非负实数，不接受布尔值。
   :raises TypeError: 输入为布尔值或非实数。
   :raises ValueError: 输入为负数或非有限值。

.. autofunction:: pypbasex.solver.solve_weighted

   用截断奇异值分解求解单组加权拟合问题。

   :param factors: 加权设计矩阵的分解因子及残差权重。
   :param data: 加权前的有限一维观测向量，每个采样行对应一个值。函数内部应用已保存的权重。
   :param rcond: 有限非负的相对截断阈值。仅保留严格大于最大奇异值乘以 ``max(rcond, eps(dtype)*max(n_samples, n_basis))`` 的奇异值。
   :return: 保留的奇异子空间内的最小范数系数向量。

从系数构建反演结果
--------------------------------------------------

.. py:currentmodule:: pypbasex.result

.. autofunction:: pypbasex.result.build_result

   由基函数系数重建径向物理量，可同时生成两种坐标下的中心切片。

   :param geometry: 已校验的探测器形状、原点和最大半径。
   :param radial_centers: 非空的一维高斯中心数组，单位为像素。
   :param legendre_orders: 与系数矩阵各行对应的严格递增非负阶数。
   :param coefficients: 有限的基函数系数矩阵，形状为 ``(n_orders, n_centers)``。
   :param fwhm: 高斯函数的半高全宽，须为正数，单位为像素。
   :param fitted_input: 原始采样网格上所有元素均有限的二维拟合信号。
   :param sampled_input: 加权前的原始采样值。仅由系数构建结果时可省略。
   :param sampling: 记录在结果中的采样方式，取 ``"polar"`` 或 ``"cartesian"``。
   :param reconstruct: 是否重建笛卡尔和极坐标中心切片，默认启用。
   :param dtype: 计算精度，仅支持 ``float64``。
   :param advance: 可选的进度回调，接收每个计算块已重建的像素数。
   :return: ``PBasexResult`` 实例。径向输出的第一轴为阶次，数组均为只读。
