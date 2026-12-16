底层数值模块
============

下面列出示例涉及的数值步骤与辅助模块. 签名和英文源码说明由 Sphinx 自动提取. 常规分析使用 :doc:`api-basis` 和 :doc:`api-model` 即可.

``DetectorGeometry.create`` / ``detector_coordinates``
   校验图像尺寸, 原点和内接半径; 或将行列坐标转换为物理 x, y, 向右和向上为正.

``PolarSamplingGrid`` / ``polar_sampling_grid``
   构造角度优先的极坐标数组, 保存左右镜像位置; 角度在 [0, π) 均匀取样.

``CartesianSamplingGrid`` / ``cartesian_sampling_grid``
   构造右半侧的矩形阵列以及反射列和有效半径掩码.

``sample_polar_image`` / ``sample_cartesian_image``
   在两侧镜像位置进行三次插值并平均; 分别返回极坐标网格或右半边矩形. 后者需另用掩码选取半径有效点.

``canonicalize_legendre_orders`` / ``radial_centers``
   整理非负整数阶数与像素半径序列; 默认阶数为 0, 2, 径向序列始终包含 0 与 rmax.

``gaussian_radial_basis`` / ``legendre_angular_basis``
   分别在半径网格和角余弦上计算径向与角向基函数; 输出首轴分别为基中心和阶数.

``project_basis_point`` / ``project_polar_block`` / ``project_cartesian_block``
   视线积分: 依次对应单个点和单个基函数, 独立的半径/角度轴, 以及一一配对的笛卡尔采样点. 返回标量,(角度, 半径, 中心) 或 (点, 中心).

``build_fitted_input`` / ``build_calc_projection``
   分别计算原生网格上的拟合值和完整探测器上的正向投影; 不是逆反演切片.

``SVDFactors`` / ``assemble_polar_design`` / ``factorize_weighted``
   极坐标投影块可展开为二维设计矩阵; 逐行应用残差权重后进行经济型 SVD, 返回只读因子.

``validate_rcond`` / ``solve_weighted``
   检验非负有限相对阈值, 并用已有因子求一维观测的截断 SVD 解.

``build_result``
   由基函数系数建立径向量, 各向异性与可选中心切片, 返回只读数组.

.. include:: ../_shared/api-modules.rst
