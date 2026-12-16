底层数值模块
============

以下概述构成 :py:class:`pypbasex.PBasexBasis` 与 :py:class:`pypbasex.PBasex`
的各个底层数值模块; 完整函数签名与详细说明以英文附于其后. 常规分析直接使用
:doc:`api-basis` 与 :doc:`api-model` 的高层接口即可.

``DetectorGeometry.create`` / ``detector_coordinates``
   校验图像尺寸, 原点与内接半径; 或将行列坐标转换为向右和向上为正的物理 ``x``, ``y`` 坐标.

``PolarSamplingGrid`` / ``polar_sampling_grid``
   构造角度优先的极坐标采样数组与左右镜像位置; 角度在 ``[0, π)`` 内均匀分布.

``CartesianSamplingGrid`` / ``cartesian_sampling_grid``
   构造右半侧的笛卡尔矩形网格, 对应镜像列及有效半径掩码.

``sample_polar_image`` / ``sample_cartesian_image``
   在左右镜像位置作三次样条插值并取平均, 分别返回极坐标网格或右半侧矩形; 后者需配合有效半径掩码选取点.

``canonicalize_legendre_orders`` / ``radial_centers``
   整理非负整数勒让德阶数与像素半径序列; 默认阶数为 ``[0, 2]``, 径向中心序列始终包含 0 与 ``rmax``.

``gaussian_radial_basis`` / ``legendre_angular_basis``
   分别在半径网格与角余弦上计算径向高斯基函数与勒让德角向基函数; 输出首轴分别为基函数中心与阶数.

``project_basis_point`` / ``project_polar_block`` / ``project_cartesian_block``
   计算视线方向积分, 依次对应单点单基函数, 独立角度/半径轴以及配对笛卡尔采样点; 返回标量, ``(角度, 半径, 中心)`` 或 ``(点, 中心)``.

``build_fitted_input`` / ``build_calc_projection``
   分别计算原生网格上的拟合正向信号与完整探测器网格上的正向投影.

``SVDFactors`` / ``assemble_polar_design`` / ``factorize_weighted``
   将极坐标投影块展开为二维设计矩阵, 逐行施加残差权重后执行经济型 SVD, 返回只读因子.

``validate_rcond`` / ``solve_weighted``
   校验有限非负的相对截断阈值, 并利用已有因子求一维观测向量的截断 SVD 解.

``build_result``
   由基函数系数构建径向物理量, 各向异性与可选中心切片, 返回只读数组.

.. include:: ../_shared/api-modules.rst
