分析自己的探测器图像
====================

以下示例假定图像中心, 竖直对称轴与可用半径范围均已校准. 请将文件路径和几何
参数替换为实际探测器的数据.

.. code-block:: python

   from pathlib import Path

   import numpy as np
   from pypbasex import PBasex, PBasexBasis

   image = np.load("detector.npy", allow_pickle=False)
   basis = PBasexBasis(
       image.shape,
       origin=(40.0, 40.0),
       rmax=39,
       legendre_orders=[0, 2],
       sampling="polar",
   ).prepare(n_jobs=1)

   model = basis.factorize(radial_center_range=(0, 38), fit_radius=(0, 39))
   Path("artifacts").mkdir(exist_ok=True)
   model.save("artifacts/vmi-model")
   model = PBasex.load("artifacts/vmi-model")
   result = model.transform(image, reconstruct=True)
   fitted_detector = model.project(result)
   radial_yield = result.intensity

关键参数与流程说明
------------------

- **基组准备, 分解与复用.** 调用 ``prepare()`` 计算投影基组, 调用
  ``factorize()`` 按选定的子集, 半径掩码和可选权重构建可复用的 SVD 因子.
  几何设置与预处理一致的图像可共用同一模型. 基组和模型的 ``save()`` 在
  已有的父目录下创建新的保存目录. 每次保存使用新路径, 复用已有文件时调用
  ``load()``. 采集元数据请另行保存. 保存模型时也可指定
  ``compression="compressed"``.
- **子集选择与权重.** ``radial_center_range`` 按中心半径筛选 **基函数列**,
  ``fit_radius`` 按半径筛选 **探测器采样行**; 二者均不直接等同于能量窗口.
  ``weights`` 指定的是完整原生采样网格上的残差乘子 (而非原始计数). 处理
  配对数据时, 应使用相同的模型与权重.
- **正则化, 精度与性能.** ``transform()`` 的 ``rcond`` 用于设置相对奇异值
  截断阈值; 即使设为 0, 仍会保留由机器精度决定的数值秩下限. 全部计算均在
  ``float64`` 下执行; 建议在已知输入上检查残差与恢复效果, 并评估
  ``rcond``, ``radial_step`` 与 ``legendre_orders`` 变化带来的敏感性.
  尽管准备好的基组是稀疏矩阵, 分解过程仍会分配稠密 SVD 数组, 因此建议先用
  较小裁切图像测试并复用已保存的因子. ``n_jobs`` 仅适用于 ``prepare()`` 与
  ``project()``.
- **不确定度传播.** 向 ``transform()`` 传入 ``variance="poisson"`` 或显式
  像素方差数组, 可在 ``result.uncertainty`` 中获得逐点标准差, 同半径协方差
  以及径向积分区间的线性误差传播; 详见 :doc:`uncertainty`.
- **输出与正向检查.** ``result.fitted_input`` 保存原生求解网格上的拟合
  信号; ``model.project(result)`` 则在完整笛卡尔探测器网格上计算拟合的
  正向投影, 便于与输入图像直接比较. ``result.sliced`` 是重建的笛卡尔中心
  切片; 传入 ``reconstruct=False`` 可跳过该切片的计算, 同时保留
  ``fitted_input`` 与全部径向输出.
- **索引与径向物理量.** ``coefficients`` 的形状为 ``(n_orders, n_centers)``,
  ``harmonics`` 的形状为 ``(n_orders, rmax + 1)``, 二者的第一维均按
  ``legendre_orders`` 中的位置索引, 而非直接以勒让德阶数作为行号. 请通过
  ``result.legendre_orders`` 与 ``result.beta_orders`` 查找对应行索引.
  当拟合包含 0 阶时, ``intensity`` 为 :math:`4\pi r^2 H_0(r)`, ``beta``
  保存各非零阶的 :math:`H_\ell / H_0`; 否则二者均为 ``None``. 在强度接近
  零的区域, 应谨慎解读各向异性比值.

将半径换算为动能
----------------

pypBasex 返回的半径以像素为单位, 而非电子动能. 若已通过独立校准得到
:math:`E = a r^2 + b`, 可据此转换横轴. 若需报告单位能量内的计数, 应先将
径向分箱的 **边界** 变换到能量轴, 再将各分箱产额除以对应的能量宽度 (也可
在远离原点处乘以 :math:`\mathrm{d}r / \mathrm{d}E`). 仅替换横轴刻度标注
并不能把 :math:`\mathrm{d}N / \mathrm{d}r` 转换为
:math:`\mathrm{d}N / \mathrm{d}E`.
