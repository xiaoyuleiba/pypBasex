用于自己的探测器图像
====================

以下示例假定中心, 轴向和可用半径已经校准. 请替换文件名和几何参数.

.. code-block:: python

   import numpy as np
   from pypbasex import PBasex, PBasexBasis

   image = np.load("detector.npy", allow_pickle=False)
   basis = PBasexBasis(
       image.shape, origin=(40.0, 40.0), rmax=39,
       legendre_orders=[0, 2], sampling="polar",
   ).prepare(n_jobs=1)

   model = basis.factorize(radial_center_range=(0, 38), fit_radius=(0, 39))
   model.save("artifacts/vmi-model")
   model = PBasex.load("artifacts/vmi-model")
   result = model.transform(image, reconstruct=True)
   fitted_detector = model.project(result)
   radial_yield = result.intensity

- ``prepare()`` 生成投影基组. ``factorize()`` 选择掩码, 权重和基组子集,
  并构造可复用的 SVD 因子. 几何及预处理兼容的图像可共用该模型.
  ``PBasexBasis.save/load`` 和 ``PBasex.save/load`` 以目录形式保存;
  使用不同的目标路径, 另外保存采集元数据. 模型可用
  ``compression="compressed"`` 保存.
- ``radial_center_range`` 按基中心选择矩阵的 **列** ,
  ``fit_radius`` 按探测器半径选择拟合的 **行** , 二者均不是能量窗口.
  ``weights`` 是覆盖整个采样网格的残差乘子, 不是计数; 应恰当估计权重,
  对配对数据保留同一模型.
- ``transform()`` 的 ``rcond`` 设置相对奇异值截断, 即使设为 0, 也仍有
  浮点精度决定的数值秩下限. 改变 dtype 会改变该下限. 建议先用 float64,
  利用已知输入检查残差和恢复效果, 并检查截断, 径向间距和阶数变化带来的影响.
  基组虽为稀疏矩阵, SVD 仍会生成稠密数组; 先用小裁切图并复用因子.
  ``n_jobs`` 可用于基组准备和直接投影, 不是 ``transform()`` 的选项.
- ``fitted_input`` 是原生求解网格上的拟合数组. ``model.project(result)``
  生成完整探测器平面上的拟合投影, 可与输入比较. ``sliced`` 是反演所得的
  笛卡尔中心切片, 不是原图, 也不是投影. ``reconstruct=False`` 可以省略
  该切片, 但仍会返回 ``fitted_input`` 和径向输出.
- ``coefficients`` 的两维分别为 Legendre 阶数的 **位置** 及基中心的位置;
  ``harmonics`` 的第二维改为半径. 用 ``result.legendre_orders`` 和
  ``result.beta_orders`` 查询阶数, 不能假定阶数就是行号. 如果拟合包含 0 阶,
  则 ``intensity`` 为 :math:`4\pi r^2H_0(r)`, 而 ``beta`` 存放非零阶
  的 :math:`H_\ell/H_0`; 否则两者均为 ``None``. 强度接近零时, 即使算出
  有限的比值也不一定可靠.

pypBasex 返回以像素为单位的半径, 不直接给出电子动能. 若独立校准得到
:math:`E=a r^2+b`, 可据此转换横轴. 要报告单位能量的计数, 应将径向分箱
**边界** 变换到能量轴, 并用对应分箱产额除以能量箱宽; 也可以在远离原点的
区域乘以 :math:`\mathrm{d}r/\mathrm{d}E`. 只更换横轴标注不会把
:math:`\mathrm{d}N/\mathrm{d}r` 变成 :math:`\mathrm{d}N/\mathrm{d}E`.
