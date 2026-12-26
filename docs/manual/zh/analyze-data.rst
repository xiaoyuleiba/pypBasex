探测器图像分析流程
==================

下面的流程假定图像中心、竖直对称轴及有效半径范围均已完成校准。
实际分析时，请将文件路径与几何参数替换为对应实验的真实配置。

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

   result = model.transform(image)
   fitted_detector = model.project(result)
   preview = model.project(result, use_fitting=True, n_jobs=2)
   radial_yield = result.intensity

核心参数与流程要点
------------------

- **基组准备、分解与复用。**
  调用 ``prepare()`` 计算投影基组，调用 ``factorize()`` 按选定的勒让德阶数子集、半径掩码及可选残差权重构建可复用的 SVD 模型。
  在满足条件的极坐标网格上，``prepare()`` 会自动启用角向 QR 压缩以缩减分解规模（详见 :ref:`opt-polar-qr`）。
  几何参数与预处理一致的所有图像可共用同一已分解模型。
  两类 ``save()`` 方法均将结果写入尚不存在的新目录（不覆盖已有路径），后续可通过 ``load()`` 直接载入；``PBasex.save()`` 还支持 ``compression="compressed"`` 压缩存储。
- **子集筛选与残差权重。**
  ``radial_center_range`` 按高斯中心半径筛选 **基函数列**，``fit_radius`` 按投影半径筛选 **探测器采样行**，二者均不等同于直接施加动能窗口。
  ``weights`` 在完整原生采样网格上指定非负残差乘子。
  进行配对比较时，所有数据集应始终共用同一模型与权重配置。
- **正则化与并行计算。**
  ``transform()`` 中的 ``rcond`` 设定相对奇异值截断阈值，用于抑制放大噪声的弱模式。
  全部核心计算均在 ``float64`` 精度下执行。
  批量处理前，建议先在代表性帧上检验拟合残差以及结果对 ``rcond``、``radial_step`` 与 ``legendre_orders`` 的敏感性。
  ``prepare()`` 与 ``project()`` 均支持通过 ``n_jobs`` 开启并行计算。
- **按需输出与正向投影验证。**
  ``transform()`` 求解基函数系数，径向物理量与中心切片均在首次访问时计算并缓存。
  如需检验重建分布对实测图像的复现程度，可调用 ``model.project(result)`` 在笛卡尔探测器网格（默认 ``mode="cartesian"``）或极坐标网格（``mode="polared"``，笛卡尔模型采用 180 个角度）上计算正向投影。
  默认直接由拟合基函数投影，适用于定量残差检验；传入 ``use_fitting=True`` 则对原生拟合值重采样（极坐标转笛卡尔采用径向三次样条，笛卡尔转极坐标采用双线性插值），适合快速目视检查。
- **解析不确定度传播。**
  对于独立的原始泊松计数图像，在保持原 ``model`` 存活的前提下调用 ``u = result.compute_uncertainty()``，即可获得独立的 :py:class:`~pypbasex.uncertainty.Uncertainty` 误差报告，提供逐点标准差、同半径阶间协方差及跨半径线性方差查询（详见 :doc:`uncertainty`）。
- **数组索引与径向物理量。**
  ``coefficients`` 的形状为 ``(n_orders, n_centers)``，``harmonics`` 的形状为 ``(n_orders, rmax + 1)``。
  两者的第 0 轴均按 ``legendre_orders`` 中的位置索引，而非直接以勒让德阶数整数作为行号；请借助 ``result.legendre_orders`` 与 ``result.beta_orders`` 定位对应阶次。
  拟合包含 0 阶时，``intensity`` 给出径向产额 :math:`4\pi r^2 H_0(r)`，``beta`` 给出各向异性比值 :math:`H_\ell / H_0`\ （0 阶恒为 1）；若未拟合 0 阶，访问任一字段都会抛出 ``ValueError``。
  在强度趋近于零的区域应谨慎解读各向异性比值。

半径向动能谱的换算
------------------

pypBasex 报告的径向物理量以像素而非动能为单位。
若已通过独立标定获得关系 :math:`E = a r^2 + b`，可据此映射横轴。
若需以“单位能量内的计数”表示能谱密度，应先将径向分箱的 **边界** 变换至能量轴，再将各分箱产额除以对应的能量宽度（或在远离原点处乘以雅可比因子 :math:`\mathrm{d}r / \mathrm{d}E`）；仅替换横轴刻度并不能把 :math:`\mathrm{d}N / \mathrm{d}r` 转化为 :math:`\mathrm{d}N / \mathrm{d}E`。

当标定关系无零点偏移（:math:`E = k r^2`）时，:py:func:`pypbasex.tools.energy_spectrum` 可直接计算能谱密度：

.. math::

   E = k r^2, \qquad Y(r) = 4\pi r^2 H_0(r), \qquad
   S(E) = \frac{Y(r)}{2 k r} = \frac{2\pi r H_0(r)}{k}.

当通过 ``uncertainty=u`` 请求标准差时，标定系数 :math:`k` 及可选归一化因子均按精确常量处理。

按分析目标选择接口
------------------

- **标准反演**：``model.transform(image)``
- **仅提取径向谐波**：``model.transform(image).harmonics``
- **独立泊松计数不确定度**：``result.compute_uncertainty()``
- **带符号数据或外部像素方差**：``result.adjoint(weights)``\ （详见 :doc:`uncertainty`）
- **全探测器正向投影与预览**：``model.project(result)`` 或 ``use_fitting=True``
- **零偏移标定动能谱**：``tools.energy_spectrum(result, k)``
- **单次曝光 LPECD 组合**：``tools.pecd.lpecd(result)``
- **配对螺旋度 PECD 分析**：``tools.pecd.paired_process(left, right)``

解析不确定度传播与精确数值重构详见 :doc:`uncertainty`，完整辅助工具参考详见 :doc:`api-tools`。
