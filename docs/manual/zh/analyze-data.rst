探测器图像分析流程
==================

下面的示例假定图像中心、竖直对称轴及有效半径范围均已完成校准。
实际使用时，请将输入路径与几何参数替换为对应探测器的真实配置。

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

- **基组准备、分解与持久化复用。**
  调用 ``prepare()`` 计算投影基组，调用 ``factorize()`` 按选定的阶数子集、半径范围及残差权重构建可复用的 SVD 模型。
  几何参数与预处理一致的所有图像可共用同一模型。
  ``save()`` 会在已存在的父目录下创建新目录，不覆盖已有目录；复用已保存的基组或模型时直接调用 ``load()``，实验采集元数据建议单独归档。
  保存模型时可通过 ``compression="compressed"`` 写入压缩归档。
- **子集筛选与残差权重。**
  ``radial_center_range`` 按基函数中心半径筛选 **设计矩阵列**，``fit_radius`` 按探测器半径筛选 **采样行**，二者均不等同于直接施加能量窗口。
  ``weights`` 在完整原生采样网格上指定残差乘子（而非原始计数）。
  处理配对数据时，应始终保持相同的模型与权重设置。
- **正则化、数值精度与性能。**
  ``transform()`` 通过 ``rcond`` 设定相对奇异值截断阈值；即使设为 0，仍保留由双精度机器精度决定的数值秩下限。
  所有核心运算均在 ``float64`` 下完成。
  虽然准备阶段以稀疏矩阵存储投影基组，但分解阶段会分配稠密 SVD 数组；对于满足条件的极坐标网格，首次调用 ``prepare()`` 时会自动启用角向 QR 压缩以显著缩小分解规模（详见 :ref:`opt-polar-qr`）。
  建议先在较小裁切尺寸上检验残差以及结果对 ``rcond``、``radial_step`` 与 ``legendre_orders`` 的敏感性。
  并行参数 ``n_jobs`` 适用于 ``prepare()`` 与 ``project()``。
- 保留原模型，对独立泊松计数调用 ``u = result.compute_uncertainty()``。计算按半径分批流式执行，返回独立的误差结果。
- 默认 ``mode="cartesian"`` 返回探测器数组。``mode="polared"`` 按角度和整数半径排列，笛卡尔模型使用 180 个角度。默认按系数计算投影。``use_fitting=True`` 从原生拟合值重采样，极坐标转笛卡尔采用径向三次样条，反向采用双线性插值。相同极坐标网格直接复用投影基。
- 径向结果和切片在首次访问时计算并复用。
- **数组索引与径向物理量。**
  ``coefficients`` 的形状为 ``(n_orders, n_centers)``，``harmonics`` 的形状为 ``(n_orders, rmax + 1)``，二者的第 0 轴均按 ``legendre_orders`` 中的位置索引，而非直接以勒让德阶数作为行号。
  请通过 ``result.legendre_orders`` 与 ``result.beta_orders`` 定位对应行。
  当拟合包含 0 阶时，``intensity`` 给出径向产额 :math:`4\pi r^2 H_0(r)`，``beta`` 给出各阶比值 :math:`H_\ell / H_0`\ （零阶恒为 1）；未拟合零阶时读取任一字段都会抛出 ``ValueError``。
  在强度接近零的区域应谨慎解读各向异性比值。

半径向动能谱的换算
------------------

pypBasex 输出的半径单位为像素，而非粒子动能。
若已通过独立标定获得关系 :math:`E = a r^2 + b`，可据此换算横轴。
若需以“单位能量内的计数”表示能谱密度，应先将径向分箱的 **边界** 映射至能量轴，再将各分箱产额除以对应的能量宽度（或在远离原点处乘以雅可比因子 :math:`\mathrm{d}r / \mathrm{d}E`）；仅替换横轴刻度并不能把 :math:`\mathrm{d}N / \mathrm{d}r` 转化为 :math:`\mathrm{d}N / \mathrm{d}E`。

当标定关系无零点偏移（即 :math:`E = k r^2`）时，可直接调用 :py:func:`pypbasex.tools.energy_spectrum` 计算能谱密度：

.. math::

   E = k r^2, \qquad Y(r) = 4\pi r^2 H_0(r), \qquad
   S(E) = \frac{Y(r)}{2 k r} = \frac{2\pi r H_0(r)}{k}.

当启用标准差输出（``uncertainty=u``）时，标定系数 :math:`k` 及可选归一化参数均视作精确常量。

按分析目标选择接口
------------------

- **常规完整反演**：``model.transform(image)``
- **极坐标角向 QR 加速**：``basis.prepare()``
- **仅求径向谱并跳过中心切片**：``model.transform(image).harmonics``
- **独立原始泊松计数的误差传播**：``result.compute_uncertainty()``
- **带符号图像或外部方差传播**：``result.adjoint(weights)``\ （详见 :doc:`uncertainty`）
- **全探测器正向投影与快速预览**：``model.project(result)`` 或传入 ``use_fitting=True``
- **非整数笛卡尔镜像的直接积分投影**：``model.project(result)``
- **零偏移标定动能谱**：``tools.energy_spectrum(result, k)``
- **单次曝光 LPECD 组合**：``tools.pecd.lpecd(result)``
- **独立双偏振配对 PECD 处理**：``tools.pecd.paired_process(left, right)``

关于误差传播与数值加速的数学细节请参阅 :doc:`uncertainty`，完整辅助工具说明请参阅 :doc:`api-tools`。
