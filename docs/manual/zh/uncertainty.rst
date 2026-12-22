像素不确定度传播
================

在固定几何参数, 基函数, 残差权重与奇异值截断后, pBasex 反演是从探测器像素
到径向谐波的线性映射. 向 ``transform()`` 传入像素方差不会改变拟合得到的谐波
系数, 而是将传播结果写入 ``result.uncertainty``; 省略 ``variance`` 时,
``result.uncertainty`` 为 ``None``.

对于相互独立的原始事件计数, 可直接传入 ``variance="poisson"``, 以每个像素的
观测计数作为方差估计. 若以已知曝光时间比 :math:`a` 从信号曝光 :math:`S` 中
扣除独立背景曝光 :math:`B`, 则扣除背景后的图像与逐像素方差数组为

.. math::

   X_i = S_i - a B_i, \qquad v_i = S_i + a^2 B_i.

显式传入的 ``variance`` 须为与探测器图像同形, 有限且非负的数组, 单位为图像
单位的平方. 若图像乘以固定增益 :math:`g`, 对应像素方差须乘以 :math:`g^2`.
``variance`` 指定误差传播所用的统计噪声模型, 不同于 ``factorize()`` 中作用
于最小二乘目标函数的残差权重 ``weights``. 由于该模型假设各像素相互独立,
外部平滑处理引入的像素间相关性无法仅由逐像素方差数组描述. 在列数为奇数且原点
居中的探测器上, 逐点协方差传播会对镜像列作解析折叠, 与完整探测器计算在浮点
舍入精度内等价 (详见 :ref:`opt-mirror-covariance`).

计算径向区间的积分产额
----------------------

:download:`示例脚本 <../_shared/uncertainty.py>` 构造一幅以
``(行, 列) = (10, 10)`` 为中心的 21 × 21 扣除背景图像, 并拟合 0 至 4 阶勒让
德谐波. 切片 ``4:9`` 选取半径 4 至 8 px 的五个单位间距采样点; 在
``result.harmonics`` 中, 第 0 行对应 :math:`H_0`, 第 1 行对应 :math:`H_1`.

.. literalinclude:: ../_shared/uncertainty.py
   :language: python

运行该脚本可得到以下参考输出:

.. code-block:: text

   Yield [4, 8] px = 264066.8, SD = 650.5
   Q(6) = -0.03928, SD = 0.02429

保留不同半径之间的协方差
------------------------

同一探测器像素往往同时影响多个重建半径, 因此直接将区间内 ``intensity_std``
的平方相加会遗漏跨半径协方差. 对任意与 ``result.harmonics`` 同形的权重数组
:math:`A`, 记 :math:`T` 为从展平探测器图像到展平谐波系数的固定线性算子, 则
对应线性泛函, 其在探测器空间中的灵敏度梯度以及与另一线性泛函 :math:`Y_B`
的协方差分别为

.. math::

   Y_A = \sum_{\ell,r} A_{\ell r} H_\ell(r), \qquad
   G_A = T^\mathsf{T}\operatorname{vec}(A), \qquad
   \operatorname{Cov}(Y_A, Y_B) = \sum_i v_i G_{A,i} G_{B,i}.

调用 ``u.adjoint(a)`` 可返回探测器坐标下的灵敏度分布 :math:`G_A`,
``u.linear_variance(a)`` 计算 :math:`\operatorname{Var}(Y_A)`,
``u.linear_covariance(a, b)`` 则计算 :math:`\operatorname{Cov}(Y_A, Y_B)`
(在上例中即区间积分产额与按相同球壳权重积分的一阶谐波之间的协方差). 相比
之下, ``harmonics_cov[:, :, r]`` 仅记录单个半径 :math:`r` 处各阶次之间的协方差.

归一化谐波组合
--------------

针对单幅图像的归一化线性组合, ``result.normalized_combination()`` 接受从已
拟合勒让德阶次到实数权重的映射, 并在各半径处返回比值及其一阶近似标准差.
示例脚本计算的物理量为

.. math::

   Q(r) = \frac{2 H_1(r) - H_3(r) / 2}{H_0(r)}.

拟合必须包含 0 阶以及字典中指定的全部阶次. 在 ``beta_valid`` 为 ``False``
的半径处, 比值与标准差均为 ``NaN``; 可借助 ``beta_snr`` 按分析需求施加信噪
比阈值. 在低信噪比区域, 一阶比值近似可能低估不确定度, 此时应通过重复模拟
曝光并执行完整反演来检验置信区间的覆盖率.

处理配对的 :doc:`pecd` 测量数据时, 应先对未经归一化的奇数阶谐波作差, 对各向
同性谐波求和后再相除, 而非组合单幅图像的比值. 若两种螺旋度曝光共用同一背景
测量, 重采样时应保持采集块的配对关系, 并在每次重复中重新执行背景扣除. 不确
定度数组结构与有效性掩码的完整说明见 :doc:`api-result`.
