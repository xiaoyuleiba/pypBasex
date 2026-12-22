数值优化与浮点等价性
====================

为避免在大尺寸探测器上重复计算积分与像素灵敏度, pypBasex 在 ``float64`` 精度
下采用三项代数等价的数值重构: 极坐标基组准备中的移位径向矩共享, 直接正向投影
中的等半径复用, 以及逐点协方差传播中的镜像列折叠.

这三项优化在同一离散网格上与直接计算在精确算术下完全等价, 既不引入径向插值,
也不改变求积节点或截断范围. 由于有限求和与插值坐标的求值次序不同, 所得结果与
未优化路径之间可能出现浮点舍入级别的数值差异 (在 ``float64`` 下通常为
:math:`10^{-14}` 至 :math:`10^{-12}`). 本章记录三项优化的数学恒等式, 适用条
件以及浮点舍入特性.

.. _opt-polar-moments:

极坐标投影中的径向矩共享
------------------------

对于 0 至 4 阶勒让德项, 逐阶独立计算投影基函数会在视线方向上重复求值相同的
半径与高斯函数. 默认设置 ``prepare(acceleration=True)`` 时, 只要满足
``sampling="polar"``, ``n_theta >= 16`` 且所有请求阶数均在 0 至 4 之间,
pypBasex 便会启用加速路径; 其余配置 (如笛卡尔采样, 角度数少于 16, 包含高于
4 阶的项或设置 ``acceleration=False``) 则使用常规逐阶路径. 由于已准备的基组
会缓存计算结果, 对比 ``acceleration=True`` 与 ``acceleration=False`` 时应创建
两个独立的基组实例:

.. code-block:: python

   from pypbasex import PBasexBasis

   options = dict(
       image_shape=(101, 101),
       sampling="polar",
       n_theta=180,
       legendre_orders=[0, 1, 2, 3, 4],
   )
   accelerated = PBasexBasis(**options).prepare(acceleration=True)
   standard = PBasexBasis(**options).prepare(acceleration=False)

沿用 :doc:`principle` 的记号, 设 :math:`w` 为视线坐标, :math:`c = \cos\theta`
为探测器方向余弦, :math:`W_k` 为径向中心 :math:`R_k` 在探测器半径 :math:`\rho`
处的有限视线截断长度:

.. math::

   r = \sqrt{\rho^2 + w^2}, \qquad a = \rho / r, \qquad
   Q_{\ell k}(\rho, \theta) = 2 \int_0^{W_k} G_k(r)\, P_\ell(a c)\,\mathrm{d}w,

其中 :math:`r = 0` 时取 :math:`a = 0`. 单一轴向投影不能直接乘以 :math:`P_\ell(c)`
得到一般角度的投影, 因为 :math:`a` 沿视线方向变化: 例如在 :math:`c = 1/\sqrt{3}`
处 :math:`P_2(c) = 0`, 但对一切 :math:`w > 0` 均有 :math:`P_2(a c) = (a^2 - 1)/2 < 0`,
因此真实的二阶投影严格为负.

为此, 令 :math:`t = c^2` 与 :math:`q = a^2 - 1` (在 :math:`a \approx 1` 时直接
对小量 :math:`q` 积分可避免相近大数相减的精度损失), 定义五个与角度无关的移位
径向矩 (暂省略下标 :math:`\rho, k`):

.. math::

   \begin{pmatrix} S_0 \\ S_1 \\ S_2 \\ S_3 \\ S_4 \end{pmatrix}
   = 2 \int_0^{W_k} G_k(r)
   \begin{pmatrix} 1 \\ a \\ q \\ a q \\ q^2 \end{pmatrix}\,\mathrm{d}w.

将 :math:`a^2 = 1 + q` 代入各阶勒让德多项式并逐项积分, 即可由同一组径向矩在任意
极角处恢复全部五阶投影:

.. math::

   \begin{aligned}
   Q_0 &= S_0, \qquad Q_1 = c S_1, \\
   Q_2 &= P_2(c) S_0 + \tfrac{3}{2} t S_2, \\
   Q_3 &= P_3(c) S_1 + \tfrac{5}{2} c t S_3, \\
   Q_4 &= P_4(c) S_0 + \frac{35 t^2 - 15 t}{4} S_2 + \frac{35}{8} t^2 S_4.
   \end{aligned}

由于复合梯形求积具有线性性, 上述多项式恒等式在相同的等距节点, 截断 :math:`W_k`
及末尾子区间上对离散求积和严格成立. 仅含偶数阶时只需 :math:`S_0, S_2, S_4`,
仅含奇数阶时只需 :math:`S_1, S_3`. 与 ``acceleration=False`` 相比, 数值差异仅
来源于浮点求和次序 (以及 ``n_jobs`` 并行归约次序), 通常处于
:math:`10^{-14}` 至 :math:`10^{-13}` 量级, 不会改变由 ``projection_step`` 与
``projection_cutoff`` 决定的离散化误差.

.. _opt-project-radii:

正向投影中的等半径复用
----------------------

当 :py:meth:`pypbasex.PBasex.project` 在完整笛卡尔探测器网格上计算拟合分布的
正向投影时, 基函数系数 :math:`C_{\ell k}` 已经确定. 若笛卡尔采样满足精确整数
水平镜像, ``project()`` 直接复用 ``fitted_input``. 否则, 当直接投影在 ``rmax``
圆内至少包含 64 个像素且所有拟合阶数均在 0 至 4 之间时, ``project()`` 按相同
半径对像素分组, 先对径向中心求和, 再施加各像素的角向权重, 从而避免逐像素重复
求积.

对像素行列索引 :math:`(i, j)` 与原点 :math:`(i_0, j_0)`, 探测器坐标为
:math:`x = j - j_0`, :math:`y = i_0 - i`, :math:`\rho = \sqrt{x^2 + y^2}`,
方向余弦为 :math:`c = y / \rho` (:math:`\rho = 0` 时取 :math:`c = 0`). 例如
:math:`(3, 4)`, :math:`(4, 3)` 与 :math:`(3, -4)` 共享完全相同的半径
:math:`\rho = 5`, 但带有不同的带符号方向余弦 :math:`4/5`, :math:`3/5` 与
:math:`-4/5`; 保留 :math:`c` 的符号可完整维持奇数阶奇偶性. 圆内像素按
``float64`` 半径 :math:`\rho` 的精确相等性分组, 不作半径舍入或插值, 得到互异
半径 :math:`u_s` 与像素分组索引 :math:`\rho_p = u_{s(p)}`.

记移位矩 :math:`S_{nk}` 在 :math:`Q_{\ell k}` 展开中的角向权重为
:math:`A_{\ell n}(c)` (与径向中心 :math:`k` 无关), 交换有限求和次序可得

.. math::

   \begin{aligned}
   I_p &= \sum_\ell \sum_k C_{\ell k}
          \sum_{n \in N_\ell} A_{\ell n}(c_p)\, S_{nk}(\rho_p)
        = \sum_\ell \sum_{n \in N_\ell}
          A_{\ell n}(c_p)\, D_{\ell n}\bigl(u_{s(p)}\bigr), \\
   D_{\ell n}(u_s) &= \sum_k C_{\ell k}\, S_{nk}(u_s),
   \end{aligned}

其中 :math:`N_\ell = \{\ell - 2j \mid j = 0, \ldots, \lfloor \ell / 2 \rfloor\}`.
每个径向中心均保留原有的梯形求积节点, 截断与末尾子区间. 超出 0 至 4 阶的高阶
项或像素数较少的情形回退至逐像素直接求积, ``rmax`` 之外的像素置零. 交换对
:math:`k` 与 :math:`n` 的求和次序在精确算术下完全等价, 仅可能引入浮点舍入级别
的微小差异 (相对逐像素直接求积通常 :math:`\lesssim 10^{-12}`).

.. _opt-mirror-covariance:

镜像列的协方差折叠
------------------

在 :doc:`uncertainty` 中, 固定采样几何, 基组, 掩码, 权重与奇异值截断后, 展平的
探测器图像 :math:`X` 到半径 :math:`r` 处各阶谐波 :math:`H(r)` 的映射是线性的.
记像素单位向量为 :math:`e_p`, 灵敏度向量为 :math:`g_p(r) = T_r e_p`, 独立像素
方差为 :math:`v_p`, 则同半径协方差矩阵为

.. math::

   H(r) = T_r X, \qquad
   C(r) = T_r \operatorname{diag}(v) T_r^{\mathsf{T}}
        = \sum_p v_p\, g_p(r) g_p(r)^{\mathsf{T}}.

当探测器列数为奇数 :math:`2m + 1` (:math:`m \ge 1`) 且原点列坐标严格为 :math:`m`
(原点行坐标允许为小数) 时, 左右镜像平均意味着映射在水平反射
:math:`(RX)_{i,j} = X_{i, 2m - j}` 下保持不变. 记 :math:`B_r` 为对左右平均后
图像的采样与拟合算子, 由 :math:`R^2 = I` 可得

.. math::

   T_r = B_r \frac{I + R}{2}, \qquad T_r R = T_r, \qquad
   g_{i, m - d}(r) = g_{i, m + d}(r).

由于水平反射不改变行坐标, 该等式对偶数阶与奇数阶勒让德项均成立. 令
:math:`u_{id} = g_{i, m + d}(r)`, 即使左右两侧的像素计数或方差不同, 同半径协
方差仍可精确折叠到探测器的右半侧:

.. math::

   C(r) = \sum_i \left[
      v_{i, m}\, u_{i0} u_{i0}^{\mathsf{T}}
      + \sum_{d=1}^{m} (v_{i, m - d} + v_{i, m + d})\, u_{id} u_{id}^{\mathsf{T}}
   \right].

由于平均系数 :math:`1/2` 已包含在灵敏度 :math:`u_{id}` 中, 每对镜像像素的独立
方差直接相加, 中轴列只计一次.

为在沿行的三次 B 样条预滤波 :math:`F` 的伴随算子中保持精确等价性, 注意其逆滤
波 :math:`A = F^{-1}` 在内部点的系数为 :math:`(1, 4, 1)/6`, 在镜像端点处向内
为 :math:`(4, 2)/6`. 将两端点行各乘以 :math:`1/2` 可使 :math:`A` 对称, 即对
:math:`D = \operatorname{diag}(1/2, 1, \ldots, 1, 1/2)` 有

.. math::

   A^{\mathsf{T}} D = D A \quad \Longrightarrow \quad F^{\mathsf{T}} = D F D^{-1}.

在左右对称的行上, 中轴列 :math:`m` 的左右邻点相等, 因此其内部模板自然退化为列
:math:`m, \ldots, 2m` 上的镜像端点模板. 对折叠后的半行施加转置滤波时, 新端点
:math:`m` 会由 :math:`D^{-1}` 引入额外的输入因子 2, 并由 :math:`D` 引入输出
因子 :math:`1/2`, pypBasex 在滤波前后予以解析抵消.

偶数宽度探测器, 单列探测器, 原点列偏离中轴的情形, 以及所有全探测器查询
(``adjoint()``, ``linear_variance()`` 与 ``linear_covariance()``) 均使用未折
叠的完整探测器算子. 由于镜像插值坐标在 ``float64`` 下的舍入可能略有不同, 折叠
路径与完整路径的协方差可能在机器精度量级存在差异 (归一化差异约
:math:`10^{-14}`), 远小于计数统计不确定度.
