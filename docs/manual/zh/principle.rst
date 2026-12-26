物理原理与反演模型
==================

视线投影与柱对称假设
--------------------

设 :math:`w` 表示沿探测器视线方向的坐标。在像素等效单位下，三维速度半径为 :math:`r = \sqrt{x^2 + y^2 + w^2}`，探测器平面上的投影半径为 :math:`\rho = \sqrt{x^2 + y^2}`。
理想 VMI 探测器记录的是三维粒子密度 :math:`F` 沿视线方向 :math:`w` 的积分：

.. math::

   I(x, y) = \int_{-\infty}^{\infty} F(x, y, w)\,\mathrm{d}w.

由于信号经过沿 :math:`w` 的积分，即使三维分布仅为极薄的球壳，也会照亮所有满足 :math:`\rho \le r` 的探测器内部区域，而不仅仅出现在中心切片 :math:`F(x, y, 0)` 上。
对于各向同性分布，作变量代换 :math:`w = \sqrt{r^2 - \rho^2}` 即得标准 Abel 投影：

.. math::

   I(\rho) = 2 \int_{\rho}^{\infty}
   \frac{r F(r)}{\sqrt{r^2 - \rho^2}}\,\mathrm{d}r.

单一方向的二维投影无法唯一确定任意三维分布。
假设分布绕探测器平面内的竖直 :math:`y` 轴柱对称后，三维密度简化为 :math:`F(r, u)`，其中 :math:`u = y / r = \cos\vartheta`。
该对称性允许 :math:`+y` 与 :math:`-y` 半球存在差异，因此能够完整保留前后向不对称信息。

镜像采样与原生网格
------------------

考虑从探测器原点出发、与 :math:`+y` 成极角 :math:`\theta` 的射线。
在每个探测器半径 :math:`\rho` 处，pypBasex 在关于竖直轴左右对称的两点对图像求值：

.. math::

   (\mathrm{row}, \mathrm{column}) =
   (c_y - \rho\cos\theta,\ c_x \pm \rho\sin\theta),

分别以三次样条插值求得像素值后取算术平均。
沿 :math:`\rho` 遍历即可得到该角度对应的径向曲线 :math:`d_\theta(\rho)`；将各角度曲线逐行堆叠，即构成“角度 × 半径”的二维采样数组。
例如，当原点为 :math:`(40, 40)`、:math:`\rho = 20\,\mathrm{px}`、:math:`\theta = 60^\circ` 时，配对采样点位于第 30 行，列坐标分别为 57.32 与 22.68。

这一平均操作仅将像素 **关于竖直轴左右折叠**，同时保持上下半球彼此独立。
:math:`60^\circ` 与 :math:`120^\circ` 射线的 :math:`y` 分量符号相反，始终处于不同行中，从而保留奇数阶前后向不对称信号。
增加采样角度数可细化插值网格，但不会产生额外的独立探测器测量信息。

在 ``"polar"`` 采样模式下，极角取 :math:`\theta_j = j\pi / n_\theta`\ （:math:`j = 0, \ldots, n_\theta - 1`），半径取 0 至 ``rmax`` 的整数像素。
在 ``"cartesian"`` 采样模式下，求解器在右半像素网格上采样，将各像素与竖直轴另一侧的水平镜像位置取平均，并在有效半径掩码内执行拟合。
两种采样模式遵循完全相同的坐标轴与奇偶对称性约定。

基函数展开、最小二乘拟合与重建
------------------------------

用勒让德多项式展开角向分布时，前四阶分别为 :math:`P_0(u) = 1`、:math:`P_1(u) = u`、:math:`P_2(u) = (3u^2 - 1)/2` 与 :math:`P_3(u) = (5u^3 - 3u)/2`。
在上下反射变换 :math:`u \mapsto -u` 下，偶数阶保持符号不变，奇数阶符号反转。
pBasex 将各阶径向谐波表示为一组相互重叠的径向高斯基函数之线性组合，中心位于 :math:`R_k`，半高全宽为 :math:`\Gamma`：

.. math::

   G_k(r) = \exp\!\left[-4\ln 2\,(r - R_k)^2 / \Gamma^2\right], \qquad
   H_\ell(r) = \sum_k c_{\ell k} G_k(r), \qquad
   F(r, u) = \sum_\ell H_\ell(r) P_\ell(u).

每个基函数先沿视线方向 :math:`w` 正向投影，并在与实测数据相同的采样网格上求值；将投影数组展平后即构成设计矩阵 :math:`A` 的一列：

.. math::

   Q_{\ell k}(\rho, \theta) =
   2 \int_0^\infty G_k\!\left(\sqrt{\rho^2 + w^2}\right)
   P_\ell\!\left(\frac{\rho\cos\theta}{\sqrt{\rho^2 + w^2}}\right)
   \,\mathrm{d}w, \qquad A_{:,\ell k} = \operatorname{vec}(Q_{\ell k}),

实际计算中沿有限截断区间作数值积分。
将采样图像展平为向量 :math:`d` 后，pypBasex 求解加权最小二乘问题：

.. math::

   \min_c \|W(Ac - d)\|_2^2,

其中 :math:`W` 为由残差乘子构成的对角矩阵（默认为单位矩阵）。
对加权设计矩阵作经济型奇异值分解（SVD） :math:`WA = U\Sigma V^\mathsf{T}`，可按对投影信号的贡献大小排序系数空间中的各个方向。
求解时将 :math:`U^\mathsf{T}Wd` 的各分量除以保留的奇异值（同时截断容易放大噪声的极小模式），再经 :math:`V` 映射回系数空间。
将恢复的系数代回未经投影的基函数，即可得到中心切片与各阶径向谐波 :math:`H_\ell(r)`。
由于相邻径向高斯基函数彼此重叠，较小的拟合残差本身并不意味着近邻径向结构已被独立分辨。

实际分析流程请参阅 :doc:`analyze-data`，逐步线性代数演练请参阅 :ref:`matrix-walkthrough`。
