从三维分布到探测器上的径向曲线
==============================

1. 投影: VMI 实际记录什么
-------------------------

设 :math:`w` 沿探测器视线方向. 用像素等效单位表示与粒子速度对应的三维
径向坐标 :math:`r=\sqrt{x^2+y^2+w^2}`; 探测器平面上的半径则为
:math:`\rho=\sqrt{x^2+y^2}`. 理想 VMI 记录的是密度 :math:`F` 沿
:math:`w` 的积分:

.. math::

   I(x,y)=\int_{-\infty}^{\infty}F(x,y,w)\,\mathrm{d}w.

这是投影, 不是中心切片 :math:`F(x,y,0)`. 即使三维分布只有一个很薄的壳层,
它也会在投影中贡献壳半径以内的一系列探测器半径. 对各向同性分布, 在视线正半轴
上代入 :math:`w=\sqrt{r^2-\rho^2}`, 就得到通常的 Abel 投影:

.. math::

   I(\rho)=2\int_{\rho}^{\infty}
   \frac{rF(r)}{\sqrt{r^2-\rho^2}}\,\mathrm{d}r.

一个视角不足以恢复任意三维分布. 假定分布绕探测器平面内的 :math:`y` 轴
柱对称后, 只需确定 :math:`F(r,u)`, 其中 :math:`u=y/r=\cos\vartheta`.
柱对称允许 :math:`+y` 与 :math:`-y` 不同, 并不要求两个半球相同.

2. 采样: 像素如何成为曲线
-------------------------

想象在探测器上从 :math:`+y` 转过角度 :math:`\theta` 后画一条射线.
对每个探测器半径 :math:`\rho`, 读取这两个数组坐标处的值:

.. math::

   (\mathrm{row},\mathrm{column}) =
   (c_y-\rho\cos\theta,\ c_x\pm\rho\sin\theta).

pypBasex 用三次样条插值取得两点的像素值并取平均. 每个角度得到一条径向
曲线 :math:`d_\theta(\rho)`; 把曲线逐行叠放, 就得到 "角度 × 半径"
数组. 例如中心为 :math:`(40,40)`, 取半径 20 px, 角度 60°, 行坐标为
30, 列坐标约为 57.32 和 22.68. 这里是 **关于竖轴的左右镜像**, 不是
上下镜像. 60° 和 120° 的纵向分量符号相反, 不互相平均. 增加角度点只会
增加插值样本, 不会增加独立测量次数.

极坐标后端的角度网格为 :math:`j\pi/n_\theta`,
:math:`j=0,\ldots,n_\theta-1`; 半径取 0 到 ``rmax`` 的整数像素.
笛卡尔后端则在原始直角坐标网格的右半边采样, 与对应镜像位置取平均,
只拟合径向掩码内的点. 两种后端采用同一物理轴和奇偶性约定.

3. 先拟合基函数的投影, 再重建分布
---------------------------------

记 :math:`P_0(u)=1`, :math:`P_1(u)=u`,
:math:`P_2(u)=(3u^2-1)/2`, :math:`P_3(u)=(5u^3-3u)/2`.
在 :math:`u\mapsto-u` 时, 偶数阶不变, 奇数阶变号. pBasex 将各阶径向
谐波写成相互重叠的高斯函数之和, 每个高斯的中心为 :math:`R_k`, 半高全宽为
:math:`\Gamma`:

.. math::

   G_k(r)=\exp[-4\ln 2\, (r-R_k)^2/\Gamma^2],\qquad
   H_\ell(r)=\sum_k c_{\ell k}G_k(r),\qquad
   F(r,u)=\sum_\ell H_\ell(r)P_\ell(u).

将每个基函数沿 :math:`w` 做 **正向投影** , 并在与实测数据相同的网格上
采样. 把所得曲线数组展平, 便得到设计矩阵的一列:

.. math::

   Q_{\ell k}(\rho,\theta)=
   2\int_0^\infty G_k\!\left(\sqrt{\rho^2+w^2}\right)
   P_\ell\!\left(\frac{\rho\cos\theta}{\sqrt{\rho^2+w^2}}\right)
   \,\mathrm{d}w,\qquad A_{:,\ell k}=\operatorname{vec}(Q_{\ell k}).

程序采用带有限积分范围的数值求积. 将实测曲线展平为 :math:`d` 后, 求解
:math:`\min_c\|W(Ac-d)\|_2^2`, 其中 :math:`W` 是残差乘子的对角矩阵
(默认全为 1). 加权奇异值分解 (SVD) :math:`WA=U\Sigma V^\mathsf{T}`
按各方向对数据的影响大小分解系数空间. 把 :math:`U^\mathsf{T}Wd` 乘以
保留奇异值的倒数, 再由 :math:`V` 映回系数空间. 过小的奇异值会放大噪声,
因此予以截断. 最后将系数代回 **未经投影** 的基函数, 得到逆重建切片及各阶径向
谐波. 残差很小, 不代表相邻信号可以分别识别.

下一章 :doc:`matrix-walkthrough` 从一个具体的亚像素采样点追到设计矩阵的一行, 并对普通 VMI 与 PECD 逐步做数值检验.
