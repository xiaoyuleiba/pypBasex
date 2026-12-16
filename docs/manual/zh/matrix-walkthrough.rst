数值演练: 从像素, 矩阵到曲线
============================

本章追踪一个亚像素探测器采样点进入最小二乘方程某一行的完整过程, 并将同一套
线性构造应用于两组合成数据: 前后反射对称的普通 VMI 图像, 以及包含奇数阶
勒让德项的 PECD 螺旋度对. 手算示例与完整反演均基于 199 × 199 像素的
探测器图像, 内外两个壳层的标称半径分别为 45 和 80 px (外环直径约 160 px).
为便于逐项核对矩阵元素, 本章采用精简的独立实现, 不直接调用 pypBasex;
使用 pypBasex 完成同类分析的流程请见 :doc:`vmi` 与 :doc:`pecd`.

定义两个壳层并投影
------------------

沿用 :doc:`principle` 中的坐标约定: :math:`x` 向右, :math:`y` 向上,
:math:`w` 沿视线方向. 在从 0 开始编号的探测器数组中, 像素 :math:`(a, b)`
对应 :math:`x = b - 99` 与 :math:`y = 99 - a`. 令
:math:`r = \sqrt{x^2 + y^2 + w^2}` 且 :math:`u = y / r`, 定义两个模型
壳层:

.. math::

   A(r) = \exp\!\left[-((r - 45) / 7.5)^2\right], \qquad
   B(r) = 0.8 \exp\!\left[-((r - 80) / 10)^2\right].

将参考径向谐波设为 :math:`H_0 = A + B`, :math:`H_2 = 0.30A - 0.15B`, 以及

.. math::

   H_1^{(h)} = h(0.20A - 0.14B), \qquad H_3^{(h)} = h(-0.06A + 0.10B).

其中 :math:`h = 0` 对应普通 VMI, :math:`h = \pm 1` 标记两种合成 PECD
螺旋度状态 (不对应具体的 LCP 或 RCP 约定). 在分布
:math:`F_h = \sum_\ell H_\ell^{(h)} P_\ell(u)` 中, 角向因子依次为
:math:`1`, :math:`u`, :math:`(3u^2 - 1)/2` 与 :math:`(5u^3 - 3u)/2`.
对 :math:`x` 作反射不改变任何一项, 而对 :math:`y` 作反射仅反转奇数阶项的
符号. 为生成输入探测器图像, 我们在 :math:`[-180, 180]\,\mathrm{px}` 区间
上用 192 个 Gauss-Legendre 节点对 :math:`F_h` 沿 :math:`w` 积分, 不添加
噪声, 也不做峰值归一化, 且与下文用于反演的基函数相互独立.

从四个像素求一个径向采样值
--------------------------

选取 50 个探测器半径 (从 0 到 98 px, 步长 2 px) 与 41 个角度 (从 0° 到
180°, 步长 4.5°), 均包含两端. 在索引 :math:`(j, i) = (12, 22)` 处, 射线
角度为 54°, 半径为 44 px, 右半平面坐标为

.. math::

   x = \rho_i \sin\theta_j = 35.5967, \qquad
   y = \rho_i \cos\theta_j = 25.8626, \qquad
   (a, b) = (73.1374, 134.5967).

在普通 VMI 图像中, 包围该点的四个相邻像素 (第 73, 74 行与第 134, 135 列)
的数值为

.. math::

   \begin{bmatrix} 89.18721 & 86.81011 \\ 89.96084 & 88.08016 \end{bmatrix}.

记小数偏移为 :math:`f = a - 73` 与 :math:`g = b - 134`, 按行分别乘以权重
:math:`(1 - f)(1 - g)`, :math:`(1 - f)g`, :math:`f(1 - g)` 与 :math:`fg`
并求和, 即得到右侧采样值. 在这一无噪声且左右对称的示例中, 左侧镜像点
:math:`(73.1374, 63.4033)` 的插值结果完全相同, 两者平均为
:math:`S_{12,22} = 87.91573`.

沿半径遍历得到该角度的曲线 :math:`S_{12,:}`, 再遍历全部角度得到矩阵
:math:`S \in \mathbb{R}^{41 \times 50}`. 按行优先 (C 顺序) 展平时, 索引为
:math:`q = 50j + i`, 故 :math:`S_{12,22}` 位于 :math:`p_{622}`. 126° 射线
位于第 :math:`j = 28` 行, 与第 12 行 (54°) 保持分离, 从而完整保留奇数阶
PECD 信号. 本章采用双线性插值以便手算验证; pypBasex 的极坐标采样器使用
三次样条插值, 且角度与半径网格设置不同.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-sample
   :end-before: # end-sample

.. figure:: ../figures/matrix-sampling.svg
   :alt: 普通 VMI 与 PECD 的探测器像素, 采样矩阵及四条径向曲线.

   上排为普通 VMI 信号, 下排为带符号的 PECD 半差. 相同颜色表示从探测器采样
   射线到对应径向曲线的映射. 曲线横轴为探测器半径 :math:`\rho`, 与反演所得
   的速度半径 :math:`r` 不同.

逐列构造设计矩阵
----------------

设置 20 个高斯中心 :math:`R_k = 5k\,\mathrm{px}` (:math:`k = 0, \ldots, 19`),
径向基函数为 :math:`G_k(r) = \exp[-((r - R_k)/7)^2]`. 其中 7 px 为
:math:`1/e` 半宽, 换算为 pypBasex 所用的半高全宽 ``fwhm`` 约为
:math:`2\sqrt{\ln 2}\,(7\,\mathrm{px}) \simeq 11.66\,\mathrm{px}`.

首先将每个基函数 :math:`G_k(r) P_\ell(u)` 投影至探测器整数像素网格. 在
像素 :math:`(a, b)` 处令 :math:`r_{ab}(w) = \sqrt{x_b^2 + y_a^2 + w^2}`,
用 128 个 Gauss-Legendre 节点 :math:`w = 180 t_n` 及权重 :math:`\omega_n`
积分; 随后对投影图像施加与输入图像完全相同的双线性插值及左右平均算符
:math:`S`:

.. math::

   B_{ab,m} = 180 \sum_n \omega_n G_k(r_{ab}(180 t_n))
       P_\ell(y_a / r_{ab}(180 t_n)), \qquad m = Lk + a_\ell,

.. math::

   \mathcal{G}_{:,m} = \operatorname{vec}_C(S B_{:,:,m}), \qquad
   p = \operatorname{vec}_C(S I).

对输入图像 :math:`I` 与投影基函数施加同一算符 :math:`S`, 可确保拟合方程
两侧的插值方式完全一致.

其中 :math:`L` 为所选阶数个数, :math:`a_\ell` 为 :math:`\ell` 在阶数列表
中从 0 开始的位置. 普通 VMI 选取 :math:`[0, 2]`, 设计矩阵大小为
:math:`\mathcal{G}_{2050 \times 40}`; PECD 选取 :math:`[0, 1, 2, 3]`,
两幅图像共用同一个 :math:`\mathcal{G}_{2050 \times 80}` 矩阵. 在采样点
:math:`q = 622` 处, :math:`(R_k, \ell) = (45, 0)` 的投影值为 50.87515,
对应普通矩阵的 :math:`(622, 18)` 与配对矩阵的 :math:`(622, 36)`. 将任意
一列重排为 41 × 50 后, 即可按与采样数据相同的布局进行对比观察.

.. figure:: ../figures/matrix-operators.svg
   :alt: 投影基函数列, 完整设计矩阵, 正规方程矩阵与奇异值谱.

   **1-3** 中心位于 45 px 的三列投影基函数, 其中间一列 (:math:`\ell = 1`)
   关于上下反射为奇. **4** 完整的配对设计矩阵. **5** 对应的正规方程矩阵.
   **6** 相对最大奇异值归一化的奇异值谱; 点线表示下文采用的截断阈值.

求解最小二乘问题
----------------

在等权情形下, 拟合目标是最小化 :math:`\|\mathcal{G}c - p\|_2^2`. 对应的
正规方程为 :math:`N\hat{c} = b`, 其中
:math:`N = \mathcal{G}^\mathsf{T}\mathcal{G}`,
:math:`b = \mathcal{G}^\mathsf{T}p`. 直接构造并对 :math:`N` 求逆在数值上
并不可取, 因为在精确算术下这会使条件数平方: 本例中满列秩普通设计矩阵
:math:`\mathcal{G}` 与 :math:`N` 的 2-范数条件数分别约为 2,062 和 425 万.
若使用非均匀残差乘子 :math:`W`, 只需在分解前将 :math:`\mathcal{G}` 与
:math:`p` 替换为 :math:`W\mathcal{G}` 与 :math:`Wp`; 本例取 :math:`W = I`.

因此改用经济型 SVD :math:`\mathcal{G} = U\Sigma V^\mathsf{T}`. 对
:math:`n = 40` 或 :math:`80`, 各因子形状分别为
:math:`U_{2050 \times n}`, :math:`\Sigma_{n \times n}` 与
:math:`V^\mathsf{T}_{n \times n}`. 先计算长度为 :math:`n` 的向量
:math:`U^\mathsf{T}p`, 将保留分量除以对应的奇异值 (截断分量置零), 再左乘
:math:`V` 得到 :math:`\hat{c}`. 等价地, 利用 :math:`n \times 2050` 的伪逆
:math:`\mathcal{G}^+ = V\Sigma^+ U^\mathsf{T}`, 可写为
:math:`\hat{c} = \mathcal{G}^+ p`.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-solve
   :end-before: # end-solve

取相对截断阈值 :math:`10^{-8}` (并结合由浮点类型决定的机器精度下限), 两组
算例分别保留全部 40 与 80 个奇异方向. 数值上满足
:math:`U\Sigma V^\mathsf{T} \simeq \mathcal{G}`,
:math:`\mathcal{G}\mathcal{G}^+\mathcal{G} \simeq \mathcal{G}` 以及
:math:`\mathcal{G}^+\mathcal{G} \simeq I` (发生截断时,
:math:`\mathcal{G}^+\mathcal{G}` 变为向保留子空间的投影算符). 若将阈值
提高至 0.01, 保留方向数分别降至 27 与 52, 相对采样残差由约 0.0036% 分别
升至 0.280% (普通 VMI) 与 0.292% (:math:`h = +1`). 对含噪数据而言, 残差
更小并不自动意味着重建结果更准确.

求得系数后, 计算 :math:`\hat{p} = \mathcal{G}\hat{c}` 与
:math:`e = p - \hat{p}` 并还原为 41 × 50 矩阵. 普通 VMI 算例中,
:math:`\hat{p}_{622} = 87.91959`, :math:`e_{622} = -0.00385`, 且
:math:`\mathcal{G}^\mathsf{T}e` 在数值精度内接近零, 符合未截断最小二乘解
的性质.

重建切片, 重投影与径向曲线
--------------------------

将 :math:`\hat{c}` 重排为 :math:`C_{20 \times L}`. 在 0 到 99 px 之间取
199 个半径构造 199 × 20 的矩阵 :math:`D_{ik} = G_k(r_i)`, 即可得到
:math:`(DC)_{i, a_\ell} = H_\ell(r_i)`. 重建的三维密度与径向产额为

.. math::

   \hat{F}(r, u) = \sum_\ell H_\ell(r) P_\ell(u), \qquad
   \frac{\mathrm{d}N}{\mathrm{d}r} = 4\pi r^2 H_0(r),

其中第二式由全立体角积分得出 (所有 :math:`P_{\ell > 0}` 的球面积分均为
零). 取 :math:`w = 0` 可得中心切片; 将 :math:`\hat{F}` 沿 :math:`w` 积分
则得到完整的 199 × 199 探测器预测图像. 在相同单位下将预测投影与输入图像
逐像素比较, 不要对其中任一幅图单独缩放. 普通 VMI 的相对采样残差为
0.0036%, 全探测器残差为 0.0049%, 199 点径向网格上 :math:`H_0(r)` 的相对
误差为 0.033%.

.. figure:: ../figures/matrix-vmi.svg
   :alt: 普通 VMI 的采样与拟合图, 残差, 切片及径向谱.

   普通 VMI. 对比 **(c)** 拟合采样网格上的残差与 **(f)** 探测器全像素残差.
   在 **(h-i)** 中, 实线为重建结果, 虚线为参考真值, 二者共用同一纵轴尺度.

对于 PECD 图像对, 使用相同的采样网格与伪逆分别反演两幅图像. 由于固定线性
算符对减法满足分配律, 探测器半差 :math:`(p_+ - p_-)/2` 满足
:math:`\mathcal{G}^+(p_+ - p_-)/2 = (\hat{c}_+ - \hat{c}_-)/2`. 若将上下
两半折叠平均, 该信号将被抵消. 将重建出的奇数阶半差除以各向同性项的平均,
得到

.. math::

   b_\ell = \frac{H_\ell^{(+)} - H_\ell^{(-)}}{H_0^{(+)} + H_0^{(-)}},
   \qquad \ell = 1, 3.

下图中仅在各向同性平均值超过其最大值 5% 的区域绘制比值. 在 :math:`r = 45`
与 :math:`80\,\mathrm{px}` 处, 重建得到的 :math:`(b_1, b_3)` 分别为
:math:`(+0.2000, -0.0600)` 与 :math:`(-0.1400, +0.1000)`, 与参考值约
:math:`(+0.20, -0.06)` 与 :math:`(-0.14, +0.10)` 在符号与幅值上均一致.
关于谱带积分, 实验坐标轴约定及实测数据检验, 请参阅 :doc:`pecd`.

.. figure:: ../figures/matrix-pecd.svg
   :alt: PECD 的带符号采样图, 残差, 奇数阶切片, 径向谐波与系数比.

   PECD. **(a-h)** 显示半差结果; **(i)** 显示经各向同性平均值归一化后的
   奇数阶系数. 实线为重建值, 虚线为参考真值.

检查探测器重投影
----------------

在整个 199 × 199 探测器上, 普通 VMI 的全像素相对 L2 误差为 **0.0049%**,
PECD 半差为 **0.0069%** (以带符号半差本身的范数归一化, 而非强得多的螺旋度
总和). 固定其他参数, 将采样角度数从 11 增至 161 时, 两项误差几乎不变,
这体现了探测器像素分辨率与角度采样密度之间的区别.

.. figure:: ../figures/matrix-projection.svg
   :alt: 199×199 普通 VMI 与 PECD 半差的输入, 重投影与残差图像.

   每行的输入与重投影共用同一色标. 残差采用该行输入峰值绝对值的 ±0.05%
   固定色标, 与上方普通 VMI 和 PECD 图中的 (c), (f) 一致. 上述极小误差仅
   针对本无噪声合成示例, 不代表实验测量精度.

复现并查看完整数组
------------------

本章仅列出代表性数值; 如需运行独立计算并查看完整矩阵, 请下载
:download:`matrix_walkthrough.py <../examples/matrix_walkthrough.py>`.
该脚本仅依赖 NumPy, SciPy 与 Matplotlib (无需安装 ``pypbasex``), 运行后
会输出本章的五幅图以及两个压缩的 NumPy 数据文件, 内含像素图像, 采样坐标,
设计矩阵与正规方程矩阵, SVD 因子, 伪逆, 残差, 径向谐波和重投影. 附加参数
``--angle-sweep`` 还会导出 ``angle-sweep.csv``.

.. code-block:: bash

   python -m pip install numpy scipy matplotlib
   python matrix_walkthrough.py --angle-sweep --output matrix-walkthrough

.. code-block:: python

   import numpy as np

   np.set_printoptions(threshold=np.inf)
   with np.load("matrix-walkthrough/vmi-arrays.npz") as a:
       print(a.files)
       print(a["G"].shape, a["p_0"][622], a["G"][622, 18])
       print(a["G"])
   with np.load("matrix-walkthrough/pecd-arrays.npz") as a:
       print(a["p_1"].reshape(41, 50))
       print(a["beta"][[90, 160]])
