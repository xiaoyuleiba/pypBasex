数值演练: 从像素, 矩阵到曲线
============================

这一章选定一个探测器采样点, 逐步追到最小二乘问题中的一行, 再用同样的构造处理两种情形: 前后反射对称的普通 VMI, 以及含奇数项的 PECD 螺旋度对. 探测器为 199 × 199 像素, 内, 外环的名义半径为 45 与 80 px, 外环直径约 160 px. 手算示例和完整拟合都取自这张图. 本章是独立的教学实现, 不调用 pypBasex; 实际库的用法见 :doc:`vmi` 和 :doc:`pecd`.

定义两个壳层并投影
------------------

沿用 :doc:`principle` 的坐标: 横向为 :math:`x`, 向上为 :math:`y`, 视线方向为 :math:`w`. 探测器数组从零编号: 像素 :math:`(a,b)` 对应 :math:`x=b-99`, :math:`y=99-a`. 令 :math:`r=\sqrt{x^2+y^2+w^2}`, :math:`u=y/r`. 两个壳层的径向函数为

.. math::

   A(r)=\exp[-((r-45)/7.5)^2],\qquad
   B(r)=0.8\exp[-((r-80)/10)^2].

真实输入满足 :math:`H_0=A+B`, :math:`H_2=0.30A-0.15B`, 以及

.. math::

   H_1^{(h)}=h(0.20A-0.14B),\qquad H_3^{(h)}=h(-0.06A+0.10B).

其中 :math:`h=0` 表示普通 VMI, :math:`h=\pm1` 给两幅合成 PECD 图像编号, 不指定实际的 LCP 或 RCP. 分布 :math:`F_h=\sum_\ell H_\ell^{(h)}P_\ell(u)` 所用的角向函数为 :math:`1`, :math:`u`, :math:`(3u^2-1)/2` 和 :math:`(5u^3-3u)/2`. 左右反射 (改变 :math:`x` 的符号) 不改变任何一项; 上下反射 (改变 :math:`y` 的符号) 只翻转奇数项. 探测器记录沿 :math:`w` 积分的结果, 而不是 :math:`w=0` 的切片. 生成输入图像时, 在 :math:`[-180,180]` px 取 192 个 Gauss-Legendre 节点积分; 不加噪声, 也不按峰值重新缩放. 真实分布不是由反演所用的基函数生成的.

从四个像素求一个径向采样值
--------------------------

在 0 到 98 px 间每隔 2 px 取一个半径, 共 50 个; 在 0° 到 180° 间每隔 4.5° 取一个角度, 共 41 个, 均含两端. 取 :math:`(j,i)=(12,22)`, 角度 54°, 半径 44 px; 右半平面坐标为

.. math::

   x=\rho_i\sin\theta_j=35.5967,\qquad
   y=\rho_i\cos\theta_j=25.8626,\qquad
   (a,b)=(73.1374,134.5967).

普通 VMI 图像在这个点周围的四个像素 (第 73, 74 行, 第 134, 135 列) 为

.. math::

   \begin{bmatrix}89.18721&86.81011\\89.96084&88.08016\end{bmatrix}.

设小数偏移为 :math:`f=a-73` 和 :math:`g=b-134`, 按行给这四个像素分别乘上 :math:`(1-f)(1-g),(1-f)g,f(1-g),fg`, 再相加. 本例无噪声且左右对称, 镜像位置 :math:`(73.1374,63.4033)` 给出相同的数值; 两点平均得到 :math:`S_{12,22}=87.91573`. 沿同一角度遍历半径, 得到曲线 :math:`S_{12,:}`; 再遍历角度, 得到 :math:`S\in\mathbb{R}^{41\times50}`. 按 C 顺序展平时, 索引 :math:`q=50j+i`, 故 :math:`p_{622}=S_{12,22}`. 126° 对应 :math:`j=28`, 必须保存在另一行, 不参加左右平均, 否则会破坏 PECD 信号. 为了能手算核对, 这里使用双线性插值; 库的极坐标采样使用三次样条, 且角度, 半径网格不同.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-sample
   :end-before: # end-sample

.. figure:: ../figures/matrix-sampling.svg
   :alt: 两种情形的像素, 采样矩阵与四条径向曲线.

   上排为普通信号, 下排为带符号的 PECD 半差. 同一颜色从探测器取样射线一直对应到径向曲线. 曲线横轴是探测器半径 :math:`\rho`, 不是反演后与速度对应的半径 :math:`r`.

一个投影基函数对应设计矩阵的一列
--------------------------------

取 20 个中心 :math:`R_k=5k` px (:math:`k=0,\ldots,19`), 径向基函数为 :math:`G_k(r)=\exp[-((r-R_k)/7)^2]`. 这里 7 px 是降到 :math:`1/e` 处的半宽; 库以半高全宽 FWHM 为参数, 此处换算为 :math:`2\sqrt{\ln 2}\,(7\,\mathrm{px})\simeq11.66\,\mathrm{px}`. 每一列先把乘积 :math:`G_k(r)P_\ell(u)` 沿视线投影至探测器的整数像素坐标, 再对投影图应用与观测图相同的双线性插值与左右平均. 在像素 :math:`(a,b)` 取 :math:`r_{ab}(w)=\sqrt{x_b^2+y_a^2+w^2}`, 在 128 个 Gauss-Legendre 节点 :math:`w=180t_n` 上求积:

.. math::

   B_{ab,m}=180\sum_n\omega_n G_k(r_{ab}(180t_n))
       P_\ell(y_a/r_{ab}(180t_n)),\qquad m=Lk+a_\ell,

.. math::

   \mathcal G_{:,m}=\operatorname{vec}_C(S B_{:,:,m}),\qquad
   p=\operatorname{vec}_C(S I).

:math:`S` 是采样算符. 这样, 输入与设计矩阵都经过同样的像素插值, 不把插值过的输入与直接在亚像素点计算的模型混用.

:math:`L` 为所选阶数的数量, :math:`a_\ell` 为 :math:`\ell` 在列表中从零起算的位置. 普通 VMI 选 :math:`[0,2]`, 矩阵大小为 :math:`2050\times40`; PECD 选 :math:`[0,1,2,3]`, 两幅图共用一个 :math:`2050\times80` 矩阵. 在刚刚追踪的那个点, :math:`(R_k,\ell)=(45,0)` 的投影值为 50.87515, 对应普通矩阵中的 :math:`(622,18)` 和 PECD 矩阵中的 :math:`(622,36)`. 任取一列都可以重排为 41 × 50, 与实测采样矩阵对照.

.. figure:: ../figures/matrix-operators.svg
   :alt: 投影基函数, 设计矩阵, 正规方程矩阵和奇异值谱.

   **1-3** 径向中心为 45 px 的三列投影基函数, 中间一列对上下反射为奇. **4** 完整 PECD 设计矩阵. **5** 对应的正规方程矩阵. **6** 两种矩阵的相对奇异值 (除以最大奇异值); 点线为本例阈值.

求解最小二乘, 并验证结果
------------------------

等权情况下要最小化 :math:`\|\mathcal Gc-p\|_2^2`. 对系数求导并令其为零, 得到 :math:`N\hat c=b`, 其中 :math:`N=\mathcal G^\mathsf{T}\mathcal G`, :math:`b=\mathcal G^\mathsf{T}p`. 不直接对 :math:`N` 求逆: 普通算例中, 满列秩的 :math:`\mathcal G` 与 :math:`N` 的 2-范数条件数分别约为 2,062 和 425 万. 在精确算术下, 构造 :math:`N` 会把条件数平方. 若有不等的残差乘数 :math:`W`, 先把 :math:`\mathcal G,p` 换成 :math:`W\mathcal G,Wp` 再分解; 本例为 :math:`W=I`.

薄 SVD 写成 :math:`\mathcal G=U\Sigma V^\mathsf T`, 对 :math:`n=40` 或 :math:`80`, 各矩阵尺寸是 :math:`U_{2050\times n},\ \Sigma_{n\times n},\ V^\mathsf T_{n\times n}`. 先计算长度为 :math:`n` 的向量 :math:`U^\mathsf T p`, 将保留的方向逐项除以奇异值, 将截断的方向置零, 再左乘 :math:`V` 得到 :math:`\hat c`. 等价地, 构造 :math:`n\times2050` 的伪逆 :math:`\mathcal G^+=V\Sigma^+U^\mathsf T`, 从而 :math:`\hat c=\mathcal G^+p`.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-solve
   :end-before: # end-solve

本例的相对阈值取 :math:`10^{-8}`, 代码还设置了浮点精度下限. 按此阈值, 分别保留全部 40 和 80 个奇异方向. 可以验证 :math:`U\Sigma V^\mathsf T\simeq\mathcal G` 和 :math:`\mathcal G\mathcal G^+\mathcal G\simeq\mathcal G`. 本例中 :math:`\mathcal G^+\mathcal G\simeq I`; 若截断奇异方向, 后者变成投影到保留方向的算符. 改用 0.01 阈值时, 两例只保留 27 和 52 个方向. 普通 VMI 和 :math:`h=+1` 的相对采样残差由约 0.0036% 分别升到 0.280% 和 0.292%. 对带噪数据, 残差更小不代表反演更准.

求得系数后, 计算 :math:`\hat p=\mathcal G\hat c` 和 :math:`e=p-\hat p`, 并将二者还原为 41 × 50 矩阵. 普通 VMI 中, :math:`\hat p_{622}=87.91959`, :math:`e_{622}=-0.00385`; :math:`\mathcal G^\mathsf T e` 接近零. 最后这个检查针对完整最小二乘解, 不要求任意截断解都满足.

区分切片, 重投影与反演曲线
--------------------------

将 :math:`\hat c` 重排为 :math:`C_{20\times L}`. 在 0 到 99 px 之间取 199 个半径, 将 :math:`D_{ik}=G_k(r_i)` 排成 199 × 20 的矩阵. 于是 :math:`(DC)_{i,a_\ell}=H_\ell(r_i)`, 三维分布及径向产额为

.. math::

   \hat F(r,u)=\sum_\ell H_\ell(r)P_\ell(u),\qquad
   \frac{\mathrm dN}{\mathrm dr}=4\pi r^2H_0(r).

第二式来自全立体角积分: :math:`P_{\ell>0}` 的积分均为零. 取 :math:`w=0` 得中央切片; 沿 :math:`w` 积分则得到 199 × 199 的探测器预测图. 保持原有共同单位, 逐像素与输入相减, 不单独缩放拟合投影或切片. 普通 VMI 的相对采样残差为 0.0036%, 全探测器残差为 0.0049%. 在 199 点径向网格上, :math:`H_0(r)` 的相对误差为 0.033%. 采样残差只检验参与拟合的采样格点.

.. figure:: ../figures/matrix-vmi.svg
   :alt: 普通 VMI 采样与拟合, 残差, 切片及谱线.

   普通 VMI. 对比 **(c)** 拟合采样点的残差与 **(f)** 全探测器像素残差. **(h-i)** 实线为反演结果, 虚线为真实输入, 两者共用纵轴.

PECD 的两幅图使用同一网格和伪逆. 拟合输入的半差为 :math:`(p_+-p_-)/2`; 因为固定求解器是线性的, :math:`\mathcal G^+(p_+-p_-)/2=(\hat c_+-\hat c_-)/2`. 不要把上下两半折叠平均, 否则会抹掉这项信号. 将反演出的奇数项半差除以各向同性项的平均, 得到

.. math::

   b_\ell=\frac{H_\ell^{(+)}-H_\ell^{(-)}}{H_0^{(+)}+H_0^{(-)}},
   \qquad\ell=1,3.

本例只在各向同性平均值高于其最大值 5% 的位置画比值. :math:`r=45,80` px 处反演得到 :math:`(+0.2000,-0.0600)` 与 :math:`(-0.1400,+0.1000)`, 输入约为 :math:`(+0.20,-0.06)` 与 :math:`(-0.14,+0.10)`. 这个无噪声算例同时恢复了符号与振幅. 实际谱带积分, 坐标方向与奇信号的检查见 :doc:`pecd`.

.. figure:: ../figures/matrix-pecd.svg
   :alt: PECD 带符号的采样, 残差, 反演切片, 径向分量与系数比.

   PECD. **(a-h)** 为半差; **(i)** 为除以各向同性平均值后的比值. 两张曲线图中, 实线为反演, 虚线为真值.

检查探测器上的重投影
--------------------

在 199 × 199 主算例中, 普通 VMI 的全探测器相对 L2 残差为 **0.0049%**, PECD 半差为 **0.0069%**, 后者以带符号的半差本身作分母, 而不是用强得多的螺旋度总和. 固定模型的其他设置, 将角度数由 11 增至 161, 两个数值都几乎不变. 脚本可以导出完整对照. 探测器有多少像素, 与实际拿多少极坐标点参与拟合, 是两回事.

.. figure:: ../figures/matrix-projection.svg
   :alt: 199×199 普通 VMI 和带符号 PECD 半差的输入, 重投影和残差.

   每行的输入与重投影使用同一色标. 残差使用该行输入绝对峰值的 ±0.05% 固定色标, 与图 3, 4 的 (c),(f) 一致. 误差仅针对这组无噪声合成数据, 不代表实验准确度.

复现并查阅矩阵中的每一个元素
----------------------------

下载 :download:`matrix_walkthrough.py <../examples/matrix_walkthrough.py>`. 该教学脚本不需要 Quarto, Notebook 内核或 pypBasex. 它生成五幅矢量图和两个全精度 NumPy 数据文件, 保存像素, 采样坐标, 矩阵及其转置, SVD 因子, 伪逆, 残差, 径向分量和重投影. PDF 只打印有代表性的数值; 若要无省略地打印整个矩阵, 可运行:

可选参数 ``--angle-sweep`` 另外输出 ``angle-sweep.csv``.

.. code-block:: bash

   python -m pip install numpy scipy matplotlib
   python matrix_walkthrough.py --angle-sweep --output audit

.. code-block:: python

   import numpy as np

   np.set_printoptions(threshold=np.inf)
   with np.load("audit/vmi-arrays.npz") as a:
       print(a.files)
       print(a["G"].shape, a["p_0"][622], a["G"][622, 18])
       print(a["G"])
   with np.load("audit/pecd-arrays.npz") as a:
       print(a["p_1"].reshape(41, 50))
       print(a["beta"][[90, 160]])
