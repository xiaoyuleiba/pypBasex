pypbasex.tools
==============

动能谱
------

.. py:function:: pypbasex.tools.energy_spectrum(result, k, *, uncertainty=None, normalization=None)

   在零偏移二次标定下，将径向产额转换为单位动能内的谱密度。
   拟合须包含 0 阶谐波，标定系数 ``k`` 须为有限正数（单位 eV/px²）。
   返回数组均为只读，在非等间距动能轴上保留整数半径网格；在半径为零处，原始谱密度与标准差均为 0。标定不确定度不计入其中。

   不传 ``uncertainty`` 时返回 :py:class:`EnergySpectrum`\ （解包为 ``energy, density``）；传入同一次反演对应的 :py:class:`~pypbasex.uncertainty.Uncertainty` 报告 ``u`` 时返回 :py:class:`EnergySpectrumWithStd`\ （解包为 ``energy, density, sd``）。

   ``normalization=None`` 返回未归一化谱密度；``"minmax"`` 减去最小值后除以极差；``"area"`` 除以沿 ``pKE`` 的梯形积分（除数为零或非有限值时抛出 ``ValueError``）。
   归一化时将平移量 :math:`b` 与除数 :math:`D` 视作固定常量，标准差按 :math:`|D|` 缩放：

   .. math::

      Y_i = \frac{S_i - b}{D}, \qquad \sigma_{Y_i} = \frac{\sigma_{S_i}}{|D|}.

   因此报告的标准差不包含估计最小值、极差或总积分的统计涨落及其与各谱点的协方差，映射至 1 的峰值仍可具有非零标准差。

.. py:class:: pypbasex.tools.EnergySpectrum

   包含 ``pKE``\ （:math:`k r^2`，单位 eV）与 ``spectrum``\ （:math:`2\pi r H_0(r) / k`，单位计数/eV）。

.. py:class:: pypbasex.tools.EnergySpectrumWithStd

   包含 ``pKE``、``spectrum`` 以及逐点标准差 ``std``\ （:math:`2\pi r \sigma_{H_0}(r) / k`，单位计数/eV）。

PECD
----

.. py:function:: pypbasex.tools.pecd.lpecd(result, calc_order=None, *, uncertainty=None)

   计算单幅反演结果的线性 PECD 组合。``result`` 须为包含 0 阶及至少一个奇数阶的 :py:class:`pypbasex.PBasexResult`；传入 :py:class:`PECDResult` 将抛出 ``TypeError``。

   省略 ``calc_order``\ （或传入 ``None``）时包含全部已拟合奇数阶；也可传入任意顺序、无重复的非空已拟合奇数阶序列。
   不传 ``uncertainty`` 时返回 :py:class:`~pypbasex.tools.pecd.LPECDResult`\ （解包为 ``values, orders``）；传入同一次反演的 ``uncertainty=u`` 时传播所选阶次的协方差子矩阵，并返回 :py:class:`~pypbasex.tools.pecd.LPECDResultWithStd`\ （解包为 ``values, sd, orders``）。

.. py:function:: pypbasex.tools.pecd.paired_process(lcp_result, rcp_result, *, uncertainty=None, calc_order=None)

   对两次独立圆偏振曝光按全探测器总计数归一化，反演其半和与半差图像，并提取配对 PECD 观测量。
   两个输入须由同一存活模型以相同的 ``rcond`` 与完全一致的 ``legendre_orders``\ （包含 0 阶）生成；阶数数组不匹配时抛出 ``ValueError``。

   省略 ``uncertainty`` 返回不含误差传播的 :py:class:`PECDResult`。
   按 ``(LCP, RCP)`` 顺序传入各自对应的误差报告 ``uncertainty=(left_u, right_u)``，则返回 :py:class:`PECDResultWithStd`，同时传播总计数涨落与半和/半差之间的交叉协方差，并将派生报告保存于 ``averaged_uncertainty`` 与 ``diff_uncertainty``。

.. py:class:: pypbasex.tools.PECDResult

   未启用误差传播时的配对 PECD 处理结果容器，保存归一化图像、半和/半差反演结果及按奇偶阶分组的谐波与各向异性比值：

   * ``lcp_total``、``rcp_total``：全探测器像素总和 :math:`N_L = \sum_i L_i`、:math:`N_R = \sum_i R_i`。
   * ``lcp_normalized``、``rcp_normalized``：总和归一化图像 :math:`P = L / N_L`、:math:`Q = R / N_R`。
   * ``averaged_image``、``diff_image``：半和图像 :math:`A = (P + Q) / 2` 与半差图像 :math:`D = (P - Q) / 2`。
   * ``averaged_result``、``diff_result``：``transform(A)`` 与 ``transform(D)`` 的反演结果。

   拟合阶次允许不连续；各阶次数组索引对应物理量数组的各行，空分组的形状为 ``(0, rmax + 1)``：

   * ``even_orders``：:math:`E = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 0\}`。
   * ``odd_orders``：:math:`O = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 1\}`。
   * ``even_beta_orders``：:math:`B = E \setminus \{0\}`。
   * ``even_harmonics``：:math:`H_\ell^A`\ （:math:`\ell \in E`）。
   * ``odd_harmonics``：:math:`H_\ell^D`\ （:math:`\ell \in O`）。
   * ``even_beta``：:math:`H_\ell^A / H_0^A`\ （:math:`\ell \in B`）。
   * ``odd_beta``：:math:`H_\ell^D / H_0^A`\ （:math:`\ell \in O`）。
   * ``lpecd_result``：:py:class:`~pypbasex.tools.pecd.LPECDResult`，保存按 ``calc_order``\ （默认 :math:`S = O`）计算的线性 PECD 加权和。

   ``calc_order`` 遵循 :py:func:`lpecd` 的选阶规则（默认 :math:`S = O`）；仅下式加权和（及启用传播时的标准差）使用所选子集 :math:`S`，其余字段保留完整拟合。未拟合任何奇数阶时，空和为零。

   .. math::

      w_\ell = (-1)^{(\ell - 1)/2}
        \frac{4\,\ell!!}{\ell(\ell + 1)(\ell - 1)!!}, \qquad
      \mathrm{LPECD}(r) = \sum_{\ell \in S} w_\ell \beta_\ell(r).

.. py:class:: pypbasex.tools.PECDResultWithStd

   向 :py:func:`paired_process` 传入 ``uncertainty=(left_u, right_u)`` 时返回此类型。包含 :py:class:`PECDResult` 的全部字段（其中 ``lpecd_result`` 为 :py:class:`~pypbasex.tools.pecd.LPECDResultWithStd`），并额外提供下列传播字段：

   * ``even_harmonics_std``：:math:`\sigma(H_\ell^A)`\ （:math:`\ell \in E`）。
   * ``odd_harmonics_std``：:math:`\sigma(H_\ell^D)`\ （:math:`\ell \in O`）。
   * ``even_beta_std``：:math:`\sigma(H_\ell^A / H_0^A)`\ （:math:`\ell \in B`）。
   * ``odd_beta_std``：:math:`\sigma(H_\ell^D / H_0^A)`\ （:math:`\ell \in O`）。
   * ``odd_beta_cov``：设奇数阶数为 :math:`m`、输出半径数为 :math:`R`，``odd_beta_cov[i, j, r]`` 保存半径 :math:`r` 处 ``odd_orders[i]`` 与 ``odd_orders[j]`` 的协方差，形状为 ``(m, m, R)``\ （无奇数阶时为 ``(0, 0, R)``）。
   * ``averaged_uncertainty``、``diff_uncertainty``：``averaged_result`` 与 ``diff_result`` 对应的 :py:class:`~pypbasex.uncertainty.Uncertainty` 误差报告。

   .. math::

      \sigma_{\mathrm{LPECD}}(r) =
        \sqrt{\sum_{i,j \in S} w_i w_j
        \operatorname{Cov}\bigl(\beta_i(r), \beta_j(r)\bigr)}.

   未拟合任何奇数阶时，传播得到的 ``lpecd_std`` 为零。

.. py:class:: pypbasex.tools.pecd.LPECDResult

   具名元组 ``(lpecd, calc_order)``。

.. py:class:: pypbasex.tools.pecd.LPECDResultWithStd

   具名元组 ``(lpecd, lpecd_std, calc_order)``。
