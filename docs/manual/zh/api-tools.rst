pypbasex.tools
==============

动能谱
------

.. py:function:: pypbasex.tools.energy_spectrum(result, k, *, uncertainty=None, normalization=None)

   将零偏移标定下的径向产额转换为单位动能内的谱密度。拟合须包含 0 阶谐波，标定系数 ``k`` 须为有限正数（单位为 eV/px²）。
   返回数组均为只读，保留原始整数半径采样点，对应非等间距动能网格；在半径为零处，原始谱密度与标准差均为 0。计算中将标定系数视作精确常量。

   默认返回 ``EnergySpectrum``。
   传入本次反演的 ``uncertainty=u`` 时返回 ``EnergySpectrumWithStd``。

   ``normalization=None`` 返回原始谱密度；``"minmax"`` 将谱值减去最小值再除以极差；``"area"`` 将谱值除以沿 ``pKE`` 计算的梯形积分。若除数为零或非有限值，则抛出 ``ValueError``。
   归一化时将平移量 :math:`b` 与除数 :math:`D` 视作固定常量，标准差仅除以 :math:`|D|`：

   .. math::

      Y_i = \frac{S_i - b}{D}, \qquad \sigma_{Y_i} = \frac{\sigma_{S_i}}{|D|}.

   所报告的标准差不包含估计最小值、极差或总积分的随机涨落及其与各谱点的协方差，因此映射至 1 的峰值仍可带有非零标准差。
   配对 PECD 则在独立流程中显式计入两次曝光总计数的涨落。

   默认解包为 ``energy, density``，传播误差时解包为 ``energy, density, sd``。

.. py:class:: pypbasex.tools.EnergySpectrum

   包含 ``pKE``\ （:math:`k r^2`，单位 eV）与 ``spectrum``\ （:math:`2\pi r H_0(r) / k`，单位为计数/eV）。

.. py:class:: pypbasex.tools.EnergySpectrumWithStd

   在 ``pKE`` 与 ``spectrum`` 之外，额外包含逐点标准差 ``std``\ （:math:`2\pi r \sigma_{H_0}(r) / k`，单位为计数/eV）。

PECD
----

.. py:function:: pypbasex.tools.pecd.lpecd(result, calc_order=None, *, uncertainty=None)

   计算单幅反演结果的线性 PECD 组合。``result`` 须为包含 0 阶及至少一个奇数阶的 :py:class:`pypbasex.PBasexResult`；传入 ``PECDResult`` 将抛出 ``TypeError``。

   省略 ``calc_order`` 或传入 ``None`` 时使用全部已拟合奇数阶；显式选阶时可传入非空整数列表或一维 NumPy 整数数组，仅允许从已拟合奇数阶中无重复地选取（允许跳阶与任意顺序），各项权重按所选阶次独立计算。
   返回具名元组，其 ``calc_order`` 为只读整数数组，按指定顺序（省略时按拟合顺序）记录实际参与计算的奇数阶。
   默认解包为 ``values, orders``。传入 ``uncertainty=u`` 时传播所选阶次的协方差，解包为 ``values, sd, orders``。

.. py:function:: pypbasex.tools.pecd.paired_process(lcp_result, rcp_result, *, uncertainty=None, calc_order=None)

   对两次独立圆偏振曝光执行总计数归一化、半和/半差反演及配对 PECD 提取。
   两个输入结果须由仍在内存中的同一模型以相同的 ``rcond`` 与完全一致的 ``legendre_orders``\ （包含 0 阶）生成；若阶数序列不一致则抛出 ``ValueError``，经 ``pickle`` 反序列化的结果须重新拟合后方可配对。

   处理时先将每幅原图除以各自有限正值的全探测器像素总和，再构造半和图像与半差图像并执行反演。
   按 LCP、RCP 顺序传入各自反演的报告 ``uncertainty=(left_u, right_u)``。传播包含独立曝光的总计数涨落和半和、半差间的交叉协方差。两份派生报告分别保存在 ``averaged_uncertainty`` 与 ``diff_uncertainty``。省略参数时不传播误差。

.. py:class:: pypbasex.tools.PECDResult

   未启用误差传播时的配对 PECD 处理结果对象，包含归一化图像、半和/半差反演结果及按奇偶阶分组的谐波与各向异性比值：

   * ``lcp_total``、``rcp_total``：两幅原图的全探测器像素总和 :math:`N_L = \sum_i L_i`、:math:`N_R = \sum_i R_i`。
   * ``lcp_normalized``、``rcp_normalized``：总和归一化图像 :math:`P = L / N_L`、:math:`Q = R / N_R`。
   * ``averaged_image``、``diff_image``：半和图像 :math:`A = (P + Q) / 2` 与半差图像 :math:`D = (P - Q) / 2`。
   * ``averaged_result``、``diff_result``：分别对应 ``transform(A)`` 与 ``transform(D)`` 的反演结果。

   拟合阶次允许不连续，各阶次标签数组逐行索引下列物理量；若某分组无对应阶次，则相应数组形状为 ``(0, rmax + 1)``：

   * ``even_orders``：:math:`E = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 0\}`。
   * ``odd_orders``：:math:`O = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 1\}`。
   * ``even_beta_orders``：:math:`B = E \setminus \{0\}`。
   * ``even_harmonics``：:math:`H_\ell^A`\ （:math:`\ell \in E`）。
   * ``odd_harmonics``：:math:`H_\ell^D`\ （:math:`\ell \in O`）。
   * ``even_beta``：:math:`H_\ell^A / H_0^A`\ （:math:`\ell \in B`）。
   * ``odd_beta``：:math:`H_\ell^D / H_0^A`\ （:math:`\ell \in O`）。
   * ``lpecd_result``：:py:class:`~pypbasex.tools.pecd.LPECDResult`，按 ``calc_order``\ （默认 :math:`S = O`）计算的线性 PECD 加权和。

   ``calc_order`` 遵循 :py:func:`lpecd` 的选阶规则，所选奇数阶集合 :math:`S` 默认取全部 :math:`O`；仅下式加权和（及启用传播时的标准差）受 ``calc_order`` 影响，其余字段保留完整拟合结果。未拟合任何奇数阶时，空和为零。

   .. math::

      w_\ell = (-1)^{(\ell - 1)/2}
        \frac{4\,\ell!!}{\ell(\ell + 1)(\ell - 1)!!}, \qquad
      \mathrm{LPECD}(r) = \sum_{\ell \in S} w_\ell \beta_\ell(r).

.. py:class:: pypbasex.tools.PECDResultWithStd

   向 :py:func:`paired_process` 传入 ``uncertainty=(left_u, right_u)`` 时返回此类型。其包含 :py:class:`PECDResult` 的全部字段（且 ``lpecd_result`` 为 :py:class:`~pypbasex.tools.pecd.LPECDResultWithStd`），并额外提供下列仅在启用传播时存在的字段：

   * ``even_harmonics_std``：:math:`\sigma(H_\ell^A)`\ （:math:`\ell \in E`）。
   * ``odd_harmonics_std``：:math:`\sigma(H_\ell^D)`\ （:math:`\ell \in O`）。
   * ``even_beta_std``：:math:`\sigma(H_\ell^A / H_0^A)`\ （:math:`\ell \in B`）。
   * ``odd_beta_std``：:math:`\sigma(H_\ell^D / H_0^A)`\ （:math:`\ell \in O`）。
   * ``odd_beta_cov``：设奇数阶数量为 :math:`m`、输出半径数为 :math:`R`，``odd_beta_cov[i, j, r]`` 给出 ``odd_orders[i]`` 与 ``odd_orders[j]`` 在半径 :math:`r` 处的协方差，形状为 ``(m, m, R)``\ （无奇数阶时为 ``(0, 0, R)``）。
   * ``averaged_uncertainty``、``diff_uncertainty``：分别对应 ``averaged_result`` 与 ``diff_result`` 的 :py:class:`~pypbasex.uncertainty.Uncertainty` 误差报告。

   .. math::

      \sigma_{\mathrm{LPECD}}(r) =
        \sqrt{\sum_{i,j \in S} w_i w_j
        \operatorname{Cov}\bigl(\beta_i(r), \beta_j(r)\bigr)}.

   未拟合任何奇数阶时，传播得到的 ``lpecd_std`` 为零。

.. py:class:: pypbasex.tools.pecd.LPECDResult

   ``(lpecd, calc_order)``

.. py:class:: pypbasex.tools.pecd.LPECDResultWithStd

   ``(lpecd, lpecd_std, calc_order)``
