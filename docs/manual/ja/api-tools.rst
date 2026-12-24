pypbasex.tools
==============

運動エネルギースペクトル
------------------------

.. py:function:: pypbasex.tools.energy_spectrum(result, k, *, uncertainty=None, normalization=None)

   ゼロオフセット二次較正の下で動径収量を単位運動エネルギー当たりのスペクトル密度へ変換します。0 次調和成分を含むフィットと有限の正の較正係数 ``k``\ （単位 eV/px²）が必要です。
   返される配列はすべて読み取り専用であり、元の整数半径標本点を不均一なエネルギー軸上に保持します。半径 0 では元の密度と標準偏差をともに 0 とし、較正係数は確定定数として扱います。

   既定では ``EnergySpectrum`` を返します。この結果の ``uncertainty=u`` を渡すと ``EnergySpectrumWithStd`` を返します。

   ``normalization=None`` は未規格化の密度を返し、``"minmax"`` は最小値を引いて極差で割り、``"area"`` は ``pKE`` に沿った台形積分で割ります（除数が 0 または非有限値の場合は ``ValueError``）。規格化ではオフセット :math:`b` と除数 :math:`D` を固定定数とみなし、標準偏差を :math:`|D|` で割ります。

   .. math::

      Y_i = \frac{S_i - b}{D}, \qquad \sigma_{Y_i} = \frac{\sigma_{S_i}}{|D|}.

   報告される標準偏差には推定最小値、極差、積分の統計揺らぎおよび各点との共分散を含まないため、1 に写されたピークでも非ゼロの標準偏差を持ち得ます。ペア PECD では各露光の総計数揺らぎを別途伝播します。

   通常は ``energy, density``、誤差伝播時は ``energy, density, sd`` に展開できます。

.. py:class:: pypbasex.tools.EnergySpectrum

   ``pKE``\ （:math:`k r^2`、単位 eV）および ``spectrum``\ （:math:`2\pi r H_0(r) / k`、単位 カウント/eV）を保持します。

.. py:class:: pypbasex.tools.EnergySpectrumWithStd

   ``pKE`` と ``spectrum`` に加え、各点標準偏差 ``std``\ （:math:`2\pi r \sigma_{H_0}(r) / k`、単位 カウント/eV）を保持します。

PECD
----

.. py:function:: pypbasex.tools.pecd.lpecd(result, calc_order=None, *, uncertainty=None)

   単一の逆解析結果に対する線形 PECD 結合を計算します。``result`` には 0 次と少なくとも一つの奇数次を含む :py:class:`pypbasex.PBasexResult` のみ指定でき、``PECDResult`` を渡すと ``TypeError`` が発生します。

   異なる奇数次を ``calc_order`` で指定します。省略時は全奇数次を使います。通常は ``values, orders``、``uncertainty=u`` で選択次数の共分散を伝播すると ``values, sd, orders`` に展開できます。

.. py:function:: pypbasex.tools.pecd.paired_process(lcp_result, rcp_result, *, uncertainty=None, calc_order=None)

   独立した二回の円偏光露光をそれぞれの全検出器総計数で規格化し、半和・半差の逆解析と対 PECD 観測量の抽出を行います。両入力はメモリ上に生存している同一モデルから同じ ``rcond`` と完全に一致する ``legendre_orders``\ （0 次を含む）で得られている必要があり、次数列が一致しない場合は ``ValueError`` を送出します。``pickle`` から復元した結果はペア処理の前に再フィットしてください。

   対応するレポートを LCP、RCP 順に ``uncertainty=(left_u, right_u)`` として渡します。独立露光の総計数変動と交差共分散を伝播し、半和と半差のレポートを ``averaged_uncertainty`` と ``diff_uncertainty`` に返します。省略時は伝播しません。

.. py:class:: pypbasex.tools.PECDResult

   不確かさ伝播を行わない場合の対 PECD 処理出力コンテナであり、規格化画像、半和・半差の逆解析結果、および偶奇次数ごとの調和成分と異方性比を保持します。

   * ``lcp_total``、``rcp_total``：全画素和 :math:`N_L = \sum_i L_i`、:math:`N_R = \sum_i R_i`。
   * ``lcp_normalized``、``rcp_normalized``：総和規格化画像 :math:`P = L / N_L`、:math:`Q = R / N_R`。
   * ``averaged_image``、``diff_image``：半和画像 :math:`A = (P + Q) / 2`、半差画像 :math:`D = (P - Q) / 2`。
   * ``averaged_result``、``diff_result``：``transform(A)`` および ``transform(D)`` の結果。

   フィット次数は不連続でも構いません。各次数ラベル配列が対応する物理量の行に対応し、該当次数がないグループの形状は ``(0, rmax + 1)`` です。

   * ``even_orders``：:math:`E = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 0\}`。
   * ``odd_orders``：:math:`O = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 1\}`。
   * ``even_beta_orders``：:math:`B = E \setminus \{0\}`。
   * ``even_harmonics``：:math:`H_\ell^A`\ （:math:`\ell \in E`）。
   * ``odd_harmonics``：:math:`H_\ell^D`\ （:math:`\ell \in O`）。
   * ``even_beta``：:math:`H_\ell^A / H_0^A`\ （:math:`\ell \in B`）。
   * ``odd_beta``：:math:`H_\ell^D / H_0^A`\ （:math:`\ell \in O`）。
   * ``lpecd_result``：``calc_order``\ （既定では :math:`S = O`）に対する線形 PECD 加重和を保持する :py:class:`~pypbasex.tools.pecd.LPECDResult`。

   ``calc_order`` は :py:func:`lpecd` と同じ選次規則に従い既定では :math:`S = O` となります。次式の加重和（および誤差伝播時の標準偏差）のみが選択集合 :math:`S` を用い、他のフィールドは全フィット次数を保持します。奇数次を含まない場合、空和は 0 です。

   .. math::

      w_\ell = (-1)^{(\ell - 1)/2}
        \frac{4\,\ell!!}{\ell(\ell + 1)(\ell - 1)!!}, \qquad
      \mathrm{LPECD}(r) = \sum_{\ell \in S} w_\ell \beta_\ell(r).

.. py:class:: pypbasex.tools.PECDResultWithStd

   :py:func:`paired_process` に ``uncertainty=(left_u, right_u)`` を渡すとこの型を返します。:py:class:`PECDResult` の全フィールド（``lpecd_result`` は :py:class:`~pypbasex.tools.pecd.LPECDResultWithStd`）に加え、誤差伝播時のみ存在する以下のフィールドを保持します。

   * ``even_harmonics_std``：:math:`\sigma(H_\ell^A)`\ （:math:`\ell \in E`）。
   * ``odd_harmonics_std``：:math:`\sigma(H_\ell^D)`\ （:math:`\ell \in O`）。
   * ``even_beta_std``：:math:`\sigma(H_\ell^A / H_0^A)`\ （:math:`\ell \in B`）。
   * ``odd_beta_std``：:math:`\sigma(H_\ell^D / H_0^A)`\ （:math:`\ell \in O`）。
   * ``odd_beta_cov``：奇数次数数を :math:`m`、出力半径数を :math:`R` とすると、``odd_beta_cov[i, j, r]`` は半径 :math:`r` における ``odd_orders[i]`` と ``odd_orders[j]`` の共分散を保持します（形状 ``(m, m, R)``、奇数次がない場合は ``(0, 0, R)``）。
   * ``averaged_uncertainty``、``diff_uncertainty``：``averaged_result`` と ``diff_result`` に対応する :py:class:`~pypbasex.uncertainty.Uncertainty` レポート。

   .. math::

      \sigma_{\mathrm{LPECD}}(r) =
        \sqrt{\sum_{i,j \in S} w_i w_j
        \operatorname{Cov}\bigl(\beta_i(r), \beta_j(r)\bigr)}.

   奇数次を含まない場合、伝播された ``lpecd_std`` は 0 です。

.. py:class:: pypbasex.tools.pecd.LPECDResult

   ``(lpecd, calc_order)``

.. py:class:: pypbasex.tools.pecd.LPECDResultWithStd

   ``(lpecd, lpecd_std, calc_order)``
