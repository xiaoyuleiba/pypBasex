pypbasex.tools
==============

運動エネルギースペクトル
------------------------

.. py:function:: pypbasex.tools.energy_spectrum(result, k, variance=False, normalization=None)

   ゼロオフセット二次較正の下で動径収量を単位運動エネルギー当たりのスペクトル密度へ変換します。0 次調和成分を含むフィットと有限の正の較正係数 ``k``\ （単位 eV/px²）が必要です。
   返される配列はすべて読み取り専用であり、元の整数半径標本点を不均一なエネルギー軸上に保持します。半径 0 では元の密度と標準偏差をともに 0 とし、較正係数は確定定数として扱います。

   フィット結果に不確かさが含まれていても既定では :py:class:`pypbasex.tools.EnergySpectrum` を返します。``variance=True`` では :py:class:`pypbasex.tools.EnergySpectrumWithStd` を返し、入力に不確かさがなければ ``ValueError`` を送出します。

   ``normalization=None`` は未規格化の密度を返し、``"minmax"`` は最小値を引いて極差で割り、``"area"`` は ``pKE`` に沿った台形積分で割ります（除数が 0 または非有限値の場合は ``ValueError``）。規格化ではオフセット :math:`b` と除数 :math:`D` を固定定数とみなし、標準偏差を :math:`|D|` で割ります。

   .. math::

      Y_i = \frac{S_i - b}{D}, \qquad \sigma_{Y_i} = \frac{\sigma_{S_i}}{|D|}.

   報告される標準偏差には推定最小値、極差、積分の統計揺らぎおよび各点との共分散を含まないため、1 に写されたピークでも非ゼロの標準偏差を持ち得ます。ペア PECD では各露光の総計数揺らぎを別途伝播します。

.. py:class:: pypbasex.tools.EnergySpectrum

   ``pKE``\ （:math:`k r^2`、単位 eV）および ``spectrum``\ （:math:`2\pi r H_0(r) / k`、単位 カウント/eV）を保持します。

.. py:class:: pypbasex.tools.EnergySpectrumWithStd

   ``pKE`` と ``spectrum`` に加え、各点標準偏差 ``std``\ （:math:`2\pi r \sigma_{H_0}(r) / k`、単位 カウント/eV）を保持します。

PECD
----

.. py:function:: pypbasex.tools.pecd.lpecd(result, calc_order=None, variance=False)

   単一の逆解析結果に対する線形 PECD 結合を計算します。``result`` には 0 次と少なくとも一つの奇数次を含む :py:class:`pypbasex.PBasexResult` のみ指定でき、``PECDResult`` を渡すと ``TypeError`` が発生します。

   ``calc_order`` を省略するか ``None`` を指定すると、フィットした全奇数次を使用します。明示的に選次する場合は、空でない整数リストまたは 1 次元 NumPy 整数配列でフィット済み奇数次を重複なく指定します（飛び次数や任意の順序を許容し、各重みを独立計算します）。戻り値は名前付きタプル :py:class:`LPECDResult` であり、``calc_order`` には実際に使用した奇数次が指定順（省略時はフィット順）の読み取り専用整数配列として格納されます。既定では ``lpecd_std`` は ``None`` となり、``variance=True`` では選択次数の共分散部分行列を伝播し、入力に不確かさがなければ ``ValueError`` を送出します。

.. py:function:: pypbasex.tools.pecd.paired_process(lcp_result, rcp_result, variance=False, calc_order=None)

   独立した二回の円偏光露光をそれぞれの全検出器総計数で規格化し、半和・半差の逆解析と対 PECD 観測量の抽出を行います。両入力はメモリ上に生存している同一モデルから同じ ``rcond`` と完全に一致する ``legendre_orders``\ （0 次を含む）で得られている必要があり、次数列が一致しない場合は ``ValueError`` を送出します。``pickle`` から復元した結果はペア処理の前に再フィットしてください。

   各原画像を有限かつ正の全画素和で割ったうえで半和画像と半差画像を構成し逆解析します。``variance=True`` では両入力に不確かさが必要であり、独立露光の仮定の下で総計数揺らぎおよび半和と半差の交差共分散を伝播します。既定の ``variance=False`` ではすべての標準偏差フィールドが ``None`` になります。

.. py:class:: pypbasex.tools.PECDResult

   対 PECD 処理の出力コンテナであり、規格化画像、半和・半差の逆解析結果、および偶奇次数ごとの調和成分と異方性比を保持します。

   * ``lcp_total``、``rcp_total``：全画素和 :math:`N_L = \sum_i L_i`、:math:`N_R = \sum_i R_i`。
   * ``lcp_normalized``、``rcp_normalized``：総和規格化画像 :math:`P = L / N_L`、:math:`Q = R / N_R`。
   * ``averaged_image``、``diff_image``：半和画像 :math:`A = (P + Q) / 2`、半差画像 :math:`D = (P - Q) / 2`。
   * ``averaged_result``、``diff_result``：``transform(A)`` および ``transform(D)`` の結果。

   フィット次数は不連続でも構いません。各次数ラベル配列が対応する物理量と標準偏差の行に対応し、該当次数がないグループの形状は ``(0, rmax + 1)`` です。

   * ``even_orders``：:math:`E = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 0\}`。
   * ``odd_orders``：:math:`O = \{\ell \in \mathrm{legendre\_orders} : \ell \bmod 2 = 1\}`。
   * ``even_beta_orders``：:math:`B = E \setminus \{0\}`。
   * ``even_harmonics``、``even_harmonics_std``：:math:`H_\ell^A` と :math:`\sigma(H_\ell^A)`\ （:math:`\ell \in E`）。
   * ``odd_harmonics``、``odd_harmonics_std``：:math:`H_\ell^D` と :math:`\sigma(H_\ell^D)`\ （:math:`\ell \in O`）。
   * ``even_beta``、``even_beta_std``：:math:`H_\ell^A / H_0^A` と :math:`\sigma(H_\ell^A / H_0^A)`\ （:math:`\ell \in B`）。
   * ``odd_beta``、``odd_beta_std``：:math:`H_\ell^D / H_0^A` と :math:`\sigma(H_\ell^D / H_0^A)`\ （:math:`\ell \in O`）。

   ``lpecd_result`` は :py:class:`LPECDResult` であり ``values, sd, orders = pair.lpecd_result`` として展開できます（両配列の形状は ``(rmax + 1,)``、``variance=False`` のとき ``sd`` は ``None``）。``calc_order`` は :py:func:`lpecd` と同じ選次規則に従い既定では :math:`S = O` となります。次式の加重和と標準偏差のみが選択集合 :math:`S` を用い、他のフィールドは全フィット次数を保持します。奇数次を含まない場合、空和と標準偏差はいずれも 0 です。

   .. math::

      w_\ell = (-1)^{(\ell - 1)/2}
        \frac{4\,\ell!!}{\ell(\ell + 1)(\ell - 1)!!}, \qquad
      \mathrm{LPECD}(r) = \sum_{\ell \in S} w_\ell \beta_\ell(r),

   .. math::

      \sigma_{\mathrm{LPECD}}(r) =
        \sqrt{\sum_{i,j \in S} w_i w_j
        \operatorname{Cov}\bigl(\beta_i(r), \beta_j(r)\bigr)}.

   奇数次数数を :math:`m`、出力半径数を :math:`R` とすると、``odd_beta_cov[i, j, r]`` は半径 :math:`r` における ``odd_orders[i]`` と ``odd_orders[j]`` の共分散を保持します（形状 ``(m, m, R)``、奇数次がない場合は ``(0, 0, R)``、伝播なしでは ``None``）。

.. py:class:: pypbasex.tools.pecd.LPECDResult

   名前付きタプル ``(lpecd, lpecd_std, calc_order)``。無次元動径 LPECD 値、任意の標準偏差、および選択された奇数次配列を順に保持します。
