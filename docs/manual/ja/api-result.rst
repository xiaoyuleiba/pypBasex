PBasexResult
============

.. py:class:: pypbasex.PBasexResult

   :py:meth:`pypbasex.PBasex.transform` が返す不変の結果オブジェクトです。
   返される NumPy 配列はすべて読み取り専用です。``coefficients`` と ``harmonics`` の第 0 軸は、ルジャンドル次数そのものではなく ``legendre_orders`` 内の位置を表します。

.. py:attribute:: pypbasex.PBasexResult.original

   サンプリング前の入力検出器画像の読み取り専用 ``float64`` コピー（形状 ``image_shape``）。

.. py:attribute:: pypbasex.PBasexResult.radii

   評価半径 ``0...rmax``\ （ピクセル単位）、形状 ``(rmax + 1,)``。

.. py:attribute:: pypbasex.PBasexResult.radial_centers

   選択された動径基底中心位置（ピクセル単位）、形状 ``(n_centers,)``。

.. py:attribute:: pypbasex.PBasexResult.legendre_orders

   フィットしたルジャンドル次数、形状 ``(n_orders,)``。

.. py:attribute:: pypbasex.PBasexResult.coefficients

   フィットした基底係数、形状 ``(n_orders, n_centers)``。

.. py:attribute:: pypbasex.PBasexResult.harmonics

   再構成された動径調和成分、形状 ``(n_orders, rmax + 1)``。

.. py:attribute:: pypbasex.PBasexResult.intensity

   動径収量 :math:`4\pi r^2 H_0(r)`。0 次を含まない場合は ``None``。

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   ``beta`` の各行に対応する非ゼロのルジャンドル次数。0 次を含まない場合は ``None``。

.. py:attribute:: pypbasex.PBasexResult.beta

   比 :math:`H_\ell / H_0`\ （形状 ``(n_nonzero_orders, rmax + 1)``）。0 次を含まない場合は ``None``。分母が厳密に 0 の点はゼロ除算エラーを送出せず 0 で埋められます。

.. py:attribute:: pypbasex.PBasexResult.sampled_input

   ``fitted_input`` と同じ格子上で、検出器座標 :math:`(x, y)` と :math:`(-x, y)` の標本値を重みなしで算術平均した画像。``fit_radius`` の範囲外も保持され、直交座標では :math:`r > \mathrm{rmax}` の要素が 0 になります。

.. py:attribute:: pypbasex.PBasexResult.fitted_input

   ソルバー固有の格子上でフィットした順投影信号。``"polar"`` では形状 ``(n_theta, rmax + 1)``、``"cartesian"`` では有効半径マスクを適用した右半面の矩形配列です。

.. py:attribute:: pypbasex.PBasexResult.sliced_polar

   極座標の中心断面（形状 ``(n_theta, rmax + 1)``）。直交座標補間や動径重み付けを行わず、半径 0 を含む全整数半径で次式を直接評価します。

   .. math::

      S_{ij} = \sum_{\ell} H_\ell(j) P_\ell(\cos\theta_i),
      \qquad \theta_i = i\pi/n_\theta,\quad 0 \le i < n_\theta.

   極座標モデルではサンプリング角度数、直交座標モデルでは 180 角度を用います。``reconstruct=False`` の場合は ``None`` です。

.. py:attribute:: pypbasex.PBasexResult.sliced

   入力検出器画像と同じ形状の再構成直交座標中心断面。``rmax`` の外側は 0、``reconstruct=False`` の場合は ``None``。

.. py:attribute:: pypbasex.PBasexResult.sampling

   ソルバー固有の格子名。

.. py:attribute:: pypbasex.PBasexResult.image_shape

   元の検出器画像の形状。

.. py:attribute:: pypbasex.PBasexResult.origin

   0 始まりの ``(行, 列)`` による検出器原点（ピクセル単位）。

.. py:attribute:: pypbasex.PBasexResult.rmax

   設定された最大半径（ピクセル単位）。

.. py:attribute:: pypbasex.PBasexResult.axis_convention

   検出器軸の規約識別子（``x`` は右向きが正、``y`` は上向きが正、極角は ``+y`` から計測）。

.. py:attribute:: pypbasex.PBasexResult.uncertainty

   :py:meth:`pypbasex.PBasex.transform` に ``variance=True`` を指定した場合の :py:class:`pypbasex.uncertainty.Uncertainty` オブジェクト。それ以外は ``None``。

.. py:method:: pypbasex.PBasexResult.normalized_combination(weights)

   フィットした調和成分の規格化線形結合 :math:`Q(r) = \bigl(\sum_\ell w_\ell H_\ell(r)\bigr) / H_0(r)` と各半径での一次近似標準偏差を計算します。

   :param weights: フィット済みルジャンドル次数から有限実数の重みへの辞書。``uncertainty`` の存在と 0 次のフィットが必要です。
   :return: 形状 ``(rmax + 1,)`` の読み取り専用 ``float64`` 配列の組 ``(values, std)``。``uncertainty.beta_valid`` が ``False`` の要素は ``NaN``。

.. py:method:: pypbasex.PBasexResult.adjoint(weights)

   線形統計量の入力検出器画素に対する感度勾配を計算します。``harmonics`` と同形の有限実数重み ``weights``\ （軸はフィット次数の行番号、半径（px）の順）に対し、固定線形写像 :math:`H = Tx` の転置勾配 :math:`g = T^\mathsf{T}w`\ （形状 ``image_shape``、検出器 ``(行, 列)`` 順の読み取り専用 ``float64`` 配列）を返し、:math:`\sum wH = \sum gx` を満たします。``variance=False`` でも負値を含む画像に使用でき（``uncertainty`` は ``None`` のまま）、``variance=True`` では ``uncertainty`` に保持された演算子を再利用します。

.. _uncertainty:

不確かさ
--------

.. py:class:: pypbasex.uncertainty.Uncertainty

   :py:attr:`PBasexResult.uncertainty` に格納される計数分散の伝播結果。返される配列はすべて読み取り専用の ``float64`` 配列であり、標準偏差は対応する出力と同単位、共分散はその二乗の単位を持ちます。

   .. py:attribute:: harmonics_std

      ``harmonics`` の各点標準偏差、形状 ``(n_orders, rmax + 1)``\ （``legendre_orders`` 順）。

   .. py:attribute:: harmonics_cov

      同一半径における ``harmonics`` の次数間共分散行列、形状 ``(n_orders, n_orders, rmax + 1)``\ （``legendre_orders`` 順）。

   .. py:attribute:: intensity_std

      動径収量 ``intensity`` の各点標準偏差。0 次を含まない場合は ``None``。

   .. py:attribute:: beta_std

      ``beta`` の一次近似標準偏差、形状 ``(n_nonzero_orders, rmax + 1)``\ （``beta_orders`` 順）。0 次を含まない場合は ``None``、``beta_valid`` が ``False`` の要素は ``NaN``。

   .. py:attribute:: beta_cov

      同一半径における ``beta`` の一次近似共分散行列、形状 ``(n_nonzero_orders, n_nonzero_orders, rmax + 1)``。0 次を含まない場合は ``None``。

   .. py:attribute:: beta_valid

      :math:`H_0(r)` が有限かつ非ゼロである半径を示す形状 ``(rmax + 1,)`` のブールマスク。0 次を含まない場合は ``None``。

   .. py:attribute:: beta_snr

      半径ごとの分母信号対雑音比 :math:`|H_0(r)| / \sigma_0(r)`。0 次を含まない場合は ``None``。:math:`\sigma_0(r) = 0` のとき、非ゼロの :math:`H_0(r)` は ``+inf``、ゼロの :math:`H_0(r)` は ``NaN`` となります。``keep = u.beta_valid & (u.beta_snr > 5)`` のようにしきい値を設定できます。

   .. py:method:: adjoint(weights)

      ``harmonics`` と同形の重み配列 ``weights`` に対し、検出器空間の感度マップ :math:`T^\mathsf{T}\operatorname{vec}(A)` を返します。

   .. py:method:: linear_variance(weights)

      線形汎関数 :math:`\sum_{\ell,r} A_{\ell r} H_\ell(r)` の伝播分散（半径間共分散を含む）を浮動小数点数で返します。

   .. py:method:: linear_covariance(weights_a, weights_b)

      ``harmonics`` に関する二つの線形汎関数間の伝播共分散（半径間共分散を含む）を浮動小数点数で返します。

   .. py:method:: normalized_combination(weights)

      :py:meth:`pypbasex.PBasexResult.normalized_combination` と同じです。

不確かさ伝播は統計的に独立な検出器画素を仮定し、固定線形逆解析のみを対象とします。外部平滑化による画素間相関、基底近似の偏り、および中心決定誤差は別途評価してください。信号対雑音比が低い領域では比の一次近似が不確かさを過小評価し得るため、計数モデルから検出器画像を繰り返し模擬して逆解析全体を再実行し、区間被覆率を確認してください。具体的な計算例と半径間統計量は :doc:`uncertainty` を参照してください。

遅延評価とオブジェクトの寿命
----------------------------

``output="spectra"`` では、各画像属性が初回参照時に計算されてキャッシュされます。``reconstruct=False`` のとき両中心断面属性は ``None`` のままです。
未評価の ``fitted_input`` は親モデルへの参照を保持するため、遅延読み込みを行う保存ディレクトリから構築されたモデルでは評価完了までディスク上のファイルを残しておく必要があります。
フィット画像の評価完了後、結果オブジェクトはモデルへの弱参照のみを保持します。不確かさ伝播を有効にした場合、``uncertainty`` は随伴問い合わせに必要な SVD 因子と補間演算子を独立に保持します。

:py:func:`pypbasex.tools.pecd.paired_process` の呼び出し、および不確かさを持たない結果に対する :py:meth:`adjoint` の呼び出しには元のモデルがメモリ上に存在している必要があり、欠落している場合は ``ValueError`` が送出されます。
``pickle`` による直列化、深いコピー、および ``dataclasses.asdict()`` は未評価の画像計算を先に実行します。深いコピーはモデルへの弱参照を引き継ぎますが、``pickle`` はモデルとキャッシュを除いた結果データのみを保存するため、復元後の結果は再フィットしてからペア処理を行い、``adjoint()`` は保存済み ``uncertainty`` を含む場合にのみ利用できます。
