PBasexResult
============

.. py:class:: pypbasex.PBasexResult

   :py:meth:`pypbasex.PBasex.transform` が返す不変の結果オブジェクトです.
   返される NumPy 配列はすべて読み取り専用です. ``coefficients`` と
   ``harmonics`` の第 1 軸は, ルジャンドル次数そのものではなく
   ``legendre_orders`` 内の位置を表します.

.. py:attribute:: pypbasex.PBasexResult.radii

   評価半径 ``0...rmax`` (ピクセル単位). 形状は ``(rmax + 1,)``.

.. py:attribute:: pypbasex.PBasexResult.radial_centers

   選択された動径基底中心位置 (ピクセル単位). 形状は ``(n_centers,)``.

.. py:attribute:: pypbasex.PBasexResult.legendre_orders

   フィットしたルジャンドル次数. 形状は ``(n_orders,)``.

.. py:attribute:: pypbasex.PBasexResult.coefficients

   フィットした基底係数. 形状は ``(n_orders, n_centers)``.

.. py:attribute:: pypbasex.PBasexResult.harmonics

   再構成された動径調和成分. 形状は ``(n_orders, rmax + 1)``.

.. py:attribute:: pypbasex.PBasexResult.intensity

   動径収量 :math:`4\pi r^2 H_0(r)`. 0 次を含まない場合は ``None``.

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   ``beta`` の各行に対応する非ゼロのルジャンドル次数. 0 次を含まない場合は ``None``.

.. py:attribute:: pypbasex.PBasexResult.beta

   比 :math:`H_\ell / H_0`. 形状は ``(n_nonzero_orders, rmax + 1)`` で, 0 次を含まない場合は ``None``. 分母が厳密に 0 の点はゼロ除算エラーを送出せず 0 で埋められます.

.. py:attribute:: pypbasex.PBasexResult.fitted_input

   ソルバー固有の格子上でフィットした順投影信号. ``"polar"`` サンプリングでは形状 ``(n_theta, rmax + 1)``, ``"cartesian"`` サンプリングでは有効半径マスクを適用した右半面の矩形です.

.. py:attribute:: pypbasex.PBasexResult.sliced

   入力検出器画像と同じ形状の再構成された直交座標の中心断面. ``rmax`` の外側は 0 で, ``reconstruct=False`` の場合は ``None``.

.. py:attribute:: pypbasex.PBasexResult.sampling

   ソルバー固有の格子名.

.. py:attribute:: pypbasex.PBasexResult.image_shape

   元の検出器画像の形状.

.. py:attribute:: pypbasex.PBasexResult.origin

   0 始まりの ``(行, 列)`` による検出器原点 (ピクセル単位).

.. py:attribute:: pypbasex.PBasexResult.rmax

   設定された最大半径 (ピクセル単位).

.. py:attribute:: pypbasex.PBasexResult.axis_convention

   検出器軸の規約を示す識別子. ``x`` は右向きが正, ``y`` は上向きが正, 極角は ``+y`` から測ります.


.. py:attribute:: pypbasex.PBasexResult.uncertainty

   :py:meth:`pypbasex.PBasex.transform` に ``variance`` を渡した場合の :py:class:`pypbasex.uncertainty.Uncertainty` オブジェクト. 省略時は ``None``.

.. py:method:: pypbasex.PBasexResult.normalized_combination(weights)

   フィットした調和成分の規格化線形結合 :math:`Q(r) = \bigl(\sum_\ell w_\ell H_\ell(r)\bigr) / H_0(r)` と各半径での一次近似標準偏差を計算します.

   :param weights: フィット済みルジャンドル次数から有限実数の重みへの辞書. ``uncertainty`` の存在と 0 次のフィットが必要です.
   :return: 形状 ``(rmax + 1,)`` の読み取り専用 ``float64`` 配列の組 ``(values, std)``. ``uncertainty.beta_valid`` が ``False`` の要素は ``NaN``.

Uncertainty
-----------

.. py:class:: pypbasex.uncertainty.Uncertainty

   :py:attr:`PBasexResult.uncertainty` に格納される計数または画素分散の伝播結果. 返される配列はすべて読み取り専用の ``float64`` 配列です. 標準偏差は対応する出力と同じ単位, 共分散はその二乗の単位を持ちます.

   .. py:attribute:: harmonics_std

      ``harmonics`` の各点での標準偏差. 形状は ``(n_orders, rmax + 1)`` で ``legendre_orders`` の順に並びます.

   .. py:attribute:: harmonics_cov

      同一半径における ``harmonics`` の次数間共分散行列. 形状は ``(n_orders, n_orders, rmax + 1)`` で ``legendre_orders`` の順に並びます.

   .. py:attribute:: intensity_std

      動径収量 ``intensity`` の各点での標準偏差. 0 次を含まない場合は ``None``.

   .. py:attribute:: beta_std

      ``beta`` の一次近似標準偏差. 形状は ``(n_nonzero_orders, rmax + 1)`` で ``beta_orders`` の順に並び, 0 次を含まない場合は ``None``. ``beta_valid`` が ``False`` の要素は ``NaN``.

   .. py:attribute:: beta_cov

      同一半径における ``beta`` の一次近似共分散行列. 形状は ``(n_nonzero_orders, n_nonzero_orders, rmax + 1)``, 0 次を含まない場合は ``None``.

   .. py:attribute:: beta_valid

      :math:`H_0(r)` が有限かつ非ゼロである半径を示す形状 ``(rmax + 1,)`` のブールマスク. 0 次を含まない場合は ``None``.

   .. py:attribute:: beta_snr

      半径ごとの分母信号対雑音比 :math:`|H_0(r)| / \sigma_0(r)`. 0 次を含まない場合は ``None``. :math:`\sigma_0(r) = 0` のとき, 非ゼロの :math:`H_0(r)` には ``+inf``, ゼロの :math:`H_0(r)` には ``NaN`` が入ります. ``keep = u.beta_valid & (u.beta_snr > 5)`` のように解析に応じたしきい値を適用できます.

   .. py:method:: adjoint(weights)

      ``harmonics`` と同じ形状の重み配列 ``weights`` に対し, 検出器空間の感度マップ :math:`T^\mathsf{T}\operatorname{vec}(A)` を返します.

   .. py:method:: linear_variance(weights)

      線形汎関数 :math:`\sum_{\ell,r} A_{\ell r} H_\ell(r)` の伝播分散を浮動小数点数として返します (半径間の共分散をすべて含みます).

   .. py:method:: linear_covariance(weights_a, weights_b)

      ``harmonics`` に関する二つの線形汎関数間の伝播共分散を浮動小数点数として返します (半径間の共分散をすべて含みます).

   .. py:method:: normalized_combination(weights)

      :py:meth:`pypbasex.PBasexResult.normalized_combination` と同じです.

不確かさ伝播は独立な検出器画素を仮定し, 固定された線形逆解析のみを対象とします. 外部の平滑化による画素間相関, 逆解析の偏り, および中心決定の不確かさは別途評価する必要があります. 信号対雑音比が低い領域では比の一次近似が不確かさを過小評価し得るため, 計数モデルから検出器画像を繰り返し模擬して逆解析全体を再実行し, 区間の被覆率を確認してください. 具体的な実行例と半径間統計量は :doc:`uncertainty` を参照してください.
