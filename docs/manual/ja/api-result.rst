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

   動径収量 :math:`4\pi r^2 H_0(r)`。0 次を含まない場合は参照時に ``ValueError`` が発生します。

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   0 次を含む場合は ``legendre_orders`` と同じ行順です。0 次の比は常に 1 で分散と共分散は 0 です。0 次を含まない場合はどちらも参照時に ``ValueError`` が発生します。

.. py:attribute:: pypbasex.PBasexResult.beta

   比 :math:`H_\ell / H_0`\ （形状 ``(n_orders, rmax + 1)``）。0 次を含まない場合は参照時に ``ValueError`` が発生します。0 次を除き分母が厳密に 0 の点はゼロ除算エラーを送出せず 0 で埋められます。

.. py:attribute:: pypbasex.PBasexResult.sampled_input

   元の格子上で、検出器座標 :math:`(x, y)` と :math:`(-x, y)` の標本値を重みなしで算術平均した画像。``fit_radius`` の範囲外も保持され、直交座標では :math:`r > \mathrm{rmax}` の要素が 0 になります。


.. py:attribute:: pypbasex.PBasexResult.sliced_polar

   極座標の中心断面（形状 ``(n_theta, rmax + 1)``）。直交座標補間や動径重み付けを行わず、半径 0 を含む全整数半径で次式を直接評価します。

   .. math::

      S_{ij} = \sum_{\ell} H_\ell(j) P_\ell(\cos\theta_i),
      \qquad \theta_i = i\pi/n_\theta,\quad 0 \le i < n_\theta.

   極座標モデルではサンプリング角度数、直交座標モデルでは 180 角度を用います。

.. py:attribute:: pypbasex.PBasexResult.sliced

   入力検出器画像と同じ形状の再構成直交座標中心断面。``rmax`` の外側は 0。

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

.. py:method:: pypbasex.PBasexResult.adjoint(weights)

   モデルを保持し、調和成分と同じ形状の重みを指定すると ``sum(weights * result.harmonics)`` の検出器勾配を返します。符号付き画像にも使えます。

.. _uncertainty:

不確かさ
--------

.. py:class:: pypbasex.uncertainty.Uncertainty

   独立ポアソン計数には ``u = result.compute_uncertainty(block_size=1)`` を使います。バッチごとの半径数を指定します。

   .. py:attribute:: harmonics_std

      ``harmonics`` の各点標準偏差、形状 ``(n_orders, rmax + 1)``\ （``legendre_orders`` 順）。

   .. py:attribute:: harmonics_cov

      同一半径における ``harmonics`` の次数間共分散行列、形状 ``(n_orders, n_orders, rmax + 1)``\ （``legendre_orders`` 順）。

   .. py:attribute:: intensity_std

      動径収量 ``intensity`` の各点標準偏差。0 次を含まない場合は参照時に ``ValueError`` が発生します。

   .. py:attribute:: beta_std

      ``beta`` の一次近似標準偏差、形状 ``(n_orders, rmax + 1)``\ （``beta_orders`` 順）。0 次を含まない場合は参照時に ``ValueError`` が発生します。0 次を除き ``beta_valid`` が ``False`` の要素は ``NaN``。

   .. py:attribute:: beta_cov

      同一半径における ``beta`` の一次近似共分散行列、形状 ``(n_orders, n_orders, rmax + 1)``。0 次を含まない場合は参照時に ``ValueError`` が発生します。

   .. py:attribute:: beta_valid

      :math:`H_0(r)` が有限かつ非ゼロである半径を示す形状 ``(rmax + 1,)`` のブールマスク。0 次を含まない場合は参照時に ``ValueError`` が発生します。

   .. py:attribute:: beta_snr

      半径ごとの分母信号対雑音比 :math:`|H_0(r)| / \sigma_0(r)`。0 次を含まない場合は参照時に ``ValueError`` が発生します。:math:`\sigma_0(r) = 0` のとき、非ゼロの :math:`H_0(r)` は ``+inf``、ゼロの :math:`H_0(r)` は ``NaN`` となります。``keep = u.beta_valid & (u.beta_snr > 5)`` のようにしきい値を設定できます。

   .. py:method:: adjoint(weights)

      ``harmonics`` と同形の重み配列 ``weights`` に対し、検出器空間の感度マップ :math:`T^\mathsf{T}\operatorname{vec}(A)` を返します。

   .. py:method:: linear_variance(weights)

      線形汎関数 :math:`\sum_{\ell,r} A_{\ell r} H_\ell(r)` の伝播分散（半径間共分散を含む）を浮動小数点数で返します。

   .. py:method:: linear_covariance(weights_a, weights_b)

      ``harmonics`` に関する二つの線形汎関数間の伝播共分散（半径間共分散を含む）を浮動小数点数で返します。

   .. py:method:: normalized_combination(weights)

      フィットした調和成分の規格化線形結合 :math:`Q(r) = \bigl(\sum_\ell w_\ell H_\ell(r)\bigr) / H_0(r)` と各半径での一次近似標準偏差を計算します。

不確かさ伝播は統計的に独立な検出器画素を仮定し、固定線形逆解析のみを対象とします。外部平滑化による画素間相関、基底近似の偏り、および中心決定誤差は別途評価してください。信号対雑音比が低い領域では比の一次近似が不確かさを過小評価し得るため、計数モデルから検出器画像を繰り返し模擬して逆解析全体を再実行し、区間被覆率を確認してください。具体的な計算例と半径間統計量は :doc:`uncertainty` を参照してください。

遅延評価とオブジェクトの寿命
----------------------------

動径量と断面は初回参照時に計算して再利用します。

.. automethod:: pypbasex.PBasexResult.compute_uncertainty

   モデルを保持し、独立ポアソン計数に対して ``u = result.compute_uncertainty()`` を呼びます。半径ごとに分割して計算し、独立した結果を返します。

   逆解析結果と誤差はフィールド名で参照します。各配列はフィット次数の順に展開できます。

   .. code-block:: python

      u = result.compute_uncertainty()
      intensity_std = u.intensity_std
      beta_std = u.beta_std
      harmonics_std = u.harmonics_std

ペア処理、勾配、誤差伝播には元のモデルを保持してください。結果の直列化では遅延配列を評価し、モデルを除外します。保存済みレポート単体でも随伴演算が可能です。
