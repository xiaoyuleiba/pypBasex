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

   ``None`` | ``pypbasex.uncertainty.Uncertainty``

.. py:method:: pypbasex.PBasexResult.normalized_combination(weights)

   :math:`Q = (\sum_l w_l H_l)/H_0`, :math:`\sigma_Q`

分散を指定すると ``result.uncertainty`` は読み取り専用の float64 配列を返します。
``harmonics_std`` の形状は（次数，半径）、同一半径の共分散
``harmonics_cov`` は（次数，次数，半径）で、``legendre_orders`` に従います。
標準偏差は各量と同じ単位、共分散はその二乗です。零次がない場合、
``intensity_std``、``beta_valid``、``beta_std``、``beta_cov`` は None です。
規格化した配列は ``beta_orders`` に従います。

固定線形推定では共有画素とスプラインの前処理を含めます。比の一次近似には次数間の共分散を含めます。
``beta_valid`` が偽の場合、規格化の不確かさと線形結合の両出力は NaN です。
従来の beta の規約は変わりません。ポアソン統計は独立な事象計数に適用します。
外部の平滑化や規格化は画素間の相関を生じ得ます。推定の偏りと幾何パラメータの誤差は別途評価します。

.. math::

   \mathrm{beta\_valid}(r) \iff |H_0(r)| >
   \max(5\sigma_0(r), \epsilon_{\rm dtype}\max_{l,s}|H_l(s)|)

.. literalinclude:: ../_shared/uncertainty.py
   :language: python
