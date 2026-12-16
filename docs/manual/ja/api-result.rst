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
