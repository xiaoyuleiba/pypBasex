PBasexResult
============

.. py:class:: pypbasex.PBasexResult

   :py:meth:`pypbasex.PBasex.transform` が返す不変の結果です. モデルが生成した配列は読み取り専用です. 係数と動径調和成分の第 1 軸は次数そのものではなく, 次数ベクトル内の位置を表します.

.. py:attribute:: pypbasex.PBasexResult.radii

   ``0...rmax`` のサンプル半径 (ピクセル). 形状は ``(rmax + 1,)``.

.. py:attribute:: pypbasex.PBasexResult.radial_centers

   選択した基底中心半径 (ピクセル). 形状は ``(n_centers,)``.

.. py:attribute:: pypbasex.PBasexResult.legendre_orders

   フィットしたルジャンドル次数. 形状は ``(n_orders,)``.

.. py:attribute:: pypbasex.PBasexResult.coefficients

   基底のフィット係数. 形状は ``(n_orders, n_centers)``.

.. py:attribute:: pypbasex.PBasexResult.harmonics

   再構成された動径調和成分. 形状は ``(n_orders, rmax + 1)``.

.. py:attribute:: pypbasex.PBasexResult.intensity

   動径収量 :math:`4\pi r^2 H_0(r)`. 零次がない場合は ``None``.

.. py:attribute:: pypbasex.PBasexResult.beta_orders

   ``beta`` の各行に対応する非零次数. 零次がない場合は ``None``.

.. py:attribute:: pypbasex.PBasexResult.beta

   比 :math:`H_\ell/H_0`. 形状は ``(n_nonzero_orders, rmax + 1)`` で, 零次がない場合は ``None``. 分母が厳密にゼロの点は実装上ゼロで埋まりますが, 異方性がゼロと測定されたわけではありません.

.. py:attribute:: pypbasex.PBasexResult.fitted_input

   入力画像そのものではなく, ソルバー格子でのフィット. 極座標では ``(n_theta, rmax + 1)``, 直交座標では右半分の矩形で, 有効点は半径マスクで決まります.

.. py:attribute:: pypbasex.PBasexResult.sliced

   入力画像と同じ形状の直交座標中心断面. ``rmax`` の外側はゼロ. 再構成を省略した場合は ``None``.

.. py:attribute:: pypbasex.PBasexResult.sampling

   ソルバー格子の名前.

.. py:attribute:: pypbasex.PBasexResult.image_shape

   元の検出器画像の形状.

.. py:attribute:: pypbasex.PBasexResult.origin

   ゼロ始まりの原点 ``(行, 列)`` (ピクセル).

.. py:attribute:: pypbasex.PBasexResult.rmax

   設定された最大半径 (ピクセル).

.. py:attribute:: pypbasex.PBasexResult.axis_convention

   軸の規約を示す識別子. ``x`` は右, ``y`` は上, 極角は ``+y`` から測ります.
