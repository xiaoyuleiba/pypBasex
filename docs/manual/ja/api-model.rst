PBasex
======

.. py:class:: pypbasex.PBasex

   不変な分解済み逆解析モデルです。内部コンストラクタを直接呼ばず、:py:meth:`pypbasex.PBasexBasis.factorize` または :py:meth:`load` からインスタンスを取得してください。

メソッド
--------

.. automethod:: pypbasex.PBasex.transform

   動径量と断面は初回参照時に計算して再利用します。独立ポアソン計数には ``u = result.compute_uncertainty(block_size=1)`` を使います。バッチごとの半径数を指定します。

   :param image: ``geometry.image_shape`` に一致する有限実数の二次元配列様入力。内部で ``float64`` に変換されます。
   :param rcond: 有限で非負の相対特異値打ち切りしきい値。``max(rcond, eps(dtype) * max(m, n)) * s_max`` 以下の特異値は除外されます（``(m, n)`` はマスク適用後の元設計行列の形状）。
   :param progress: ``"auto"``、``True``、または ``False``。
   :return: :py:class:`pypbasex.PBasexResult`。
   :raises TypeError: 引数の型が不正な場合。
   :raises ValueError: 画像形状の不一致、非有限値の混入、または ``rcond``、``progress`` が不正な場合。


.. automethod:: pypbasex.PBasex.project

   ``mode="cartesian"`` は検出器画素、``mode="polared"`` は角度と整数半径の配列を返します。直交座標モデルは 180 角を使います。既定では係数から投影します。``use_fitting=True`` は元のフィット値を再標本化し、極座標から直交座標には動径三次スプライン、逆方向には双線形補間を使います。同じ極座標格子では投影基底を再利用します。

   非整数鏡映には ``use_fitting=True`` の場合だけ線形補間を使います。

.. automethod:: pypbasex.PBasex.save

   保存時は QR 圧縮行と角度行列を保持します。従来の非圧縮行も読み込めます。

   :param path: 親ディレクトリが既存で、自身はまだ存在しない保存先ディレクトリ。
   :param compression: ``"uncompressed"`` はメモリマップ可能な ``.npy`` 因子を書き出し、``"compressed"`` は ``.npz`` 圧縮アーカイブを書き出します。
   :return: ``None``。
   :raises ValueError: ``compression`` が未対応の場合。
   :raises FileExistsError: ``path`` がすでに存在する場合。
   :raises FileNotFoundError: 親ディレクトリが存在しない場合。

.. automethod:: pypbasex.PBasex.load

   保存済みの ``float64`` モデルとその SVD 因子を再分解なしに復元します。

   :param path: 既存の保存済みモデルディレクトリへのパス。
   :return: すぐに使用可能な :py:class:`PBasex` モデル。
   :raises FileNotFoundError: ``path`` が存在しない場合。
   :raises pypbasex.errors.PBasexArtifactError: 形式、完全性、または保存形式バージョンの検証に失敗した場合。

属性
----

.. py:attribute:: pypbasex.PBasex.geometry

   検証済みの検出器幾何。

.. py:attribute:: pypbasex.PBasex.legendre_orders

   選択された昇順のルジャンドル次数配列。

.. py:attribute:: pypbasex.PBasex.radial_centers

   選択された動径基底中心位置（ピクセル単位）。

.. py:attribute:: pypbasex.PBasex.sampling

   ソルバー固有の格子名。

.. py:attribute:: pypbasex.PBasex.dtype

   計算用の浮動小数点型。

.. py:attribute:: pypbasex.PBasex.fwhm

   動径ガウス基底の半値全幅（ピクセル単位）。

.. py:attribute:: pypbasex.PBasex.projection_step

   視線方向の積分刻み（ピクセル単位）。

.. py:attribute:: pypbasex.PBasex.projection_cutoff

   ガウス指数の無次元打ち切りしきい値。

.. py:attribute:: pypbasex.PBasex.weights

   選択されたソルバー行に対する残差乗数の一次元配列。

.. py:attribute:: pypbasex.PBasex.factors

   重み付き SVD 因子（:py:class:`pypbasex.solver.SVDFactors` を参照）。
