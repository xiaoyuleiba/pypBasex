PBasex
======

.. py:class:: pypbasex.PBasex

   不変な分解済み逆解析モデルです。直接インスタンス化せず、:py:meth:`pypbasex.PBasexBasis.factorize` または :py:meth:`load` から取得してください。

メソッド
--------

.. automethod:: pypbasex.PBasex.transform

   検出器画像を基底係数へ逆解析し、不変の :py:class:`pypbasex.PBasexResult` を返します。動径プロファイルと中心断面は初回アクセス時に計算され結果にキャッシュされます。独立ポアソン計数の不確かさ伝播を行う場合は、このモデルを保持したまま返された結果上で :py:meth:`pypbasex.PBasexResult.compute_uncertainty` を呼び出してください。

   :param image: ``geometry.image_shape`` に一致する有限実数の二次元配列。内部で ``float64`` に変換されます。
   :param rcond: 有限で非負の相対特異値打ち切りしきい値。``max(rcond, eps(dtype) * max(m, n)) * s_max`` 以下の特異値が打ち切られます（``(m, n)`` はマスク適用後の元設計行列の形状）。
   :param progress: ``"auto"``、``True``、または ``False``。
   :return: :py:class:`pypbasex.PBasexResult`。
   :raises TypeError: 引数の型が不正な場合。
   :raises ValueError: 画像形状の不一致、非有限値の混入、または ``rcond``、``progress`` が不正な場合。

.. automethod:: pypbasex.PBasex.project

   フィット結果 :py:class:`pypbasex.PBasexResult` の視線方向への順投影を、直交座標の検出器格子または極座標の角度 × 半径格子上で評価します。``rmax`` の外側の画素は 0 です。

   :param result: 互換モデルから得られた逆解析結果。
   :param mode: ``"cartesian"``\ （既定）は検出器画像と同形の配列を返し、``"polared"`` は角度 × 整数半径の配列を返します（直交座標モデルでは 180 角度を使用）。
   :param use_fitting: ``False``\ （既定）は投影基底を直接評価するため定量的な残差確認に適します。``True`` は元のフィット値を再標本化して高速に目視プレビューします（極座標からは動径三次スプライン、非整数直交座標鏡映では線形補間、直交座標から極座標へは双線形補間）。
   :param n_jobs: 並列ワーカー数（``None`` または ``1`` で直列、``-1`` で利用可能な全 CPU）。
   :param progress: ``"auto"``、``True``、または ``False``。
   :return: 指定格子上の ``float64`` 投影配列。

.. automethod:: pypbasex.PBasex.save

   分解済みモデル（角度方向 QR 圧縮を用いている場合はその表現を含む）を既存の保存先を上書きせず新しいディレクトリへ保存します。

   :param path: 親ディレクトリが既存である保存先ディレクトリ。
   :param compression: ``"uncompressed"`` は ``.npy`` 因子配列を書き出し、``"compressed"`` は ``.npz`` 圧縮アーカイブを書き出します。
   :return: ``None``。
   :raises ValueError: ``compression`` が未対応の場合。
   :raises FileExistsError: ``path`` がすでに存在する場合。
   :raises FileNotFoundError: 親ディレクトリが存在しない場合。

.. automethod:: pypbasex.PBasex.load

   保存済みの ``float64`` モデルとその SVD 因子を再分解なしにディスクから復元します。

   :param path: 既存の保存済みモデルディレクトリへのパス。
   :return: すぐに使用可能な :py:class:`PBasex` モデル。
   :raises FileNotFoundError: ``path`` が存在しない場合。
   :raises pypbasex.errors.PBasexArtifactError: 形式、完全性、またはバージョンの検証に失敗した場合。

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
