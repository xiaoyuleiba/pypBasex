PBasex
======

.. py:class:: pypbasex.PBasex

   不変な分解済み逆解析モデルです. 内部コンストラクタを直接呼ばず,
   :py:meth:`pypbasex.PBasexBasis.factorize` または :py:meth:`load` から
   インスタンスを作成してください.

メソッド
--------

.. automethod:: pypbasex.PBasex.transform

   モデルを変更せずに 1 枚の検出器画像を逆解析します.

   :param image: ``geometry.image_shape`` に一致する有限実数の二次元配列様入力. モデルの浮動小数点型に変換されます.
   :param variance: 独立な画素分散または非負の観測計数に対する ``'poisson'``。既定の ``None`` は伝播を省略します。
   :param uncertainty_block_size: 一度に処理する半径の数。正の整数で既定値は 1 です。
   :param rcond: 有限で非負の相対特異値打ち切りしきい値. ``max(rcond, eps(dtype) * max(m, n)) * s_max`` 以下の特異値は除外されます. ここで ``(m, n)`` はマスク適用後の設計行列の形状です.
   :param reconstruct: 再構成した直交座標の中心断面を計算するかどうかを指定するブール値. ``False`` にすると ``sliced`` を省略し, 動径出力と ``fitted_input`` のみを返します.
   :param progress: ``"auto"``, ``True``, または ``False``.
   :return: :py:class:`pypbasex.PBasexResult`.
   :raises TypeError: 引数の型が不正な場合.
   :raises ValueError: 画像形状の不一致, 非有限値の混入, または ``rcond`` や ``progress`` が不正な場合.

.. automethod:: pypbasex.PBasex.project

   フィットした分布の順投影を検出器の直交座標格子全体で評価します. ``rmax`` の外側の画素は 0 です.

   :param result: 幾何, サンプリング, ルジャンドル次数, 動径中心, 配列形状, および型が一致する :py:class:`pypbasex.PBasexResult`.
   :param n_jobs: ワーカー設定. :py:meth:`pypbasex.PBasexBasis.prepare` と同じです. 直交座標の整数鏡映高速経路では直列実行される場合があります.
   :param progress: ``"auto"``, ``True``, または ``False``.
   :return: 検出器画像と同じ形状の浮動小数点配列.
   :raises TypeError: 引数の型が不正な場合.
   :raises ValueError: ``result`` が非互換, または ``n_jobs`` や ``progress`` が不正な場合.

.. automethod:: pypbasex.PBasex.save

   分解済みモデルを新しいディレクトリへアトミックに保存します. 入力画像や変換結果は保存されません.

   :param path: 親ディレクトリが既存で, 自身はまだ存在しない保存先ディレクトリ.
   :param compression: ``"uncompressed"`` はメモリマップ可能な ``.npy`` 因子を書き出し, ``"compressed"`` は ``.npz`` アーカイブを書き出します.
   :return: ``None``.
   :raises ValueError: ``compression`` が未対応の場合.
   :raises FileExistsError: ``path`` がすでに存在する場合.
   :raises FileNotFoundError: 親ディレクトリが存在しない場合.

.. automethod:: pypbasex.PBasex.load

   再分解せずに保存済みモデルとその SVD 因子を復元します.

   :param path: 既存の保存済みモデルディレクトリへのパス.
   :return: すぐに使用可能な :py:class:`PBasex` モデル.
   :raises FileNotFoundError: ``path`` が存在しない場合.
   :raises pypbasex.errors.PBasexArtifactError: 形式, 完全性, または保存形式バージョンの検証に失敗した場合.

属性
----

.. py:attribute:: pypbasex.PBasex.geometry

   検証済みの検出器幾何.

.. py:attribute:: pypbasex.PBasex.legendre_orders

   選択された昇順のルジャンドル次数配列.

.. py:attribute:: pypbasex.PBasex.radial_centers

   選択された動径基底中心位置 (ピクセル単位).

.. py:attribute:: pypbasex.PBasex.sampling

   ソルバー固有の格子名.

.. py:attribute:: pypbasex.PBasex.dtype

   計算用の浮動小数点型.

.. py:attribute:: pypbasex.PBasex.fwhm

   動径ガウス基底の半値全幅 (ピクセル単位).

.. py:attribute:: pypbasex.PBasex.projection_step

   視線方向の積分刻み (ピクセル単位).

.. py:attribute:: pypbasex.PBasex.projection_cutoff

   ガウス指数の無次元打ち切りしきい値.

.. py:attribute:: pypbasex.PBasex.weights

   選択されたソルバー行に対する残差乗数の一次元配列.

.. py:attribute:: pypbasex.PBasex.factors

   重み付き SVD 因子. :py:class:`pypbasex.solver.SVDFactors` を参照してください.
