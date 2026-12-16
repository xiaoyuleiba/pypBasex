PBasex
======

.. py:class:: pypbasex.PBasex

   分解済みの不変モデル. 内部コンストラクターを直接呼ばず, :py:meth:`pypbasex.PBasexBasis.factorize` または :py:meth:`load` を使います.

メソッド
--------

.. automethod:: pypbasex.PBasex.transform

   モデルを変更せず一枚の画像を逆解析します.

   :param image: ``geometry.image_shape`` に一致する有限実数の二次元配列. モデルの型に変換されます.
   :param rcond: 有限で非負の相対打ち切り値. 特異値が ``max(rcond, eps(dtype) * max(m, n)) * s_max`` 以下なら除外します. ``m, n`` はマスク適用後の設計行列の寸法です.
   :param reconstruct: ブール値. ``False`` は逆解析の中心断面のみ省略し, ``fitted_input`` と動径出力は返します.
   :param progress: ``"auto"``, ``True`` または ``False``.
   :return: :py:class:`pypbasex.PBasexResult`.
   :raises TypeError: 引数の型が不正な場合.
   :raises ValueError: 画像形状, 非有限値, 打ち切り値または進捗設定が不適切な場合.

.. automethod:: pypbasex.PBasex.project

   フィットした分布を検出器の直交座標格子全体に順投影します. 逆解析断面とは異なり, ``rmax`` の外側はゼロです.

   :param result: 幾何, 格子, 基底次数 / 中心, 配列の形状と型が適合する :py:class:`pypbasex.PBasexResult`.
   :param n_jobs: :py:meth:`pypbasex.PBasexBasis.prepare` と同じ. 整数反射を用いる直交座標の高速経路では直列の場合があります.
   :param progress: ``"auto"``, ``True`` または ``False``.
   :return: 検出器画像と同じ形状の浮動小数点配列.
   :raises TypeError: 引数の型が不正な場合.
   :raises ValueError: 結果との非互換, ワーカー数または進捗設定が不正な場合.

.. automethod:: pypbasex.PBasex.save

   モデルをディレクトリーにアトミックに保存します. 最後の入力画像や結果は保存しません.

   :param path: 親ディレクトリーが既存の保存先. 上書きはしません.
   :param compression: ``"uncompressed"`` はメモリーマップ可能な ``.npy``, ``"compressed"`` は ``.npz``.
   :return: ``None``.
   :raises ValueError: 未対応の圧縮指定.
   :raises FileExistsError: 保存先が既に存在する場合.
   :raises FileNotFoundError: 親ディレクトリーがない場合.

.. automethod:: pypbasex.PBasex.load

   SVD を再計算せず, モデルと因子を復元します.

   :param path: 保存済みモデルのディレクトリー.
   :return: 使用可能なモデル.
   :raises FileNotFoundError: ディレクトリーが存在しない場合.
   :raises pypbasex.errors.PBasexArtifactError: 形式, 完全性, 版の検証に失敗した場合.

属性
----

.. py:attribute:: pypbasex.PBasex.geometry

   検証済みの検出器の幾何.

.. py:attribute:: pypbasex.PBasex.legendre_orders

   選択された昇順のルジャンドル次数.

.. py:attribute:: pypbasex.PBasex.radial_centers

   選択された基底中心半径 (ピクセル).

.. py:attribute:: pypbasex.PBasex.sampling

   ソルバー格子の名前.

.. py:attribute:: pypbasex.PBasex.dtype

   計算時の浮動小数点型.

.. py:attribute:: pypbasex.PBasex.fwhm

   動径ガウスの半値全幅 (ピクセル).

.. py:attribute:: pypbasex.PBasex.projection_step

   順投影の積分刻み (ピクセル).

.. py:attribute:: pypbasex.PBasex.projection_cutoff

   ガウス指数の無次元打ち切り閾値.

.. py:attribute:: pypbasex.PBasex.weights

   選択されたソルバー行に対する残差乗数の一次元配列.

.. py:attribute:: pypbasex.PBasex.factors

   重み付き SVD の因子. :py:class:`pypbasex.solver.SVDFactors` を参照.
