PBasexBasis
===========

投影基底を設定し, 準備します. 準備済みまたは読み込み済みの基底から, 互いに独立したモデルを複数作れます.

.. autoclass:: pypbasex.PBasexBasis

   コンストラクターは設定を検証するだけです. :py:meth:`prepare` を呼ぶと投影列を計算します.

   :param image_shape: 正方形の検出器画像の ``(行数, 列数)``. 正の Python 整数を指定します.
   :param legendre_orders: 非負の Python 整数からなる空でない次数列. 重複を除き昇順にします. ``None`` は ``[0, 2]``. PECD では奇数次を明示します.
   :param sampling: ソルバーの格子. ``"polar"`` または ``"cartesian"``. いずれも鉛直軸の左右の反射点を平均し, 上下の半球は平均しません.
   :param dtype: NumPy の ``float64`` または ``float32``. 既定値は倍精度です.
   :param fwhm: 動径ガウス基底の半値全幅. 単位はピクセルで, 有限の正値です.
   :param radial_step: 基底中心間隔. ピクセル単位の正整数で, 割り切れない場合も末尾に ``rmax`` を含めます.
   :param n_theta: 極座標の角度サンプル数. 正整数を指定し, 検出器の ``+y`` から ``[0, π)`` を走査します. 直交座標格子には使われません.
   :param projection_step: 視線方向の積分刻み. ピクセル単位の有限の正値です.
   :param projection_cutoff: ガウス指数の絶対値に対する無次元の打ち切り閾値. 有限の正値です.
   :param origin: 画像内のゼロ始まりの ``(行, 列)``. 非整数も可. ``None`` は画像の幾何中心です.
   :param rmax: ピクセル単位の非負整数半径. 省略時は, 指定した原点を中心として画像に内接する最大の整数半径です.
   :raises TypeError: 引数の型が不適切な場合.
   :raises ValueError: 値, 範囲, 幾何, 次数列または格子指定が不適切な場合.

メソッド
--------

.. automethod:: pypbasex.PBasexBasis.prepare

   投影列を計算し, 準備済みとなった自分自身を返します. 再呼び出しでは引数のみ検証し, 並行呼び出しは一つの準備処理を共有します. 失敗時に半端な準備状態は残りません.

   :param n_jobs: ``None`` または ``1`` は直列実行. 他のゼロでない Python 整数は Joblib の規約に従い, ``-1`` は利用可能な CPU を使います.
   :param progress: ``"auto"`` は対話的な出力時のみ表示. ``True`` で表示, ``False`` で非表示です.
   :return: 準備済みになった同一インスタンス.
   :raises TypeError: 引数の型が不正な場合.
   :raises ValueError: ワーカー数または進捗設定が不正な場合.

.. automethod:: pypbasex.PBasexBasis.factorize

   選択した列から重み付き設計行列を組み立て, SVD で分解します.

   :param legendre_orders: 準備済み次数の部分集合. ``None`` はすべて.
   :param radial_center_range: 動径基底の中心列を選ぶ閉区間. ピクセル単位で, ``None`` はすべて.
   :param fit_radius: 検出器のサンプル行を選ぶ閉区間. ピクセル単位で, ``None`` は幾何的に有効な全行.
   :param weights: 半径マスク適用前の格子全体に指定する, 有限かつ非負の残差乗数. 極座標は ``(n_theta, rmax + 1)``, 直交座標は ``(n_rows, n_right_columns)``. ``None`` は有効点に単位重み. 重みゼロの行は目的関数に寄与せず, 選択行に一つ以上の正の重みが必要です.
   :param progress: :py:meth:`prepare` と同じ.
   :return: 独立した :py:class:`pypbasex.PBasex` モデル.
   :raises pypbasex.errors.PBasexBasisNotPreparedError: 基底が未準備の場合.
   :raises ValueError: 選択が空, 形状の不一致, または次数 / 区間 / 重みが不正な場合.

.. automethod:: pypbasex.PBasexBasis.save

   準備済み基底をディレクトリーにアトミックに保存します.

   :param path: 保存先ディレクトリー. 親は既存である必要があり, 保存先を上書きしません.
   :return: ``None``.
   :raises pypbasex.errors.PBasexBasisNotPreparedError: 基底が未準備の場合.
   :raises FileExistsError: 保存先が既に存在する場合.
   :raises FileNotFoundError: 親ディレクトリーが存在しない場合.

.. automethod:: pypbasex.PBasexBasis.load

   再積分せず準備済み基底を復元します. 各次数の投影配列は必要になったとき読み込みます.

   :param path: 保存済み基底のディレクトリー.
   :return: 独立した準備済み基底.
   :raises FileNotFoundError: ディレクトリーが存在しない場合.
   :raises pypbasex.errors.PBasexArtifactError: 形式, 完全性, 版の検証に失敗した場合. 遅延読み込み時にもファイルエラーが発生し得ます.

属性
----

.. py:attribute:: pypbasex.PBasexBasis.geometry

   形状 / 原点 / 半径を含む検証済みの :py:class:`pypbasex.geometry.DetectorGeometry`.

.. py:attribute:: pypbasex.PBasexBasis.image_shape

   検証済みの正方画像形状.

.. py:attribute:: pypbasex.PBasexBasis.legendre_orders

   昇順で読み取り専用の ``int64`` 次数配列.

.. py:attribute:: pypbasex.PBasexBasis.radial_centers

   動径基底中心の半径. ピクセル単位で読み取り専用.

.. py:attribute:: pypbasex.PBasexBasis.sampling

   ソルバー格子の名前.

.. py:attribute:: pypbasex.PBasexBasis.dtype

   実際に使用される NumPy 浮動小数点型.

.. py:attribute:: pypbasex.PBasexBasis.fwhm

   動径ガウスの半値全幅 (ピクセル).

.. py:attribute:: pypbasex.PBasexBasis.radial_step

   指定した基底中心間隔 (ピクセル).

.. py:attribute:: pypbasex.PBasexBasis.n_theta

   極座標格子の角度サンプル数.

.. py:attribute:: pypbasex.PBasexBasis.projection_step

   視線方向の積分刻み (ピクセル).

.. py:attribute:: pypbasex.PBasexBasis.projection_cutoff

   ガウス指数の無次元打ち切り閾値.
