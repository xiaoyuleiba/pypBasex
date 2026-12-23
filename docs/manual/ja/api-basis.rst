PBasexBasis
===========

投影基底を設定し、一度だけ準備します。
準備済みまたは読み込み済みの基底から、互いに独立した :py:class:`pypbasex.PBasex` モデルをいくつでも生成できます。

.. autoclass:: pypbasex.PBasexBasis

   設定パラメータの検証のみを行い、投影計算は実行しません。投影基底列を計算するには :py:meth:`prepare` を呼び出してください。

   :param image_shape: 正方形検出器画像の寸法 ``(行数, 列数)``。正の Python 整数で指定します。
   :param legendre_orders: 非負の Python 整数からなる空でないルジャンドル次数列。自動的に重複を除き昇順へ並べ替えます。``None`` は ``[0, 2]`` を選択します。PECD 解析では奇数次を明示してください。
   :param sampling: ソルバー固有の格子（``"polar"`` または ``"cartesian"``）。いずれのモードも鉛直軸に関する左右の鏡映点を平均し、上下の半球は分離したままにします。
   :param dtype: 浮動小数点精度。``float64`` のみをサポートします。
   :param fwhm: 動径ガウス基底の半値全幅（ピクセル単位）。有限の正値です。
   :param radial_step: 動径基底中心の間隔（ピクセル単位の正整数）。割り切れない場合も末尾の中心に ``rmax`` を含めます。
   :param n_theta: 極座標の角度サンプル数（正整数）。検出器の ``+y`` 軸から ``[0, π)`` にわたります。``"polar"`` サンプリングのみに適用されます。
   :param projection_step: 視線方向の数値積分刻み（ピクセル単位）。有限の正値です。
   :param projection_cutoff: ガウス指数の絶対値に対する無次元の打ち切りしきい値。有限の正値です。
   :param origin: 画像内の 0 始まりの有限な ``(行, 列)`` ピクセル座標（非整数も可）。``None`` は幾何中心を選択します。
   :param rmax: 非負整数の最大半径（ピクセル単位）。省略時は ``origin`` を中心として画像に内接する最大の整数半径になります。
   :raises TypeError: 設定引数の型が不正な場合。
   :raises ValueError: 値、範囲、幾何、次数リスト、またはサンプリングモードが不正な場合。

メソッド
--------

.. automethod:: pypbasex.PBasexBasis.prepare

   投影基底列を計算し、準備済み状態のこのインスタンス自身を返します。再呼び出しでは引数のみ検証して既存の結果を再利用し、並行呼び出しは単一の準備処理を共有します。

   :param compressed: 初回準備時に ``True`` を指定すると極座標の角度方向 QR 圧縮を有効にします（詳細は :ref:`opt-polar-qr`）。高速極座標サンプリング、角度数 16 以上、および全次数が 0 から 4 の範囲にあることが条件です。既定値は ``False`` です。
   :param acceleration: 対応する設定で極座標投影の高速化を有効にします（既定値は ``True``）。角度数 16 以上かつ次数 0 から 4 の極座標格子でシフト動径モーメントを共有します。``False`` では次数ごとの標準積分を使用し、計算機精度レベルで浮動小数点丸めが異なる場合があります（詳細は :ref:`opt-polar-moments`）。
   :param n_jobs: ``None`` または ``1`` で直列実行します。その他の非ゼロ Python 整数は Joblib のワーカー規約に従い、``-1`` は利用可能な全 CPU を使用します。
   :param progress: ``"auto"`` は対話セッションで進捗を表示し、``True`` は強制表示、``False`` は非表示にします。
   :return: このインスタンス自身。呼び出しが失敗した場合、基底は未準備のままになります。
   :raises TypeError: 引数の型が不正な場合。
   :raises ValueError: ``n_jobs``、``progress``、または圧縮条件が不正な場合。

.. automethod:: pypbasex.PBasexBasis.factorize

   選択した投影列を重み付き設計行列に組み立て、縮約 SVD で分解します。

   :param legendre_orders: 準備済みルジャンドル次数の部分集合。``None`` は全次数を使用します。
   :param radial_center_range: 選択する基底中心列の閉区間（ピクセル単位）。``None`` は全中心を使用します。
   :param fit_radius: 選択する検出器サンプル行の閉区間（ピクセル単位）。``None`` は幾何的に有効な全行を使用します。
   :param weights: ``fit_radius`` 適用前の完全なソルバー格子に指定する有限かつ非負の残差乗数。形状は ``"polar"`` で ``(n_theta, rmax + 1)``、``"cartesian"`` で ``(n_rows, n_right_columns)`` です。``None`` は全有効行に単位重みを与えます。0 の行は目的関数から除外され、選択行に少なくとも一つの正の重みが必要です。
   :param progress: 進捗表示の設定（:py:meth:`prepare` と同様）。
   :return: 独立した :py:class:`pypbasex.PBasex` モデル。
   :raises pypbasex.errors.PBasexBasisNotPreparedError: 基底が未準備の場合。
   :raises ValueError: 選択が空、または形状、次数、区間、重みが不正な場合。

.. automethod:: pypbasex.PBasexBasis.save

   準備済み基底を新しいディレクトリへアトミックに書き込みます。角度方向 QR 圧縮が有効な場合、保存時に永続化形式を統一するため元の標本行へ展開され、再読み込み後も展開形式を保持します。ファイル圧縮と角度圧縮は互いに独立です。

   :param path: 保存先ディレクトリ。親ディレクトリは既存である必要があり、既存の保存先は上書きしません。
   :return: ``None``。
   :raises pypbasex.errors.PBasexBasisNotPreparedError: 基底が未準備の場合。
   :raises FileExistsError: ``path`` がすでに存在する場合。
   :raises FileNotFoundError: 親ディレクトリが存在しない場合。

.. automethod:: pypbasex.PBasexBasis.load

   保存済みの ``float64`` 基底を投影の再計算なしに復元します。各次数の投影配列は初回アクセス時に遅延読み込みされます。

   :param path: 既存の保存済み基底ディレクトリへのパス。
   :return: 独立した準備済み基底インスタンス。
   :raises FileNotFoundError: ``path`` が存在しない場合。
   :raises pypbasex.errors.PBasexArtifactError: 形式、完全性、または保存形式バージョンの検証に失敗した場合。遅延読み込みにより、後から次数へアクセスした際にもファイルエラーが発生する場合があります。

属性
----

.. py:attribute:: pypbasex.PBasexBasis.geometry

   形状、原点、最大半径を保持する検証済みの :py:class:`pypbasex.geometry.DetectorGeometry`。

.. py:attribute:: pypbasex.PBasexBasis.image_shape

   検証済みの正方形画像形状 ``(行数, 列数)``。

.. py:attribute:: pypbasex.PBasexBasis.legendre_orders

   昇順の読み取り専用 ``int64`` ルジャンドル次数配列。

.. py:attribute:: pypbasex.PBasexBasis.radial_centers

   読み取り専用の動径基底中心位置配列（ピクセル単位）。

.. py:attribute:: pypbasex.PBasexBasis.sampling

   ソルバー固有の格子名（``"polar"`` または ``"cartesian"``）。

.. py:attribute:: pypbasex.PBasexBasis.dtype

   解決された NumPy 浮動小数点型。

.. py:attribute:: pypbasex.PBasexBasis.fwhm

   動径ガウス基底の半値全幅（ピクセル単位）。

.. py:attribute:: pypbasex.PBasexBasis.radial_step

   動径基底中心の公称間隔（ピクセル単位）。

.. py:attribute:: pypbasex.PBasexBasis.n_theta

   極座標サンプリングに用いる角度サンプル数。

.. py:attribute:: pypbasex.PBasexBasis.projection_step

   視線方向の積分刻み（ピクセル単位）。

.. py:attribute:: pypbasex.PBasexBasis.projection_cutoff

   ガウス指数の無次元打ち切りしきい値。
