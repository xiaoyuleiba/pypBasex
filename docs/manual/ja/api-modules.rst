低水準の数値計算モジュール
==========================

通常の解析には :doc:`api-basis` と :doc:`api-model` を使います。以下の関数とクラスを使うと、各計算段階を個別に確認できます。

検出器の幾何と極座標格子
--------------------------------------------------

.. index:: pair: モジュール; pypbasex.geometry

.. py:module:: pypbasex.geometry
   :no-index-entry:

.. autoclass:: pypbasex.geometry.DetectorGeometry

   正方形の検出器の幾何情報を保持します。``create()`` で値を検証してからインスタンスを作成します。

   :ivar image_shape: 画像の形状 ``(行数, 列数)``。両者は等しい正の整数です。
   :ivar origin: 0 始まりの原点座標 ``(行, 列)``。単位は画素で、小数も使えます。
   :ivar rmax: モデルで使う内接円の最大半径（画素）。

.. automethod:: pypbasex.geometry.DetectorGeometry.create

   幾何パラメーターを検証し、変更不可の検出器幾何オブジェクトを作成します。

   :param image_shape: 行、列の順に指定する等しい二つの Python の正整数 ``(N, N)``。
   :param origin: 画像内の 0 始まりの行・列座標。既定値は幾何中心 ``((N-1)/2, (N-1)/2)`` です。
   :param rmax: 非負整数。原点から最も近い辺までの距離を切り捨てた整数が上限です。``None`` ではこの上限を使います。
   :return: 形状、原点、半径を規定の形式にそろえた ``DetectorGeometry`` インスタンス。

.. autoclass:: pypbasex.geometry.PolarSamplingGrid

   鉛直軸に関して対称な二組の標本座標を保持します。座標配列の形状は ``(n_theta, n_radius)`` です。

   :ivar radii: ゼロを含む半径の一次元配列（画素）。
   :ivar theta: 物理座標の ``+y`` 軸から測った角度の一次元配列（ラジアン）。
   :ivar rows: 各鏡映対に共通の行座標。小数を含みます。
   :ivar columns_positive: 原点の列座標に ``r sin(θ)`` を加えた列座標。
   :ivar columns_negative: 原点の列座標から ``r sin(θ)`` を引いた列座標。

.. autofunction:: pypbasex.geometry.detector_coordinates

   配列の行・列座標を画素単位の物理座標に変換します。

   :param rows: 0 始まりの行座標。小数も使えます。
   :param columns: 0 始まりの列座標。小数も使えます。
   :param origin: 行、列の順で表した原点 ``(i0, j0)``。
   :return: 二つの配列 ``x = columns - j0`` と ``y = i0 - rows``。

.. autofunction:: pypbasex.geometry.polar_sampling_grid

   角度を第 1 軸、半径を第 2 軸とする極座標格子とその鏡映座標を作成します。

   :param geometry: 検証済みの検出器の形状、原点、最大半径。
   :param n_theta: ``+y`` 軸からの角度を ``[0, π)`` 内で等間隔に取る標本数。既定値は 180 です。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: 半径 0 から ``rmax`` まで 1 画素刻みの ``PolarSamplingGrid``。鏡映先の列座標を含みます。

直交座標格子と画像の標本化
--------------------------------------------------

.. index:: pair: モジュール; pypbasex.sampling

.. py:module:: pypbasex.sampling
   :no-index-entry:

.. autoclass:: pypbasex.sampling.CartesianSamplingGrid

   検出器の右半分とその鏡映先の座標を保持します。各配列の形状は ``(n_rows, n_right_columns)`` です。

   :ivar rows: 画素の行番号。
   :ivar columns: 原点の列座標を切り上げた整数から始まる列番号。
   :ivar reflected_columns: 鏡映先の列座標 ``2*j0 - columns``。``j0`` は原点の列座標で、結果は小数になり得ます。
   :ivar radii: 原点からの距離（画素）。
   :ivar detector_cosine: 物理座標の ``+y`` 軸に対する方向余弦。原点では 0 と定義します。
   :ivar valid: ``radii <= rmax`` を満たす画素の真偽値マスク。

.. autofunction:: pypbasex.sampling.cartesian_sampling_grid

   右半分の長方形格子と有効半径のマスクを作成します。

   :param geometry: 検証済みの検出器の形状、原点、最大半径。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: 画素座標、鏡映座標、有効マスクを含む ``CartesianSamplingGrid``。

.. autofunction:: pypbasex.sampling.sample_polar_image

   鉛直軸に関して対称な二点で三次スプライン補間を行い、算術平均を取ります。上下の差は保持されます。

   :param image: すべての要素が有限の二次元検出器画像。
   :param grid: 両側の標本座標が画像内にある格子。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: 形状 ``(n_theta, n_radius)`` の平均値配列。

.. autofunction:: pypbasex.sampling.sample_cartesian_image

   鉛直軸に関して対称な二点で三次スプライン補間を行い、算術平均を取ります。上下の差は保持されます。

   :param image: すべての要素が有限の二次元検出器画像。
   :param grid: 右側の標本点は画像内に限ります。鏡映先が画像外の場合は定数 0 を使います。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: 形状 ``(n_rows, n_right_columns)`` の平均値配列。

動径基底と角度基底
--------------------------------------------------

.. index:: pair: モジュール; pypbasex.basis

.. py:module:: pypbasex.basis
   :no-index-entry:

.. autofunction:: pypbasex.basis.canonicalize_legendre_orders

   ルジャンドル次数を検証し、重複を除いて昇順に並べます。

   :param legendre_orders: 非負の Python 整数からなる空でないルジャンドル次数列。``None`` では ``(0, 2)`` を使います。
   :return: 狭義単調増加の読み取り専用一次元 ``int64`` 配列。

.. autofunction:: pypbasex.basis.radial_centers

   動径ガウス基底の中心位置を画素単位で生成します。

   :param rmax: 中心半径の最大値。非負の Python 整数を指定します。
   :param radial_step: 中心の間隔。Python の正整数を指定します。この関数の既定値は 1 です。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: 0 から始まる中心位置の配列。間隔で割り切れない場合も末尾に ``rmax`` を追加します。

.. autofunction:: pypbasex.basis.gaussian_radial_basis

   各中心でピーク値が 1 となる動径ガウス基底を評価します。

   :param radii: 有限かつ非負の半径の一次元配列（画素）。
   :param centers: 有限かつ非負のガウス中心の一次元配列（画素）。
   :param fwhm: ガウス関数の半値全幅。画素単位で正の値を指定します。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: 形状 ``(n_centers, n_radii)`` の基底関数値の配列。

.. autofunction:: pypbasex.basis.legendre_angular_basis

   指定した角度の余弦に対してルジャンドル多項式を評価します。

   :param cosine: ``[-1, 1]`` 内の有限な余弦値の一次元配列。
   :param legendre_orders: 非負の Python 整数からなる空でないルジャンドル次数列。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: 形状 ``(n_distinct_orders, n_points)`` の配列。重複を除いた次数の昇順に並びます。

基底関数の視線積分
--------------------------------------------------

.. index:: pair: モジュール; pypbasex.projection

.. py:module:: pypbasex.projection
   :no-index-entry:

ガウス中心を ``c``、半値全幅を ``w``、打ち切り値を ``q`` とすると、以下の三つの関数で使う積分の外半径は次式で与えられます。

.. math::

   R_{\max}=c+w\sqrt{q/(4\ln 2)}.

.. autofunction:: pypbasex.projection.project_basis_point

   動径ガウス基底とルジャンドル多項式の積を一つの検出点で視線方向に積分します。

   :param detector_radius: 検出器上の非負の半径（画素）。
   :param detector_cosine: ``+y`` 軸に対する方向余弦。範囲は ``[-1, 1]`` です。
   :param radial_center: ガウス中心の非負の半径（画素）。
   :param legendre_order: 一つのルジャンドル次数。非負の Python 整数を指定します。
   :param fwhm: ガウス関数の半値全幅。画素単位で正の値を指定します。
   :param projection_step: 視線方向の積分刻み。画素単位で正の値を指定します。
   :param projection_cutoff: ガウス関数の指数の絶対値に対する正の無次元打ち切り値。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: 指定した検出点での投影値を浮動小数点数で返します。

.. autofunction:: pypbasex.projection.project_polar_block

   すべての角度と半径の組み合わせについて視線積分を計算します。

   :param radii: 有限かつ非負の半径の一次元配列（画素）。
   :param detector_cosine: ``+y`` 軸に対する方向余弦の一次元配列。範囲は ``[-1, 1]`` です。長さは半径配列と異なっても構いません。
   :param centers: 有限かつ非負のガウス中心の一次元配列（画素）。
   :param legendre_order: 一つのルジャンドル次数。非負の Python 整数を指定します。
   :param fwhm: ガウス関数の半値全幅。画素単位で正の値を指定します。
   :param projection_step: 視線方向の積分刻み。画素単位で正の値を指定します。
   :param projection_cutoff: ガウス関数の指数の絶対値に対する正の無次元打ち切り値。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: 形状 ``(n_theta, n_radius, n_centers)`` の投影ブロック。

.. autofunction:: pypbasex.projection.project_cartesian_block

   半径と方向余弦を同じ添字で組にして、各点の視線積分を計算します。

   :param radii: 有限かつ非負の半径の一次元配列（画素）。
   :param detector_cosine: ``+y`` 軸に対する方向余弦の一次元配列。範囲は ``[-1, 1]`` です。長さは半径配列と同じにします。
   :param centers: 有限かつ非負のガウス中心の一次元配列（画素）。
   :param legendre_order: 一つのルジャンドル次数。非負の Python 整数を指定します。
   :param fwhm: ガウス関数の半値全幅。画素単位で正の値を指定します。
   :param projection_step: 視線方向の積分刻み。画素単位で正の値を指定します。
   :param projection_cutoff: ガウス関数の指数の絶対値に対する正の無次元打ち切り値。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: 形状 ``(n_points, n_centers)`` の投影ブロック。

フィット信号と順投影
--------------------------------------------------

.. index:: pair: モジュール; pypbasex.forward

.. py:module:: pypbasex.forward
   :no-index-entry:

.. autofunction:: pypbasex.forward.build_fitted_input

   フィット用マスクを適用する前の標本格子でフィット信号を計算します。

   :param grid: 極座標または直交座標の標本格子。
   :param projected: 整数の次数をキーとする辞書。値はマスク適用前の CSR 疎行列で、行が標本点、列が基底中心に対応します。
   :param legendre_orders: 係数行列の各行に対応する空でない一次元の次数配列。
   :param coefficients: 形状 ``(n_orders, n_centers)`` の有限な基底係数行列。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :param advance: 各次数で計算した標本行数を受け取る進捗通知用のコールバック。省略できます。
   :return: 極座標では形状 ``(n_theta, rmax + 1)`` の配列、直交座標では無効画素を 0 とした右半分の長方形配列。

.. autofunction:: pypbasex.forward.build_calc_projection

   検出器全体の画素座標でフィット結果の順投影を直接計算します。

   :param geometry: 検証済みの検出器の形状、原点、最大半径。
   :param radial_centers: 空でないガウス中心の一次元配列（画素）。
   :param legendre_orders: 係数行列の各行に対応する空でない一次元の次数配列。
   :param coefficients: 形状 ``(n_orders, n_centers)`` の有限な基底係数行列。
   :param fwhm: ガウス関数の半値全幅。画素単位で正の値を指定します。
   :param projection_step: 視線方向の積分刻み。画素単位で正の値を指定します。
   :param projection_cutoff: ガウス関数の指数の絶対値に対する正の無次元打ち切り値。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :param n_jobs: ``None`` と ``1`` は逐次実行です。その他のゼロ以外の整数は Joblib の並列実行規則に従います。
   :param acceleration: 有効にすると、大きな格子で 0 次から 4 次までの投影にシフトした動径モーメントを再利用します。
   :param advance: 計算済みの画素と次数の組数を受け取る任意のコールバック。
   :return: 行、列の順に並べた検出器全体の投影画像。半径が ``geometry.rmax`` を超える画素は 0 です。

重み付き特異値分解と求解
--------------------------------------------------

.. index:: pair: モジュール; pypbasex.solver

.. py:module:: pypbasex.solver
   :no-index-entry:

.. autoclass:: pypbasex.solver.SVDFactors

   残差重みで各行をスケーリングした設計行列の縮約特異値分解を保持します。``k = min(m, n_basis)`` とします。``factorize_weighted()`` が返す配列は読み取り専用です。

   :ivar u: 左特異ベクトルの行列。形状は ``(m, k)`` です。行数は通常 ``n_samples``、角度圧縮時は ``n_modes * n_fit_radii`` です。
   :ivar s: 降順に並べた ``k`` 個の特異値。
   :ivar vh: 右特異ベクトル行列の転置。形状は ``(k, n_basis)`` です。
   :ivar weights: 元の標本行に対応する長さ ``n_samples`` の残差重み。設計行列と観測データの両方に掛けます。
   :ivar angular: 元の角度格子上で列が正規直交する形状 ``(n_theta, n_modes)`` の行列。圧縮しない場合は ``None`` です。

.. automethod:: pypbasex.solver.SVDFactors.expand

   角度圧縮したデータを元の標本行に展開します。

   :param rows: 圧縮時の形状は ``(n_modes * n_fit_radii, batch)`` で、各列が一組のデータに対応します。
   :return: 形状 ``(n_samples, batch)`` の配列。圧縮していない場合は入力をそのまま返します。

.. autofunction:: pypbasex.solver.assemble_polar_design

   極座標の投影ブロックを二次元の設計行列に並べ替えます。

   :param projected: 形状 ``(n_orders, n_theta, n_radius, n_centers)`` の空でない有限値配列。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: 形状 ``(n_theta*n_radius, n_orders*n_centers)`` の行列。行では半径、列では基底中心の添字が最も速く変化します。

.. autofunction:: pypbasex.solver.factorize_weighted

   設計行列の各行に残差重みを掛けて縮約特異値分解を行います。

   :param design_matrix: 形状 ``(n_samples, n_basis)`` の空でない有限値行列。
   :param weights: 標本点ごとに有限かつ非負の重みを指定します。少なくとも一つは正とします。``None`` ではすべて 1 です。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :return: ``solve_weighted()`` で使用する読み取り専用の分解因子と重みを格納した ``SVDFactors``。

.. autofunction:: pypbasex.solver.validate_rcond

   相対打ち切り値を検証し、浮動小数点数に変換します。

   :param rcond: 有限かつ非負の実数。真偽値は指定できません。
   :raises TypeError: 真偽値または実数以外を指定した場合。
   :raises ValueError: 負の値または有限でない値を指定した場合。

.. autofunction:: pypbasex.solver.solve_weighted

   打ち切り特異値分解を用いて一組の重み付きフィットを解きます。

   :param factors: 重み付き設計行列の分解因子と残差重み。
   :param data: 重み付け前の有限な一次元観測ベクトル。標本行ごとに一つの値を指定します。保存済みの重みは関数内で掛けます。
   :param rcond: 有限かつ非負の相対打ち切り値。最大特異値に ``max(rcond, eps(dtype)*max(n_samples, n_basis))`` を掛けた値を厳密に上回る特異値だけを残します。
   :return: 残した特異部分空間での最小ノルム係数ベクトル。

係数からの逆解析結果の構築
--------------------------------------------------

.. py:currentmodule:: pypbasex.result

.. autofunction:: pypbasex.result.build_result

   基底係数から動径分布を再構成します。必要に応じて二つの座標系の中心断面も生成します。

   :param geometry: 検証済みの検出器の形状、原点、最大半径。
   :param radial_centers: 空でないガウス中心の一次元配列（画素）。
   :param legendre_orders: 係数行列の各行に対応する非負の次数を狭義単調増加の順で指定します。
   :param coefficients: 形状 ``(n_orders, n_centers)`` の有限な基底係数行列。
   :param fwhm: ガウス関数の半値全幅。画素単位で正の値を指定します。
   :param fitted_input: 元の標本格子上の有限値からなる二次元フィット信号。
   :param sampled_input: 重み付け前の標本値。係数のみから結果を作る場合は省略できます。
   :param sampling: 結果に記録する標本化方式。``"polar"`` または ``"cartesian"`` を指定します。
   :param reconstruct: 直交座標と極座標の中心断面を再構成するかどうかを指定します。既定では有効です。
   :param dtype: 計算精度は ``float64`` のみ指定できます。
   :param advance: 各ブロックで再構成した画素数を受け取る任意のコールバック。
   :return: ``PBasexResult`` インスタンス。動径分布の第 1 軸は次数で、配列は読み取り専用です。
