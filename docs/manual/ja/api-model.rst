PBasex
======

.. py:class:: pypbasex.PBasex

   不変な分解済み逆解析モデルです。内部コンストラクタを直接呼ばず、:py:meth:`pypbasex.PBasexBasis.factorize` または :py:meth:`load` からインスタンスを取得してください。

メソッド
--------

.. automethod:: pypbasex.PBasex.transform

   モデルを変更せずに 1 枚の検出器画像を逆解析します。``variance=True`` を指定すると、独立な非負の生計数をポアソン分散として ``result.uncertainty`` へ伝播し、フィットされる調和係数は変更しません。

   :param image: ``geometry.image_shape`` に一致する有限実数の二次元配列様入力。内部で ``float64`` に変換されます。
   :param output: 既定の ``"full"`` は全画像出力を直ちに計算し、``"spectra"`` は画像属性を初回参照時まで遅延します。
   :param variance_cache_bytes: 共分散カーネルの上限メモリ予算（バイト単位の非負整数）。0 では逐次計算します。
   :param variance: ``True`` は非負の生計数を独立なポアソン分散として伝播します。既定値 ``False`` は誤差伝播を省略します。
   :param uncertainty_block_size: 不確かさ伝播で 1 バッチあたりに処理する出力半径数を指定する正整数（既定値は ``1``）。
   :param rcond: 有限で非負の相対特異値打ち切りしきい値。``max(rcond, eps(dtype) * max(m, n)) * s_max`` 以下の特異値は除外されます（``(m, n)`` はマスク適用後の元設計行列の形状）。
   :param reconstruct: 直交座標および極座標の中心断面を再構成するか指定します。``False`` の場合は ``sliced`` と ``sliced_polar`` を省略しつつ、動径出力、``sampled_input``、``fitted_input`` を返します。
   :param progress: ``"auto"``、``True``、または ``False``。
   :return: :py:class:`pypbasex.PBasexResult`。
   :raises TypeError: 引数の型が不正な場合。
   :raises ValueError: 画像形状の不一致、非有限値の混入、または ``uncertainty_block_size``、``rcond``、``progress`` が不正な場合。

.. automethod:: pypbasex.PBasex.clear_variance_cache

   キャッシュされた共分散カーネルを解放し、再利用可能なサンプリング補間演算子を保持します。

.. automethod:: pypbasex.PBasex.project

   フィット係数から検出器の直交座標格子全体へ直接順投影を計算します。:py:meth:`project_cartesian` と同じ引数（``use_fitting`` を除く）を受け取り、極座標モデルおよび直交座標モデルの非整数鏡映列のいずれにも直接視線積分を用います。

.. automethod:: pypbasex.PBasex.project_cartesian

   フィットした分布の順投影を検出器の直交座標格子全体で評価し、``rmax`` の外側の画素は 0 とします。極座標モデルの直接投影で次数が 0 から 4 の範囲にある場合、``float64`` 半径が厳密に一致する画素で動径積分を共有してから角度重みを適用し、画素ごとの直接積分と浮動小数点丸め誤差の範囲で一致します（詳細は :ref:`opt-project-radii`）。

   極座標モデルでは既定でフィット係数から直接視線積分を行います。``use_fitting=True`` を指定すると、``result.fitted_input`` から整数半径ごとのルジャンドル展開係数を求めて動径方向に三次スプライン補間する高速プレビューに切り替わります。非整数半径では近似値となり、角度行列のランクが不足する場合は ``ValueError`` を送出します。残差の定量評価には既定値を推奨します。

   直交座標モデルでは常にフィット済みの右半画像をコピーし、欠けた列 :math:`j` を鏡映位置 :math:`2j_0 - j` から復元します。非整数位置は線形補間（有効端点でクランプ）し、有効サンプルがない行には最寄りの有効行を使用します。非整数鏡映に対して直接積分が必要な場合は :py:meth:`project` を使用してください。

   :param result: 幾何、サンプリング、ルジャンドル次数、動径中心、配列形状、およびデータ型が一致する :py:class:`pypbasex.PBasexResult`。
   :param use_fitting: 極座標フィットを再利用してスプラインプレビューを生成するか（既定は ``False``）。直交座標モデルでは常に再利用します。
   :param n_jobs: Joblib の並列ワーカー数。直接積分はプロセス、補間はスレッドを使用し、整数鏡映では値コピーのみ行います。
   :param progress: ``"auto"``、``True``、または ``False``。
   :return: 検出器画像と同形の ``float64`` 配列。
   :raises TypeError: 引数の型が不正な場合。
   :raises ValueError: ``result`` が非互換、または ``n_jobs``・``progress`` が不正な場合。

.. automethod:: pypbasex.PBasex.save

   分解済みモデルを新しいディレクトリへアトミックに書き込みます（入力画像や変換結果は保存しません）。角度方向 QR 圧縮を用いたモデルでは、保存時に元の標本行へ展開され、再読み込み後も展開形式が使用されます。ファイル圧縮（``.npz``）と角度圧縮は互いに独立です。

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
