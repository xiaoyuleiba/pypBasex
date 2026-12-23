検出器画像の解析手順
====================

次の例では、画像中心、鉛直対称軸、および有効半径範囲がすでに校正済みであると仮定します。
ファイルパスと幾何パラメータは、使用する検出器の設定に合わせて置き換えてください。

.. code-block:: python

   from pathlib import Path

   import numpy as np
   from pypbasex import PBasex, PBasexBasis

   image = np.load("detector.npy", allow_pickle=False)
   basis = PBasexBasis(
       image.shape,
       origin=(40.0, 40.0),
       rmax=39,
       legendre_orders=[0, 2],
       sampling="polar",
   ).prepare(n_jobs=1)

   model = basis.factorize(radial_center_range=(0, 38), fit_radius=(0, 39))
   Path("artifacts").mkdir(exist_ok=True)
   model.save("artifacts/vmi-model")
   model = PBasex.load("artifacts/vmi-model")

   result = model.transform(image, reconstruct=True)
   fitted_detector = model.project_cartesian(result)
   preview = model.project_cartesian(result, use_fitting=True, n_jobs=2)
   radial_yield = result.intensity

主な設定と手順のポイント
------------------------

- **基底の準備、分解と保存・再利用。**
  ``prepare()`` で投影済み基底を計算し、``factorize()`` で選択した次数、半径マスク、および任意の残差重みを適用して再利用可能な SVD モデルを構築します。
  幾何設定と前処理が共通の全ての画像には同一のモデルを再利用できます。
  基底とモデルの ``save()`` は既存の親ディレクトリ配下に新しいディレクトリをアトミックに作成し、既存の保存先を上書きしません。
  保存済みデータを再利用する際は ``load()`` を呼び出し、測定メタデータは別途保管してください。
  モデルの保存時には ``compression="compressed"`` も指定できます。
- **部分集合の選択と残差重み。**
  ``radial_center_range`` は中心半径によって **基底列** を選択し、``fit_radius`` は半径によって **検出器サンプル行** を選択します。いずれも直接のエネルギー窓ではありません。
  ``weights`` は生計数ではなく、ソルバー固有の完全なサンプリング格子に対する残差乗数です。
  対になったデータセットには共通のモデルと重みを使用してください。
- **正則化、数値精度と計算性能。**
  ``transform()`` の ``rcond`` は相対特異値打ち切りしきい値を指定します。0 を指定しても ``float64`` の計算機精度に基づく数値ランク下限が維持されます。
  主要な数値計算はすべて ``float64`` で実行されます。
  準備済み基底は疎行列として保持されますが、分解時には密な SVD 配列を確保します。極座標格子では初回の ``prepare(compressed=True)`` により角度方向の QR 圧縮を有効にでき、分解規模を大幅に削減できます（詳細は :ref:`opt-polar-qr`）。
  まず小さな切り出しサイズで残差および ``rcond``、``radial_step``、``legendre_orders`` への感度を確認してください。
  ``n_jobs`` による並列実行は ``prepare()`` と ``project_cartesian()`` に適用されます。
- **不確かさ伝播と繰り返し測定。**
  独立な生ポアソン計数画像に対して ``variance=True`` を渡すと、各点での標準偏差、同一半径の共分散、および半径間を含む線形誤差伝播が ``result.uncertainty`` に格納されます。
  単発解析では既定の逐次計算を使用し、同一モデルで多数の画像を連続解析する場合は ``transform()`` の呼び出しごとに ``variance_cache_bytes`` で共分散カーネルのメモリ上限を指定してください（詳細は :doc:`uncertainty`）。
- **出力と順投影の確認。**
  ``result.fitted_input`` にはソルバー格子上のフィット結果が格納されます。``model.project_cartesian(result)`` はフィット分布を検出器の直交座標格子全体に順投影し、入力画像と画素ごとに比較できるようにします。
  極座標モデルでは既定で直接視線積分を行い、``use_fitting=True`` を指定するとスプライン補間による高速プレビューに切り替わります。
  ``result.sliced`` と ``result.sliced_polar`` はそれぞれ直交座標および極座標の中心断面であり、``reconstruct=False`` で断面計算を省略しても ``fitted_input`` と全ての動径出力を取得できます。
  動径スペクトルのみを先に取得したい場合は ``output="spectra"`` を指定すると画像属性の計算が初回参照時まで遅延されます。
- **配列の添字と動径物理量。**
  ``coefficients`` の形状は ``(n_orders, n_centers)``、``harmonics`` の形状は ``(n_orders, rmax + 1)`` であり、第 0 軸はルジャンドル次数そのものではなく ``legendre_orders`` 内の位置を表します。
  対応する行番号は ``result.legendre_orders`` と ``result.beta_orders`` で確認してください。
  0 次を含む場合、``intensity`` は動径収量 :math:`4\pi r^2 H_0(r)`、``beta`` は各非ゼロ次数の :math:`H_\ell / H_0` となり、0 次を含まない場合はいずれも ``None`` です。
  強度がゼロに近い領域では異方性比の解釈に注意してください。

半径から運動エネルギースペクトルへの変換
----------------------------------------

pypBasex が返す半径の単位はピクセルであり、粒子運動エネルギーではありません。
独立な校正関係 :math:`E = a r^2 + b` がある場合は、これに従って横軸を変換します。
単位エネルギー当たりのカウント密度として表すには、動径ビンの **境界** をエネルギー軸へ写し、各ビンの収量をエネルギー幅で割る必要があります（原点から離れた領域ではヤコビアン :math:`\mathrm{d}r / \mathrm{d}E` を掛けても同等です）。横軸の目盛りを書き換えるだけでは :math:`\mathrm{d}N / \mathrm{d}r` は :math:`\mathrm{d}N / \mathrm{d}E` に変換されません。

オフセットがゼロの校正（:math:`E = k r^2`）では、:py:func:`pypbasex.tools.energy_spectrum` によりエネルギースペクトル密度を直接計算できます。

.. math::

   E = k r^2, \qquad Y(r) = 4\pi r^2 H_0(r), \qquad
   S(E) = \frac{Y(r)}{2 k r} = \frac{2\pi r H_0(r)}{k}.

標準偏差を出力する場合（``variance=True``）、校正係数 :math:`k` および任意の規格化係数は確定定数として扱われます。

解析目的に応じたインターフェース選択
------------------------------------

- **通常の完全逆解析**：``model.transform(image)``
- **極座標の角度 QR 圧縮**：``basis.prepare(compressed=True)``
- **中心断面を省略したスペクトル抽出**：``model.transform(image, output="spectra", reconstruct=False)``
- **独立生ポアソン計数の誤差伝播**：``model.transform(image, variance=True)``
- **繰り返し測定の共分散カーネルキャッシュ**：``model.transform(image, variance=True, variance_cache_bytes=...)``
- **負値を含む画像または外部の分散伝播**：``result.adjoint(weights)``\ （:doc:`uncertainty` を参照）
- **検出器全体への順投影と高速プレビュー**：``model.project_cartesian(result)`` または ``use_fitting=True``
- **非整数鏡映での直交座標直接積分**：``model.project(result)``
- **ゼロオフセット校正の運動エネルギースペクトル**：``tools.energy_spectrum(result, k)``
- **単一露光の LPECD 結合**：``tools.pecd.lpecd(result)``
- **独立した偏光ペアの PECD 解析**：``tools.pecd.paired_process(left, right)``

誤差伝播と数値最適化の数学的詳細は :doc:`uncertainty` を、解析ツールの仕様は :doc:`api-tools` を参照してください。
