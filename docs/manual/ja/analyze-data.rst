検出器画像の解析手順
====================

次の手順は、画像中心、鉛直対称軸、および有効半径範囲がすでに校正済みであることを前提としています。
ファイルパスと幾何パラメータはご自身の実験設定に合わせて置き換えてください。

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

   result = model.transform(image)
   fitted_detector = model.project(result)
   preview = model.project(result, use_fitting=True, n_jobs=2)
   radial_yield = result.intensity

主な設定と手順のポイント
------------------------

- **基底の準備、分解と再利用。**
  ``prepare()`` で投影済み基底を計算し、``factorize()`` で選択したルジャンドル次数部分集合、半径マスク、および任意の残差重みに基づく再利用可能な SVD モデルを構築します。
  対応する極座標格子では、``prepare()`` が角度方向の QR 圧縮を自動的に適用して分解規模を削減します（詳細は :ref:`opt-polar-qr`）。
  検出器幾何および前処理が共通のすべての画像には同一の分解済みモデルを再利用できます。
  基底とモデルの ``save()`` は既存の保存先を上書きせず新しいディレクトリへ書き出し、``load()`` で再利用できます。``PBasex.save()`` は ``compression="compressed"`` にも対応しています。
- **部分集合の選択と残差重み。**
  ``radial_center_range`` はガウス中心半径によって **基底列** を限定し、``fit_radius`` は投影半径によって **検出器サンプル行** を限定します。いずれも直接の運動エネルギー窓ではありません。
  ``weights`` は完全なソルバー格子上で非負の残差乗数を指定します。
  対になる比較データセットには常に同一のモデルと重みを適用してください。
- **正則化と並列実行。**
  ``transform()`` の ``rcond`` は、雑音を増幅する弱いモードを打ち切るための相対特異値しきい値を指定します。
  主要な計算はすべて ``float64`` 精度で実行されます。
  一括処理の前に、代表的なフレームで残差および ``rcond``、``radial_step``、``legendre_orders`` に対する感度を確認してください。
  ``prepare()`` と ``project()`` では ``n_jobs`` による並列実行が利用できます。
- **オンデマンド評価と順投影による確認。**
  ``transform()`` は基底係数を求め、動径プロファイルと中心断面は初回アクセス時に計算されます。
  再構成分布が観測画像をどの程度再現しているかを確認するには、``model.project(result)`` を呼び出して直交座標の検出器格子（既定の ``mode="cartesian"``）または極座標の角度 × 半径格子（``mode="polared"``、直交座標モデルでは 180 角度）へ順投影します。
  既定ではフィット基底から直接投影するため定量的な残差評価に適しています。``use_fitting=True`` を指定すると元のフィット値を再標本化して（極座標から直交座標へは動径三次スプライン、直交座標から極座標へは双線形補間）高速に目視確認できます。
- **解析的不確かさ伝播。**
  独立な生ポアソン計数では、元の ``model`` を保持したまま ``u = result.compute_uncertainty()`` を呼び出すと、各点標準偏差、同一半径の次数間共分散、および異なる半径間の線形分散評価を提供する独立した :py:class:`~pypbasex.uncertainty.Uncertainty` レポートが得られます（詳細は :doc:`uncertainty`）。
- **配列添字と動径物理量。**
  ``coefficients`` の形状は ``(n_orders, n_centers)``、``harmonics`` の形状は ``(n_orders, rmax + 1)`` です。
  両配列とも第 0 軸はルジャンドル次数そのものではなく ``legendre_orders`` 内の位置で添字付けされるため、``result.legendre_orders`` と ``result.beta_orders`` で対象次数を確認してください。
  0 次を含む場合、``intensity`` は動径収量 :math:`4\pi r^2 H_0(r)`、``beta`` は異方性比 :math:`H_\ell / H_0`\ （0 次は 1 固定）を返し、0 次を省いた場合はどちらを参照しても ``ValueError`` が送出されます。
  強度がゼロに近い領域では異方性比の解釈に注意してください。

半径から運動エネルギースペクトルへの変換
----------------------------------------

pypBasex が返す動径物理量の単位は運動エネルギーではなくピクセルです。
独立な校正関係 :math:`E = a r^2 + b` がある場合は、これに従って横軸を変換します。
単位エネルギー当たりのカウント密度として表すには、動径ビンの **境界** をエネルギー軸へ変換して各ビンの収量をエネルギー幅で割ります（原点から離れた領域ではヤコビアン :math:`\mathrm{d}r / \mathrm{d}E` を掛けても同等です）。横軸の目盛りを書き換えるだけでは :math:`\mathrm{d}N / \mathrm{d}r` は :math:`\mathrm{d}N / \mathrm{d}E` に変換されません。

オフセットがゼロの校正（:math:`E = k r^2`）では、:py:func:`pypbasex.tools.energy_spectrum` によりエネルギースペクトル密度を直接算出できます。

.. math::

   E = k r^2, \qquad Y(r) = 4\pi r^2 H_0(r), \qquad
   S(E) = \frac{Y(r)}{2 k r} = \frac{2\pi r H_0(r)}{k}.

``uncertainty=u`` により標準偏差を求める場合、校正係数 :math:`k` および任意の規格化係数は厳密な定数として扱われます。

解析目的に応じたインターフェース選択
------------------------------------

- **標準的な逆解析**：``model.transform(image)``
- **動径調和成分のみの取得**：``model.transform(image).harmonics``
- **独立ポアソン計数の不確かさ伝播**：``result.compute_uncertainty()``
- **符号付きデータまたは外部の画素分散伝播**：``result.adjoint(weights)``\ （:doc:`uncertainty` を参照）
- **検出器全体への順投影とプレビュー**：``model.project(result)`` または ``use_fitting=True``
- **ゼロオフセット校正の運動エネルギースペクトル**：``tools.energy_spectrum(result, k)``
- **単一露光の LPECD 結合**：``tools.pecd.lpecd(result)``
- **対になったヘリシティの PECD 解析**：``tools.pecd.paired_process(left, right)``

解析的不確かさ伝播と厳密な数値再定式化については :doc:`uncertainty` を、解析補助ツールの仕様は :doc:`api-tools` を参照してください。
