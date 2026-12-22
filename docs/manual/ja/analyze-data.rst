実際の検出器画像を解析する
==========================

次の例では, 画像中心, 鉛直の対称軸, 有効な半径範囲が校正済みであると仮定
します. ファイルパスと幾何パラメータは, ご自身の検出器に合わせて置き換えて
ください.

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
   fitted_detector = model.project(result)
   radial_yield = result.intensity

主な設定と手順のポイント
------------------------

- **基底の準備, 分解, 再利用.** ``prepare()`` で投影済み基底を計算し,
  ``factorize()`` で部分集合, 半径マスク, 任意の重みを適用して再利用可能な
  SVD 因子を構築します. 幾何設定と前処理が共通の画像には同じモデルを再利用
  してください. 基底とモデルの ``save()`` は, 既存の親ディレクトリの下に
  新しい保存先を作成します. 保存のたびに新しいパスを指定し, 保存済みデータ
  の再利用には ``load()`` を使います. 測定メタデータは別途保存してください.
  モデルの保存時には ``compression="compressed"`` も指定できます.
- **部分集合の選択と重み.** ``radial_center_range`` は中心半径によって
  **基底列** を選び, ``fit_radius`` は半径によって **検出器サンプル行** を
  選びます. いずれも直接のエネルギー窓ではありません. ``weights`` は, 生の
  カウントではなく, ソルバー固有のサンプリング格子全体に対する残差乗数を指定
  します. 対になったデータセットには共通のモデルと重みを使用してください.
- **正則化, 精度, 計算性能.** ``transform()`` の ``rcond`` は相対的な特異値
  の打ち切りしきい値を設定します. 0 を指定しても, 計算機イプシロンに応じた数値
  ランクの下限は残ります. 計算はすべて ``float64`` で実行されます. 既知の入力
  で残差と復元結果を確認しつつ, ``rcond``, ``radial_step``, ``legendre_orders``
  に対する感度を確認してください. 準備済み基底は疎行列ですが, 分解時には密な
  SVD 配列が確保されるため, 小さな切り出し画像で試したうえで保存済み因子を
  再利用すると効率的です. ``n_jobs`` は ``prepare()`` と ``project()`` のみ
  に適用されます.
- **不確かさの伝播.** ``transform()`` に ``variance="poisson"`` または画素ごとの
  分散配列を渡すと, 各半径の標準偏差, 同一半径の共分散, および動径バンド積分の
  線形誤差伝播が ``result.uncertainty`` に格納されます. 詳細は :doc:`uncertainty`
  を参照してください.
- **出力と順投影の確認.** ``result.fitted_input`` にはソルバー固有の格子上
  のフィット結果が格納されます. ``model.project(result)`` はフィット結果を
  検出器の直交座標格子全体に順投影し, 入力画像と直接比較できるようにします.
  ``result.sliced`` は再構成された直交座標の中心断面です.
  ``reconstruct=False`` を渡すと ``sliced`` の計算を省略しつつ,
  ``fitted_input`` とすべての動径出力を取得できます.
- **添字と動径物理量.** ``coefficients`` の形状は
  ``(n_orders, n_centers)``, ``harmonics`` の形状は
  ``(n_orders, rmax + 1)`` であり, 第 1 軸はルジャンドル次数そのものでは
  なく ``legendre_orders`` 内の並び順を表します. 行番号は
  ``result.legendre_orders`` と ``result.beta_orders`` で確認してください.
  0 次を含む場合, ``intensity`` は :math:`4\pi r^2 H_0(r)`, ``beta`` は各非
  ゼロ次数の :math:`H_\ell / H_0` となります. 0 次を含まない場合はどちらも
  ``None`` です. 強度が 0 に近い領域では, 異方性の比を慎重に解釈して
  ください.

半径から運動エネルギーへの変換
------------------------------

pypBasex が返す半径の単位はピクセルであり, 電子の運動エネルギーではあり
ません. 独立な校正 :math:`E = a r^2 + b` により横軸を変換してください.
単位エネルギー当たりのカウントとしてスペクトルを表すには, 動径ビンの
**境界** をエネルギーへ変換し, 各ビンの収量を対応するエネルギー幅で割ります
(原点から離れた領域では :math:`\mathrm{d}r / \mathrm{d}E` を掛けても同様
です). 横軸のラベルを書き換えるだけでは :math:`\mathrm{d}N / \mathrm{d}r`
から :math:`\mathrm{d}N / \mathrm{d}E` への変換にはなりません.
