実際の検出器画像に適用する
==========================

次の例では画像中心, 軸および有効な半径範囲は校正済みとします.
ファイル名と幾何パラメーターは実験に合わせて置き換えます.

.. code-block:: python

   import numpy as np
   from pypbasex import PBasex, PBasexBasis

   image = np.load("detector.npy", allow_pickle=False)
   basis = PBasexBasis(
       image.shape, origin=(40.0, 40.0), rmax=39,
       legendre_orders=[0, 2], sampling="polar",
   ).prepare(n_jobs=1)

   model = basis.factorize(radial_center_range=(0, 38), fit_radius=(0, 39))
   model.save("artifacts/vmi-model")
   model = PBasex.load("artifacts/vmi-model")
   result = model.transform(image, reconstruct=True)
   fitted_detector = model.project(result)
   radial_yield = result.intensity

- ``prepare()`` で投影済み基底を作り, ``factorize()`` でマスク, 重み,
  基底の部分集合を選んで再利用可能な SVD 因子を作ります. 幾何設定と前処理が
  共通の画像には同じモデルを使います. ``PBasexBasis.save/load`` と
  ``PBasex.save/load`` はディレクトリー形式です. 別々の保存先を用い,
  測定メタデータは別途保存します. モデルの保存では
  ``compression="compressed"`` を指定できます.
- ``radial_center_range`` は基底中心の座標により行列の **列** を選び,
  ``fit_radius`` は検出器半径によりフィットの **行** を選びます.
  どちらも直接のエネルギー窓ではありません. ``weights`` は全サンプリング
  格子に対応する残差の乗数で, カウントではありません. 適切な値を見積もり,
  対のデータは共通のモデルで処理します.
- ``transform()`` の ``rcond`` は相対的な特異値の切り捨て閾値です.
  0 にしても dtype に応じた数値ランクの下限が残ります. まず float64 で
  始め, 既知の入力で残差と復元結果を確認し, 打ち切り / 動径間隔 / 次数を
  変えたときの安定性を見ます. 基底は疎でも SVD では密行列を確保するので,
  小さな切り出し画像で試し, 因子を再利用してください. ``n_jobs`` は
  基底準備と直接投影に指定でき, ``transform()`` のオプションではありません.
- ``fitted_input`` はソルバー固有の格子上のフィット結果です.
  ``model.project(result)`` はフィットを検出器面全体に投影します.
  ``sliced`` は逆再構成した直交座標の中心断面であり, 元画像や投影では
  ありません. ``reconstruct=False`` では断面だけを省略し,
  ``fitted_input`` と動径の出力は残ります.
- ``coefficients`` の軸は Legendre 次数の **並び順** と基底中心の
  並び順です. ``harmonics`` の第 2 軸は半径です. 行番号を次数と
  同一視せず, ``result.legendre_orders`` と ``result.beta_orders`` を
  参照します. 0 次を含むとき, ``intensity`` は
  :math:`4\pi r^2H_0(r)`, ``beta`` は非ゼロ次数の
  :math:`H_\ell/H_0` です. 含まなければ両方とも ``None`` です.
  強度がゼロに近いところでは, 有限値でも比は信頼できるとは限りません.

pypBasex が返すのはピクセル単位の半径であり, 電子の運動エネルギーでは
ありません. 独立な校正で :math:`E=a r^2+b` を求めて横軸を変換します.
エネルギー当たりのカウントを報告する際は, 動径ビンの **境界** を変換し,
各ビンの収量を対応するエネルギー幅で割ります. あるいは原点から離れた
領域で :math:`\mathrm{d}r/\mathrm{d}E` を掛けます. 横軸のラベルを
変えるだけでは :math:`\mathrm{d}N/\mathrm{d}r` から
:math:`\mathrm{d}N/\mathrm{d}E` への変換になりません.
