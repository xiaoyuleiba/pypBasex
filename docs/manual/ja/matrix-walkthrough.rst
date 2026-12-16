数値でたどる pBasex: 画素から行列と曲線へ
=========================================

本章では, 検出器上のサブピクセル座標のサンプル一点が最小二乗問題の一行に
なるまでを追い, 同じ線形構成を二つの合成データに適用します. 一つは前後対称
な通常の VMI 画像, もう一つは奇数次のルジャンドル項を含む PECD のヘリシティ
対です. 手計算の例と全体の逆解析のいずれにも, 公称半径 45 px および 80 px の
二つのシェル (外側のリング直径は約 160 px) を含む 199 × 199 画素の検出器
画像を用います. 各行列要素を手計算で確認しやすくするため, 本章では pypBasex
を直接呼び出さず最小限の独立実装を使用します. pypBasex を使った手順に
ついては :doc:`vmi` および :doc:`pecd` をご覧ください.

二つのシェルを定義して投影する
------------------------------

:doc:`principle` の座標規約に従い, :math:`x` を右向き, :math:`y` を上向き,
:math:`w` を視線方向とします. 0 始まりの検出器配列において, 画素
:math:`(a, b)` は :math:`x = b - 99`, :math:`y = 99 - a` に対応します.
:math:`r = \sqrt{x^2 + y^2 + w^2}`, :math:`u = y / r` とおき, 二つのモデル
シェルを定義します.

.. math::

   A(r) = \exp\!\left[-((r - 45) / 7.5)^2\right], \qquad
   B(r) = 0.8 \exp\!\left[-((r - 80) / 10)^2\right].

参照用の動径調和成分を :math:`H_0 = A + B`, :math:`H_2 = 0.30A - 0.15B`,
および次式で与えます.

.. math::

   H_1^{(h)} = h(0.20A - 0.14B), \qquad H_3^{(h)} = h(-0.06A + 0.10B).

ここで :math:`h = 0` が通常の VMI, :math:`h = \pm 1` が二つの合成 PECD
ヘリシティ状態を表します (物理的な LCP/RCP の割り当てを固定するものでは
ありません). :math:`F_h = \sum_\ell H_\ell^{(h)} P_\ell(u)` の角度因子は
:math:`1`, :math:`u`, :math:`(3u^2 - 1)/2`, :math:`(5u^3 - 3u)/2` です.
:math:`x` の反転ではどの項も変化せず, :math:`y` の反転では奇数次の項のみ符号
が反転します. 各入力検出器画像は, 後述の逆解析用基底とは独立に,
:math:`[-180, 180]\,\mathrm{px}` の区間で 192 点の Gauss-Legendre 求積を
用いて :math:`F_h` を :math:`w` 方向へ積分して作成します. ノイズやピーク値に
よる再スケールは加えていません.

四つの画素から一つの動径サンプルを求める
----------------------------------------

検出器半径は 0 から 98 px まで 2 px 刻みの 50 点, 角度は 0° から 180° まで
4.5° 刻みの 41 点とし, いずれも両端を含めます. 添字
:math:`(j, i) = (12, 22)` では角度が 54°, 半径が 44 px であり, 右半面の
座標は次のとおりです.

.. math::

   x = \rho_i \sin\theta_j = 35.5967, \qquad
   y = \rho_i \cos\theta_j = 25.8626, \qquad
   (a, b) = (73.1374, 134.5967).

通常の VMI 画像で, この点を囲む四画素 (73, 74 行目および 134, 135 列目) の
値は次のようになります.

.. math::

   \begin{bmatrix} 89.18721 & 86.81011 \\ 89.96084 & 88.08016 \end{bmatrix}.

小数部分のオフセットを :math:`f = a - 73`, :math:`g = b - 134` とし, これら
四つの値に行順で :math:`(1 - f)(1 - g)`, :math:`(1 - f)g`,
:math:`f(1 - g)`, :math:`fg` を掛けて足し合わせると右側のサンプル値が得られ
ます. 左右対称でノイズのない本例では, 左側の鏡映点
:math:`(73.1374, 63.4033)` も同じ値となるため, 両者の平均は
:math:`S_{12,22} = 87.91573` です.

半径方向に走査すると角度 54° の曲線 :math:`S_{12,:}` が得られ, すべての角度
について行うと :math:`S \in \mathbb{R}^{41 \times 50}` が得られます. 行優先
(C 順序) で一次元化すると添字は :math:`q = 50j + i` となり,
:math:`S_{12,22}` は :math:`p_{622}` に配置されます. 126° の半直線は行
:math:`j = 28` に置かれ, 54° の行とは分離されるため, 奇数次の PECD 成分が
保たれます. ここでは計算を手で追いやすいよう双線形補間を用いていますが,
pypBasex の極座標サンプラーは三次スプライン補間を用い, 角度と半径の格子も
異なります.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-sample
   :end-before: # end-sample

.. figure:: ../figures/matrix-sampling.svg
   :alt: 通常の VMI と PECD について, 検出器画素からサンプル配列と四本の動径曲線を得る様子.

   上段は通常の VMI 信号, 下段は符号付きの PECD 半差です. 同じ色が検出器上の
   各サンプリング線と動径曲線の対応を示します. 曲線の横軸は検出器半径
   :math:`\rho` であり, 再構成後の速度半径 :math:`r` とは異なります.

設計行列を列ごとに組み立てる
----------------------------

20 個のガウス中心を :math:`R_k = 5k\,\mathrm{px}` (:math:`k = 0, \ldots, 19`)
に配置し, :math:`G_k(r) = \exp[-((r - R_k)/7)^2]` とします. 7 px は
:math:`1/e` 半幅であり, pypBasex の ``fwhm`` (半値全幅) に換算すると約
:math:`2\sqrt{\ln 2}\,(7\,\mathrm{px}) \simeq 11.66\,\mathrm{px}` です.

まず各基底関数 :math:`G_k(r) P_\ell(u)` を検出器の整数画素格子へ投影します.
画素 :math:`(a, b)` で :math:`r_{ab}(w) = \sqrt{x_b^2 + y_a^2 + w^2}` とし,
128 個の Gauss-Legendre 節点 :math:`w = 180 t_n` と重み :math:`\omega_n` で
積分します. その後, 入力画像と同じ双線形補間と左右平均の演算子 :math:`S` を
各投影画像に適用します.

.. math::

   B_{ab,m} = 180 \sum_n \omega_n G_k(r_{ab}(180 t_n))
       P_\ell(y_a / r_{ab}(180 t_n)), \qquad m = Lk + a_\ell,

.. math::

   \mathcal{G}_{:,m} = \operatorname{vec}_C(S B_{:,:,m}), \qquad
   p = \operatorname{vec}_C(S I).

入力画像 :math:`I` と各投影基底の両方に同じ :math:`S` を適用することで,
フィットの両辺における補間の一貫性を保ちます.

ここで :math:`L` は選択した次数の個数, :math:`a_\ell` は次数リスト内での
:math:`\ell` の 0 始まりの位置です. 通常の VMI で :math:`[0, 2]` を選ぶと
設計行列は :math:`\mathcal{G}_{2050 \times 40}`, PECD で
:math:`[0, 1, 2, 3]` を選ぶと両画像で共通の
:math:`\mathcal{G}_{2050 \times 80}` となります. サンプル :math:`q = 622` に
おける :math:`(R_k, \ell) = (45, 0)` の投影値は 50.87515 であり, 通常の行列
では要素 :math:`(622, 18)`, 対の行列では要素 :math:`(622, 36)` に入ります.
任意の列を 41 × 50 に並べ直すと, サンプルデータと同じ配置で表示できます.

.. figure:: ../figures/matrix-operators.svg
   :alt: 投影基底の列, 設計行列全体, 正規方程式の行列, および特異値スペクトル.

   **1-3** 中心 45 px の三つの投影基底列. 中央 (:math:`\ell = 1`) は上下反転
   に対して奇です. **4** 対の設計行列全体. **5** 対応する正規方程式の行列.
   **6** 最大値で規格化した特異値スペクトル. 点線は以下で用いる打ち切り
   しきい値を示します.

最小二乗問題を解く
------------------

等重みの場合, フィットでは :math:`\|\mathcal{G}c - p\|_2^2` を最小化します.
対応する正規方程式は :math:`N = \mathcal{G}^\mathsf{T}\mathcal{G}`,
:math:`b = \mathcal{G}^\mathsf{T}p` を用いて :math:`N\hat{c} = b` ですが,
:math:`N` を直接構成して逆行列を求めるのは数値的に望ましくありません. 厳密
演算では条件数が二乗されるためです. 本例の列フルランクな通常の設計行列では,
:math:`\mathcal{G}` と :math:`N` の 2-ノルム条件数はそれぞれ約 2,062 と
425 万です. 一様でない残差乗数 :math:`W` を使う場合は, 分解前に
:math:`\mathcal{G}`, :math:`p` を :math:`W\mathcal{G}`, :math:`Wp` に置き
換えます. 本例では :math:`W = I` です.

代わりに縮約 SVD :math:`\mathcal{G} = U\Sigma V^\mathsf{T}` を用います.
:math:`n = 40` または :math:`80` に対し, 各因子の形状は
:math:`U_{2050 \times n}`, :math:`\Sigma_{n \times n}`,
:math:`V^\mathsf{T}_{n \times n}` です. 長さ :math:`n` のベクトル
:math:`U^\mathsf{T}p` を計算し, 保持する成分を対応する特異値で割って
(打ち切った成分は 0 とします), :math:`V` を左から掛けると :math:`\hat{c}` が
得られます. これは :math:`n \times 2050` の擬似逆行列
:math:`\mathcal{G}^+ = V\Sigma^+ U^\mathsf{T}` を用いた
:math:`\hat{c} = \mathcal{G}^+ p` と等価です.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-solve
   :end-before: # end-solve

相対しきい値を :math:`10^{-8}` (浮動小数点型に応じた計算機イプシロン下限と
併用) とすると, 40 および 80 のすべての特異方向が保持されます. 数値的には
:math:`U\Sigma V^\mathsf{T} \simeq \mathcal{G}`,
:math:`\mathcal{G}\mathcal{G}^+\mathcal{G} \simeq \mathcal{G}`,
:math:`\mathcal{G}^+\mathcal{G} \simeq I` が成り立ちます (方向を打ち切った
場合, :math:`\mathcal{G}^+\mathcal{G}` は保持された部分空間への射影演算子
になります). しきい値を 0.01 に上げると保持数は 27 と 52 に減り, 相対
サンプル残差は約 0.0036% から 0.280% (通常の VMI) および 0.292%
(:math:`h = +1`) に増加します. ノイズを含むデータでは, 残差が小さいことが
そのまま再構成精度の高さを意味するわけではありません.

フィットを確認するため, :math:`\hat{p} = \mathcal{G}\hat{c}` と
:math:`e = p - \hat{p}` を計算し, 両者を 41 × 50 に戻します. 通常の VMI では
:math:`\hat{p}_{622} = 87.91959`, :math:`e_{622} = -0.00385` となり,
打ち切りのない最小二乗解から期待されるとおり :math:`\mathcal{G}^\mathsf{T}e`
は数値精度の範囲で 0 になります.

断面, 再投影, 動径曲線を再構成する
----------------------------------

:math:`\hat{c}` を :math:`C_{20 \times L}` に並べ直します. 0 から 99 px の
199 点の半径上で 199 × 20 の行列 :math:`D_{ik} = G_k(r_i)` を作ると,
:math:`(DC)_{i, a_\ell} = H_\ell(r_i)` となります. 再構成された三次元密度と
動径収量は次式で与えられます.

.. math::

   \hat{F}(r, u) = \sum_\ell H_\ell(r) P_\ell(u), \qquad
   \frac{\mathrm{d}N}{\mathrm{d}r} = 4\pi r^2 H_0(r).

第 2 式は全立体角にわたる積分から得られます (:math:`P_{\ell > 0}` はすべて
球面上で積分すると 0 になります). :math:`\hat{F}` を :math:`w = 0` で評価
すると中心断面が得られ, :math:`w` 方向に積分すると 199 × 199 の検出器予測
画像が得られます. 予測投影はどちらの画像も個別に規格化せず, 同じ単位で入力と
画素ごとに比較します. 通常の VMI では, 相対サンプル残差は 0.0036%, 検出器
全画素の残差は 0.0049%, 199 点の動径格子における :math:`H_0(r)` の相対誤差
は 0.033% です.

.. figure:: ../figures/matrix-vmi.svg
   :alt: 通常の VMI のサンプルおよびフィットマップ, 残差, 断面, スペクトル.

   通常の VMI. **(c)** フィットしたサンプリング格子上の残差と **(f)** 検出器
   全画素の残差を比較しています. **(h-i)** では実線が再構成値, 破線が参照値
   であり, 同じ尺度で描いています.

PECD の画像対では, 同じサンプリング格子と擬似逆行列で両画像を逆解析します.
固定された線形演算子は減算に対して線形であるため, 検出器半差
:math:`(p_+ - p_-)/2` は
:math:`\mathcal{G}^+(p_+ - p_-)/2 = (\hat{c}_+ - \hat{c}_-)/2` を満たし
ます. 上下の行を平均するとこの信号は打ち消されます. 復元した奇数次半差を
等方成分の平均で規格化すると次式を得ます.

.. math::

   b_\ell = \frac{H_\ell^{(+)} - H_\ell^{(-)}}{H_0^{(+)} + H_0^{(-)}},
   \qquad \ell = 1, 3.

下の図では, 等方成分の平均が最大値の 5% を超える範囲のみ比を表示しています.
:math:`r = 45` および :math:`80\,\mathrm{px}` における復元値
:math:`(b_1, b_3)` は :math:`(+0.2000, -0.0600)` と
:math:`(-0.1400, +0.1000)` であり, 参照値の約 :math:`(+0.20, -0.06)` および
:math:`(-0.14, +0.10)` と符号と大きさともに一致します. バンド積分, 実験軸の
規約, 実測データの検証については :doc:`pecd` をご覧ください.

.. figure:: ../figures/matrix-pecd.svg
   :alt: PECD の符号付きマップ, 残差, 奇数次断面, 動径調和成分と比.

   PECD. パネル **(a-h)** は半差, **(i)** は等方成分の平均で規格化した奇数次
   係数です. 実線が再構成値, 破線が参照値です.

検出器の再投影画像を検証する
----------------------------

199 × 199 の検出器全体での相対 L2 誤差は, 通常の VMI で **0.0049%**, PECD
半差で **0.0069%** です (後者はより明るいヘリシティ和ではなく, 符号付き半差
自身のノルムで規格化しています). 他の設定を固定したままサンプリング角度数を
11 から 161 へ変えても両誤差はほとんど変化せず, 検出器の画素分解能と
サンプリング密度の違いが表れています.

.. figure:: ../figures/matrix-projection.svg
   :alt: 199×199 の通常の VMI と PECD 半差に対する入力, 再投影, 残差画像.

   各行で入力と再投影は共通のカラースケールを使用します. 残差は各行の入力
   ピーク絶対値の ±0.05% に固定しており, 上の通常 VMI および PECD の図の
   (c), (f) と同じ尺度です. これらの小さな誤差はノイズのない合成例に対する値
   であり, 実験精度を示すものではありません.

計算の再現と全配列の確認
------------------------

本章では代表的な要素のみを抜粋しています. 独立した計算を実行して行列全体を
確認するには, :download:`matrix_walkthrough.py <../examples/matrix_walkthrough.py>`
をダウンロードしてください. このスクリプトは NumPy, SciPy, Matplotlib のみで
動作し (``pypbasex`` は不要です), 本章の 5 枚の図と, 画素画像, サンプル
座標, 設計行列と正規方程式の行列, SVD 因子, 擬似逆行列, 残差, 動径調和成分,
再投影を収めた 2 つの圧縮 NumPy アーカイブを出力します. ``--angle-sweep`` を
付けると ``angle-sweep.csv`` も書き出されます.

.. code-block:: bash

   python -m pip install numpy scipy matplotlib
   python matrix_walkthrough.py --angle-sweep --output matrix-walkthrough

.. code-block:: python

   import numpy as np

   np.set_printoptions(threshold=np.inf)
   with np.load("matrix-walkthrough/vmi-arrays.npz") as a:
       print(a.files)
       print(a["G"].shape, a["p_0"][622], a["G"][622, 18])
       print(a["G"])
   with np.load("matrix-walkthrough/pecd-arrays.npz") as a:
       print(a["p_1"].reshape(41, 50))
       print(a["beta"][[90, 160]])
