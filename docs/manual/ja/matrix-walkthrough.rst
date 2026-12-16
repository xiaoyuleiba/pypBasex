数値でたどる pBasex: 画素から行列と曲線へ
=========================================

検出器上のサンプルを一つ選び, 最小二乗問題の一行になるまでを追う. 同じ手順で, 前後対称な通常の VMI と, 奇数次成分を持つ PECD のヘリシティ対を扱う. 検出器は 199 × 199 画素, 内側と外側のリングの公称半径は 45, 80 px で, 外側の直径は約 160 px である. 手計算と全画像のフィットには同じ画像を使う. ここでは原理を示す独立した実装を使う. pypBasex ライブラリでの実行方法は :doc:`vmi` と :doc:`pecd` を参照.

二つのシェルを定義して投影する
------------------------------

:doc:`principle` と同じく, 水平方向を :math:`x`, 鉛直上向きを :math:`y`, 視線方向を :math:`w` とする. 検出器配列の添字はゼロから始まり, 画素 :math:`(a,b)` の座標は :math:`x=b-99`, :math:`y=99-a` である. :math:`r=\sqrt{x^2+y^2+w^2}`, :math:`u=y/r` とおく. 二つのシェルの動径関数は

.. math::

   A(r)=\exp[-((r-45)/7.5)^2],\qquad
   B(r)=0.8\exp[-((r-80)/10)^2].

であり, 真値を :math:`H_0=A+B`, :math:`H_2=0.30A-0.15B` と, 次の奇数次成分で与える.

.. math::

   H_1^{(h)}=h(0.20A-0.14B),\qquad H_3^{(h)}=h(-0.06A+0.10B).

:math:`h=0` は通常の VMI, :math:`h=\pm1` は合成した PECD 画像のラベルであり, 物理的な LCP/RCP の割り当てではない. :math:`F_h=\sum_\ell H_\ell^{(h)}P_\ell(u)` に用いる角度関数は :math:`1`, :math:`u`, :math:`(3u^2-1)/2`, :math:`(5u^3-3u)/2` である. 左右を反転して :math:`x` の符号を変えても各項は変わらない. 上下を反転して :math:`y` の符号を変えると奇数次の項だけが反転する. 検出器が記録するのは :math:`w=0` の断面ではなく, :math:`w` 方向への積分である. 入力画像は :math:`[-180,180]` px の区間を 192 点の Gauss-Legendre 求積で積分して作る. ノイズもピーク値による規格化も加えず, 反転に使う基底関数から独立に真値を与える.

四つの画素から一つの動径サンプルを得る
--------------------------------------

検出器半径は 0-98 px を 2 px 刻みで 50 点, 角度は 0°-180° を 4.5° 刻みで 41 点とし, いずれも両端を含める. 添字 :math:`(j,i)=(12,22)` では角度 54°, 半径 44 px で, 右半面の座標は

.. math::

   x=\rho_i\sin\theta_j=35.5967,\qquad
   y=\rho_i\cos\theta_j=25.8626,\qquad
   (a,b)=(73.1374,134.5967).

となる. 通常の VMI 画像で, この点を囲む四画素 (73, 74 行目と 134, 135 列目) の値は次のとおり.

.. math::

   \begin{bmatrix}89.18721&86.81011\\89.96084&88.08016\end{bmatrix}.

小数部分を :math:`f=a-73`, :math:`g=b-134` とし, 画素値に行順で :math:`(1-f)(1-g),(1-f)g,f(1-g),fg` を掛けて足す. 左右対称でノイズのない本例では, 鏡映点 :math:`(73.1374,63.4033)` でも同じ値を得る. 両者の平均は :math:`S_{12,22}=87.91573` になる. 一つの角度で半径を走査すると曲線 :math:`S_{12,:}`, 全角度で行うと :math:`S\in\mathbb{R}^{41\times50}` を得る. C 順序で一次元化すると :math:`q=50j+i` なので, :math:`p_{622}=S_{12,22}` である. 126° のレイは :math:`j=28` の別の行に記録する. これを 54° のレイと平均すると PECD の情報を失う. ここでは手計算できる双線形補間を使うが, ライブラリの極座標サンプラーは三次スプライン補間を用い, 半径 / 角度の格子も異なる.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-sample
   :end-before: # end-sample

.. figure:: ../figures/matrix-sampling.svg
   :alt: 画素からサンプル行列と四本の動径曲線を得る二つの例.

   上段は通常の信号, 下段は符号付きの PECD 半差. 検出器上のレイと動径曲線を同じ色で示す. 曲線の横軸は検出器半径 :math:`\rho` であり, 反転後の速度に対応する半径 :math:`r` ではない.

投影基底関数と設計行列の列を対応させる
--------------------------------------

基底の中心は :math:`R_k=5k` px (:math:`k=0,\ldots,19`), 動径基底は :math:`G_k(r)=\exp[-((r-R_k)/7)^2]` とする. 7 px は :math:`1/e` での半幅で, ライブラリが受け取る半値全幅に換算すると :math:`2\sqrt{\ln 2}\,(7\,\mathrm{px})\simeq11.66\,\mathrm{px}` である. まず積 :math:`G_k(r)P_\ell(u)` を検出器上の整数画素へ投影する. 画素 :math:`(a,b)` で :math:`r_{ab}(w)=\sqrt{x_b^2+y_a^2+w^2}` として 128 個の Gauss-Legendre 節点 :math:`w=180t_n` で積分する. その投影画像に, 入力と同じ双線形補間と左右平均を適用して一列とする.

.. math::

   B_{ab,m}=180\sum_n\omega_n G_k(r_{ab}(180t_n))
       P_\ell(y_a/r_{ab}(180t_n)),\qquad m=Lk+a_\ell,

.. math::

   \mathcal G_{:,m}=\operatorname{vec}_C(S B_{:,:,m}),\qquad
   p=\operatorname{vec}_C(S I).

:math:`S` はサンプリング演算子である. 補間した入力と, サブピクセル位置で直接評価したモデルを混用しない.

:math:`L` は選んだ次数の個数, :math:`a_\ell` はそのリスト内のゼロ始まりの位置である. 通常の VMI では :math:`[0,2]` を選ぶので設計行列は :math:`2050\times40`. PECD では :math:`[0,1,2,3]` を選び, 二画像で同じ :math:`2050\times80` 行列を使う. 先ほどのサンプルで :math:`(R_k,\ell)=(45,0)` を投影すると 50.87515 となり, 通常の行列では要素 :math:`(622,18)`, PECD の行列では :math:`(622,36)` に入る. 一列を 41 × 50 に戻すと, 観測サンプルと同じ形のマップとして表示できる.

.. figure:: ../figures/matrix-operators.svg
   :alt: 投影基底, 設計行列, 正規方程式の行列, および特異値スペクトル.

   **1-3** 動径中心 45 px の三つの投影基底. 中央は上下反転に対して奇. **4** PECD の設計行列全体. **5** 対応する正規方程式の行列. **6** 最大値で割った特異値スペクトル. 点線は本例のしきい値.

最小二乗問題を解き, 結果を検証する
----------------------------------

等重みでは :math:`\|\mathcal Gc-p\|_2^2` を最小化する. 係数で微分してゼロと置くと :math:`N\hat c=b`, ただし :math:`N=\mathcal G^\mathsf{T}\mathcal G`, :math:`b=\mathcal G^\mathsf{T}p` を得る. :math:`N` の逆行列は求めない. 通常の VMI の満列ランクの設計行列と :math:`N` の 2-ノルム条件数は約 2,062 と 425 万 で, 厳密演算では正規方程式にすると条件数が二乗される. 残差に異なる倍率 :math:`W` を掛ける場合は, 分解の前に :math:`\mathcal G,p` を :math:`W\mathcal G,Wp` で置き換える. 本例では :math:`W=I`.

薄い SVD では :math:`\mathcal G=U\Sigma V^\mathsf T` と分解する. :math:`n=40` または :math:`80` のとき形状は :math:`U_{2050\times n},\ \Sigma_{n\times n},\ V^\mathsf T_{n\times n}` である. まず長さ :math:`n` の :math:`U^\mathsf T p` を作る. 残した成分は対応する特異値で割り, 打ち切った成分はゼロとする. 最後に :math:`V` を左から掛けて :math:`\hat c` を得る. これは :math:`n\times2050` の擬似逆行列 :math:`\mathcal G^+=V\Sigma^+U^\mathsf T` による :math:`\hat c=\mathcal G^+p` と等価である.

.. literalinclude:: ../examples/matrix_walkthrough.py
   :language: python
   :start-after: # begin-solve
   :end-before: # end-solve

相対しきい値は :math:`10^{-8}` とし, コードでは浮動小数点精度による下限も設ける. この例では 40 および 80 の全方向が残る. :math:`U\Sigma V^\mathsf T\simeq\mathcal G` と :math:`\mathcal G\mathcal G^+\mathcal G\simeq\mathcal G` を数値で確かめられる. ここでは :math:`\mathcal G^+\mathcal G\simeq I` だが, 打ち切った場合は残った係数方向への射影になる. しきい値を 0.01 にすると 27 および 52 方向が残る. 相対サンプル残差は約 0.0036% から, 通常の VMI で 0.280%, :math:`h=+1` で 0.292% に増える. ノイズのあるデータでは, 残差の小ささだけで復元精度は判断できない.

次に :math:`\hat p=\mathcal G\hat c` と :math:`e=p-\hat p` を計算し, 41 × 50 に戻す. 通常の VMI では :math:`\hat p_{622}=87.91959`, :math:`e_{622}=-0.00385` で, :math:`\mathcal G^\mathsf T e` はほぼゼロとなる. 最後の確認は打ち切りなしの最小二乗解に対するものであり, 一般の打ち切り解には要求しない.

断面 / 再投影 / 反転後の曲線を区別する
--------------------------------------

:math:`\hat c` を :math:`C_{20\times L}` に並べ直す. 0-99 px の 199 点で :math:`D_{ik}=G_k(r_i)` を計算し, 199 × 20 の行列を作る. すると :math:`(DC)_{i,a_\ell}=H_\ell(r_i)` であり, 三次元分布と動径収量は

.. math::

   \hat F(r,u)=\sum_\ell H_\ell(r)P_\ell(u),\qquad
   \frac{\mathrm dN}{\mathrm dr}=4\pi r^2H_0(r).

となる. 第2式は全立体角で積分して得られる. :math:`P_{\ell>0}` の積分はゼロである. :math:`w=0` で評価したものが中央断面, :math:`w` 方向へ積分したものが 199 × 199 の検出器再投影である. 再投影や断面をそれぞれのピークで規格化せず, 元の共通単位で入力との差を画素ごとにとる. 通常の VMI ではサンプル残差は 0.0036%, 検出器の全画素での残差は 0.0049% である. 199 点での :math:`H_0(r)` の相対誤差は 0.033% である. サンプル残差が検証するのはフィットした格子上の値だけである.

.. figure:: ../figures/matrix-vmi.svg
   :alt: 通常の VMI のサンプル, フィット, 残差, 断面とスペクトル.

   通常の VMI. **(c)** はフィット点の残差, **(f)** は検出器全画素の残差. **(h-i)** の実線は復元値, 破線は真値で, 縦軸の尺度は共通.

PECD の二画像では同じ格子と擬似逆行列を使う. 入力ベクトルの半差は :math:`(p_+-p_-)/2`. 固定した演算は線形なので, :math:`\mathcal G^+(p_+-p_-)/2=(\hat c_+-\hat c_-)/2` となる. 画像の上下を折り返して平均するとこの信号は消える. 奇数次の半差を等方成分の平均で割ると,

.. math::

   b_\ell=\frac{H_\ell^{(+)}-H_\ell^{(-)}}{H_0^{(+)}+H_0^{(-)}},
   \qquad\ell=1,3.

を得る. 本例では等方成分の平均が最大値の 5% を超える点だけで比を表示する. :math:`r=45,80` px での復元値はそれぞれ :math:`(+0.2000,-0.0600)` と :math:`(-0.1400,+0.1000)`, 入力の真値はおよそ :math:`(+0.20,-0.06)` と :math:`(-0.14,+0.10)` である. ノイズのない本例では符号と大きさがどちらも復元できる. 帯域積分, 実験軸の定義, 奇数信号の検証は :doc:`pecd` を参照.

.. figure:: ../figures/matrix-pecd.svg
   :alt: PECD の符号付きマップ, 残差, 断面, 動径成分と比.

   PECD. **(a-h)** は半差, **(i)** は等方成分の平均で割った比である. 曲線の実線が復元値, 破線が真値.

検出器上の再投影を確認する
--------------------------

199 × 199 の主例で全画素の相対 L2 残差は, 通常の VMI で **0.0049%**, PECD 半差で **0.0069%** である. 後者は明るいヘリシティ和ではなく, 符号付き半差そのもののノルムで規格化した. 他の条件を固定して角度数を 11 から 161 へ増やしても, いずれの値もほとんど変わらない. スクリプトから全条件の結果を出力できる. 検出器の画素数とフィットに使う極座標サンプル数は別の設定である.

.. figure:: ../figures/matrix-projection.svg
   :alt: 199×199 の通常の VMI と PECD 半差の入力, 再投影, 残差.

   各行で入力と再投影は色尺度を共用する. 残差は図 3, 4 の (c),(f) と同様に, 各行の入力の絶対ピークに対して ±0.05% の固定尺度で表示する. これはノイズのない合成画像の誤差であり, 実験精度を予測する値ではない.

再現して行列要素をすべて確認する
--------------------------------

:download:`matrix_walkthrough.py <../examples/matrix_walkthrough.py>` をダウンロードする. この教材用スクリプトに Quarto, ノートブックカーネル, pypBasex は不要である. 五枚のベクトル図と, 画素, サンプル座標, 行列と転置, SVD 因子, 擬似逆行列, 残差, 動径成分, 再投影を含む二個の NumPy アーカイブを全精度で出力する. PDF には代表的な数値を載せている. 行列全体を省略せずに表示するには, 次のように実行する.

オプション ``--angle-sweep`` を付けると ``angle-sweep.csv`` も出力する.

.. code-block:: bash

   python -m pip install numpy scipy matplotlib
   python matrix_walkthrough.py --angle-sweep --output audit

.. code-block:: python

   import numpy as np

   np.set_printoptions(threshold=np.inf)
   with np.load("audit/vmi-arrays.npz") as a:
       print(a.files)
       print(a["G"].shape, a["p_0"][622], a["G"][622, 18])
       print(a["G"])
   with np.load("audit/pecd-arrays.npz") as a:
       print(a["p_1"].reshape(41, 50))
       print(a["beta"][[90, 160]])
