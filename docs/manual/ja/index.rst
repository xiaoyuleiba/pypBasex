pypBasex ユーザーマニュアル
===========================

**日本語 / pypBasex 4.0.0**

pypBasex は、pBasex 極座標基底展開法を用いて二次元の速度マップ画像（VMI）から円筒対称な三次元荷電粒子分布を再構成する Python パッケージです。
本マニュアルでは、画像の準備と座標規約、視線投影と線形逆解析モデル、実験データの解析手順、解析的不確かさ伝播と厳密な数値再定式化を順に解説し、通常の VMI、光電子円二色性（PECD）、運動エネルギースペクトル、および初めての方にも追いやすい段階的な数値演練を通して逆解析の流れを示したうえで、完全な API リファレンスを収録しています。

.. toctree::
   :maxdepth: 2
   :caption: ユーザーガイド

   getting-started
   principle
   analyze-data
   uncertainty

.. toctree::
   :maxdepth: 2
   :caption: 実行例

   examples

.. toctree::
   :maxdepth: 2
   :caption: リファレンス

   api
   references
