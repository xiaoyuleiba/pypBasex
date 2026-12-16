pypBasex ユーザーマニュアル
===========================

**日本語 / pypBasex 1.0.0**

pypBasex は, 速度マップ画像 (VMI) から円筒対称な三次元荷電粒子分布を
逆再構成する Python パッケージです. 本書では視線方向への投影から始め,
画像の画素を放射状にサンプリングして曲線に変換する過程を説明します.
続いて, 通常の VMI と光電子円二色性 (PECD) を同じ手順で解析します.
どちらの例も合成データであり, 実験データは不要です.

.. toctree::
   :maxdepth: 2
   :caption: ユーザーガイド

   getting-started
   principle
   matrix-walkthrough
   analyze-data

.. toctree::
   :maxdepth: 2
   :caption: 実行例

   vmi
   pecd
   run-examples

.. toctree::
   :maxdepth: 2
   :caption: リファレンス

   api
   references
