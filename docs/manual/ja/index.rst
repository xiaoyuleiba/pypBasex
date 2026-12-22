pypBasex ユーザーマニュアル
===========================

**日本語 / pypBasex 1.0.2**

pypBasex は, 二次元の速度マップ画像 (VMI) から円筒対称な三次元荷電粒子分布
を再構成する Python パッケージです. 本マニュアルでは, 視線方向の投影から
始め, 検出器の画素が動径曲線および設計行列の各行に対応づく過程と解析的な
不確かさ伝播を説明します. 続いて, 数値による具体的な追跡と合成データを用いた
実行例により, 通常の VMI と光電子円二色性 (PECD) の逆解析手順を紹介します.

.. toctree::
   :maxdepth: 2
   :caption: ユーザーガイド

   getting-started
   principle
   matrix-walkthrough
   analyze-data
   uncertainty
   numerical-optimizations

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
