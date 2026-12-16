実行例
======

:download:`完全なサンプルスクリプト <../examples/workflows.py>` を
ダウンロードし, 同じディレクトリから実行します.

.. code-block:: bash

   python -m pip install pypbasex matplotlib
   python workflows.py --output pypbasex-figures

以下は中心となる逆解析部分の抜粋です. 通常は ``transform()`` が内部で
サンプリングを行いますが, ダウンロード可能なスクリプトでは中間の動径曲線を
描画するためサンプリング補助関数も直接呼び出しています.

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-analysis
   :end-before: # end-analysis
