実行例
======

:download:`完全なサンプルスクリプト <../examples/workflows.py>` をダウンロードし,
同じディレクトリで以下を実行します.

.. code-block:: bash

   python -m pip install pypbasex matplotlib
   python workflows.py --output pypbasex-figures

以下に逆解析の中核部分を示します. 通常の解析ではサンプリングを ``transform()``
が内部で行いますが, ダウンロード可能なスクリプトでは中間の動径曲線を描画する
ためにサンプリング補助関数も直接呼び出しています.

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-analysis
   :end-before: # end-analysis

無雑音の図 2 枚に加えて ``vmi-errors.svg`` と ``pecd-errors.svg`` が出力され,
二つの殻の中心での復元値と各点の標準偏差が標準出力に表示されます. 以下の補助関数
はポアソン計数を生成し, 対になった PECD 比の不確かさを伝播します.

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-poisson
   :end-before: # end-poisson

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-paired-error
   :end-before: # end-paired-error
