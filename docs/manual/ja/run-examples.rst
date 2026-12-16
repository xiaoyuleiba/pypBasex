実行例
======

:download:`完全なサンプルスクリプト <../examples/workflows.py>` を
ダウンロードし, 保存したディレクトリで実行します.

.. code-block:: bash

   python -m pip install pypbasex matplotlib
   python workflows.py --output pypbasex-figures

以下は逆解析部分です. サンプリングは ``transform()`` の内部で行われます.
図の作成時は中間の曲線を示すため, サンプリング後の配列も別途取得します.

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-analysis
   :end-before: # end-analysis
