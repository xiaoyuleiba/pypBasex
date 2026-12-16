运行案例
========

下载 :download:`完整案例脚本 <../examples/workflows.py>`, 在保存它的目录运行:

.. code-block:: bash

   python -m pip install pypbasex matplotlib
   python workflows.py --output pypbasex-figures

下面的代码片段展示反演路径. 采样由 ``transform()`` 在内部完成; 绘图脚本
另外提取采样后的数组, 便于查看中间曲线.

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-analysis
   :end-before: # end-analysis
