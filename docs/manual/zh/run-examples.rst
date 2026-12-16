运行示例
========

下载 :download:`完整示例脚本 <../examples/workflows.py>`, 并在同一目录下运行:

.. code-block:: bash

   python -m pip install pypbasex matplotlib
   python workflows.py --output pypbasex-figures

下面的代码片段展示了核心反演流程. 常规使用时, ``transform()`` 会在内部完成
采样; 可下载的脚本还直接调用了采样辅助函数, 以便绘制中间的径向曲线.

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-analysis
   :end-before: # end-analysis
