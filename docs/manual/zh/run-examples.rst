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

除两张无噪声示例图外, 该脚本还会生成 ``vmi-errors.svg`` 与
``pecd-errors.svg``, 并在终端打印两个壳层中心处的恢复值与逐点标准差. 下方
辅助函数用于生成泊松计数并传播配对 PECD 比值的不确定度.

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-poisson
   :end-before: # end-poisson

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-paired-error
   :end-before: # end-paired-error
