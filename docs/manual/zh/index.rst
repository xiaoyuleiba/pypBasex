pypBasex 使用手册
=================

**简体中文 / pypBasex 1.0.2**

pypBasex 用于从二维速度成像 (VMI) 图像重建具有柱对称性的三维带电粒子分布.
本手册从视线方向投影讲起, 说明探测器像素如何映射为径向曲线与设计矩阵的行,
介绍解析不确定度传播方法, 并通过完整的数值演练与合成示例, 演示普通 VMI 与
光电子圆二色性 (PECD) 的反演流程.

.. toctree::
   :maxdepth: 2
   :caption: 使用指南

   getting-started
   principle
   matrix-walkthrough
   analyze-data
   uncertainty
   numerical-optimizations

.. toctree::
   :maxdepth: 2
   :caption: 示例

   vmi
   pecd
   run-examples

.. toctree::
   :maxdepth: 2
   :caption: 参考

   api
   references
