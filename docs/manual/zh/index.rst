pypBasex 使用手册
=================

**简体中文 / pypBasex 1.0.0**

pypBasex 从二维速度成像 (VMI) 图像反演具有柱对称性的三维带电粒子分布.
本手册从视线投影讲起, 逐步说明怎样沿射线采样像素, 得到径向曲线, 再用同一套
流程反演普通 VMI 和光电子圆二色性 (PECD) 图像. 两组案例均为合成数据,
不需要实验文件.

.. toctree::
   :maxdepth: 2
   :caption: 使用指南

   getting-started
   principle
   matrix-walkthrough
   analyze-data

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
