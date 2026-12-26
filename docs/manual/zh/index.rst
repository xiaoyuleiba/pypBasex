pypBasex 使用手册
=================

**简体中文 / pypBasex 4.0.0**

pypBasex 基于 pBasex 极坐标基函数展开方法，用于从二维速度成像（VMI）探测器图像重建具有柱对称性的三维带电粒子分布。
本手册依次介绍图像准备与坐标约定、视线投影与线性反演模型、常规实验数据分析流程、解析不确定度传播与精确数值重构，并通过普通 VMI、光电子圆二色性（PECD）、动能谱分析以及面向初学者的逐步矩阵演练展示完整反演过程，最后提供完整的 API 参考。

.. toctree::
   :maxdepth: 2
   :caption: 使用指南

   getting-started
   principle
   analyze-data
   uncertainty

.. toctree::
   :maxdepth: 2
   :caption: 示例

   examples

.. toctree::
   :maxdepth: 2
   :caption: 参考

   api
   references
