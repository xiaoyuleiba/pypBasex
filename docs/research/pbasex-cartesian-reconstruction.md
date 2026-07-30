# `PBasexResult.fitted_input` 的 Cartesian 重建路径

调查日期：2026 年 7 月 31 日

## 结论

如果目标是把 polar 后端产生的 `PBasexResult.fitted_input` 表示成完整
Cartesian 探测器图像，应直接调用：

```python
cartesian_fitted_projection = model.project(result, progress=False)
```

这里不应重新拟合。`model.project(result)` 保留已经求得的 pBASEX 系数，
在目标 Cartesian 像素坐标

\[
x=\mathrm{column}-c_x,\qquad
y=c_y-\mathrm{row},\qquad
r=\sqrt{x^2+y^2},\qquad
\cos\theta=
\begin{cases}
y/r,&r>0,\\
0,&r=0
\end{cases}
\]

上重新计算同一个正向模型。源码将 `result.coefficients`、原模型的 FWHM、
投影步长和截断参数传给 `build_calc_projection()`，因此这是坐标域重评估，
不是第二次最小二乘求解。[本仓库 `PBasex.project()`][local-project]
[本仓库 Cartesian 正向评估][local-forward]

如果目标其实是逆变换后的 Cartesian 切片，则不需要处理
`fitted_input`。`model.transform(image, reconstruct=True)` 已将它放在
`result.sliced` 中。`fitted_input` 是输入投影的拟合值，`sliced` 是逆重建的
Cartesian 分布，二者物理含义不同。[结果字段定义][local-result]
[Cartesian 切片的基函数评估][local-slice]

PyAbel 当前没有可直接接收 polar 图像数组并返回 Cartesian 图像数组的公开
重采样 API。`abel.tools.polar.reproject_image_into_polar()` 的方向是
Cartesian 到 polar；`polar2cart()` 只把 \((r,\theta)\) 转为 \((x,y)\)，
不插值图像强度。[PyAbel `polar.py`][pyabel-polar]

因此，在当前两个具体选项中，本仓库已有的直接 Cartesian 重评估更合适。
不能把两条路径概括为“没有显著差距”，因为 PyAbel 并不存在语义等价的
现成转换路径。

## 三种容易混淆的操作

| 操作 | 数学含义 | 是否改变 pBASEX 系数 | 建议 |
| --- | --- | ---: | --- |
| `model.project(result)` | 用既有 \(c_{lk}\) 计算 \(\sum_{l,k}c_{lk}G_{lk}(x,y)\) | 否 | 首选 |
| 用 Cartesian 后端重新 `transform(original_image)` | 在另一组采样点和权重下重新解最小二乘问题 | 是 | 仅在研究后端差异时使用 |
| 将 polar `fitted_input` 插值到 Cartesian 网格 | 对离散拟合值做第二次采样 | 否 | 仅在没有系数和模型时使用 |

`fitted_input` 本身就是投影基的线性组合。polar 后端的布局为
`(n_theta, rmax + 1)`，Cartesian 后端的布局为右半平面矩形；两者只是同一
类拟合模型在不同原生网格上的取值。[本仓库 `build_fitted_input()`][local-fitted]

重新拟合 `fitted_input` 不增加观测信息。若将原 polar 拟合值当成 Cartesian
后端的新数据，必须先插值或填充，随后再解一次不同设计矩阵的最小二乘问题。
这个过程会把第一次拟合的残差丢掉，并把插值误差及新的采样权重带入第二组
系数。若确实需要比较 polar 和 Cartesian 后端，应让二者分别拟合同一张原始
探测器图像，而不应让 Cartesian 后端拟合 polar 后端的 `fitted_input`。

## 本仓库现有路径的精确行为

`transform()` 只求解一次系数。求解后，它用模型自有的稀疏投影算子构造原生
网格上的 `fitted_input`，并把同一组系数存入结果。[求解与结果构造][local-transform]

`project()` 有两条实现路径：

1. Cartesian 后端且反射坐标恰好落在整数列时，它把右半平面
   `fitted_input` 写入原列和反射列。这一步没有插值，也没有重新计算基函数。
   [整数坐标快速路径][local-fast-path]
2. polar 后端，或水平原点使反射列为亚像素坐标时，它在每个
   \(r\le r_{\max}\) 的探测器像素上直接计算 projected pBASEX basis，并与既有
   系数相乘。[直接评估回退路径][local-direct-path]

仓库测试分别验证了 Cartesian 快速路径与精确镜像数组相等、polar 路径与
`build_calc_projection()` 一致、亚像素 Cartesian 路径调用直接评估且在
\(10^{-13}\) 相对与绝对容差内一致。[投影路径测试][local-project-tests]
[亚像素路径测试][local-subpixel-tests]

这些证据也说明“原地再拟合一次”不是本仓库为该需求设计的操作。

## PyAbel 能提供什么

PyAbel 的通用 `abel.Transform` 与 `rbasex_transform()` 执行 Abel 正变换或
逆变换，不是网格格式转换器。PyAbel 的 rBasex 与 pBASEX 思路相近，但官方
文档明确列出它使用三角径向基替代 Gaussian、使用余弦幂替代 Legendre，
并先抽取径向分布，再对每个角阶应用变换矩阵。[PyAbel rBasex 方法说明][pyabel-rbasex-doc]

rBasex 的公开函数接收 Cartesian 图像 `IM`，先调用 `_profiles()` 从图像提取
径向余弦幂分量，然后应用它自己的正变换或逆变换矩阵，最后才由私有
`_image()` 生成输出图像。[PyAbel `rbasex_transform()`][pyabel-rbasex-transform]
私有 `_image()` 在整数半径箱之间使用

\[
I(r,\theta)
=
(1-\delta)\,c_n(\lfloor r\rfloor)
+\delta\,c_n(\lfloor r\rfloor+1)
\]

并乘以相应的 \(\cos^n\theta\)，其中
\(\delta=r-\lfloor r\rfloor\)。这是对 rBasex 自己的径向 profiles 进行线性
插值，接口和基函数都不兼容本仓库的 Gaussian 与 Legendre pBASEX 系数。
[PyAbel 私有图像构造][pyabel-rbasex-image]

原始 pBASEX 论文的核心方法是用已知逆 Abel 积分的极坐标基函数拟合二维投影。
因此，一旦展开系数已知，在新坐标上计算同一组基函数的线性组合就是保持该
模型的自然做法。[Garcia、Nahon 与 Powis，2004][pbasex-paper]

## 差距何时会明显

直接基函数评估与对 `fitted_input` 的数值插值具有不同误差来源：

\[
F_{\mathrm{direct}}(x,y)
=
\sum_{l,k}c_{lk}G_{lk}(r(x,y),\cos\theta(x,y))
\]

只继承现有系数、投影积分离散化和浮点误差。插值路径则从离散样本
\(F(r_i,\theta_j)\) 再估计 \(F(r,\theta)\)，其误差还依赖
\(\Delta r\)、\(\Delta\theta\)、插值阶数、角度周期边界和信号局部曲率。

对径向和角向都很平滑、`n_theta` 足够大、峰宽明显大于一个像素的数据，
插值结果可能与直接评估很接近。对窄径向峰、高 Legendre 阶、小
`n_theta`、\(r_{\max}\) 边界或亚像素原点，差异可能成为主导误差。PyAbel 的
rBasex 数学说明也指出 projected basis 在 \(r\approx R\) 处可能具有大曲率，
整数网格上的分段线性近似并不能充分表示单个窄基函数；只有对充分采样的实际
峰，线性近似才被预期为合理。[PyAbel rBasex 数学说明][pyabel-rbasex-math]

仓库与 PyAbel 官方资料没有给出“pypBasex 直接 Cartesian 评估”对“polar
数组反向插值”的统一误差阈值或基准测试。因此无法基于现有证据断言两者总是
无显著差距。若项目需要可量化判断，应固定代表性图像集，至少报告

\[
\mathrm{relRMSE}
=
\frac{\lVert F_{\mathrm{candidate}}-F_{\mathrm{direct}}\rVert_2}
{\lVert F_{\mathrm{direct}}\rVert_2},
\qquad
\mathrm{maxAbs}
=
\lVert F_{\mathrm{candidate}}-F_{\mathrm{direct}}\rVert_\infty
\]

并按半径、角阶、峰宽、`n_theta` 和原点小数部分分层统计。这里应把
`model.project(result)` 当作“同一已拟合 pBASEX 模型在 Cartesian 坐标上的
定义值”，而不是把两种独立算法的平均值当作基准。

## 实际决策

| 需求 | 调用 |
| --- | --- |
| polar `fitted_input` 对应的完整 Cartesian 拟合投影 | `model.project(result)` |
| 逆 Abel 后的 Cartesian 切片 | `result.sliced` |
| 比较 polar 与 Cartesian 求解器的统计性质 | 两个模型分别拟合同一原始图像 |
| 与 PyAbel 做独立算法交叉验证 | 单独运行 PyAbel rBasex，并按不同基函数方法解释差异 |

[local-result]: ../../src/pypbasex/result.py#L48-L73
[local-slice]: ../../src/pypbasex/result.py#L156-L190
[local-fitted]: ../../src/pypbasex/forward.py#L22-L66
[local-forward]: ../../src/pypbasex/forward.py#L69-L130
[local-transform]: ../../src/pypbasex/model.py#L239-L297
[local-project]: ../../src/pypbasex/model.py#L377-L437
[local-fast-path]: ../../src/pypbasex/model.py#L393-L419
[local-direct-path]: ../../src/pypbasex/model.py#L421-L437
[local-project-tests]: ../../tests/test_model.py#L443-L487
[local-subpixel-tests]: ../../tests/test_model.py#L2093-L2147
[pyabel-polar]: https://github.com/PyAbel/PyAbel/blob/f4459a7ce5f62088781b863d0cd08bbb54ed123b/abel/tools/polar.py#L5-L162
[pyabel-rbasex-doc]: https://pyabel.readthedocs.io/en/latest/transform_methods/rbasex.html#differences-from-pbasex
[pyabel-rbasex-transform]: https://github.com/PyAbel/PyAbel/blob/f4459a7ce5f62088781b863d0cd08bbb54ed123b/abel/rbasex.py#L53-L267
[pyabel-rbasex-image]: https://github.com/PyAbel/PyAbel/blob/f4459a7ce5f62088781b863d0cd08bbb54ed123b/abel/rbasex.py#L291-L358
[pyabel-rbasex-math]: https://pyabel.readthedocs.io/en/latest/transform_methods/rbasex-math.html#basis-projections
[pbasex-paper]: https://doi.org/10.1063/1.1807578
