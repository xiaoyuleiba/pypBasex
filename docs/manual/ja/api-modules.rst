低水準の数値計算モジュール
==========================

各計算段階のシグネチャーと英語の説明はソースから自動生成されます. 通常の解析では :doc:`api-basis` と :doc:`api-model` を使用してください.

``DetectorGeometry.create`` / ``detector_coordinates``
   画像寸法, 原点, 内接半径を検証します. 行と列を物理 x, y に変換する場合, 右と上が正です.

``PolarSamplingGrid`` / ``polar_sampling_grid``
   角度優先の極座標配列と左右の反射座標を作ります. 角度は [0, π) で等間隔です.

``CartesianSamplingGrid`` / ``cartesian_sampling_grid``
   右半面の矩形格子, 反射列, 有効半径マスクを作ります.

``sample_polar_image`` / ``sample_cartesian_image``
   左右の反射点を三次補間して平均し, 極座標格子または右半面矩形を返します. 後者の有効点は別途マスクで選びます.

``canonicalize_legendre_orders`` / ``radial_centers``
   非負の整数次数と半径列を整えます. 既定の次数は 0 と 2, 半径は両端の 0 と rmax を含みます.

``gaussian_radial_basis`` / ``legendre_angular_basis``
   半径上で動径基底を, 角度余弦上で角度基底を求めます. 出力の第 1 軸はそれぞれ中心と次数です.

``project_basis_point`` / ``project_polar_block`` / ``project_cartesian_block``
   視線積分を, 単一点と単一基底, 独立した角 / 半径軸, あるいは対になった検出器点で計算します. 出力は順にスカラー,(角度, 半径, 中心),(点, 中心) です.

``build_fitted_input`` / ``build_calc_projection``
   それぞれソルバー格子上のフィット値と全検出器上の順投影を求めます. 逆解析の中心断面とは異なります.

``SVDFactors`` / ``assemble_polar_design`` / ``factorize_weighted``
   極座標投影を二次元の設計行列に展開し, 各行に残差重みを掛けて縮約 SVD を行います. 因子は読み取り専用です.

``validate_rcond`` / ``solve_weighted``
   有限な非負の相対閾値を検証し, 既存因子を使って一次元データに対する打ち切り SVD 解を求めます.

``build_result``
   基底係数から動径量, 異方性と任意の中心断面を組み立て, 読み取り専用配列を返します.

.. include:: ../_shared/api-modules.rst
