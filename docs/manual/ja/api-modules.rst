低水準の数値計算モジュール
==========================

以下に :py:class:`pypbasex.PBasexBasis` と :py:class:`pypbasex.PBasex` を
構成する各低水準モジュールの概要を示します. 詳細なシグネチャと説明はその後に
英語で記載しています. 通常の解析では :doc:`api-basis` と :doc:`api-model` の
高水準インターフェースをご使用ください.

``DetectorGeometry.create`` / ``detector_coordinates``
   画像寸法, 原点, 内接半径を検証します. 行列座標を右向きと上向きが正の物理座標 ``x``, ``y`` へ変換する関数も含みます.

``PolarSamplingGrid`` / ``polar_sampling_grid``
   角度優先の極座標サンプリング配列と左右の鏡映位置を作成します. 角度は ``[0, π)`` で等間隔です.

``CartesianSamplingGrid`` / ``cartesian_sampling_grid``
   右半面の直交座標矩形格子, 対応する鏡映列, 有効半径マスクを作成します.

``sample_polar_image`` / ``sample_cartesian_image``
   左右の鏡映点を三次スプライン補間して平均し, 極座標格子または右半面矩形を返します. 後者の有効点は別途マスクで選択します.

``canonicalize_legendre_orders`` / ``radial_centers``
   非負の整数ルジャンドル次数とピクセル半径列を整形します. 既定の次数は ``[0, 2]``, 半径列は常に 0 と ``rmax`` を含みます.

``gaussian_radial_basis`` / ``legendre_angular_basis``
   半径格子上で動径ガウス基底を, 角度余弦上でルジャンドル角度基底を計算します. 出力の第 1 軸はそれぞれ基底中心と次数です.

``project_basis_point`` / ``project_polar_block`` / ``project_cartesian_block``
   視線積分を, 単一点と単一基底, 独立した角度/半径軸, または対になった直交座標点について計算します. 出力は順にスカラー, ``(角度, 半径, 中心)``, ``(点, 中心)`` です.

``build_fitted_input`` / ``build_calc_projection``
   ソルバー格子上のフィット順投影信号と, 全検出器上の順投影をそれぞれ計算します.

``SVDFactors`` / ``assemble_polar_design`` / ``factorize_weighted``
   極座標投影ブロックを二次元の設計行列に展開し, 各行に残差重みを掛けて縮約 SVD を実行します. 因子は読み取り専用です.

``validate_rcond`` / ``solve_weighted``
   有限かつ非負の相対打ち切りしきい値を検証し, 既存因子を用いて一次元データに対する打ち切り SVD 解を求めます.

``build_result``
   基底係数から動径物理量, 異方性, 任意の中心断面を組み立て, 読み取り専用配列を返します.

.. include:: ../_shared/api-modules.rst
