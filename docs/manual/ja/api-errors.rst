例外
====

.. py:exception:: pypbasex.errors.PBasexBasisNotPreparedError

   準備または読み込み前の基底を分解 / 保存しようとしました. ``RuntimeError`` のサブクラスです.


.. py:exception:: pypbasex.errors.PBasexArtifactError

   保存データの検証エラーの基底クラス. ``RuntimeError`` を継承し, 下記の三種類をまとめて捕捉できます.


.. py:exception:: pypbasex.errors.PBasexArtifactFormatError

   メタデータまたはファイル構造が不正です. :py:exc:`PBasexArtifactError` のサブクラスです.


.. py:exception:: pypbasex.errors.PBasexArtifactIntegrityError

   必要ファイルの欠落, ダイジェストの不一致, 配列形状または型の不一致です. :py:exc:`PBasexArtifactError` のサブクラスです.


.. py:exception:: pypbasex.errors.PBasexArtifactVersionError

   保存形式の版がパッケージと互換性を持ちません. :py:exc:`PBasexArtifactError` のサブクラスです.
