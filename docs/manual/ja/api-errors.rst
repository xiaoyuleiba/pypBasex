例外
====

.. py:exception:: pypbasex.errors.PBasexBasisNotPreparedError

   未準備または未読み込みの基底に対して分解または保存を実行したときに送出されます。``RuntimeError`` のサブクラスです。

.. py:exception:: pypbasex.errors.PBasexArtifactError

   保存済み基底およびモデルの検証失敗の基底クラス（``RuntimeError`` のサブクラス）。この例外を捕捉することで、以下の三つの具体的な検証エラーを一括処理できます。

.. py:exception:: pypbasex.errors.PBasexArtifactFormatError

   保存済みのメタデータ、ディレクトリ構造、配列形状、またはデータ型が期待される形式に一致しない場合に送出されます。:py:exc:`PBasexArtifactError` のサブクラスです。

.. py:exception:: pypbasex.errors.PBasexArtifactIntegrityError

   保存データが不完全・破損している場合、または完全性検証に失敗した場合に送出されます。:py:exc:`PBasexArtifactError` のサブクラスです。

.. py:exception:: pypbasex.errors.PBasexArtifactVersionError

   保存データの形式バージョンがインストール済みの pypBasex と非互換である場合に送出されます。:py:exc:`PBasexArtifactError` のサブクラスです。
