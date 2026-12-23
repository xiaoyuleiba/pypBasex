例外
====

.. py:exception:: pypbasex.errors.PBasexBasisNotPreparedError

   未準備または未読み込みの基底に対して分解または保存を実行したときに送出されます。``RuntimeError`` のサブクラスです。

.. py:exception:: pypbasex.errors.PBasexArtifactError

   保存済み基底およびモデルの検証エラーの基底クラス（``RuntimeError`` のサブクラス）。この例外を捕捉することで、以下の三つの検証エラーを一括処理できます。

.. py:exception:: pypbasex.errors.PBasexArtifactFormatError

   保存済みのメタデータ、ディレクトリ構造、配列形状、またはデータ型が形式仕様に適合しない場合に送出されます。:py:exc:`PBasexArtifactError` のサブクラスです。

.. py:exception:: pypbasex.errors.PBasexArtifactIntegrityError

   必須ファイルの欠落、SHA-256 ダイジェストの不一致、または必須パスがシンボリックリンクである場合に送出されます。:py:exc:`PBasexArtifactError` のサブクラスです。

.. py:exception:: pypbasex.errors.PBasexArtifactVersionError

   保存データの形式バージョンがインストール済みの pypBasex と非互換である場合に送出されます。:py:exc:`PBasexArtifactError` のサブクラスです。
