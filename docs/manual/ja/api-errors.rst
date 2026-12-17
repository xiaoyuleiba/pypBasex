例外
====

.. py:exception:: pypbasex.errors.PBasexBasisNotPreparedError

   未準備または未読み込みの基底を分解または保存しようとしたときに送出されます. ``RuntimeError`` のサブクラスです.

.. py:exception:: pypbasex.errors.PBasexArtifactError

   保存済み基底およびモデルの検証エラーの基底クラス (``RuntimeError`` のサブクラス). このクラスを捕捉すると, 以下の三つの具体的な検証エラーをまとめて処理できます.

.. py:exception:: pypbasex.errors.PBasexArtifactFormatError

   保存済みのメタデータ, ディレクトリ構造, 配列の形状やデータ型などが
   形式の要件を満たさない場合に送出されます. :py:exc:`PBasexArtifactError`
   のサブクラスです.

.. py:exception:: pypbasex.errors.PBasexArtifactIntegrityError

   必須ファイルが存在しない場合, SHA-256 ダイジェストが一致しない場合,
   または必須パスがシンボリックリンクである場合に送出されます.
   :py:exc:`PBasexArtifactError` のサブクラスです.

.. py:exception:: pypbasex.errors.PBasexArtifactVersionError

   保存データの形式バージョンがインストール済みの pypBasex と互換性を持たない場合に送出されます. :py:exc:`PBasexArtifactError` のサブクラスです.
