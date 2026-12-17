API リファレンス
================

本章では, トップレベルで公開されるすべてのクラスとその公開メンバー, 公開例外,
および低水準の数値計算モジュールを収録します. 一連の解析手順は
:doc:`analyze-data` をご覧ください. 文字列 ``pypbasex.__version__`` は
インストールされているパッケージのバージョンを表します.

VS Code で Python 言語サーバーを有効にし, pypBasex のクラス名や関数名に
カーソルを合わせると, シグネチャと docstring を確認できます. docstring
には引数, 戻り値, 単位や配列の軸順序などの数値計算上の規約を記載しています.

.. py:data:: pypbasex.__version__
   :type: str

.. toctree::
   :maxdepth: 1

   api-basis
   api-model
   api-result
   api-errors
   api-modules
