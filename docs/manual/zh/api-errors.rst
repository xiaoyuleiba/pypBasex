异常
====

.. py:exception:: pypbasex.errors.PBasexBasisNotPreparedError

   对尚未准备或载入的基组执行分解或保存时抛出，继承自 ``RuntimeError``。

.. py:exception:: pypbasex.errors.PBasexArtifactError

   已保存基组与模型校验失败的基类（继承自 ``RuntimeError``）。捕获该异常可统一处理下列三种具体校验错误。

.. py:exception:: pypbasex.errors.PBasexArtifactFormatError

   当保存的元数据、目录结构、数组形状或数据类型不符合预期格式时抛出，继承自 :py:exc:`PBasexArtifactError`。

.. py:exception:: pypbasex.errors.PBasexArtifactIntegrityError

   当已保存的数据不完整、受损或未通过完整性校验时抛出，继承自 :py:exc:`PBasexArtifactError`。

.. py:exception:: pypbasex.errors.PBasexArtifactVersionError

   当已保存数据使用的存储版本与当前安装的 pypBasex 不兼容时抛出，继承自 :py:exc:`PBasexArtifactError`。
