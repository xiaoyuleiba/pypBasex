异常
====

.. py:exception:: pypbasex.errors.PBasexBasisNotPreparedError

   对尚未准备或载入的基组执行分解或保存时抛出，继承自 ``RuntimeError``。

.. py:exception:: pypbasex.errors.PBasexArtifactError

   已保存基组与模型校验异常的基类（继承自 ``RuntimeError``）。捕获该异常可统一处理下列三种具体校验错误。

.. py:exception:: pypbasex.errors.PBasexArtifactFormatError

   当保存目录的元数据、目录结构、数组形状或数据类型不符合格式规范时抛出，继承自 :py:exc:`PBasexArtifactError`。

.. py:exception:: pypbasex.errors.PBasexArtifactIntegrityError

   当必需文件缺失、SHA-256 摘要校验失败或必需路径为符号链接时抛出，继承自 :py:exc:`PBasexArtifactError`。

.. py:exception:: pypbasex.errors.PBasexArtifactVersionError

   当保存目录的存储格式版本与当前安装的 pypBasex 不兼容时抛出，继承自 :py:exc:`PBasexArtifactError`。
