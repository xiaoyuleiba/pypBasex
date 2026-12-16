异常
====

.. py:exception:: pypbasex.errors.PBasexBasisNotPreparedError

   基组尚未准备或从磁盘载入, 不能分解或保存. 继承自 ``RuntimeError``.


.. py:exception:: pypbasex.errors.PBasexArtifactError

   工件校验异常的基类, 继承自 ``RuntimeError``. 捕获它可统一处理下面三类错误.


.. py:exception:: pypbasex.errors.PBasexArtifactFormatError

   元数据或文件结构不合法. 继承自 :py:exc:`PBasexArtifactError`.


.. py:exception:: pypbasex.errors.PBasexArtifactIntegrityError

   必需文件缺失, 摘要不符, 或数组形状, 数据类型不符. 继承自 :py:exc:`PBasexArtifactError`.


.. py:exception:: pypbasex.errors.PBasexArtifactVersionError

   工件格式版本与软件不兼容. 继承自 :py:exc:`PBasexArtifactError`.
