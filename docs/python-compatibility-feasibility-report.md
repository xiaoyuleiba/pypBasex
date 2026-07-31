# pypBasex Python 版本兼容性可行性报告

**目标范围**: Python 3.9.x – 3.14.x  
**当前基线**: Python >=3.14  
**审查日期**: 2026-07-31  
**项目版本**: 0.1.0

---

## 目录

1. [总体结论](#1-总体结论)
2. [当前项目概况](#2-当前项目概况)
3. [各 Python 版本兼容性矩阵](#3-各-python-版本兼容性矩阵)
4. [语法/语言特性阻断点分析](#4-语法语言特性阻断点分析)
5. [依赖兼容性分析](#5-依赖兼容性分析)
6. [逐版本的改造工作量估算](#6-逐版本的改造工作量估算)
7. [推荐方案](#7-推荐方案)
8. [附录: 代码审查中发现的问题](#8-附录-代码审查中发现的问题)

---

## 1. 总体结论

| Python 版本 | 可行性 | 改造难度 | 关键阻断点 |
|---|---|---|---|
| **3.14.x** | ✅ 当前基线，0 改造 | 无 | — |
| **3.13.x** | ✅ 零改造 | 无 | — |
| **3.12.x** | ✅ 零改造 | 无 | — |
| **3.11.x** | ✅ 零改造 | 无 | — |
| **3.10.x** | ✅ 轻微改造 | 低 | 降低依赖版本下限 |
| **3.9.x** | ⚠️ 需要中等改造 | 中 | PEP 604 联合类型语法 + `@dataclass(slots=True)` + 依赖降级 |

**核心发现**: 该代码库实际**未使用任何 Python 3.11+ 独有特性**。代码的 `requires-python = ">=3.14"` 约束来自依赖版本下限 (`numpy>=2.4`, `scipy>=1.17`)，而非代码本身的语法要求。代码在语法层面与 **Python 3.10 完全兼容**。

---

## 2. 当前项目概况

### 2.1 项目结构

```
src/pypbasex/          — 14 个源文件，约 2600 行 Python
tests/                 — 17 个测试文件，560 个测试（全部通过）
benchmarks/            — 2 个性能基准测试
```

### 2.2 当前版本配置

```toml
# pyproject.toml
requires-python = ">=3.14"
dependencies = [
    "numpy>=2.4",
    "scipy>=1.17",
]

[tool.ruff]
target-version = "py314"
```

### 2.3 依赖清单

| 依赖 | 当前版本 (uv.lock) | 声明范围 | 最低 Python 要求 |
|---|---|---|---|
| `numpy` | 2.5.1 | `>=2.4` | >=3.10 (2.x 系列) |
| `scipy` | (1.17+) | `>=1.17` | >=3.10 |
| `joblib` | 1.5.3 | `>=1.4` (可选) | >=3.9 |
| `pytest` | (dev) | — | >=3.9 |
| `ruff` | (dev) | — | >=3.9 |

---

## 3. 各 Python 版本兼容性矩阵

### 3.1 代码语法兼容性

| 语言特性 | 3.9 | 3.10 | 3.11 | 3.12 | 3.13 | 3.14 | 使用量 |
|---|---|---|---|---|---|---|---|
| `from __future__ import annotations` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 14/14 文件 |
| `X \| Y` 联合类型语法 (PEP 604) | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ | ~75 处 |
| `@dataclass(slots=True)` | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ | 5 个类 |
| `typing.TypeAlias` | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ | 2 处 |
| `Literal["auto"] \| bool` (运行时) | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ | 1 处 |
| `dict[X, Y]` / `list[X]` 泛型注解 | ✅¹ | ✅ | ✅ | ✅ | ✅ | ✅ | ~15 处 |
| `np.trapezoid` (NumPy 2.0+) | ✅² | ✅² | ✅² | ✅² | ✅² | ✅² | 1 处 |

> ¹ 仅在注解上下文中使用（有 `from __future__ import annotations`），非运行时求值。  
> ² 此函数随 NumPy 版本变化，非 Python 版本问题。

### 3.2 依赖可用性

| Python 版本 | numpy>=2.4 | scipy>=1.17 | 推荐 numpy 版本 | 推荐 scipy 版本 |
|---|---|---|---|---|
| 3.9 | ❌ 无 wheel | ❌ 无 wheel | `>=1.24, <2.1` | `>=1.8, <1.12` |
| 3.10 | ✅ | ✅ (需验证) | `>=2.0` | `>=1.11` |
| 3.11 | ✅ | ✅ | `>=2.0` | `>=1.11` |
| 3.12 | ✅ | ✅ | `>=2.0` | `>=1.12` |
| 3.13 | ✅ | ✅ | `>=2.1` | `>=1.14` |
| 3.14 | ✅ (当前基线) | ✅ (当前基线) | `>=2.4` | `>=1.17` |

---

## 4. 语法/语言特性阻断点分析

### 4.1 PEP 604 `X | Y` 联合类型语法 (~75 处)

**阻断等级**: 🔴 严重 — Python 3.9 完全不可用

**说明**: Python 3.10 (PEP 604) 引入了 `int | None` 形式的联合类型语法，替代 `Optional[int]` / `Union[int, None]`。由于这是一个**语法级别**的改变，在 Python 3.9 中即使使用了 `from __future__ import annotations`，解析器仍会报 `SyntaxError`。

**涉及文件**（全部 14 个源文件）:
- `basis.py`: `Sequence[int] | None`, `NDArray[np.floating]`
- `solver.py`: `ArrayLike | None`, `np.dtype[np.float32] | np.dtype[np.float64]`
- `basis_model.py`: `str | None`, `int | None`, `PolarSamplingGrid | CartesianSamplingGrid | None` 等
- `model.py`: `_ConstructionToken | None`, `NDArray[np.bool_] | None` 等
- `result.py`: `NDArray[np.floating] | None` (×4)
- `geometry.py`: `Sequence[Real] | None`, `int | None`
- `_progress.py`: `Literal["auto"] | bool`, `BaseException | None` 等
- `forward.py`: `ProgressAdvance | None`
- `_validation.py`: `np.dtype[np.float32] | np.dtype[np.float64]`
- `_artifact_io.py`: `str | None`
- `sampling.py`: `np.dtype[np.float32] | np.dtype[np.float64]`

**修复方案（针对 3.9）**:
```python
# 之前 (3.10+)
def foo(x: int | None) -> str | None: ...

# 之后 (3.9 兼容)
from __future__ import annotations
from typing import Optional, Union
def foo(x: Optional[int]) -> Optional[str]: ...
# 或保留字符串注解 + typing.Union
```

### 4.2 `@dataclass(slots=True)` (5 个数据类)

**阻断等级**: 🔴 严重 — Python 3.9 完全不可用

**说明**: `dataclasses.dataclass` 的 `slots=True` 参数在 Python 3.10 (bpo-42269) 中添加。在 3.9 中使用会引发 `TypeError: dataclass() got an unexpected keyword argument 'slots'`。

**涉及的类**:
1. `SVDFactors` — [solver.py:25](src/pypbasex/solver.py#L25)
2. `PBasexResult` — [result.py:45](src/pypbasex/result.py#L45)
3. `DetectorGeometry` — [geometry.py:22](src/pypbasex/geometry.py#L22)
4. `PolarSamplingGrid` — [geometry.py:91](src/pypbasex/geometry.py#L91)
5. `CartesianSamplingGrid` — [sampling.py:57](src/pypbasex/sampling.py#L57)

**修复方案（针对 3.9）**:
```python
# 之前 (3.10+)
@dataclass(frozen=True, slots=True)
class SVDFactors:
    ...

# 之后 (3.9 兼容 — 手动定义 __slots__)
@dataclass(frozen=True)
class SVDFactors:
    __slots__ = ("u", "s", "vh", "weights")
    ...
```

**⚠️ 权衡**: 手动 `__slots__` 失去自动生成、`@dataclass(slots=True)` 的内存优化等效但代码更冗长。需注意 `frozen=True` 与手动 `__slots__` 的继承行为。

### 4.3 `typing.TypeAlias` (2 处)

**阻断等级**: 🟡 中等 — Python 3.9 不可用，可用 `typing_extensions` 替代

**涉及文件**:
- [forward.py:18](src/pypbasex/forward.py#L18): `ProgressAdvance: TypeAlias = Callable[[int], None]`
- [_progress.py:12-13](src/pypbasex/_progress.py#L12-L13):
  ```python
  ProgressSetting: TypeAlias = Literal["auto"] | bool
  ProgressOperation: TypeAlias = Literal["prepare", "factorize", "transform", "project"]
  ```

**修复方案（针对 3.9）**:
```python
import sys
if sys.version_info >= (3, 10):
    from typing import TypeAlias
else:
    from typing_extensions import TypeAlias
```

### 4.4 运行时 `X | Y` 表达式 (1 处关键)

**阻断等级**: 🟡 中等 — 运行时求值 `Literal["auto"] | bool` 在 Python 3.9 中引发 `TypeError`

**涉及位置**: [_progress.py:12](src/pypbasex/_progress.py#L12)
```python
ProgressSetting: TypeAlias = Literal["auto"] | bool
```

即使移除 `TypeAlias`，`Literal["auto"] | bool` 作为运行时表达式在 Python 3.9 中也会失败（`type.__or__` 在 3.10+ 才定义）。

**修复方案**:
```python
ProgressSetting = Union[Literal["auto"], bool]
```

### 4.5 `np.trapezoid` (1 处)

**阻断等级**: 🟢 轻微 — 仅当 NumPy 降级到 <2.0 时需处理

**涉及位置**: [projection.py:114](src/pypbasex/projection.py#L114)
```python
np.trapezoid(gaussian * angular, x=line_of_sight)
```

`numpy.trapezoid` 在 NumPy 2.0 引入，替代 `numpy.trapz`。如果用 `numpy<2.0`（Python 3.9 所需），需要回退到 `np.trapz`。

**修复方案**:
```python
try:
    trapezoid = np.trapezoid  # NumPy 2.0+
except AttributeError:
    trapezoid = np.trapz      # NumPy <2.0
```

---

## 5. 依赖兼容性分析

### 5.1 numpy

| NumPy 版本 | Python 兼容 | 说明 |
|---|---|---|
| 2.4.x–2.5.x | 3.10–3.14 | 当前锁定版本 |
| 2.0.x–2.3.x | 3.9–3.12/3.13 | 支持向下到 3.9/3.10 |
| 1.24.x–1.26.x | 3.9–3.11/3.12 | Python 3.9 需要 |

**API 差异**:
- `np.trapezoid` (2.0+) vs `np.trapz` (<2.0) — 需要兼容层
- `np.lib.format.open_memmap` — 所有版本可用
- 类型注解 `NDArray`, `ArrayLike` — `numpy.typing` 在 1.20+ 可用

### 5.2 scipy

| SciPy 版本 | Python 兼容 | 说明 |
|---|---|---|
| 1.17.x | 3.10–3.14 | 当前锁定版本 |
| 1.11.x–1.16.x | 3.10–3.14 | 3.10+ 可用 |
| 1.8.x–1.10.x | 3.9–3.11/3.12 | Python 3.9 可用 |

**API 差异**:
- `scipy.sparse.csr_array` (1.8+) — 3.9 兼容，最低需要 SciPy 1.8
- `scipy.sparse.save_npz/load_npz` — 所有版本可用
- `scipy.special.eval_legendre` — 所有版本可用
- `scipy.linalg.svd` — 所有版本可用
- `scipy.ndimage.map_coordinates` — 所有版本可用

### 5.3 joblib (可选依赖)

joblib 1.4+ 支持 Python >=3.9。无兼容性问题。

---

## 6. 逐版本的改造工作量估算

### 6.1 支持 Python 3.13.x（零改造）

**改造项**: 无代码改动  
**依赖调整**:
```toml
requires-python = ">=3.13"
dependencies = ["numpy>=2.4", "scipy>=1.17"]  # 保持不变
```
**工作量**: 0 小时 — 仅修改 `pyproject.toml` 一处数值 + CI 矩阵加 3.13

### 6.2 支持 Python 3.12.x（零改造）

**改造项**: 同 3.13，无代码改动  
**依赖调整**:
```toml
requires-python = ">=3.12"
dependencies = ["numpy>=2.4", "scipy>=1.17"]  # 保持不变
```
**工作量**: 0 小时

### 6.3 支持 Python 3.11.x（零改造）

**改造项**: 同 3.12，无代码改动  
**工作量**: 0 小时

### 6.4 支持 Python 3.10.x（轻微改造）

**代码改动**: 无（语法完全兼容）  
**依赖调整**:
```toml
requires-python = ">=3.10"
dependencies = [
    "numpy>=2.0",    # numpy 2.x 支持 3.10+，需验证 >=2.0 是否满足全部 API
    "scipy>=1.11",   # scipy 1.11 支持 3.10+
]
```
**潜在风险**:
- numpy 2.0 的 API 与 2.4 有差异（主要是新增功能），需确认现有代码未使用 2.1+ 新增的 API
- `ruff target-version` 改为 `py310`

**测试验证**: 在 Python 3.10 环境运行全部 560 个测试  
**工作量**: ~2-4 小时（主要是 CI 和依赖测试）

### 6.5 支持 Python 3.9.x（中等改造）

**代码改动清单**:

| 文件 | 改动类型 | 改动量 |
|---|---|---|
| 全部 14 个 `.py` 文件 | `X \| Y` → `Union[X, Y]` / `Optional[X]` | ~75 行 |
| `solver.py`, `result.py`, `geometry.py`, `sampling.py` | `@dataclass(slots=True)` → 手动 `__slots__` | 5 个类 |
| `forward.py`, `_progress.py` | `TypeAlias` → `typing_extensions.TypeAlias` | 2 行 |
| `_progress.py` | `Literal["auto"] \| bool` → `Union[Literal["auto"], bool]` | 1 行 |
| `projection.py` | `np.trapezoid` → 兼容层 | 3 行 |
| `pyproject.toml` | 版本约束调整 | 5 行 |

**依赖调整**:
```toml
requires-python = ">=3.9"
dependencies = [
    "numpy>=1.24,<2.1 ; python_version == '3.9'",
    "numpy>=2.0 ; python_version >= '3.10'",
    "scipy>=1.8,<1.12 ; python_version == '3.9'",
    "scipy>=1.11 ; python_version >= '3.10'",
]
```

**工作量**: ~1-2 天（含代码修改 + 兼容性测试 + CI 矩阵）

### 6.6 统一方案：支持 Python 3.9–3.14

**推荐依赖策略**:
```toml
requires-python = ">=3.9"
dependencies = [
    "numpy>=1.24",
    "scipy>=1.8",
    "typing_extensions>=4.0 ; python_version < '3.10'",
]
```

**改造清单**: 综合以上 6.5 节的所有改动，外加：

1. **CI 矩阵**: 至少覆盖 3.9, 3.10, 3.12, 3.14 (覆盖最低、关键边界、最新)
2. **ruff 配置**: `target-version = "py39"` 或通过 CI 动态设置
3. **兼容层模块**: 建议新增 `src/pypbasex/_compat.py` 集中管理版本适配

**总工作量估算**: ~2-3 天

---

## 7. 推荐方案

### 🏆 推荐: 方案 B — 支持 Python 3.10–3.14

**理由**:
1. **零代码改动** — 项目语法已与 Python 3.10 完全兼容
2. **覆盖绝大多数用户** — Python 3.9 已于 2025 年 10 月 EOL，3.10 是最早的仍有活跃支持的版本
3. **依赖可用** — numpy 2.x、scipy 1.11+ 均完整支持 3.10+
4. **维护成本最低** — 不需要条件分支或兼容层

**改动**:
```toml
# pyproject.toml
requires-python = ">=3.10"
dependencies = [
    "numpy>=2.0",
    "scipy>=1.11",
]

[tool.ruff]
target-version = "py310"
```

**工作量**: ~2 小时（配置修改 + CI 验证）

### 备选: 方案 A — 支持 Python 3.9–3.14

如果确实需要 Python 3.9 支持（例如下游用户使用旧版科学计算发行版），采用上述 6.6 节的完整改造方案。

### 不推荐: 方案 C — 维持现状 (>=3.14)

`requires-python = ">=3.14"` 不必要地限制了用户群。项目未使用任何 Python 3.11+ 独有特性，建议至少放宽到 `>=3.10`。

---

## 8. 附录: 代码审查中发现的问题

### 8.1 🐛 Bug: `except` 语句语法错误

**文件**: [_progress.py:47](src/pypbasex/_progress.py#L47)

```python
# 当前代码（有问题）
try:
    interactive = bool(resolved_stream.isatty())
except AttributeError, OSError:
    interactive = False
```

**问题**: `except AttributeError, OSError:` 在 Python 3 中解释为「捕获 `AttributeError` 并将异常对象绑定到变量 `OSError`」（即等效于 `except AttributeError as OSError:`）。这会**遮蔽内置的 `OSError` 类**，并且不会捕获 `OSError`。

**正确写法**:
```python
except (AttributeError, OSError):
    interactive = False
```

**影响**: 当 `isatty()` 调用因非 `AttributeError` 的原因抛出 `OSError` 时（例如设备 I/O 错误），此异常不会被捕获且会向上传播。在实际使用中 `isatty()` 抛出 `OSError` 的概率较低，因此 560 个测试未暴露此问题。

**适用版本**: 此 bug 在所有 Python 3.x 版本中行为一致，与版本兼容性无关。

### 8.2 ℹ️ `requires-python = ">=3.14"` 过于严格

项目代码未使用任何 Python 3.11+ 独有特性（如 `match/case`、`ExceptionGroup`、`Self` 类型、改进的 f-string 等）。约束来源于依赖版本号而非代码语法需求。建议按推荐方案放宽。

### 8.3 ℹ️ 无类型检查器配置

项目中未配置 mypy/pyright，建议在放宽版本兼容性的同时添加静态类型检查，以确保 `Union`/`Optional` 替代 `X | Y` 后的类型注解正确性。

---

> **总结**: pypBasex 的代码质量高、测试覆盖充分（560 个测试全部通过）。语法层面与 Python 3.10 完全兼容，向后兼容到 3.9 只需要中等量的、机械化的类型注解转换和 dataclass 调整。最大的改造挑战不在代码层面，而在依赖版本的管理策略。
