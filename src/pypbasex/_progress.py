"""Jupyter-friendly progress reporting for long-running public operations."""

from __future__ import annotations

import builtins
import sys
from typing import Literal, TypeAlias

ProgressSetting: TypeAlias = Literal["auto"] | bool


def _validate_progress(value: object) -> ProgressSetting:
    if type(value) is bool:
        return value
    if isinstance(value, str):
        if value == "auto":
            return value
        raise ValueError("progress must be 'auto', True, or False")
    raise TypeError("progress must be 'auto' or a Boolean")


def _in_jupyter_kernel() -> bool:
    get_ipython = getattr(builtins, "get_ipython", None)
    if get_ipython is None:
        return False
    try:
        shell = get_ipython()
    except Exception:
        return False
    return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"


def _progress_enabled(
    setting: ProgressSetting,
    *,
    stream: object | None = None,
) -> bool:
    if type(setting) is bool:
        return setting
    resolved_stream = sys.stderr if stream is None else stream
    try:
        interactive = bool(resolved_stream.isatty())
    except AttributeError, OSError:
        interactive = False
    return _in_jupyter_kernel() or interactive
