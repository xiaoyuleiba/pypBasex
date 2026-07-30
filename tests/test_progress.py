"""Unit tests for progress mode validation and environment selection."""

import builtins

import pytest

from pypbasex._progress import _progress_enabled, _validate_progress


@pytest.mark.parametrize("value", ["auto", True, False])
def test_validate_progress_accepts_supported_values(value: object) -> None:
    assert _validate_progress(value) == value


@pytest.mark.parametrize("value", ["always", "never", "AUTO"])
def test_validate_progress_rejects_other_strings(value: str) -> None:
    with pytest.raises(ValueError, match="progress"):
        _validate_progress(value)


@pytest.mark.parametrize("value", [None, 1, 0, object()])
def test_validate_progress_rejects_other_types(value: object) -> None:
    with pytest.raises(TypeError, match="progress"):
        _validate_progress(value)


class _Stream:
    def __init__(self, interactive: bool) -> None:
        self.interactive = interactive

    def isatty(self) -> bool:
        return self.interactive


def test_auto_progress_uses_terminal_interactivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(builtins, "get_ipython", raising=False)
    assert _progress_enabled("auto", stream=_Stream(True))
    assert not _progress_enabled("auto", stream=_Stream(False))


def test_auto_progress_detects_jupyter_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shell_type = type("ZMQInteractiveShell", (), {})
    monkeypatch.setattr(
        builtins,
        "get_ipython",
        lambda: shell_type(),
        raising=False,
    )
    assert _progress_enabled("auto", stream=_Stream(False))


def test_boolean_progress_overrides_interactivity() -> None:
    assert _progress_enabled(True, stream=_Stream(False))
    assert not _progress_enabled(False, stream=_Stream(True))
