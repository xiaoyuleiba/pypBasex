"""Pickle state for frozen, slotted result data."""

from dataclasses import MISSING, fields

import numpy as np


def _restore_fields(instance, state):
    """Restore read-only arrays and fill fields added after the 2.0.1 layout."""
    for i, f in enumerate(fields(instance)):
        value = state[i] if i < len(state) else f.default
        if value is MISSING:
            raise ValueError(f"missing required field {f.name}")
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
        object.__setattr__(instance, f.name, value)


def readonly_state(cls):
    """Install after dataclass, which overwrites __setstate__ on Python 3.10."""
    cls.__setstate__ = _restore_fields
    return cls
