"""Pickle state for frozen, slotted result data."""

from dataclasses import MISSING, fields

import numpy as np


def _restore_fields(instance, state):
    """Restore read-only arrays and fill fields added after the 2.0.1 layout."""
    # Old results included a native fit before the slice and omitted beta_0.
    if hasattr(type(instance), "beta_orders") and len(state) in (16, 19):
        state = list(state)
        del state[8]
        if state[7] is not None:
            state[6] = state[2]
            state[7] = np.vstack((np.ones_like(state[0]), state[7]))
    if hasattr(type(instance), "beta_orders") and len(state) in (15, 18):
        state = list(state)
        del state[14]  # Old embedded uncertainty report.
        if len(state) == 14:
            # 2.0.1 predated original, sampled_input, and sliced_polar.
            state.extend((None, None, None))
    if (
        hasattr(type(instance), "beta_cov")
        and state[2] is not None
        and state[2].shape[0] + 1 == state[0].shape[0]
    ):
        state = list(state)
        state[2] = np.pad(state[2], ((1, 0), (0, 0)))
        state[3] = np.pad(state[3], ((1, 0), (1, 0), (0, 0)))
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
