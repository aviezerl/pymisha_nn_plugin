"""Deprecated: ``install(pm)`` no longer changes pymisha."""

from __future__ import annotations

import warnings
from typing import Any


def install(pm: Any) -> Any:
    """Deprecated no-op kept for old scripts. Model virtual tracks now use pymisha's public
    model and function sources (``pm.gvtrack_create``); nothing needs installing."""
    warnings.warn(
        "pymisha_nn.install(pm) is deprecated and does nothing: model virtual tracks are "
        "created with pm.gvtrack_create(name, runner, head=...) or "
        "pymisha_nn.gvtrack_create_model(...). Remove the call.",
        DeprecationWarning,
        stacklevel=2,
    )
    return pm
