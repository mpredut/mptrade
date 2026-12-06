"""1:1 SSOT store owner for ``vexecutor_state.json``."""
from __future__ import annotations

import os
from typing import Any

from botcore import FileLock
from cachepaths import VEXECUTOR_STATE_FILENAME, resolve_statedb_filepath, state_path

from .base import StateStoreBase


class VexecutorStateStore(StateStoreBase):
    """Exclusive 1:1 owner for reading and locked-persisting ``vexecutor_state.json``."""

    FILENAME = VEXECUTOR_STATE_FILENAME
    SUBDOMAIN = "bots"

    @classmethod
    def default_path(cls) -> str:
        """Return default canonical path for ``vexecutor_state.json``."""
        return str(resolve_statedb_filepath(state_path(cls.FILENAME), migrate=True))

    @classmethod
    def load_state(cls, path: str) -> dict[str, Any]:
        """Load ``vexecutor_state.json`` under ``FileLock``, failing closed on corruption."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with FileLock(f"{path}.lock"):
            data = cls.load_state_file(path, default_factory=dict, fail_closed=True, label="VExecutor", root_type=dict)
            return data if isinstance(data, dict) else {}

    @classmethod
    def save_state(cls, value: dict[str, Any], path: str) -> None:
        """Persist ``vexecutor_state.json`` atomically under ``FileLock``."""
        with FileLock(f"{path}.lock"):
            cls.save_state_file(path, value, indent=None, sort_keys=True, separators=(",", ":"), skip_if_unchanged=True)
