"""1:1 SSOT store owner for ``monitororder_state.json`` (persistent drift/anti-churn/passive state)."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from cachepaths import MONITORORDER_STATE_FILENAME, resolve_statedb_filepath, state_path

from .base import StateStoreBase


class MonitororderStateStore(StateStoreBase):
    """Exclusive 1:1 owner for reading and atomically persisting ``monitororder_state.json``."""

    FILENAME = MONITORORDER_STATE_FILENAME
    SUBDOMAIN = "orders"
    STORAGE_ROOT = "statedb"

    @classmethod
    def default_path(cls) -> str:
        """Return default canonical path for ``monitororder_state.json`` under ``statedb/orders``."""
        return str(resolve_statedb_filepath(state_path(cls.FILENAME), migrate=False))

    @classmethod
    def load_state(cls, path: Optional[str] = None) -> dict[str, Any]:
        """Read ``monitororder_state.json`` with ``.previous`` recovery; returns ``{}`` when absent."""
        target = path or cls.default_path()
        data = cls.read_file_dict(target, default={}, recover_previous=True)
        return data if isinstance(data, dict) else {}

    @classmethod
    def save_state(cls, payload: Mapping[str, Any], path: Optional[str] = None) -> bool:
        """Atomically persist ``monitororder_state.json``, skipping disk writes when unchanged."""
        if not isinstance(payload, Mapping):
            return False
        target = path or cls.default_path()
        cls.save_state_file(
            target,
            dict(payload),
            indent=None,
            sort_keys=True,
            separators=(",", ":"),
            skip_if_unchanged=True,
        )
        return True
