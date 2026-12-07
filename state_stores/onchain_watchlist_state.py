"""1:1 SSOT store owner for ``onchain_watchlist_state.json`` (Bitcoin on-chain whale & CEX watchlist)."""
from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional

from cachepaths import ONCHAIN_WATCHLIST_STATE_FILENAME
from state_io import read_json_dict

from .base import StateStoreBase


class OnchainWatchlistStateStore(StateStoreBase):
    """Exclusive 1:1 owner for reading and locked-updating ``onchain_watchlist_state.json``."""

    FILENAME = ONCHAIN_WATCHLIST_STATE_FILENAME
    SUBDOMAIN = "system"
    STORAGE_ROOT = "statedb"

    @classmethod
    def read_watchlist_doc(cls, path: str) -> Dict[str, Any]:
        """Passive read-only loader (``repair_files=False``)."""
        if not path:
            return {}
        raw = read_json_dict(path, default=None, recover_previous=True, repair_files=False)
        return raw if isinstance(raw, dict) else {}

    @classmethod
    def upsert_entries(
        cls,
        path: str,
        entries: Mapping[str, Mapping[str, Any]],
        *,
        updated_utc: str,
    ) -> Dict[str, Any]:
        """Cross-process locked read-modify-write upsert for watchlist addresses."""
        if not path:
            return {}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with cls.generation_lock(path):
            cur = read_json_dict(path, default={}, recover_previous=True, repair_files=True)
            addrs = dict(cur.get("addresses", {})) if isinstance(cur, dict) and isinstance(cur.get("addresses"), dict) else {}
            for addr, spec in entries.items():
                if addr and isinstance(spec, Mapping):
                    addrs[str(addr).strip()] = dict(spec)
            doc: Dict[str, Any] = {"updated_utc": updated_utc, "addresses": addrs}
            cls.save_state_file(path, doc, indent=2)
            return doc
