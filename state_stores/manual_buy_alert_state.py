"""1:1 SSOT store owner for ``manual_buy_alert_state.json`` (last buy-back alert sent per SELL-only position)."""
from __future__ import annotations

import os
from typing import Any, Callable

from cachepaths import MANUAL_BUY_ALERT_STATE_FILENAME

from .base import StateStoreBase


class ManualBuyAlertStateStore(StateStoreBase):
    """Exclusive 1:1 owner for reading and locked-updating ``manual_buy_alert_state.json``."""

    FILENAME = MANUAL_BUY_ALERT_STATE_FILENAME
    SUBDOMAIN = "orders"

    @classmethod
    def update_locked(cls, cachedb_dir: str, mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        """Run ``mutate`` on the ``{"<venue>:<symbol>": alert}`` map under the generation lock and persist the result."""
        path = cls.resolve_path(cachedb_dir)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with cls.generation_lock(path):
            loaded = cls.load_state_file(path, fail_closed=False)
            alerts = dict(loaded) if isinstance(loaded, dict) else {}
            mutate(alerts)
            cls.save_state_file(path, alerts, sort_keys=True, skip_if_unchanged=True)
            return alerts
