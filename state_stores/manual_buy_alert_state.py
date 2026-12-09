"""1:1 SSOT store owner for ``manual_buy_alert_state.json`` (last buy-back alert sent per SELL-only position)."""
from __future__ import annotations

from cachepaths import MANUAL_BUY_ALERT_STATE_FILENAME

from .base import StateStoreBase


class ManualBuyAlertStateStore(StateStoreBase):
    """Exclusive 1:1 owner of ``manual_buy_alert_state.json``: a ``{"<venue>:<symbol>": alert}`` map (``update_locked``)."""

    FILENAME = MANUAL_BUY_ALERT_STATE_FILENAME
    SUBDOMAIN = "orders"
