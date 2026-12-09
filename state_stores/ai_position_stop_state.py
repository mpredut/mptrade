"""1:1 SSOT store owner for ``ai_position_stop_state.json`` (the stop the AI executor named for each held position)."""
from __future__ import annotations

from cachepaths import AI_POSITION_STOP_STATE_FILENAME

from .base import StateStoreBase


class AiPositionStopStateStore(StateStoreBase):
    """Exclusive 1:1 owner of ``ai_position_stop_state.json``: a ``{"<venue>:<symbol>": stop}`` map (``update_locked``)."""

    FILENAME = AI_POSITION_STOP_STATE_FILENAME
    SUBDOMAIN = "orders"
