"""Cross-venue clientOrderId process-lineage, bot-prefix, actor-attribution, and venue-CID SSOT."""

from dataclasses import dataclass
import hashlib
import importlib
import itertools
import math
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Iterable, Optional, Union

from botcore import (
    _first_mapped,
    clean_order_id,
    clean_scalar_str,
    clean_upper_scalar,
    extract_order_id,
    safe_nonneg_int,
    sanitize_identifier,
)
from cachepaths import clean_symbol_key, normalize_venue_name
from instrument_registry import canonical_display_symbol
from .ohlc_utils import ProviderError

CLIENT_ORDER_ID_MAX_LEN = 36

_PROCESS_NAME_OVERRIDES = {
    "tradeall": "TA",
    "trade": "T",
    "trade2": "T2",
    "trade3": "T3",
    "trade4": "T4",
    "trade5": "T5",
    "rtrade": "RT",
    "monitortrades": "MT",
    "monitororder": "MO",
    "market_alerts": "MA",
    "watchdogfor_cacheandconfig": "CW",
    "server": "SRV",
    "spot_dca": "SD",
    "trailing_stop": "SD",
    "assetguardian": "AG",
    "vexecutor": "VX",
    "vexecutor_rise": "VR",
}

MANUAL_CID_PREFIXES: tuple[str, ...] = ("and_", "ios_", "web_", "x-", "electron_")
_GENERIC_CID_TOKENS = frozenset({"OR", "MAINTHREAD", "WORKER", "BOT", "ORDER", "RETRY", "OUTBOX"})
_CLIENT_ORDER_ID_KEYS = ("clientOrderId", "client_order_id", "cloid", "cl_ord_id", "userref")

# Declarative SSOT table: (prefix, owner_name, telemetry_module, match_mode).
# - "token": matches token-bounded CIDs ("<pfx>_..." or exact "<pfx>").
# - "stem": matches stem-prefixed CIDs (e.g. AGS/AGB).
# - "prefix_only": matches "<pfx>_..." CIDs.
BOT_CID_SPEC_TABLE: tuple[tuple[str, Optional[str], Optional[str], str], ...] = (
    ("MO_MN", "manual", "manual", "token"),
    ("MO_TA", "tradeall", "tradeall", "token"),
    ("MO_MT", "monitortrades", "monitortrades", "token"),
    ("MO_RT", "rtrade", "rtrade", "token"),
    ("MO_SD", "spot_dca", "trailing", "token"),
    ("MO_AG", "assetguardian", "assetguardian", "token"),
    ("MO_AI", "ai_executor", None, "token"),
    ("TA_OR", "tradeall", "tradeall", "token"),
    ("MT_OR", "monitortrades", "monitortrades", "token"),
    ("AG_OR", "assetguardian", "assetguardian", "token"),
    ("RT_OR", "rtrade", "rtrade", "token"),
    ("SD_OR", "spot_dca", "trailing", "token"),
    ("MO_OR", "monitororder", "monitororder", "token"),
    ("MN_OR", "manual", "manual", "token"),
    ("AI_OR", "ai_executor", None, "token"),
    ("VX_OR", "vexecutor", "vexecutor", "token"),
    ("VR_OR", "vexecutor_rise", "vexecutor", "token"),
    ("AGS", "assetguardian", "assetguardian", "stem"),
    ("AGB", "assetguardian", "assetguardian", "stem"),
    ("TRL", None, "trailing", "token"),
    ("SRV", "server", None, "token"),
    ("TA", "tradeall", "tradeall", "token"),
    ("TO", None, "tradeall", "token"),
    ("MT", "monitortrades", "monitortrades", "token"),
    ("AG", "assetguardian", "assetguardian", "token"),
    ("RT", "rtrade", "rtrade", "token"),
    ("VX", "vexecutor", "vexecutor", "token"),
    ("VR", "vexecutor_rise", "vexecutor", "token"),
    ("MO", "monitororder", "monitororder", "token"),
    ("TS", None, "trailing", "token"),
    ("SD", "spot_dca", "trailing", "token"),
    ("MN", "manual", "manual", "token"),
    ("OR", "order_retry", None, "token"),
    ("AI", "ai_executor", None, "token"),
    ("CW", "watchdogfor_cacheandconfig", None, "prefix_only"),
    ("MA", "market_alerts", None, "prefix_only"),
    ("T2", "trade2", None, "prefix_only"),
    ("T3", "trade3", None, "prefix_only"),
    ("T4", "trade4", None, "prefix_only"),
    ("T5", "trade5", None, "prefix_only"),
    ("T", "trade", None, "prefix_only"),
)

_SORTED_BOT_CID_SPECS = tuple(sorted(BOT_CID_SPEC_TABLE, key=lambda row: len(row[0]), reverse=True))


KNOWN_BOT_PROCESS_CODES = frozenset(_PROCESS_NAME_OVERRIDES.values()) | frozenset({"MN", "AI"})

REPRICEABLE_BOTS = frozenset({"tradeall", "monitororder", "manual"})

# Bots whose BUYs carry their own hard cash cap (tier allocation, per-episode budget, one lot at a time) and
# may therefore skip the trend-weighted 24h quantity budget (G_QLIMIT1). Every other caller keeps it.
QUANTITY_POLICY_EXEMPT_BUY_BOTS = frozenset({"assetguardian", "rtrade", "vexecutor", "vexecutor_rise"})

# Owners whose fills and resting orders are no reference for the other callers: a short round trip of one lot
# is neither a sale the fleet has yet to buy back nor a buy-back of the fleet's sales (G_PROF), no use of the
# AI's per-symbol risk budget and no bot entry or exit the AI's stop-loss grace and flip cooldown answer to.
# Such an owner still sees every fill in its own profit reference.
ISOLATED_FILL_OWNERS = frozenset({"rtrade"})

# The owner name of the AI executor's orders (client order id prefix ``AI``).
AI_OWNER = "ai_executor"

BOT_PRIORITY_RANKS: dict[str, int] = {
    "rtrade": 10,
    "tradeall": 20,
    "assetguardian": 30,
    "monitortrades": 40,
    "spot_dca": 50,
    "trailing_stop": 50,
    "manual": 60,
    "ai_executor": 70,
}

_CLIENT_ORDER_COUNTER = itertools.count()

VENUE_PROVIDER_SPECS: dict[str, tuple[str, str]] = {
    "binance": ("providers.binance_provider", "BinanceProvider"),
    "hyperliquid": ("providers.hyperliquid_provider", "HyperliquidProvider"),
    "kraken": ("providers.kraken_provider", "KrakenProvider"),
    "t212": ("providers.t212_provider", "T212Provider"),
}


_PROCESS_STEM_SPLIT_RE = re.compile(r"[_\-.]+")
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]")
_CID_TOKEN_SPLIT_RE = re.compile(r"[_-]+")


def _derive_process_name(stem):
    stem = "python" if (stem is None or isinstance(stem, bool)) else (str(stem) or "python")
    key = stem.lower()
    if key in _PROCESS_NAME_OVERRIDES:
        return _PROCESS_NAME_OVERRIDES[key]

    parts = [part for part in _PROCESS_STEM_SPLIT_RE.split(stem) if part]
    if len(parts) > 1:
        return "".join(part[0].upper() for part in parts if part)

    alpha = _NON_ALNUM_RE.sub("", stem)
    return alpha[:6].upper() if alpha else "PY"


def _sanitize_name(value, default="unknown"):
    return sanitize_identifier(value, default=default, sep="_", allow_dots_hyphens=False, strip_chars="_")


def _base36(value):
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    value = safe_nonneg_int(value, default=0)
    if value == 0:
        return "0"
    chars = []
    while value:
        value, rem = divmod(value, 36)
        chars.append(alphabet[rem])
    return "".join(reversed(chars))


PROCESS_NAME = _sanitize_name(
    _derive_process_name(
        os.path.splitext(os.path.basename((sys.argv[0] if sys.argv else "") or "python"))[0] or "python"
    ),
    default="PY",
)


def get_process_name():
    return PROCESS_NAME


def create_client_order_id(process_name=None):
    pname = _sanitize_name(process_name, default=get_process_name()) if process_name else get_process_name()
    tname = _sanitize_name(threading.current_thread().name, default="MainThread")
    prefix = _sanitize_name(f"{pname}_{tname}", default=pname)
    counter = next(_CLIENT_ORDER_COUNTER) % (36 * 36)
    suffix = f"_{_base36(math.trunc(time.time() * 1000))[-8:]}{_base36(counter).zfill(2)}"
    max_prefix_len = CLIENT_ORDER_ID_MAX_LEN - len(suffix)

    if len(prefix) > max_prefix_len:
        prefix = (prefix[:max_prefix_len].rstrip("_-") or pname)[:max_prefix_len].rstrip("_-") or "PY"

    return f"{prefix}{suffix}"


def extract_client_order_id(order: Any, default: Optional[str] = None) -> Optional[str]:
    """Extract and normalize client order ID or user reference from any venue shape."""
    return _first_mapped(order, _CLIENT_ORDER_ID_KEYS, clean_order_id, default)


def record_client_order_id(record: Any) -> Optional[str]:
    """Strictly extract normalized ``record['place_kwargs']['client_order_id']`` from an outbox/claim record."""
    if not isinstance(record, dict):
        return None
    place_kw = record.get("place_kwargs")
    return clean_order_id(place_kw.get("client_order_id")) if isinstance(place_kw, dict) else None


def is_isolated_owner_row(row: Any) -> bool:
    """True for a fill or an open order of an isolated owner (``ISOLATED_FILL_OWNERS``): by the ``owner`` a venue
    adds to its normalized fills, else by the owner its client order id names."""
    return isinstance(row, dict) and fill_owner(row) in ISOLATED_FILL_OWNERS


def fill_owner(row: dict) -> str:
    """Who placed a fill or an open order: the ``owner`` a venue or a caller put on the row, else the owner its
    client order id names (``resolve_order_owner``)."""
    return row.get("owner") or resolve_order_owner(extract_client_order_id(row))


def resolve_order_owner(client_order_id: Optional[str]) -> str:
    """Resolve the responsible bot or origin from a venue clientOrderId.

    Single Source of Truth (SSOT) across all fleet bots and reporting tools.
    Returns:
        One of 'rtrade', 'tradeall', 'monitororder', 'monitortrades',
        'spot_dca', 'assetguardian', 'server', 'manual', 'unspecified', or 'alt:...'.
    """
    if not isinstance(client_order_id, str):
        return "unspecified"
    cid = clean_order_id(client_order_id)
    if not cid:
        return "unspecified"
    cid_up = cid.upper()
    for pfx, bot, _tel_mod, mode in _SORTED_BOT_CID_SPECS:
        if bot is not None and (
            cid_up.startswith(pfx)
            if mode == "stem"
            else (
                cid_up.startswith(f"{pfx}_")
                if mode == "prefix_only"
                else (cid_up == pfx or cid_up.startswith((f"{pfx}_", f"{pfx}-")))
            )
        ):
            return bot
    if cid.lower().startswith(MANUAL_CID_PREFIXES):
        return "manual"
    return f"alt:{cid[:4]}" if len(cid) >= 4 else "unknown"


GENERIC_WRAPPER_OWNERS: frozenset[str] = frozenset({
    "unspecified",
    "unknown",
    "market_api",
    "market_api_py",
    "instrument",
    "instrument_py",
    "strategy_executor",
    "strategy_executor_py",
    "order_retry_worker",
    "order_retry_worker_py",
})
_UNRESOLVED_OWNERS_BASE: frozenset[str] = frozenset({"", "unspecified", "unknown"})


def is_unresolved_order_owner(
    owner: object,
    *,
    include_order_retry: bool = False,
    include_wrappers: bool = False,
    include_external: bool = False,
) -> bool:
    """Return True when ``owner`` is empty, generic/wrapper, or an unresolved ``alt:*`` tag."""
    low = (clean_scalar_str(owner) or "").lower()
    if low in _UNRESOLVED_OWNERS_BASE or low.startswith(("alt:", "alt_")):
        return True
    if include_order_retry and low == "order_retry":
        return True
    if include_external and low == "external":
        return True
    return bool(include_wrappers and low in GENERIC_WRAPPER_OWNERS)


def is_order_repriceable_by_monitororder(
    client_order_id: Optional[str], *, resolved_owner: Optional[str] = None
) -> bool:
    """Determine whether an open Binance order is eligible for monitororder repricing.

    Safety invariant:
    - Only orders owned by bots in REPRICEABLE_BOTS ('tradeall', 'monitororder', 'manual')
      may be adjusted toward market price.
    - Grid orders ('rtrade'), protective stops ('spot_dca'), stop-loss ('monitortrades'),
      manual app/web orders, and unknown orders are protected
      and must NEVER be cancelled or modified by monitororder.
    - Unspecified/empty clientOrderId (e.g. legacy test mocks) is allowed for test compatibility.
    """
    owner = resolve_order_owner(client_order_id)
    resolved_lc = resolved_owner.strip().lower() if isinstance(resolved_owner, str) else ""
    if resolved_lc and resolved_lc not in ("unspecified", "unknown", "monitororder"):
        eff_owner = resolved_lc
    elif resolved_lc == "monitororder" and owner.startswith("alt:"):
        # Venue-hashed 128-bit CIDs (Hyperliquid/Kraken) cannot carry the MO_ prefix on-chain,
        # so trust accepted-order tracking when it explicitly resolves to monitororder.
        eff_owner = "monitororder"
    else:
        eff_owner = owner
    if eff_owner == "unspecified":
        return True
    return eff_owner in REPRICEABLE_BOTS


def resolve_priority_bot_owner(order_or_cid: Any, *, owner_map: Optional[dict[str, str]] = None) -> str:
    """Resolve the canonical bot owner of an order or clientOrderId for priority preemption."""
    if isinstance(order_or_cid, str):
        clean_s = order_or_cid.strip().lower()
        if clean_s in BOT_PRIORITY_RANKS:
            return clean_s
        if clean_s == "asset_guardian":
            return "assetguardian"
    cid = (
        extract_client_order_id(order_or_cid, default="")
        if isinstance(order_or_cid, dict)
        else (clean_order_id(order_or_cid) or "")
    )
    oid = extract_order_id(order_or_cid, default="") if isinstance(order_or_cid, dict) else ""
    if cid:
        cid_u = cid.upper()
        if cid_u == "TO" or cid_u.startswith(("TO_", "TO-")):
            return "tradeall"
        if cid_u in ("TS", "TRL") or cid_u.startswith(("TS_", "TS-", "TRL_", "TRL-")):
            return "trailing_stop"
        owner = resolve_order_owner(cid).lower()
        if owner in BOT_PRIORITY_RANKS:
            return owner
    if isinstance(owner_map, dict):
        for k in (oid, cid, cid.lower() if cid else ""):
            if k and k in owner_map:
                mapped = (clean_scalar_str(owner_map.get(k)) or "").lower()
                if mapped in BOT_PRIORITY_RANKS:
                    return mapped
    return "unspecified"


def resolve_owner_cid_prefix(owner: Optional[str]) -> Optional[str]:
    """Return the canonical ``create_client_order_id`` process prefix for a bot or actor owner name."""
    if not isinstance(owner, str) or not (key := owner.strip().lower()):
        return None
    if key == "ai_executor":
        return "AI"
    if key == "manual":
        return "MN"
    return _PROCESS_NAME_OVERRIDES.get(key)


def resolve_monitororder_replace_prefix(owner: Optional[str]) -> str:
    """Return the clientOrderId prefix for a monitororder replacement preserving ``owner``."""
    pfx = resolve_owner_cid_prefix(owner)
    return f"MO_{pfx}_OR" if pfx and pfx != "MO" else "MO_OR"


def bot_priority_rank(order_or_cid: Any, *, owner_map: Optional[dict[str, str]] = None) -> int:
    """Return numeric priority rank for a bot owner name, order dict, or clientOrderId (0 if unknown)."""
    owner = resolve_priority_bot_owner(order_or_cid, owner_map=owner_map)
    return BOT_PRIORITY_RANKS.get(owner, 0)


def preemptible_owners_for(caller_bot: Optional[str]) -> frozenset[str]:
    """Return the set of strictly lower-priority bot owners that ``caller_bot`` may preempt for balance."""
    caller_rank = bot_priority_rank(caller_bot)
    if caller_rank <= 0:
        return frozenset()
    return frozenset(
        bot for bot, rank in BOT_PRIORITY_RANKS.items() if 0 < rank < caller_rank
    )


def can_bot_preempt_order(
    caller_bot: Optional[str],
    order_or_cid: Any,
    *,
    owner_map: Optional[dict[str, str]] = None,
) -> bool:
    """Return True if ``caller_bot`` has strictly higher priority than the owner of ``order_or_cid``."""
    caller_rank = bot_priority_rank(caller_bot)
    if caller_rank <= 0:
        return False
    target_rank = bot_priority_rank(order_or_cid, owner_map=owner_map)
    return 0 < target_rank < caller_rank


def _normalize_allowed_owners(allowed_owners: Union[str, Iterable[str], None]) -> set[str]:
    if allowed_owners is None or isinstance(allowed_owners, (bool, dict)):
        return set()
    if isinstance(allowed_owners, str):
        clean_owner = clean_scalar_str(allowed_owners)
        return {clean_owner.lower()} if clean_owner else set()
    if not isinstance(allowed_owners, Iterable):
        return set()
    return {
        s.lower()
        for o in allowed_owners
        if o is not None
        and not isinstance(o, (bool, dict, list, tuple, set, frozenset))
        and (s := clean_scalar_str(str(o))) is not None
    }


def order_matches_owner(client_order_id: Optional[str], allowed_owners: Union[str, Iterable[str], None]) -> bool:
    """Check if an order's clientOrderId matches any of the allowed owners."""
    if allowed_owners is None:
        return True
    allowed_set = _normalize_allowed_owners(allowed_owners)
    if not allowed_set:
        return False
    owner = resolve_order_owner(client_order_id).lower()
    if owner in allowed_set:
        return True
    cid_str = "" if client_order_id is None or isinstance(client_order_id, bool) else str(client_order_id).strip()
    if "monitororder" in allowed_set and cid_str.upper().startswith("MO_"):
        return True
    return False


_KNOWN_AI_ID_SETS_CACHE: dict[frozenset[Any], tuple[frozenset[str], frozenset[str]]] = {}


def _resolve_known_ai_id_sets(
    known_ai_order_ids: Any,
) -> tuple[frozenset[str], frozenset[str]]:
    if known_ai_order_ids is None or isinstance(known_ai_order_ids, (bool, str, bytes, dict)) or not hasattr(known_ai_order_ids, "__iter__"):
        return frozenset(), frozenset()
    if isinstance(known_ai_order_ids, frozenset):
        cached = _KNOWN_AI_ID_SETS_CACHE.get(known_ai_order_ids)
        if cached is not None:
            return cached
    exact_ids: set[str] = set()
    lower_ids: set[str] = set()
    for item in known_ai_order_ids:
        if (cid := clean_order_id(item)) is not None:
            exact_ids.add(cid)
            lower_ids.add(cid.lower())
    pair = (frozenset(exact_ids), frozenset(lower_ids))
    if isinstance(known_ai_order_ids, frozenset):
        if len(_KNOWN_AI_ID_SETS_CACHE) >= 64:
            _KNOWN_AI_ID_SETS_CACHE.clear()
        _KNOWN_AI_ID_SETS_CACHE[known_ai_order_ids] = pair
    return pair


@dataclass(frozen=True, slots=True)
class OrderKey:
    """Canonical cross-venue order identity scoped by ``(venue, canonical_symbol, order_id, account)``."""

    venue: str
    symbol: str
    order_id: str
    account: str = ""


def _norm_order_key_venue(raw: Any) -> str:
    if raw is None or isinstance(raw, bool):
        return ""
    norm = normalize_venue_name(raw)
    if norm:
        return norm
    clean = clean_scalar_str(raw)
    return clean.lower() if clean else ""


def _norm_order_key_symbol(raw: Any, *, venue: str = "") -> str:
    if raw is None or isinstance(raw, bool):
        return ""
    disp = canonical_display_symbol(raw, venue=venue or None) or clean_symbol_key(raw)
    return disp.lower() if disp else ""


def _norm_order_key_account(raw: Any) -> str:
    clean = clean_scalar_str(raw)
    return clean.lower() if clean else ""


def make_order_key(
    venue: Any,
    symbol: Any,
    order_id: Any,
    *,
    account: Any = "",
) -> Optional[OrderKey]:
    """Build a normalized ``OrderKey`` or return ``None`` when ``order_id`` is invalid."""
    oid = clean_order_id(order_id)
    if not oid:
        return None
    v_norm = _norm_order_key_venue(venue)
    s_norm = _norm_order_key_symbol(symbol, venue=v_norm)
    a_norm = _norm_order_key_account(account)
    return OrderKey(venue=v_norm, symbol=s_norm, order_id=oid.lower(), account=a_norm)


class ScopedOrderIdSet(set):
    """``set[str]`` subclass retaining ``OrderKey`` scoping to prevent cross-venue/symbol ID collisions."""

    def __init__(self, initial: Iterable[str] = ()):
        super().__init__()
        self.scoped_keys: set[OrderKey] = set()
        self.unscoped_ids: set[str] = set()
        for item in initial:
            self.add_unscoped(item)

    def add_unscoped(self, raw_id: Any) -> None:
        if cid := clean_order_id(raw_id):
            super().add(cid)
            self.unscoped_ids.add(cid.lower())

    def add_scoped(
        self,
        raw_id: Any,
        *,
        venue: Any = "",
        symbol: Any = "",
        account: Any = "",
    ) -> None:
        cid = clean_order_id(raw_id)
        if not cid:
            return
        super().add(cid)
        v_norm = _norm_order_key_venue(venue)
        s_norm = _norm_order_key_symbol(symbol, venue=v_norm)
        a_norm = _norm_order_key_account(account)
        if v_norm or s_norm or a_norm:
            self.scoped_keys.add(OrderKey(venue=v_norm, symbol=s_norm, order_id=cid.lower(), account=a_norm))
        else:
            self.unscoped_ids.add(cid.lower())

    def matches(
        self,
        oid: Any = None,
        cid: Any = None,
        *,
        venue: Any = "",
        symbol: Any = "",
        account: Any = "",
    ) -> bool:
        cands = [tok.lower() for raw in (oid, cid) if (tok := clean_order_id(raw))]
        if not cands:
            return False
        if any(tok in self.unscoped_ids for tok in cands):
            return True
        if not self.scoped_keys:
            return False
        v_norm = _norm_order_key_venue(venue)
        s_norm = _norm_order_key_symbol(symbol, venue=v_norm)
        a_norm = _norm_order_key_account(account)
        for tok in cands:
            if (v_norm or s_norm) and OrderKey(v_norm, s_norm, tok, a_norm) in self.scoped_keys:
                return True
            for key in self.scoped_keys:
                if key.order_id != tok:
                    continue
                if v_norm and key.venue and key.venue != v_norm:
                    continue
                if s_norm and key.symbol and key.symbol != s_norm:
                    continue
                if a_norm and key.account and key.account != a_norm:
                    continue
                return True
        return False


_MANUAL_BOT_CID_PREFIXES: tuple[str, ...] = tuple(
    _pfx for _pfx, _owner, _tel_mod, _mode in _SORTED_BOT_CID_SPECS if _owner == "manual" or _tel_mod == "manual"
)


def _matches_bot_cid_spec(cid_up: str, pfx: str, mode: str) -> bool:
    if mode == "stem":
        return cid_up.startswith(pfx)
    if mode == "prefix_only":
        return cid_up.startswith(f"{pfx}_")
    return cid_up == pfx or cid_up.startswith((f"{pfx}_", f"{pfx}-"))


def _is_manual_cid(raw_cid: str) -> bool:
    if not raw_cid:
        return False
    if raw_cid.lower().startswith(MANUAL_CID_PREFIXES):
        return True
    cid_up = raw_cid.upper()
    return any(_matches_bot_cid_spec(cid_up, pfx, "token") for pfx in _MANUAL_BOT_CID_PREFIXES)


def _matches_non_manual_bot_cid(raw_cid: str) -> bool:
    if not raw_cid:
        return False
    cid_up = raw_cid.upper()
    return any(
        _matches_bot_cid_spec(cid_up, pfx, mode)
        for pfx, owner, tel_mod, mode in _SORTED_BOT_CID_SPECS
        if owner != "manual" and tel_mod != "manual" and owner != "ai_executor"
    )


def _is_manual_order(order: dict[str, Any], raw_cid: str) -> bool:
    if _is_manual_cid(raw_cid):
        return True
    if raw_cid and _matches_non_manual_bot_cid(raw_cid):
        return False
    raw_mod = _first_mapped(order, ("owner", "module", "origin_module", "bot", "caller"), clean_scalar_str)
    return bool(raw_mod and raw_mod.lower() == "manual")


def resolve_order_actor(
    order: Any,
    known_ai_order_ids: Optional[set[str]] = None,
    *,
    venue: Any = None,
    symbol: Any = None,
    account: Any = None,
) -> str:
    """Classify an order or fill record as placed by ``'AI'``, ``'MANUAL'``, or ``'BOT'`` (deterministic fleet)."""
    if not isinstance(order, dict):
        return "BOT"
    explicit = clean_upper_scalar(order.get("actor")) or ""
    if explicit in ("AI", "BOT", "MANUAL"):
        return explicit
    raw_cid = extract_client_order_id(order, default="") or ""
    raw_cid_up = raw_cid.upper()
    if raw_cid_up.startswith(("AI_", "MO_AI_")):
        return "AI"
    oid = extract_order_id(order, default="")
    if not oid and not raw_cid:
        return "MANUAL" if _is_manual_order(order, "") else "BOT"
    if isinstance(known_ai_order_ids, ScopedOrderIdSet):
        eff_venue = venue if venue is not None else (
            order.get("venue") or order.get("provider_name") or order.get("provider") or ""
        )
        eff_symbol = symbol if symbol is not None else (order.get("symbol") or order.get("pair") or "")
        eff_account = account if account is not None else (order.get("account_ref") or order.get("account") or "")
        if known_ai_order_ids.matches(
            oid, raw_cid_up, venue=eff_venue, symbol=eff_symbol, account=eff_account
        ):
            return "AI"
        return "MANUAL" if _is_manual_order(order, raw_cid) else "BOT"
    if isinstance(known_ai_order_ids, (set, frozenset)) and oid and str(oid) in known_ai_order_ids:
        return "AI"
    exact_ids, lower_ids = _resolve_known_ai_id_sets(known_ai_order_ids)
    if oid and exact_ids and (str(oid) in exact_ids or str(oid).lower() in lower_ids):
        return "AI"
    if raw_cid_up and lower_ids and raw_cid_up.lower() in lower_ids:
        return "AI"
    return "MANUAL" if _is_manual_order(order, raw_cid) else "BOT"


def resolve_order_origin(
    order: Any,
    known_ai_order_ids: Optional[set[str]] = None,
    audit_origin_map: Optional[dict[str, tuple[Optional[str], Optional[str]]]] = None,
    *,
    venue: Any = None,
    symbol: Any = None,
    account: Any = None,
) -> tuple[str, Optional[str], Optional[str]]:
    """Resolve ``(actor, module, rule)`` for an order or fill record."""
    actor = resolve_order_actor(
        order, known_ai_order_ids, venue=venue, symbol=symbol, account=account
    )
    if actor == "AI" or not isinstance(order, dict):
        return actor, None, None

    raw_mod = _first_mapped(order, ("module", "origin_module", "bot", "caller"), clean_scalar_str)
    mod = raw_mod.lower() if raw_mod else None
    rule = _first_mapped(
        order, ("rule", "decision_rule", "trigger_rule", "kind", "role", "motivation"), clean_scalar_str
    )
    oid = extract_order_id(order, default="")
    raw_cid = extract_client_order_id(order, default="") or ""

    if isinstance(audit_origin_map, dict):
        for lookup_key in (str(oid) if oid else "", raw_cid, raw_cid.lower()):
            if lookup_key and isinstance(entry := audit_origin_map.get(lookup_key), (tuple, list)) and len(entry) >= 2:
                a_mod, a_rule = entry[0], entry[1]
                mod = mod or clean_scalar_str(a_mod)
                rule = rule or clean_scalar_str(a_rule)

    if raw_cid:
        cid_up = raw_cid.upper()
        for pfx, _owner, bot_name, mode in _SORTED_BOT_CID_SPECS:
            if bot_name is not None and _matches_bot_cid_spec(cid_up, pfx, mode):
                mod = mod or bot_name
                if not rule:
                    if mode == "stem":
                        rule = "SL_PROTECT" if pfx == "AGS" else "BUY_TIER"
                    else:
                        rem = raw_cid[len(pfx):].lstrip("_-")
                        tokens = [t for t in _CID_TOKEN_SPLIT_RE.split(rem) if t and t.upper() not in _GENERIC_CID_TOKENS]
                        if tokens:
                            cand = (
                                "_".join(tokens[:-1])
                                if len(tokens) > 1 and (tokens[-1].isdigit() or len(tokens[-1]) >= 8)
                                else tokens[0]
                            )
                            if not (len(cand) >= 8 and all(c in "0123456789abcdefABCDEF" for c in cand)) and not cand.isdigit():
                                rule = cand.upper()
                break
        if mod is None and raw_cid.lower().startswith(MANUAL_CID_PREFIXES):
            mod = "manual"
    if actor == "MANUAL" or (mod is not None and mod.lower() == "manual"):
        return "MANUAL", mod or "manual", rule
    return "BOT", mod, rule


def format_actor_tag(actor: Optional[str], module: Optional[str] = None, rule: Optional[str] = None) -> str:
    """Format compact actor attribution string (e.g. ``'AI'`` or ``'BOT(module=assetguardian, rule=SL_PANIC)'``)."""
    act_u = (
        ""
        if actor is None or isinstance(actor, (bool, dict, list, tuple, set, frozenset))
        else (clean_upper_scalar(str(actor)) or "")
    )
    if act_u != "BOT":
        return act_u or "BOT"
    parts = [f"{k}={s}" for k, v in (("module", module), ("rule", rule)) if (s := clean_scalar_str(v))]
    return f"BOT({', '.join(parts)})" if parts else "BOT"


def resolve_venue_provider_class(
    venue: Any,
    *,
    provider: Any = None,
    base_cls: Any = None,
    specs: Optional[dict[str, tuple[str, str]]] = None,
) -> Any:
    """Resolve the concrete ``MarketDataProvider`` subclass for ``venue`` or ``provider``."""
    spec_map = specs if isinstance(specs, dict) else VENUE_PROVIDER_SPECS
    if not isinstance(venue, bool) and venue is not None:
        if isinstance(venue, type) and (
            (base_cls is not None and issubclass(venue, base_cls)) or hasattr(venue, "supports_symbol")
        ):
            return venue
        if not isinstance(venue, (str, bytes)) and (
            (base_cls is not None and isinstance(venue, base_cls)) or hasattr(type(venue), "supports_symbol")
        ):
            return type(venue)
        spec = spec_map.get(normalize_venue_name(venue))
        if spec is not None:
            mod_path, cls_name = spec
            resolved = getattr(importlib.import_module(mod_path), cls_name, None)
            if resolved is not None:
                return resolved
    if provider is not None and not isinstance(provider, (str, bytes, bool)):
        if isinstance(provider, type) and (
            (base_cls is not None and issubclass(provider, base_cls)) or hasattr(provider, "supports_symbol")
        ):
            return provider
        if (base_cls is not None and isinstance(provider, base_cls)) or hasattr(type(provider), "supports_symbol"):
            return type(provider)
    return None


def derive_venue_128bit_client_order_id(venue: Any, client_order_id: Any) -> str:
    """Map one durable client ID to the declarative 128-bit clientOrderId form for ``venue``."""
    prov_cls = resolve_venue_provider_class(venue)
    spec = getattr(prov_cls, "_CLIENT_ID_128BIT_SPEC", None) if prov_cls is not None else None
    if spec is None:
        raise ProviderError(f"Unsupported 128-bit client_order_id venue: {venue!r}")
    venue_label, domain_prefix, exact_re, hex_prefix = spec
    if isinstance(client_order_id, (bool, list, tuple, dict, set, frozenset)):
        raise ProviderError(f"{venue_label} client_order_id must contain 1-128 characters")
    raw = clean_order_id(client_order_id) or ""
    if not raw or len(raw) > 128:
        raise ProviderError(f"{venue_label} client_order_id must contain 1-128 characters")
    try:
        encoded = raw.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ProviderError(f"{venue_label} client_order_id must be ASCII") from exc
    if exact_re.fullmatch(raw):
        return raw.lower()
    return hex_prefix + hashlib.sha256(domain_prefix + encoded).hexdigest()[:32]


def all_venue_native_client_order_ids(client_order_id: Any) -> set[str]:
    """Return the lowercase venue-native forms of one durable client ID across all registered venues."""
    raw = clean_order_id(client_order_id)
    if not raw:
        return set()
    out = {raw.lower()}
    for venue_key in VENUE_PROVIDER_SPECS:
        prov_cls = resolve_venue_provider_class(venue_key)
        if getattr(prov_cls, "_CLIENT_ID_128BIT_SPEC", None) is None:
            continue
        try:
            out.add(derive_venue_128bit_client_order_id(prov_cls, raw).lower())
        except Exception:
            pass
    return out


_UUID_HEX_SUFFIX_RE = re.compile(r"([0-9a-fA-F]{32})$")


def format_venue_intent_client_order_id(venue: Any, token: str) -> Optional[str]:
    """Format a 32-hex intent token into the venue's clientOrderId format (or ``None`` when unsupported)."""
    if isinstance(token, bool) or not isinstance(token, str) or not token.strip():
        return None
    prov_cls = resolve_venue_provider_class(venue)
    fmt = getattr(prov_cls, "_INTENT_CLIENT_ID_FORMAT", None) if prov_cls is not None else None
    return fmt.format(token=token.strip()) if isinstance(fmt, str) and fmt else None


def derive_ai_intent_client_order_id(intent_id: Any) -> Optional[str]:
    """Durable ``AI_`` client ID of an autonomous intent (<= 36 chars, Binance newClientOrderId compatible)."""
    raw = clean_order_id(intent_id) or ""
    if not raw:
        return None
    cid_body = (
        f"{raw[:18]}_{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:6]}_{raw[-7:]}"
        if len(raw) > 33
        else raw
    )
    return f"AI_{cid_body}"


def derive_executor_intent_client_order_id(venue: Any, intent_id: Any) -> Optional[str]:
    """Encode a strategy-executor intent ID into the venue's deterministic 128-bit clientOrderId format."""
    if isinstance(intent_id, (bool, list, tuple, dict, set, frozenset)):
        return None
    raw = clean_order_id(intent_id)
    if not raw:
        return None
    match = _UUID_HEX_SUFFIX_RE.search(raw)
    token = (
        match.group(1).lower()
        if match
        else hashlib.blake2s(raw.encode("utf-8"), digest_size=16).hexdigest()
    )
    v_slug = sanitize_identifier(venue, sep="-", allow_dots_hyphens=True, strip_chars="-").lower()
    return format_venue_intent_client_order_id(normalize_venue_name(v_slug) or v_slug, token)


def all_correlatable_client_order_ids(identifier: Any) -> set[str]:
    """Return all lowercase clientOrderId forms (raw, AI_, executor 128-bit, venue-native) for ``identifier``."""
    raw = clean_order_id(identifier)
    if not raw:
        return set()
    out = set(all_venue_native_client_order_ids(raw))
    if ai_cid := derive_ai_intent_client_order_id(raw):
        out.update(all_venue_native_client_order_ids(ai_cid))
    for venue_key in VENUE_PROVIDER_SPECS:
        if exec_cid := derive_executor_intent_client_order_id(venue_key, raw):
            out.add(exec_cid.lower())
    return out


def normalize_cancel_target_ids(target_order_ids: Optional[Iterable[Any]]) -> Optional[set[str]]:
    """Return lowercase target IDs when ``target_order_ids`` is given, or ``None`` for untargeted cancels."""
    if target_order_ids is None:
        return None
    out: set[str] = set()
    for item in target_order_ids:
        if item is None or isinstance(item, bool):
            continue
        if oid := clean_order_id(item):
            out.add(oid.lower())
    return out


def evaluate_order_cancel_policy(
    order: Optional[dict[str, Any]],
    *,
    order_side: str,
    candidate_refs: Iterable[Any],
    is_ai_order: bool,
    targeted_lc: Optional[set[str]] = None,
    allow_ai: bool = True,
    include_bot_orders: bool = False,
    non_ai_cancel_filter: Optional[Callable[[Optional[dict[str, Any]], str], bool]] = None,
) -> tuple[bool, str, set[str]]:
    """Single SSOT deciding whether an open order or retry record may be canceled or credited as replaced.

    Returns ``(allowed, reason, matched_refs_lc)`` where ``reason`` is one of
    ``""`` (allowed), ``"target_mismatch"``, ``"ai_excluded"``, ``"bot_excluded"``, or ``"preempt_denied"``.
    """
    matched_lc: set[str] = set()
    if targeted_lc is not None:
        refs_lc = {
            cid.lower()
            for ref in candidate_refs
            if ref is not None and not isinstance(ref, bool) and (cid := clean_order_id(ref))
        }
        matched_lc = refs_lc & targeted_lc
        if not matched_lc:
            return False, "target_mismatch", matched_lc
    if is_ai_order:
        return (True, "", matched_lc) if allow_ai else (False, "ai_excluded", matched_lc)
    if not include_bot_orders:
        return False, "bot_excluded", matched_lc
    if callable(non_ai_cancel_filter) and not non_ai_cancel_filter(order, order_side):
        return False, "preempt_denied", matched_lc
    return True, "", matched_lc
