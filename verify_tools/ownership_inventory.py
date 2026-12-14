#!/usr/bin/env python3
"""Read-only inventory of processes that can execute orders.

It neither reads nor displays API keys and does not block orders. It correlates
the process manifest with existing gates/configuration and flags only two active
``primary`` owners on the same venue/account/symbol. Protective processes
(trailing) are shown as intentional overlaps rather than conflicts.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from botcore import (
    load_ini_config,
    load_layered_env_config,
    parse_ini_profiles,
    parse_procs_manifest,
    _parse_bool_flag,
)
from cachepaths import (  # noqa: E402
    VENUE_CAPABILITIES,
    ensure_quote_suffix,
    normalize_venue_name,
    split_symbol_assets,
    venue_capabilities,
)
from providers.quantity import resolve_assets  # noqa: E402
from state_io import encode_json_payload  # noqa: E402


@dataclass(frozen=True)
class Owner:
    owner_id: str
    venue: str
    account_ref: str
    symbol: str
    base: str
    quote: str
    role: str
    coordination: str
    process_pattern: str | None
    configured: bool
    live_enabled: bool
    running: bool | None
    source: str

    def active(self, *, require_running: bool) -> bool:
        if require_running:
            return self.live_enabled and self.running is True
        return self.configured and self.live_enabled


def _env(*paths: Path) -> dict[str, str]:
    """Later paths have higher priority; values are never reported."""
    return load_layered_env_config(*paths)


_NON_ALNUM_UPPER_RE = re.compile(r"[^A-Z0-9]+")


def _account_ref(
    env: dict[str, str], venue: str, owner_id: str | None = None,
) -> str:
    owner_key = (
        _NON_ALNUM_UPPER_RE.sub("_", owner_id.upper()).strip("_") + "_ACCOUNT_REF"
        if owner_id else ""
    )
    return (
        (env.get(owner_key) if owner_key else None)
        or env.get(f"{venue.upper()}_ACCOUNT_REF")
        or env.get("OWNERSHIP_ACCOUNT_REF")
        or f"{venue}:default"
    ).strip()


def _commands() -> list[str]:
    try:
        result = subprocess.run(
            ["ps", "-eo", "args="],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _running(pattern: str | None, commands: list[str] | None) -> bool | None:
    if commands is None:
        return None
    if pattern is None:
        return False
    try:
        return any(re.search(pattern, command) for command in commands)
    except re.error:
        marker = pattern.rstrip("$")
        return any(marker in command for command in commands)


def _fleet_role_instruments(root: Path) -> dict[str, list[tuple[str, str, str, str]]]:
    """Read per-role multi-venue instrument memberships from ``instruments.conf``.

    Returns ``{owner_id: [(venue, symbol, base, quote), ...]}`` honoring explicit
    ``role.*`` flags across every venue. Minimal test fixtures omitting ``role.*``
    keys retain the legacy primary-venue fallback.
    """
    role_map: dict[str, list[tuple[str, str, str, str]]] = {
        "tradeall": [],
        "rtrade": [],
        "assetguardian": [],
        "binance-trailing": [],
        "trailing": [],
    }
    conf_path = root / "instruments.conf"
    if not conf_path.exists():
        return role_map
    parser = load_ini_config(conf_path, must_exist=False, inline_comments=True)
    role_specs = (
        ("tradeall", "role.tradeall_fire", False),
        ("rtrade", "role.rtrade", False),
        ("assetguardian", "role.assetguardian", False),
        ("binance-trailing", "role.trailing", True),
        ("trailing", "role.trailing", False),
    )
    seen: dict[str, set[tuple[str, str]]] = {k: set() for k in role_map}
    for section in parser.sections():
        vals = parser[section]
        if not _parse_bool_flag(vals.get("enabled"), True):
            continue
        venue = normalize_venue_name(vals.get("provider", "")) or ""
        sym = vals.get("symbol", "").strip()
        if not venue or not sym:
            continue
        base = vals.get("base", "").strip()
        quote = vals.get("quote", "").strip()
        default_roles = venue_capabilities(venue).has_legacy_default_roles
        for owner_id, role_key, legacy_only in role_specs:
            if legacy_only and not default_roles:
                continue
            raw_flag = vals.get(role_key)
            if raw_flag is not None:
                enabled_for_role = _parse_bool_flag(raw_flag)
            elif default_roles:
                enabled_for_role = (sym == "TAOUSDC") if owner_id == "rtrade" else True
            else:
                enabled_for_role = False
            if enabled_for_role and (venue, sym) not in seen[owner_id]:
                seen[owner_id].add((venue, sym))
                role_map[owner_id].append((venue, sym, base, quote))
    return role_map


_TRAILING_VENUE_FLAG_RE = re.compile(r"(?:^|\s)--venue(?:=|\s+)([^\s]+)")
_ROOT_TRAILING_CMD_RE = re.compile(r"(?:^|[\s/])trailing_stop\.py(?:\s|$)")
_VENUE_CODE_DIRS = frozenset(caps.code_dir for caps in VENUE_CAPABILITIES.values() if caps.code_dir)


def _trailing_command_covers_venue(command: str, venue: str, legacy_process: str) -> bool:
    if legacy_process in command:
        return True
    if not _ROOT_TRAILING_CMD_RE.search(command):
        return False
    # Ignore legacy per-venue paths for a different venue (e.g. binance_api/trailing_stop.py),
    # while still accepting absolute paths to root trailing_stop.py (e.g. /home/.../mptrade/trailing_stop.py).
    for token in command.split():
        if token.endswith("/trailing_stop.py") and Path(token).parent.name in _VENUE_CODE_DIRS:
            return token.endswith(legacy_process)
    match = _TRAILING_VENUE_FLAG_RE.search(command)
    if not match:
        return True
    raw_venues = [v.strip().lower() for v in match.group(1).split(",") if v.strip()]
    if "all" in raw_venues:
        return True
    norm_target = normalize_venue_name(venue) or venue.lower()
    return any((normalize_venue_name(v) or v) == norm_target for v in raw_venues)


def _running_trailing(venue: str, legacy_process: str, commands: list[str] | None) -> bool | None:
    if commands is None:
        return None
    return any(_trailing_command_covers_venue(cmd, venue, legacy_process) for cmd in commands)


def _resolve_trailing_manifest_pattern(venue: str, legacy_process: str, patterns: set[str]) -> tuple[str, bool]:
    if legacy_process in patterns:
        return legacy_process, True
    venue_pat = f"trailing_stop.py --venue {venue}"
    if venue_pat in patterns:
        return venue_pat, True
    if "trailing_stop.py" in patterns or "trailing_stop.py --venue all" in patterns:
        return "trailing_stop.py", True
    return "trailing_stop.py", False


def _record(
    *, owner_id: str, venue: str, account_ref: str, symbol: str,
    role: str, coordination: str, pattern: str | None, enabled: bool,
    source: str, commands: list[str] | None, base: str = "", quote: str = "",
    configured: bool | None = None, running_override: bool | None = None,
) -> Owner:
    resolved_base, resolved_quote = resolve_assets(
        symbol, base=base or None, quote=quote or None)
    if not resolved_quote and not base and not quote:
        sb, sq = split_symbol_assets(symbol) or ("", "")
        if sb:
            resolved_base = sb
        if sq:
            resolved_quote = sq
    base, quote = resolved_base, resolved_quote or ""
    return Owner(
        owner_id=owner_id,
        venue=venue,
        account_ref=account_ref,
        symbol=symbol,
        base=base,
        quote=quote,
        role=role,
        coordination=coordination,
        process_pattern=pattern,
        configured=pattern is not None if configured is None else configured,
        live_enabled=enabled,
        running=_running(pattern, commands) if running_override is None else running_override,
        source=source,
    )


def build_inventory(root: Path = ROOT, commands: list[str] | None = None) -> list[Owner]:
    root = root.resolve()
    patterns = {p["pattern"] for p in parse_procs_manifest(str(root), roles=("bot", "fleet"))}
    owners: list[Owner] = []

    root_env = _env(root / "config.env", root / "binance_api" / "binance.conf", root / ".env", root / "binance_api" / ".env")
    trade_settings = _env(root / "config.txt")
    kraken_env = _env(root / "kraken" / "kraken.conf", root / "kraken" / "kraken_bot.conf", root / "kraken" / ".env")
    hl_env = _env(root / "hyperliquid" / "hyperliquid.conf", root / "hyperliquid" / "hl_bot.conf", root / "hyperliquid" / ".env")
    t212_conf = root / "t212" / "t212_bot.conf"
    t212_env = _env(root / "t212" / "t212.conf", root / "t212" / ".env")

    kraken_pair = kraken_env.get("KRAKEN_PAIR", "HYPEUSD").split("#", 1)[0].strip()
    kraken_ref = _account_ref(kraken_env, "kraken", "kraken-spot-dca")
    kraken_bot = "kraken_bot.py"
    owners.append(_record(
        owner_id="kraken-spot-dca", venue="kraken", account_ref=kraken_ref,
        symbol=kraken_pair, role="primary", coordination="spot-dca",
        pattern=kraken_bot,
        configured=kraken_bot in patterns,
        enabled=(
            _parse_bool_flag(kraken_env.get("STRAT_EXECUTE"))
            and not _parse_bool_flag(kraken_env.get("KRAKEN_BOT_OBSERVE_ONLY"))
        ),
        source="kraken/kraken_bot.conf", commands=commands,
    ))

    dn_pair = hl_env.get("HL_COIN", "HYPE").strip() or "HYPE"
    owners.append(_record(
        owner_id="hyperliquid-dn", venue="hyperliquid",
        account_ref=_account_ref(hl_env, "hyperliquid", "hyperliquid-dn"),
        symbol=dn_pair,
        base=dn_pair, quote="USDC", role="primary", coordination="delta-neutral",
        pattern="dn_bot.py$",
        configured="dn_bot.py$" in patterns,
        enabled=_parse_bool_flag(hl_env.get("STRAT_EXECUTE")),
        source="hyperliquid/hl_bot.conf", commands=commands,
    ))

    hl_token = (
        hl_env.get("HL_SPOT_TOKEN") or hl_env.get("HL_COIN") or "HYPE"
    ).strip()
    owners.append(_record(
        owner_id="hyperliquid-spot-dca", venue="hyperliquid",
        account_ref=_account_ref(
            hl_env, "hyperliquid", "hyperliquid-spot-dca",
        ),
        symbol=ensure_quote_suffix(hl_token, "USDC"), base=hl_token, quote="USDC",
        role="primary", coordination="spot-dca", pattern="hl_bot.py",
        configured="hl_bot.py" in patterns,
        enabled=(
            _parse_bool_flag(hl_env.get("STRAT_EXECUTE"))
            and _parse_bool_flag(hl_env.get("HL_LIVE_ORDERS"))
            and not _parse_bool_flag(hl_env.get("HL_BOT_OBSERVE_ONLY"))
        ),
        source="hyperliquid/hl_bot.py", commands=commands,
    ))

    monitor_pattern = "monitortrades.py"
    monitor_configured = monitor_pattern in patterns
    raw_trade_enabled = next(
        (
            v
            for v in (
                trade_settings.get("trade_enabled"),
                trade_settings.get("TRADE_ENABLED"),
                root_env.get("TRADE_ENABLED"),
                root_env.get("trade_enabled"),
            )
            if _parse_bool_flag(v, None) is not None
        ),
        True,
    )
    trade_enabled = bool(_parse_bool_flag(raw_trade_enabled, True))
    venue_envs = {
        "binance": root_env,
        "kraken": kraken_env,
        "hyperliquid": hl_env,
        "t212": t212_env,
    }
    instruments_path = root / "instruments.conf"
    if instruments_path.exists():
        parser = load_ini_config(instruments_path, must_exist=False, inline_comments=True)
        live_gates = {
            "binance": True,
            "kraken": _parse_bool_flag(kraken_env.get("KRAKEN_LIVE_ORDERS")),
            "hyperliquid": _parse_bool_flag(hl_env.get("HL_LIVE_ORDERS")),
            "t212": _parse_bool_flag(t212_env.get("T212_LIVE_ORDERS")),
        }
        for section in parser.sections():
            values = parser[section]
            mt_role = values.get("role.mt")
            if mt_role is not None and not _parse_bool_flag(mt_role):
                continue
            venue = normalize_venue_name(values.get("provider", "unknown")) or "unknown"
            symbol = values.get("symbol", section).strip()
            enabled = (
                _parse_bool_flag(values.get("enabled"), True)
                and trade_enabled
                and not _parse_bool_flag(root_env.get("MT_NOTIFY_ONLY"))
                and live_gates.get(venue, False)
            )
            env = venue_envs.get(venue, {})
            owners.append(_record(
                owner_id=f"monitortrades:{section}", venue=venue,
                account_ref=(
                    values.get("ownership.account_ref", "").strip()
                    or _account_ref(env, venue, "monitortrades")
                ),
                symbol=symbol,
                base=values.get("base", "").strip(),
                quote=values.get("quote", "").strip(), role="primary",
                coordination=venue_capabilities(venue).order_coordination,
                pattern=monitor_pattern, configured=monitor_configured,
                enabled=enabled,
                source=f"instruments.conf[{section}]", commands=commands,
            ))

    t212_pattern = "t212_bot.py"
    t212_configured = t212_pattern in patterns
    for profile, profile_env in parse_ini_profiles(t212_conf, only_enabled=True):
        symbol = profile_env.get("T212_TICKER", profile).split("#", 1)[0].strip()
        owners.append(_record(
            owner_id=f"t212:{profile}", venue="t212",
            account_ref=_account_ref({**profile_env, **t212_env}, "t212"),
            symbol=symbol, role="primary", coordination="t212-bot",
            pattern=t212_pattern, configured=t212_configured,
            enabled=(
                _parse_bool_flag(profile_env.get("STRAT_ENABLED"))
                and _parse_bool_flag(profile_env.get("STRAT_EXECUTE"))
                and not _parse_bool_flag(profile_env.get("T212_BOT_OBSERVE_ONLY"))
            ),
            source=f"t212/t212_bot.conf[{profile}]", commands=commands,
        ))

    role_instruments = _fleet_role_instruments(root)
    fleet_specs = (
        ("tradeall", "tradeall.py", "primary"),
        ("rtrade", "rtrade.py", "primary"),
        ("assetguardian", "assetguardian.py", "protective"),
    )
    for owner_id, process, role in fleet_specs:
        configured = process in patterns
        for venue, symbol, base, quote in role_instruments.get(owner_id, ()):
            env = venue_envs.get(venue, {})
            owners.append(_record(
                owner_id=owner_id,
                venue=venue,
                account_ref=_account_ref(env, venue),
                symbol=symbol,
                base=base,
                quote=quote,
                role=role,
                coordination=venue_capabilities(venue).order_coordination,
                pattern=process,
                configured=configured,
                enabled=True,
                source=process,
                commands=commands,
            ))

    # Dynamic per-venue trailing-stop inventory derived from instruments.conf + procs.conf.
    trailing_entries: list[tuple[str, str, str, str]] = list(role_instruments.get("trailing", ()))
    trailing_venues_present = {v for v, _s, _b, _q in trailing_entries}
    for pat in sorted(patterns):
        if not pat.endswith("/trailing_stop.py"):
            continue
        pat_dir = pat.rsplit("/", 1)[0]
        pat_venue = "binance" if pat_dir == "binance_api" else (normalize_venue_name(pat_dir) or pat_dir)
        if pat_venue in trailing_venues_present:
            continue
        fallback_sym = kraken_pair if pat_venue == "kraken" else (
            ensure_quote_suffix(hl_token, "USDC") if pat_venue == "hyperliquid" else ""
        )
        if fallback_sym:
            trailing_entries.append((pat_venue, fallback_sym, "", ""))
            trailing_venues_present.add(pat_venue)

    for venue, symbol, base, quote in trailing_entries:
        caps = venue_capabilities(venue)
        rel_dir = caps.code_dir or venue
        legacy_process = f"{rel_dir}/trailing_stop.py"
        process, configured = _resolve_trailing_manifest_pattern(venue, legacy_process, patterns)
        owner_id = f"{venue}-trailing"
        env = venue_envs.get(venue, {})
        t_conf_name = caps.trailing_config_filename or "trailing_stop.conf"
        t_conf_path = root / rel_dir / t_conf_name
        t_conf_raw = _env(t_conf_path)
        t_layers: list[Path] = []
        if caps.provider_config_filename:
            t_layers.append(root / rel_dir / caps.provider_config_filename)
        if caps.bot_config_filename:
            t_layers.append(root / rel_dir / caps.bot_config_filename)
        t_layers.extend((t_conf_path, root / rel_dir / ".env", root / ".env"))
        t_env = _env(*t_layers)
        enabled_key = next(
            (k for k in t_conf_raw if k.endswith("TRAILING_ENABLED")),
            next((k for k in t_env if k.endswith("TRAILING_ENABLED")), "TRAILING_ENABLED"),
        )
        enabled = _parse_bool_flag(t_env.get(enabled_key))
        acct_ref = (
            _account_ref(env, venue)
            if caps.shared_account_ref_for_trailing
            else _account_ref(env, venue, owner_id)
        )
        owners.append(_record(
            owner_id=owner_id,
            venue=venue,
            account_ref=acct_ref,
            symbol=symbol,
            base=base,
            quote=quote,
            role="protective",
            coordination=caps.trailing_coordination,
            pattern=process,
            configured=configured,
            enabled=enabled,
            source=f"{rel_dir}/{t_conf_name}" if t_conf_path.exists() else process,
            commands=commands,
            running_override=_running_trailing(venue, legacy_process, commands),
        ))

    return sorted(owners, key=lambda item: (
        item.venue, item.account_ref, item.symbol, item.owner_id,
    ))


def find_overlaps(owners: list[Owner], *, require_running: bool = False) -> list[dict]:
    groups: dict[tuple[str, str, str], list[Owner]] = {}
    for owner in owners:
        if owner.active(require_running=require_running):
            groups.setdefault(
                (owner.venue, owner.account_ref, owner.symbol), []
            ).append(owner)

    overlaps = []
    for (venue, account_ref, symbol), group in sorted(groups.items()):
        if len(group) < 2:
            continue
        primary = [owner for owner in group if owner.role == "primary"]
        primary_domains = sorted({owner.coordination for owner in primary})
        overlaps.append({
            "venue": venue,
            "account_ref": account_ref,
            "symbol": symbol,
            "severity": (
                "warning"
                if len(primary) > 1 and len(primary_domains) > 1
                else "info"
            ),
            "owners": [owner.owner_id for owner in group],
            "primary_owners": [owner.owner_id for owner in primary],
            "primary_coordination_domains": primary_domains,
        })
    return overlaps


def _print(owners: list[Owner], *, require_running: bool) -> None:
    print(
        "Scope: processes running right now"
        if require_running else
        "Scope: versioned/local configuration (the process may not be running right now)"
    )
    print(
        "venue         account_ref          symbol          owner                         role        active\n"
        "------------- -------------------- --------------- ----------------------------- ----------- ------"
    )
    for owner in owners:
        active = "yes" if owner.active(require_running=require_running) else "no"
        print(
            f"{owner.venue:<13} {owner.account_ref:<20} {owner.symbol:<15} "
            f"{owner.owner_id:<29} {owner.role:<11} {active}"
        )
    overlaps = find_overlaps(owners, require_running=require_running)
    print("\nOverlaps:")
    if not overlaps:
        print("  none")
    for item in overlaps:
        owners_text = ", ".join(item["owners"])
        print(
            f"  {item['severity'].upper():<7} {item['venue']}/"
            f"{item['account_ref']}/{item['symbol']}: {owners_text}"
        )


def create_root_cli_parser(
    description: str | None, default_root: Path = ROOT
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, default=default_root)
    return parser


def main() -> int:
    parser = create_root_cli_parser(__doc__, ROOT)
    parser.add_argument(
        "--running", action="store_true",
        help="treat an owner as active only if its process is running right now",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    commands = _commands() if args.running else None
    owners = build_inventory(args.root, commands=commands)
    overlaps = find_overlaps(owners, require_running=args.running)
    if args.as_json:
        sys.stdout.write(encode_json_payload({
            "scope": "running" if args.running else "configured",
            "owners": [
                {**asdict(owner), "active": owner.active(require_running=args.running)}
                for owner in owners
            ],
            "overlaps": overlaps,
        }, indent=2, ensure_ascii=False) + "\n")
    else:
        _print(owners, require_running=args.running)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
