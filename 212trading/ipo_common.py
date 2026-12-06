#!/usr/bin/env python3
"""
ipo_common.py -- T212-specific runtime utilities (notify, environment layering, dual ET/Bucharest timestamp).
Shared logging, .env, config, HTTP, and numeric coercion primitives live in root botcore.py.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)  # repository root
from botcore import (  # noqa: E402
    BUCHAREST,
    ET,
    _parse_bool_flag,
    load_dotenv,
    load_ini_section_env,
    load_layered_env_config,
    load_local_module,
    parse_ini_profiles,
    parse_ini_section,
    required_env,
    required_float_env,
)
from notify_engine.ntfyapi import bind_notify  # noqa: E402

notify = bind_notify(("SYMBOL_LABEL", "YAHOO_SYMBOL"), "STOCK")
T212_PROVIDER_CONFIG_FILENAME = "t212.conf"
T212_CONFIG_FILENAME = "t212_bot.conf"
_PROFILE_EXCLUDE_KEYS = frozenset({"enabled"})


def load_t212_market_data():
    """Load ``212trading/market_data.py`` without colliding with other venue ``market_data`` modules."""
    here = os.path.dirname(os.path.abspath(__file__))
    return load_local_module(here, "market_data", module_key="t212_market_data", register=False)


def t212_provider_config_path(cfg_dir: str | None = None) -> str:
    """Return the canonical path to the general Trading 212 provider config ``212trading/t212.conf``."""
    base_dir = cfg_dir or os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(base_dir, T212_PROVIDER_CONFIG_FILENAME))


def t212_config_path(cfg_dir: str | None = None) -> str:
    """Return the canonical 1:1 path to ``212trading/t212_bot.conf``."""
    base_dir = cfg_dir or os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(base_dir, T212_CONFIG_FILENAME))


def t212_env_layer_paths(env_file: str, *, provider_file: str | None = None) -> list[str]:
    """Return canonical T212 environment layer paths in precedence order."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    prov_path = os.path.abspath(provider_file) if provider_file else t212_provider_config_path(here)
    return [os.path.abspath(env_file), os.path.join(root, ".env"), prov_path]


def load_t212_profile_cfg(
    profile: str,
    *,
    cfg_dir: str | None = None,
    config_file: str | None = None,
) -> dict[str, str]:
    """Return the resolved strategy configuration dict for one equity profile in ``t212_bot.conf``."""
    conf_path = os.path.abspath(config_file) if config_file else t212_config_path(cfg_dir)
    return parse_ini_section(
        conf_path,
        profile,
        defaults_section="strategy_defaults",
        exclude_keys=_PROFILE_EXCLUDE_KEYS,
    )


def discover_t212_profiles(
    cfg_dir: str | None = None,
    *,
    config_file: str | None = None,
    only_enabled: bool = True,
) -> list[tuple[str, dict[str, str]]]:
    """Return sorted ``[(profile_name, resolved_cfg), ...]`` from ``t212_bot.conf``."""
    conf_path = os.path.abspath(config_file) if config_file else t212_config_path(cfg_dir)
    return parse_ini_profiles(
        conf_path,
        defaults_section="strategy_defaults",
        runtime_section="runtime",
        only_enabled=only_enabled,
    )


def add_t212_env_file_arg(parser, default_dir: str | None = None) -> None:
    """Register the canonical ``--env-file`` argument for T212 CLI entrypoints."""
    base_dir = default_dir or os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--env-file", default=os.path.join(base_dir, ".env"))


def parse_t212_cli_args(parser, default_dir: str | None = None):
    """Register ``--env-file`` and return parsed CLI arguments for T212 entrypoints."""
    add_t212_env_file_arg(parser, default_dir)
    return parser.parse_args()


def load_t212_environment(
    env_file: str,
    *,
    profile: str | None = None,
    config_file: str | None = None,
    provider_file: str | None = None,
) -> None:
    """Load T212 configuration using one explicit precedence policy.

    Existing process values win, followed by T212 secrets, shared repository
    secrets, an optional equity profile section from ``t212_bot.conf``, and
    the general Trading 212 provider config ``t212.conf``. ``load_dotenv``
    keeps the first value, so later layers only fill gaps.
    """
    cfg_dir = os.path.dirname(os.path.abspath(config_file)) if config_file else None
    eff_prov = provider_file or (t212_provider_config_path(cfg_dir) if cfg_dir else None)
    env_path, root_env_path, prov_path = t212_env_layer_paths(env_file, provider_file=eff_prov)
    bot_conf_path = os.path.abspath(config_file) if config_file else t212_config_path()
    load_dotenv(env_path)
    load_dotenv(root_env_path)
    if profile:
        load_ini_section_env(
            bot_conf_path,
            profile,
            defaults_section="strategy_defaults",
            exclude_keys=_PROFILE_EXCLUDE_KEYS,
        )
    load_dotenv(prov_path)


def load_isolated_t212_cfg(
    env_file: str,
    *,
    profile: str | None = None,
    config_file: str | None = None,
    provider_file: str | None = None,
) -> dict[str, str]:
    """Load T212 provider config, optional profile section, and secrets into an isolated dict without mutating ``os.environ``."""
    cfg_dir = os.path.dirname(os.path.abspath(config_file)) if config_file else None
    eff_prov = provider_file or (t212_provider_config_path(cfg_dir) if cfg_dir else None)
    env_path, root_env_path, prov_path = t212_env_layer_paths(env_file, provider_file=eff_prov)
    bot_conf_path = os.path.abspath(config_file) if config_file else t212_config_path()
    cfg: dict[str, str] = {}
    if os.path.exists(prov_path):
        cfg.update(load_layered_env_config(prov_path))
    if profile and os.path.exists(bot_conf_path):
        cfg.update(load_t212_profile_cfg(profile, config_file=bot_conf_path))
    cfg.update(
        load_layered_env_config(
            root_env_path,
            env_path,
            override_prefixes=("T212_", "YAHOO_"),
        )
    )
    return cfg


def now_str() -> str:
    """Return a clear timestamp in ET and Bucharest time."""
    n = datetime.now(timezone.utc)
    return (
        f"{n.astimezone(ET):%Y-%m-%d %H:%M:%S} ET  |  "
        f"{n.astimezone(BUCHAREST):%H:%M:%S} Bucharest"
    )


def build_t212_client_from_env(
    client_cls,
    creds_fn,
    *,
    include_order_gap: bool = False,
    lower_env: bool = True,
):
    """Instantiate ``client_cls`` using ``creds_fn()`` and standard T212 environment variables."""
    credentials = creds_fn()
    raw_env = required_env("T212_ENV").strip()
    kwargs = {
        "env": raw_env.lower() if _parse_bool_flag(lower_env, True) else raw_env,
        "min_gap_sec": required_float_env("T212_MIN_GAP_SEC"),
        "portfolio_ttl_sec": required_float_env("T212_PORTFOLIO_TTL_SEC"),
    }
    if _parse_bool_flag(include_order_gap, False):
        kwargs["order_min_gap_sec"] = required_float_env("T212_ORDER_MIN_GAP_SEC")
    return client_cls(credentials.key, credentials.secret, **kwargs)
