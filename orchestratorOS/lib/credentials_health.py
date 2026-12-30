"""3-tier polymorphic monitor for venue API credentials and infrastructure account expiry.

Decouples periodic credential / agent-wallet / VPN subscription expiry monitoring from
live trading execution loops (``order_executor_worker.py``, venue bots) and autonomous
AI trading agents (``auto_cryptotrade_executor`` / ``auto_sharetrade_executor``).

Architecture (Open-Closed Principle & 3-tier polymorphism):
- Level 1 pure abstract contract: ``CredentialHealthProbeInterface``
- Level 2 domain abstract bases & registry: ``CredentialHealthProbeBase``,
  ``VenueCredentialProbeBase``, ``InfraAccountProbeBase``, ``CREDENTIAL_HEALTH_PROBE_REGISTRY``
- Level 3 concrete leaf probes: ``AllVenuesCredentialProbe`` (polymorphically invokes
  ``MarketDataProvider.check_execution_auth_health()`` across all configured venues) and
  ``PiaVpnAccountProbe`` (verifies PIA subscription + Dedicated IP expiry via PIA Client API v2) and
  ``AiCliLoginProbe`` (sign-ins of the Claude Code, agy and Qwen CLIs, read from their local credential files) and
  ``ClaudeTokenProbe`` (the one-year Claude token the AI executors use once that sign-in has ended).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
import os
from pathlib import Path
from typing import Any, Optional, Type

from botcore import (
    FileLock,
    _parse_bool_flag,
    is_interval_due,
    load_env_stack,
    require_pos_float,
    required_bool_env,
    required_env,
    required_float_env,
    required_int_env,
    resolve_now_ts,
    safe_float,
    safe_nonneg_float,
    safe_pos_float,
    secret_env,
)
from cachepaths import clean_scalar_str
from core.http import http_request, is_waf_block_403
from core.time_market import normalize_epoch_sec
from providers.base import MarketDataProvider
from state_io import parse_json_payload, read_json_dict
from state_stores.credentials_health_state import CredentialsHealthStateStore

CREDENTIAL_HEALTH_PROBE_REGISTRY: dict[str, Type["CredentialHealthProbeBase"]] = {}

_REQUIRED_CFG_KEYS: tuple[str, ...] = (
    "CREDENTIALS_HEALTH_ENABLED",
    "CREDENTIALS_HEALTH_INTERVAL_SEC",
    "CREDENTIALS_EXPIRY_WARN_DAYS",
    "CREDENTIALS_EXPIRY_CRITICAL_DAYS",
    "PIA_API_BASE_URL",
)

_HTTP_TIMEOUT_SEC: float = 15.0
_PIA_HTTP_HEADERS: dict[str, str] = {
    "User-Agent": "privateinternetaccess.com/3.7.2",
    "Accept": "application/json",
}


def load_credentials_health_config(
    cfg_map: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Load and validate mandatory credentials health monitor policy without static fallbacks."""
    if cfg_map is None:
        load_env_stack()
        enabled = required_bool_env("CREDENTIALS_HEALTH_ENABLED")
        pia_url_raw = required_env("PIA_API_BASE_URL")
        cfg_dict = None
    else:
        cfg_dict = dict(cfg_map)
        for key in _REQUIRED_CFG_KEYS:
            if key not in cfg_dict:
                raise KeyError(f"Missing mandatory credentials health setting: {key}")
        raw_enabled = cfg_dict["CREDENTIALS_HEALTH_ENABLED"]
        s_en = raw_enabled if isinstance(raw_enabled, bool) else (clean_scalar_str(raw_enabled) or "").lower()
        if s_en in {True, "1", "true", "yes", "on"}:
            enabled = True
        elif s_en in {False, "0", "false", "no", "off"}:
            enabled = False
        else:
            raise ValueError(f"Invalid boolean for CREDENTIALS_HEALTH_ENABLED: {raw_enabled!r}")
        pia_url_raw = clean_scalar_str(cfg_dict["PIA_API_BASE_URL"]) or ""

    interval_sec = require_pos_float(
        required_int_env("CREDENTIALS_HEALTH_INTERVAL_SEC", cfg_dict),
        "CREDENTIALS_HEALTH_INTERVAL_SEC",
    )
    warn_days = require_pos_float(
        required_float_env("CREDENTIALS_EXPIRY_WARN_DAYS", cfg_dict),
        "CREDENTIALS_EXPIRY_WARN_DAYS",
    )
    critical_days = require_pos_float(
        required_float_env("CREDENTIALS_EXPIRY_CRITICAL_DAYS", cfg_dict),
        "CREDENTIALS_EXPIRY_CRITICAL_DAYS",
    )
    if critical_days >= warn_days:
        raise ValueError(
            f"CREDENTIALS_EXPIRY_CRITICAL_DAYS ({critical_days}) must be strictly below "
            f"CREDENTIALS_EXPIRY_WARN_DAYS ({warn_days})"
        )
    pia_url = pia_url_raw.rstrip("/")
    if not pia_url.lower().startswith(("http://", "https://")):
        raise ValueError(f"Invalid PIA_API_BASE_URL: {pia_url_raw!r}")

    return {
        "enabled": enabled,
        "interval_sec": interval_sec,
        "warn_days": warn_days,
        "critical_days": critical_days,
        "warning_alert_cooldown_sec": interval_sec * 4.0,
        "critical_alert_cooldown_sec": interval_sec,
        "state_max_age_sec": interval_sec * 3.0,
        "pia_api_base_url": pia_url,
    }


def _normalize_probe_report(
    raw: Mapping[str, Any],
    *,
    default_target: str,
    default_kind: str,
    checked_ts: float,
) -> dict[str, Any]:
    """Normalize any probe result into the canonical persisted report schema (never retaining secrets)."""
    out = dict(raw)
    target = (
        clean_scalar_str(out.get("target"))
        or clean_scalar_str(out.get("venue"))
        or default_target
    ).lower()
    kind = (clean_scalar_str(out.get("kind")) or default_kind).lower()
    status = (clean_scalar_str(out.get("status")) or "ok").lower()
    severity = (clean_scalar_str(out.get("severity")) or "ok").lower()
    alert = _parse_bool_flag(out.get("alert"), False)
    out.update({
        "target": target,
        "kind": kind,
        "status": status,
        "severity": severity,
        "alert": alert,
        "checked_ts": checked_ts,
    })
    return out


# ---------------------------------------------------------------------------
# 3-Tier Polymorphic Probe Hierarchy & Declarative Registry
# ---------------------------------------------------------------------------


class CredentialHealthProbeInterface(ABC):
    """Level 1 pure abstract contract for a read-only credential or subscription health probe."""

    probe_id: str = ""
    kind: str = ""

    @abstractmethod
    def probe(self, *, now_ts: float, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Execute read-only credential/subscription checks and return normalized reports."""


class CredentialHealthProbeBase(CredentialHealthProbeInterface, ABC):
    """Level 2 abstract base auto-registering concrete credential health probes."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        pid = (clean_scalar_str(getattr(cls, "probe_id", "")) or "").lower()
        if pid and not getattr(cls, "__abstractmethods__", None):
            CREDENTIAL_HEALTH_PROBE_REGISTRY[pid] = cls


class VenueCredentialProbeBase(CredentialHealthProbeBase, ABC):
    """Level 2 abstract base for exchange/broker credential probes delegating to MarketDataProvider."""

    kind: str = "venue"


class InfraAccountProbeBase(CredentialHealthProbeBase, ABC):
    """Level 2 abstract base for non-venue infrastructure accounts and subscriptions (VPN, DNS, etc.)."""

    kind: str = "infra"


class AllVenuesCredentialProbe(VenueCredentialProbeBase):
    """Level 3 concrete probe enumerating all configured MarketDataProvider adapters polymorphically."""

    probe_id: str = "venues"

    def __init__(
        self,
        providers_fn: Optional[Callable[[], Sequence[MarketDataProvider]]] = None,
    ) -> None:
        self._providers_fn = providers_fn

    def _resolve_providers(self) -> list[MarketDataProvider]:
        if callable(self._providers_fn):
            return list(self._providers_fn() or ())
        from providers.market_api import api as mkt_api

        raw = getattr(mkt_api, "providers", None)
        if callable(raw):
            return list(raw() or ())
        if isinstance(raw, (list, tuple)):
            return list(raw)
        return []

    def probe(self, *, now_ts: float, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
        warn_d = safe_pos_float(cfg.get("warn_days"), default=14.0) or 14.0
        crit_d = safe_pos_float(cfg.get("critical_days"), default=3.0) or 3.0
        reports: list[dict[str, Any]] = []
        try:
            providers = self._resolve_providers()
        except Exception as exc:  # noqa: BLE001
            return [_normalize_probe_report(
                {
                    "target": "venues",
                    "status": "check_error",
                    "severity": "ok",
                    "alert": False,
                    "message": f"Failed to enumerate MarketDataProvider adapters: {exc}",
                },
                default_target="venues",
                default_kind=self.kind,
                checked_ts=now_ts,
            )]

        for prov in providers:
            prov_name = (clean_scalar_str(getattr(prov, "name", "")) or "venue").lower()
            check_fn = getattr(prov, "check_execution_auth_health", None)
            if not callable(check_fn):
                continue
            try:
                raw_rep = check_fn(warn_days=warn_d, critical_days=crit_d, now_ts=now_ts)
            except Exception as exc:  # noqa: BLE001
                reports.append(_normalize_probe_report(
                    {
                        "target": prov_name,
                        "venue": prov_name,
                        "status": "check_error",
                        "severity": "ok",
                        "alert": False,
                        "message": f"Venue credential check raised {type(exc).__name__}: {exc}",
                    },
                    default_target=prov_name,
                    default_kind=self.kind,
                    checked_ts=now_ts,
                ))
                continue
            if isinstance(raw_rep, Mapping):
                reports.append(_normalize_probe_report(
                    raw_rep,
                    default_target=prov_name,
                    default_kind=self.kind,
                    checked_ts=now_ts,
                ))
        return reports


class PiaVpnAccountProbe(InfraAccountProbeBase):
    """Level 3 concrete probe for Private Internet Access (PIA) subscription & Dedicated IP expiry."""

    probe_id: str = "pia_vpn"

    def __init__(
        self,
        *,
        http_fn: Optional[Callable[..., tuple[int, bytes]]] = None,
        secret_getter: Optional[Callable[[str], str]] = None,
    ) -> None:
        self._http_fn = http_fn or http_request
        self._secret_getter = secret_getter

    def _get_secret(self, key: str) -> str:
        if callable(self._secret_getter):
            return clean_scalar_str(self._secret_getter(key)) or ""
        return clean_scalar_str(secret_env(key, "")) or ""

    def _parse_json_obj(self, body: bytes) -> Any:
        if not body:
            return None
        try:
            return parse_json_payload(body)
        except ValueError:
            return None

    def _probe_account(
        self,
        *,
        base_url: str,
        auth_headers: dict[str, str],
        now_ts: float,
        warn_days: float,
        critical_days: float,
    ) -> dict[str, Any]:
        status_code, body = self._http_fn(
            "GET",
            f"{base_url}/account",
            headers=auth_headers,
            timeout=_HTTP_TIMEOUT_SEC,
        )
        if status_code == 401 or (status_code == 403 and not is_waf_block_403(status_code, body)):
            return _normalize_probe_report(
                {
                    "target": "pia_account",
                    "status": "auth_failed",
                    "severity": "critical",
                    "alert": True,
                    "http_status": status_code,
                    "message": (
                        f"PIA account endpoint rejected auth token (HTTP {status_code}). "
                        "Verify PIA subscription status and PIA_USER/PIA_PASS in .env."
                    ),
                },
                default_target="pia_account",
                default_kind=self.kind,
                checked_ts=now_ts,
            )
        if status_code != 200:
            return _normalize_probe_report(
                {
                    "target": "pia_account",
                    "status": "check_error",
                    "severity": "ok",
                    "alert": False,
                    "http_status": status_code,
                    "message": f"PIA /account probe returned HTTP {status_code}.",
                },
                default_target="pia_account",
                default_kind=self.kind,
                checked_ts=now_ts,
            )
        data = self._parse_json_obj(body)
        if not isinstance(data, dict):
            return _normalize_probe_report(
                {
                    "target": "pia_account",
                    "status": "check_error",
                    "severity": "ok",
                    "alert": False,
                    "message": "PIA /account returned non-dict payload.",
                },
                default_target="pia_account",
                default_kind=self.kind,
                checked_ts=now_ts,
            )

        plan = clean_scalar_str(data.get("plan")) or ""
        active = _parse_bool_flag(data.get("active"), True) if "active" in data else True
        expired_flag = _parse_bool_flag(data.get("expired"), False)
        canceled = _parse_bool_flag(data.get("canceled"), False)
        cancel_note = " (auto-renew canceled)" if canceled else ""

        exp_ts = safe_pos_float(data.get("expiration_time"), default=None)
        days_rem_raw = safe_float(data.get("days_remaining"), default=None)
        if exp_ts is None and days_rem_raw is not None:
            exp_ts = now_ts + days_rem_raw * 86400.0

        base_info: dict[str, Any] = {
            "target": "pia_account",
            "plan": plan,
            "active": active,
            "canceled": canceled,
        }
        expiry = MarketDataProvider.classify_credential_expiry(
            exp_ts,
            now_ts=now_ts,
            warn_days=warn_days,
            critical_days=critical_days,
        )
        if expiry is not None:
            exp_status, exp_severity, exp_alert, remaining_days, valid_until_s = expiry
            base_info["valid_until_ts"] = valid_until_s
            base_info["remaining_days"] = remaining_days
        else:
            exp_status, exp_severity, exp_alert, remaining_days = "ok", "ok", False, None

        if expired_flag or not active or exp_status == "expired":
            return _normalize_probe_report(
                {
                    **base_info,
                    "status": "expired",
                    "severity": "critical",
                    "alert": True,
                    "message": (
                        f"PIA VPN subscription ({plan or 'unknown plan'}) is EXPIRED or inactive{cancel_note}. "
                        "Renew the PIA VPN account immediately to keep the trading VPN tunnel and Dedicated IP active."
                    ),
                },
                default_target="pia_account",
                default_kind=self.kind,
                checked_ts=now_ts,
            )
        if exp_alert and remaining_days is not None:
            urgency = "Renew immediately" if exp_status == "critical" else "Plan renewal"
            return _normalize_probe_report(
                {
                    **base_info,
                    "status": exp_status,
                    "severity": exp_severity,
                    "alert": True,
                    "message": (
                        f"PIA VPN subscription ({plan or 'active'}) expires in {remaining_days:.1f} day(s){cancel_note}. "
                        f"{urgency} in the Private Internet Access billing dashboard before VPN connectivity halts."
                    ),
                },
                default_target="pia_account",
                default_kind=self.kind,
                checked_ts=now_ts,
            )
        return _normalize_probe_report(
            {**base_info, "status": "ok", "severity": "ok", "alert": False},
            default_target="pia_account",
            default_kind=self.kind,
            checked_ts=now_ts,
        )

    def _probe_dedicated_ips(
        self,
        *,
        base_url: str,
        auth_headers: dict[str, str],
        dip_specs: Sequence[tuple[str, str, str, str]],
        now_ts: float,
        warn_days: float,
        critical_days: float,
    ) -> list[dict[str, Any]]:
        if not dip_specs:
            return []
        status_code, body = self._http_fn(
            "POST",
            f"{base_url}/dedicated_ip",
            headers=auth_headers,
            payload={"tokens": [tok for _, _, _, tok in dip_specs]},
            timeout=_HTTP_TIMEOUT_SEC,
        )
        if status_code == 401 or (status_code == 403 and not is_waf_block_403(status_code, body)):
            return [
                _normalize_probe_report(
                    {
                        "target": target_id,
                        "status": "auth_failed",
                        "severity": "critical",
                        "alert": True,
                        "http_status": status_code,
                        "message": (
                            f"PIA Dedicated IP probe for {label} rejected (HTTP {status_code}). "
                            "Check PIA account status and Dedicated IP add-on renewal."
                        ),
                    },
                    default_target=target_id,
                    default_kind=self.kind,
                    checked_ts=now_ts,
                )
                for target_id, label, _, _ in dip_specs
            ]
        if status_code != 200:
            return [
                _normalize_probe_report(
                    {
                        "target": target_id,
                        "status": "check_error",
                        "severity": "ok",
                        "alert": False,
                        "http_status": status_code,
                        "message": f"PIA /dedicated_ip probe for {label} returned HTTP {status_code}.",
                    },
                    default_target=target_id,
                    default_kind=self.kind,
                    checked_ts=now_ts,
                )
                for target_id, label, _, _ in dip_specs
            ]
        payload = self._parse_json_obj(body)
        if not isinstance(payload, list):
            return [
                _normalize_probe_report(
                    {
                        "target": target_id,
                        "status": "check_error",
                        "severity": "ok",
                        "alert": False,
                        "message": f"PIA /dedicated_ip returned non-list payload for {label}.",
                    },
                    default_target=target_id,
                    default_kind=self.kind,
                    checked_ts=now_ts,
                )
                for target_id, label, _, _ in dip_specs
            ]

        by_token: dict[str, dict[str, Any]] = {}
        for item in payload:
            if isinstance(item, dict):
                tok_val = clean_scalar_str(item.get("token"))
                if tok_val:
                    by_token[tok_val] = item

        reports: list[dict[str, Any]] = []
        for idx, (target_id, label, impact_note, raw_tok) in enumerate(dip_specs):
            entry = by_token.get(raw_tok)
            if entry is None and idx < len(payload) and isinstance(payload[idx], dict):
                entry = payload[idx]
            if not isinstance(entry, dict):
                reports.append(_normalize_probe_report(
                    {
                        "target": target_id,
                        "status": "invalid_key",
                        "severity": "critical",
                        "alert": True,
                        "message": (
                            f"PIA Dedicated IP token for {label} was not recognized by PIA API. "
                            f"{impact_note}"
                        ),
                    },
                    default_target=target_id,
                    default_kind=self.kind,
                    checked_ts=now_ts,
                ))
                continue

            dip_status = (clean_scalar_str(entry.get("status")) or "").lower()
            region_id = clean_scalar_str(entry.get("id")) or ""
            dip_ip = clean_scalar_str(entry.get("ip")) or ""
            base_info: dict[str, Any] = {
                "target": target_id,
                "dip_status": dip_status,
                "region_id": region_id,
                "dip_ip": dip_ip,
            }
            expiry = MarketDataProvider.classify_credential_expiry(
                entry.get("dip_expire"),
                now_ts=now_ts,
                warn_days=warn_days,
                critical_days=critical_days,
            )
            if expiry is not None:
                exp_status, exp_severity, exp_alert, remaining_days, valid_until_s = expiry
                base_info["valid_until_ts"] = valid_until_s
                base_info["remaining_days"] = remaining_days
            else:
                exp_status, exp_severity, exp_alert, remaining_days = "ok", "ok", False, None

            if dip_status and dip_status != "active":
                reports.append(_normalize_probe_report(
                    {
                        **base_info,
                        "status": "expired" if dip_status == "expired" else "invalid_key",
                        "severity": "critical",
                        "alert": True,
                        "message": (
                            f"PIA Dedicated IP {label} ({region_id or dip_ip or 'unknown'}) has status='{dip_status}'. "
                            f"{impact_note}"
                        ),
                    },
                    default_target=target_id,
                    default_kind=self.kind,
                    checked_ts=now_ts,
                ))
                continue
            if exp_status == "expired":
                reports.append(_normalize_probe_report(
                    {
                        **base_info,
                        "status": "expired",
                        "severity": "critical",
                        "alert": True,
                        "message": (
                            f"PIA Dedicated IP {label} ({region_id or dip_ip or 'unknown'}) has EXPIRED. "
                            f"{impact_note}"
                        ),
                    },
                    default_target=target_id,
                    default_kind=self.kind,
                    checked_ts=now_ts,
                ))
                continue
            if exp_alert and remaining_days is not None:
                reports.append(_normalize_probe_report(
                    {
                        **base_info,
                        "status": exp_status,
                        "severity": exp_severity,
                        "alert": True,
                        "message": (
                            f"PIA Dedicated IP {label} ({region_id or dip_ip or 'unknown'}) expires in "
                            f"{remaining_days:.1f} day(s). {impact_note}"
                        ),
                    },
                    default_target=target_id,
                    default_kind=self.kind,
                    checked_ts=now_ts,
                ))
                continue
            reports.append(_normalize_probe_report(
                {**base_info, "status": "ok", "severity": "ok", "alert": False},
                default_target=target_id,
                default_kind=self.kind,
                checked_ts=now_ts,
            ))
        return reports

    def probe(self, *, now_ts: float, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
        user = self._get_secret("PIA_ACCOUNT_USER") or self._get_secret("PIA_USER")
        password = self._get_secret("PIA_PASS")
        if not user and not password:
            return [_normalize_probe_report(
                {
                    "target": "pia_account",
                    "status": "disabled",
                    "severity": "ok",
                    "alert": False,
                    "message": "PIA_USER/PIA_PASS not configured.",
                },
                default_target="pia_account",
                default_kind=self.kind,
                checked_ts=now_ts,
            )]
        if not user or not password:
            return [_normalize_probe_report(
                {
                    "target": "pia_account",
                    "status": "invalid_key",
                    "severity": "critical",
                    "alert": True,
                    "message": "Incomplete PIA VPN credentials in .env (missing PIA_USER or PIA_PASS).",
                },
                default_target="pia_account",
                default_kind=self.kind,
                checked_ts=now_ts,
            )]

        base_url = (clean_scalar_str(cfg.get("pia_api_base_url")) or "").rstrip("/")
        warn_d = safe_pos_float(cfg.get("warn_days"), default=14.0) or 14.0
        crit_d = safe_pos_float(cfg.get("critical_days"), default=3.0) or 3.0

        tok_status, tok_body = self._http_fn(
            "POST",
            f"{base_url}/token",
            headers=dict(_PIA_HTTP_HEADERS),
            form={"username": user, "password": password},
            timeout=_HTTP_TIMEOUT_SEC,
        )
        if tok_status == 401 or (tok_status == 403 and not is_waf_block_403(tok_status, tok_body)):
            return [_normalize_probe_report(
                {
                    "target": "pia_account",
                    "status": "auth_failed",
                    "severity": "critical",
                    "alert": True,
                    "http_status": tok_status,
                    "message": (
                        f"PIA VPN account login failed (HTTP {tok_status}). "
                        "Verify PIA_USER/PIA_PASS in .env and confirm the PIA subscription has not expired."
                    ),
                },
                default_target="pia_account",
                default_kind=self.kind,
                checked_ts=now_ts,
            )]
        if tok_status != 200:
            return [_normalize_probe_report(
                {
                    "target": "pia_account",
                    "status": "check_error",
                    "severity": "ok",
                    "alert": False,
                    "http_status": tok_status,
                    "message": f"PIA /token endpoint returned HTTP {tok_status}.",
                },
                default_target="pia_account",
                default_kind=self.kind,
                checked_ts=now_ts,
            )]
        tok_data = self._parse_json_obj(tok_body)
        token = clean_scalar_str(tok_data.get("token")) if isinstance(tok_data, dict) else None
        if not token:
            return [_normalize_probe_report(
                {
                    "target": "pia_account",
                    "status": "check_error",
                    "severity": "ok",
                    "alert": False,
                    "message": "PIA /token response did not contain a valid token.",
                },
                default_target="pia_account",
                default_kind=self.kind,
                checked_ts=now_ts,
            )]

        auth_headers = {**_PIA_HTTP_HEADERS, "Authorization": f"Token {token}"}
        reports: list[dict[str, Any]] = [
            self._probe_account(
                base_url=base_url,
                auth_headers=auth_headers,
                now_ts=now_ts,
                warn_days=warn_d,
                critical_days=crit_d,
            )
        ]

        dip_specs: list[tuple[str, str, str, str]] = []
        tok_de = self._get_secret("PIA_DIP_TOKEN_FRANKFURT") or self._get_secret("PIA_DIP_TOKEN")
        if tok_de:
            dip_specs.append((
                "pia_dip_frankfurt",
                "Frankfurt",
                "Renew the Dedicated IP add-on in PIA dashboard and update PIA_DIP_TOKEN_FRANKFURT in .env "
                "(loss of the whitelisted Frankfurt static IP breaks exchange IP whitelists with -2015).",
                tok_de,
            ))
        tok_be = self._get_secret("PIA_DIP_TOKEN_BELGIUM")
        if tok_be:
            dip_specs.append((
                "pia_dip_belgium",
                "Belgium",
                "Renew the Belgium fallback Dedicated IP add-on in PIA dashboard and update PIA_DIP_TOKEN_BELGIUM in .env.",
                tok_be,
            ))
        if dip_specs:
            reports.extend(
                self._probe_dedicated_ips(
                    base_url=base_url,
                    auth_headers=auth_headers,
                    dip_specs=dip_specs,
                    now_ts=now_ts,
                    warn_days=warn_d,
                    critical_days=crit_d,
                )
            )
        return reports


class AiCliLoginProbe(InfraAccountProbeBase):
    """Level 3 concrete probe for the AI CLI sign-ins: only Claude Code records a date after which it must sign in again."""

    probe_id: str = "ai_cli_logins"
    # target, credential file under the home folder, token section, refresh key, sign-in expiry key, how to renew
    LOGINS: tuple[tuple[str, str, str, str, str, str], ...] = (
        ("claude_login", ".claude/.credentials.json", "claudeAiOauth", "refreshToken", "refreshTokenExpiresAt",
         "~/.local/bin/claude auth login"),
        ("agy_bot_login", "agy_bot_home/.gemini/antigravity-cli/antigravity-oauth-token", "token", "refresh_token", "",
         "HOME=~/agy_bot_home ~/.local/bin/agy login"),
        ("agy_ui_login", ".gemini/antigravity-cli/antigravity-oauth-token", "token", "refresh_token", "",
         "~/.local/bin/agy login"),
        ("qwen_login", ".qwen/subscription_credentials.json", "tokens", "refresh_token", "",
         "~/.local/bin/qwen, then /auth"),
    )

    def __init__(self, home: Optional[str | os.PathLike[str]] = None) -> None:
        self._home = Path(home) if home is not None else Path.home()

    def probe(self, *, now_ts: float, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
        reports: list[dict[str, Any]] = []
        for target, rel_path, section, refresh_key, expiry_key, renew_cmd in self.LOGINS:
            tokens = read_json_dict(self._home / rel_path, default={}).get(section)
            report: dict[str, Any] = {"target": target, "status": "ok", "severity": "ok", "alert": False}
            if not isinstance(tokens, Mapping) or not clean_scalar_str(tokens.get(refresh_key)):
                report.update(
                    status="invalid_key", severity="critical", alert=True,
                    message=f"No renewable sign-in in ~/{rel_path}. Sign in over SSH on PROD: {renew_cmd}",
                )
            elif expiry_key and (expiry := MarketDataProvider.classify_credential_expiry(
                tokens.get(expiry_key), now_ts=now_ts, warn_days=cfg["warn_days"], critical_days=cfg["critical_days"],
            )) is not None:
                status, severity, alert, remaining_days, valid_until_ts = expiry
                report.update(
                    status=status, severity=severity, alert=alert, remaining_days=remaining_days, valid_until_ts=valid_until_ts,
                    message=f"The sign-in ends in {remaining_days:.1f} day(s) and use does not extend it. "
                            f"Sign in again over SSH on PROD: {renew_cmd}",
                )
            reports.append(_normalize_probe_report(
                report, default_target=target, default_kind=self.kind, checked_ts=now_ts,
            ))
        return reports


class ClaudeTokenProbe(InfraAccountProbeBase):
    """Level 3 concrete probe for the one-year Claude token: it does not tell when it ends, so ``.env`` holds the day."""

    probe_id: str = "claude_token"

    def probe(self, *, now_ts: float, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
        if not secret_env("CLAUDE_CODE_TOKEN"):
            return []
        expiry = MarketDataProvider.classify_credential_expiry(
            normalize_epoch_sec(secret_env("CLAUDE_CODE_TOKEN_EXPIRES"), default=None, allow_iso=True),
            now_ts=now_ts, warn_days=cfg["warn_days"], critical_days=cfg["critical_days"],
        )
        status, severity, alert, remaining_days, valid_until_ts = expiry or ("invalid_key", "critical", True, None, None)
        ends = f"ends in {remaining_days:.1f} day(s)" if expiry else "has no readable CLAUDE_CODE_TOKEN_EXPIRES in .env"
        return [_normalize_probe_report(
            {
                "status": status, "severity": severity, "alert": alert,
                "remaining_days": remaining_days, "valid_until_ts": valid_until_ts,
                "message": f"The one-year Claude token of the AI executors {ends}. Store a new one over SSH on PROD: "
                           "./orchestratorOS/run_python.sh orchestratorOS/admin/set_claude_token.py",
            },
            default_target=self.probe_id, default_kind=self.kind, checked_ts=now_ts,
        )]


# ---------------------------------------------------------------------------
# Coordinator & Passive Telemetry Summary Reader
# ---------------------------------------------------------------------------


def _build_default_probes(
    probes: Optional[Sequence[CredentialHealthProbeInterface]] = None,
) -> list[CredentialHealthProbeInterface]:
    if probes is not None:
        return list(probes)
    return [cls() for cls in CREDENTIAL_HEALTH_PROBE_REGISTRY.values()]


def run_credentials_health_check(
    workspace_dir: Optional[str] = None,
    *,
    now_ts: Optional[float] = None,
    cfg: Optional[Mapping[str, Any]] = None,
    probes: Optional[Sequence[CredentialHealthProbeInterface]] = None,
    targets: Optional[Sequence[str]] = None,
    force: bool = False,
    dry_run: bool = False,
    event_handler: Optional[Callable[[dict[str, Any]], None]] = None,
    state_path: Optional[str | os.PathLike[str]] = None,
) -> dict[str, Any]:
    """Run one periodic read-only credentials & infrastructure expiry check with persistent cooldowns."""
    eff_cfg = load_credentials_health_config(cfg)
    eff_now = resolve_now_ts(now_ts)
    if not eff_cfg["enabled"] and not force:
        return {
            "status": "disabled",
            "checked_ts": eff_now,
            "targets": {},
            "alerts_dispatched": [],
            "degraded_targets": [],
        }

    resolved_state_path = (
        Path(state_path)
        if state_path is not None
        else CredentialsHealthStateStore.default_state_path(workspace_dir)
    )
    lock_path = str(resolved_state_path) + ".run.lock"
    os.makedirs(resolved_state_path.parent, exist_ok=True)
    target_filter = {
        clean_scalar_str(t).lower()
        for t in (targets or ())
        if clean_scalar_str(t)
    }

    with FileLock(lock_path, timeout=30.0):
        prev_state = CredentialsHealthStateStore.load_state(resolved_state_path)
        prev_run_ts = safe_nonneg_float(prev_state.get("last_run_ts"), default=0.0) or 0.0
        if (
            not force
            and not dry_run
            and not target_filter
            and prev_run_ts > 0.0
            and eff_now >= prev_run_ts
            # Cron fires once per interval: keep 10% slack so start jitter never skips a scheduled run.
            and not is_interval_due(eff_now, prev_run_ts, eff_cfg["interval_sec"] * 0.9, force=False)
        ):
            return {
                "status": "not_due",
                "checked_ts": eff_now,
                "last_run_ts": prev_run_ts,
                "targets": dict(prev_state.get("targets") or {}),
                "alerts_dispatched": [],
                "degraded_targets": [
                    k
                    for k, v in (prev_state.get("targets") or {}).items()
                    if isinstance(v, Mapping) and _parse_bool_flag(v.get("alert"), False)
                ],
            }

        prev_targets = dict(prev_state.get("targets") or {})
        prev_cooldowns_raw = prev_state.get("alert_cooldowns")
        alert_cooldowns: dict[str, float] = {}
        if isinstance(prev_cooldowns_raw, Mapping):
            for ck, cv in prev_cooldowns_raw.items():
                if (cv_f := safe_pos_float(cv, default=None)) is not None and clean_scalar_str(ck):
                    alert_cooldowns[str(ck)] = cv_f

        active_probes = _build_default_probes(probes)
        collected: list[dict[str, Any]] = []
        for probe_obj in active_probes:
            try:
                probe_reports = probe_obj.probe(now_ts=eff_now, cfg=eff_cfg) or []
            except Exception as exc:  # noqa: BLE001
                pid = (clean_scalar_str(getattr(probe_obj, "probe_id", "")) or "probe").lower()
                pkind = (clean_scalar_str(getattr(probe_obj, "kind", "")) or "infra").lower()
                probe_reports = [_normalize_probe_report(
                    {
                        "target": pid,
                        "status": "check_error",
                        "severity": "ok",
                        "alert": False,
                        "message": f"Probe '{pid}' crashed: {type(exc).__name__}: {exc}",
                    },
                    default_target=pid,
                    default_kind=pkind,
                    checked_ts=eff_now,
                )]
            for rep in probe_reports:
                if not isinstance(rep, Mapping):
                    continue
                norm = _normalize_probe_report(
                    rep,
                    default_target=getattr(probe_obj, "probe_id", "target") or "target",
                    default_kind=getattr(probe_obj, "kind", "infra") or "infra",
                    checked_ts=eff_now,
                )
                if target_filter and norm["target"] not in target_filter:
                    continue
                collected.append(norm)

        merged_targets = dict(prev_targets)
        alerts_dispatched: list[dict[str, Any]] = []
        degraded_targets: list[str] = []

        for rep in collected:
            t_key = rep["target"]
            merged_targets[t_key] = rep
            if rep["status"] in ("ok", "disabled"):
                # Clear prior cooldown entries on recovery so a future regression alerts immediately.
                prefix = f"{t_key}:"
                for existing_key in [k for k in alert_cooldowns if k.startswith(prefix)]:
                    alert_cooldowns.pop(existing_key, None)
                continue
            if not rep["alert"]:
                continue

            degraded_targets.append(t_key)
            severity = rep["severity"]
            cooldown_sec = (
                eff_cfg["critical_alert_cooldown_sec"]
                if severity == "critical"
                else eff_cfg["warning_alert_cooldown_sec"]
            )
            cd_key = f"{t_key}:{rep['status']}"
            last_alert_ts = alert_cooldowns.get(cd_key, 0.0)
            due_alert = (
                last_alert_ts <= 0.0
                or eff_now < last_alert_ts
                or (eff_now - last_alert_ts) >= cooldown_sec
            )
            if not due_alert:
                continue
            if not dry_run:
                alert_cooldowns[cd_key] = eff_now
                if callable(event_handler):
                    try:
                        event_handler(rep)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[credentials_monitor] alert dispatch failed for {t_key}: {exc}")
            alerts_dispatched.append(rep)

        new_state = {
            "last_run_ts": eff_now if not target_filter else (prev_run_ts or eff_now),
            "last_check_ts": eff_now,
            "interval_sec": eff_cfg["interval_sec"],
            "warn_days": eff_cfg["warn_days"],
            "critical_days": eff_cfg["critical_days"],
            "targets": merged_targets,
            "alert_cooldowns": alert_cooldowns,
        }
        if not dry_run:
            CredentialsHealthStateStore.save_state(resolved_state_path, new_state)

        return {
            "status": "degraded" if degraded_targets else "ok",
            "checked_ts": eff_now,
            "targets": {r["target"]: r for r in collected} if target_filter else merged_targets,
            "alerts_dispatched": alerts_dispatched,
            "degraded_targets": degraded_targets,
            "state_path": str(resolved_state_path),
        }


def read_degraded_credentials_summary(
    workspace_dir: str,
    *,
    now_ts: Optional[float] = None,
    max_age_sec: Optional[float] = None,
    read_json_fn: Optional[Callable[[str], Any]] = None,
) -> list[dict[str, Any]]:
    """Passively read degraded credential/subscription alerts from disk for nightly SRE telemetry.

    Returns an empty list when healthy, absent, or stale so healthy runs add zero prompt tokens.
    """
    eff_now = resolve_now_ts(now_ts)
    _, state, age_sec = CredentialsHealthStateStore.inspect_workspace(
        workspace_dir,
        now_ts=eff_now,
        read_json_fn=read_json_fn,
    )
    if not isinstance(state, Mapping):
        return []
    targets = state.get("targets")
    if not isinstance(targets, Mapping):
        return []

    derived_max_age = safe_pos_float(max_age_sec, default=None)
    if derived_max_age is None:
        state_interval = safe_pos_float(state.get("interval_sec"), default=21600.0) or 21600.0
        derived_max_age = state_interval * 3.0

    last_check = normalize_epoch_sec(state.get("last_check_ts") or state.get("last_run_ts"), default=None)
    if last_check is not None:
        if last_check > eff_now + 60.0 or (eff_now - last_check) > derived_max_age:
            return []
    elif age_sec is not None and age_sec > derived_max_age:
        return []

    degraded: list[dict[str, Any]] = []
    for t_key, item in sorted(targets.items()):
        if not isinstance(item, Mapping):
            continue
        if not _parse_bool_flag(item.get("alert"), False):
            continue
        entry: dict[str, Any] = {
            "target": clean_scalar_str(item.get("target")) or str(t_key),
            "kind": clean_scalar_str(item.get("kind")) or "unknown",
            "status": clean_scalar_str(item.get("status")) or "warning",
            "severity": clean_scalar_str(item.get("severity")) or "warning",
            "message": clean_scalar_str(item.get("message")) or "",
        }
        if item.get("remaining_days") is not None:
            entry["remaining_days"] = item.get("remaining_days")
        degraded.append(entry)
    return degraded
