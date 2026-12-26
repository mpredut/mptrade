"""Tests for the decoupled periodic venue credentials & PIA VPN expiry health monitor."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from orchestratorOS.admin import monitor_credentials_health as mch
from orchestratorOS.lib.credentials_health import (
    AiCliLoginProbe,
    AllVenuesCredentialProbe,
    CREDENTIAL_HEALTH_PROBE_REGISTRY,
    ClaudeTokenProbe,
    PiaVpnAccountProbe,
    load_credentials_health_config,
    read_degraded_credentials_summary,
    run_credentials_health_check,
)
from state_stores.credentials_health_state import CredentialsHealthStateStore


def _base_cfg(**overrides):
    cfg = {
        "CREDENTIALS_HEALTH_ENABLED": True,
        "CREDENTIALS_HEALTH_INTERVAL_SEC": 21600,
        "CREDENTIALS_EXPIRY_WARN_DAYS": 14,
        "CREDENTIALS_EXPIRY_CRITICAL_DAYS": 3,
        "PIA_API_BASE_URL": "https://www.privateinternetaccess.com/api/client/v2",
    }
    cfg.update(overrides)
    return cfg


def test_credentials_health_config_validation_and_formulaic_derivations() -> None:
    cfg = load_credentials_health_config(_base_cfg())
    assert cfg["enabled"] is True
    assert cfg["interval_sec"] == pytest.approx(21600.0)
    assert cfg["warn_days"] == pytest.approx(14.0)
    assert cfg["critical_days"] == pytest.approx(3.0)
    assert cfg["warning_alert_cooldown_sec"] == pytest.approx(86400.0)
    assert cfg["critical_alert_cooldown_sec"] == pytest.approx(21600.0)
    assert cfg["state_max_age_sec"] == pytest.approx(64800.0)
    assert "venues" in CREDENTIAL_HEALTH_PROBE_REGISTRY
    assert "pia_vpn" in CREDENTIAL_HEALTH_PROBE_REGISTRY
    assert "ai_cli_logins" in CREDENTIAL_HEALTH_PROBE_REGISTRY

    with pytest.raises(KeyError):
        bad = _base_cfg()
        bad.pop("PIA_API_BASE_URL")
        load_credentials_health_config(bad)

    with pytest.raises(ValueError):
        load_credentials_health_config(_base_cfg(CREDENTIALS_EXPIRY_CRITICAL_DAYS=14, CREDENTIALS_EXPIRY_WARN_DAYS=14))

    with pytest.raises(ValueError):
        load_credentials_health_config(_base_cfg(PIA_API_BASE_URL="ftp://invalid"))


def test_binance_provider_check_execution_auth_health(monkeypatch) -> None:
    from providers import binance_provider as bp_mod
    from providers.binance_provider import BinanceProvider

    now_s = 1_796_570_000.0
    prov = BinanceProvider(live_enabled=True)

    # 1. Auth/IP whitelist rejection (-2015) -> critical alert
    class _Err2015(Exception):
        code = -2015

    fake_bapi = SimpleNamespace(
        client=SimpleNamespace(
            get_account_api_permissions=lambda: (_ for _ in ()).throw(_Err2015("APIError(code=-2015): Invalid API-key, IP, or permissions"))
        )
    )
    monkeypatch.setattr(bp_mod, "_get_bapi", lambda: fake_bapi)
    rep_2015 = prov.check_execution_auth_health(now_ts=now_s)
    assert rep_2015["status"] == "auth_failed"
    assert rep_2015["severity"] == "critical"
    assert rep_2015["alert"] is True

    # 2. Spot trading permission disabled -> critical permission_error
    fake_bapi.client.get_account_api_permissions = lambda: {
        "ipRestrict": True,
        "enableSpotAndMarginTrading": False,
    }
    rep_perm = prov.check_execution_auth_health(now_ts=now_s)
    assert rep_perm["status"] == "permission_error"
    assert rep_perm["alert"] is True

    # 3. 90-day unrestricted-IP expiry within warn window (8 days)
    fake_bapi.client.get_account_api_permissions = lambda: {
        "ipRestrict": False,
        "enableSpotAndMarginTrading": True,
        "tradingAuthorityExpirationTime": int((now_s + 8.0 * 86400.0) * 1000),
    }
    rep_warn = prov.check_execution_auth_health(now_ts=now_s, warn_days=14.0, critical_days=3.0)
    assert rep_warn["status"] == "expiring_soon"
    assert rep_warn["severity"] == "warning"
    assert rep_warn["alert"] is True
    assert rep_warn["remaining_days"] == pytest.approx(8.0)

    # 4. Broken Ed25519 WS key when BINANCE_API_KEY_WS is configured -> invalid_key
    fake_bapi.client.get_account_api_permissions = lambda: {
        "ipRestrict": True,
        "enableSpotAndMarginTrading": True,
    }
    fake_creds = SimpleNamespace(api_key_ws="ws_key_123")
    fake_http = SimpleNamespace(_load_ed25519_signing_key=lambda: None)
    orig_import = bp_mod.importlib.import_module

    def _patched_import(name, *a, **kw):
        if name == "credentials":
            return fake_creds
        if name == "core.http":
            return fake_http
        return orig_import(name, *a, **kw)

    monkeypatch.setattr(bp_mod.importlib, "import_module", _patched_import)
    rep_ws_bad = prov.check_execution_auth_health(now_ts=now_s)
    assert rep_ws_bad["status"] == "invalid_key"
    assert rep_ws_bad["alert"] is True

    # 5. Healthy IP-restricted key + valid Ed25519 key
    fake_http._load_ed25519_signing_key = lambda: object()
    rep_ok = prov.check_execution_auth_health(now_ts=now_s)
    assert rep_ok["status"] == "ok"
    assert rep_ok["alert"] is False
    assert rep_ok["ws_ed25519_ok"] is True

    # 6. Transient network error -> check_error (no false alert)
    fake_bapi.client.get_account_api_permissions = lambda: (_ for _ in ()).throw(TimeoutError("read timed out"))
    rep_net = prov.check_execution_auth_health(now_ts=now_s)
    assert rep_net["status"] == "check_error"
    assert rep_net["alert"] is False


def test_kraken_provider_check_execution_auth_health(monkeypatch) -> None:
    from providers import kraken_provider as kp_mod
    from providers.kraken_provider import KrakenProvider

    # 1. Injected client healthy
    prov_ok = KrakenProvider(client=SimpleNamespace(balance=lambda: {"ZUSD": "100.0"}))
    rep_ok = prov_ok.check_execution_auth_health()
    assert rep_ok["status"] == "ok"
    assert rep_ok["alert"] is False

    # 2. Injected client invalid key -> critical alert
    prov_bad = KrakenProvider(
        client=SimpleNamespace(balance=lambda: (_ for _ in ()).throw(RuntimeError("Kraken Balance: ['EAPI:Invalid key']")))
    )
    rep_bad = prov_bad.check_execution_auth_health()
    assert rep_bad["status"] == "auth_failed"
    assert rep_bad["severity"] == "critical"
    assert rep_bad["alert"] is True

    # 3. Transient nonce/rate-limit error -> check_error (no alert)
    prov_rl = KrakenProvider(
        client=SimpleNamespace(balance=lambda: (_ for _ in ()).throw(RuntimeError("EAPI:Rate limit exceeded")))
    )
    rep_rl = prov_rl.check_execution_auth_health()
    assert rep_rl["status"] == "check_error"
    assert rep_rl["alert"] is False

    # 4. Transfer profile configured alongside fleet profile -> both checked
    monkeypatch.setattr(
        kp_mod,
        "env_values_map",
        lambda *_a, **_kw: {
            "KRAKEN_API_KEY": "k1",
            "KRAKEN_API_SECRET": "s1",
            "KRAKEN_API_KEY_TRANSFER": "k_tr",
            "KRAKEN_API_SECRET_TRANSFER": "s_tr",
        },
    )
    seen_keys: list[str] = []

    def _fake_build(api_key=None, api_secret=None):
        seen_keys.append(str(api_key))
        if api_key == "k_tr":
            return SimpleNamespace(balance=lambda: (_ for _ in ()).throw(RuntimeError("EGeneral:Permission denied")))
        return SimpleNamespace(balance=lambda: {"ZUSD": "10"})

    prov_multi = KrakenProvider()
    monkeypatch.setattr(prov_multi, "build_client", _fake_build)
    rep_multi = prov_multi.check_execution_auth_health()
    assert seen_keys == ["k1", "k_tr"]
    assert rep_multi["status"] == "auth_failed"
    assert rep_multi["profile"] == "Kraken TRANSFER"
    assert rep_multi["alert"] is True


def test_t212_provider_check_execution_auth_health() -> None:
    from providers.t212_provider import T212Provider

    prov_ok = T212Provider(
        client=SimpleNamespace(env="live", check_auth_status=lambda: (200, {"id": 42, "currencyCode": "EUR"}))
    )
    rep_ok = prov_ok.check_execution_auth_health()
    assert rep_ok["status"] == "ok"
    assert rep_ok["alert"] is False
    assert rep_ok["currency_code"] == "EUR"

    prov_401 = T212Provider(client=SimpleNamespace(env="live", check_auth_status=lambda: (401, None)))
    rep_401 = prov_401.check_execution_auth_health()
    assert rep_401["status"] == "auth_failed"
    assert rep_401["severity"] == "critical"
    assert rep_401["alert"] is True

    prov_429 = T212Provider(client=SimpleNamespace(env="live", check_auth_status=lambda: (429, None)))
    rep_429 = prov_429.check_execution_auth_health()
    assert rep_429["status"] == "check_error"
    assert rep_429["alert"] is False

    prov_waf = T212Provider(client=SimpleNamespace(env="live", check_auth_status=lambda: (403, {"waf_blocked": True})))
    rep_waf = prov_waf.check_execution_auth_health()
    assert rep_waf["status"] == "check_error"
    assert rep_waf["alert"] is False


def test_core_http_default_user_agent_and_waf_403_classifier(monkeypatch) -> None:
    """core.http injects a non-urllib default User-Agent across http_request/fetch_json_post/http_post_status."""
    import io
    import urllib.request
    import core.http as ch

    seen_headers: list[dict[str, str]] = []

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"ok": true}'

    def _fake_urlopen(req, timeout=None):
        del timeout
        seen_headers.append({k.lower(): v for k, v in req.header_items()})
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    st, _ = ch.http_request("GET", "https://example.test/api")
    assert st == 200
    assert seen_headers[-1].get("user-agent") == ch.DEFAULT_HTTP_USER_AGENT

    # Caller-provided User-Agent (any casing) must be preserved
    st2, _ = ch.http_request("GET", "https://example.test/api", headers={"user-agent": "custom-agent/2.0"})
    assert st2 == 200
    assert seen_headers[-1].get("user-agent") == "custom-agent/2.0"

    res = ch.fetch_json_post("https://example.test/info", {"type": "ping"})
    assert res == {"ok": True}
    assert seen_headers[-1].get("user-agent") == ch.DEFAULT_HTTP_USER_AGENT

    code = ch.http_post_status("https://example.test/ntfy", b"hi", urlopen_fn=_fake_urlopen)
    assert code == 200
    assert seen_headers[-1].get("user-agent") == ch.DEFAULT_HTTP_USER_AGENT

    assert ch.is_waf_block_403(403, b"error code: 1010\n") is True
    assert ch.is_waf_block_403(403, b"<html>Attention Required! | Cloudflare</html>") is True
    assert ch.is_waf_block_403(403, b'{"error": "invalid_api_key"}') is False
    assert ch.is_waf_block_403(401, b"error code: 1010") is False


def test_pia_vpn_account_and_dedicated_ip_expiry_probe() -> None:
    now_s = 1_796_570_000.0
    cfg = load_credentials_health_config(_base_cfg())
    secrets = {
        "PIA_USER": "p1234567",
        "PIA_PASS": "super-secret-pass",
        "PIA_DIP_TOKEN_FRANKFURT": "DIP_SECRET_DE_TOKEN",
        "PIA_DIP_TOKEN_BELGIUM": "DIP_SECRET_BE_TOKEN",
    }

    def _mock_http(method, url, headers=None, payload=None, form=None, timeout=None):
        assert isinstance(headers, dict) and headers.get("User-Agent"), "explicit User-Agent required to avoid Cloudflare 1010"
        if url.endswith("/token"):
            assert form == {"username": "p1234567", "password": "super-secret-pass"}
            return 200, json.dumps({"token": "tok_xyz"}).encode()
        if url.endswith("/account"):
            assert headers.get("Authorization") == "Token tok_xyz"
            return 200, json.dumps({
                "plan": "yearly",
                "active": True,
                "expired": False,
                "canceled": True,
                "days_remaining": 9,
                "expiration_time": int(now_s + 9.0 * 86400.0),
            }).encode()
        if url.endswith("/dedicated_ip"):
            assert headers.get("Authorization") == "Token tok_xyz"
            assert payload == {"tokens": ["DIP_SECRET_DE_TOKEN", "DIP_SECRET_BE_TOKEN"]}
            return 200, json.dumps([
                {
                    "id": "de_frankfurt",
                    "ip": "198.51.100.10",
                    "status": "active",
                    "dip_expire": int(now_s + 2.0 * 86400.0),
                },
                {
                    "id": "belgium",
                    "ip": "198.51.100.20",
                    "status": "active",
                    "dip_expire": int(now_s + 120.0 * 86400.0),
                },
            ]).encode()
        raise AssertionError(f"unexpected url: {url}")

    probe = PiaVpnAccountProbe(http_fn=_mock_http, secret_getter=lambda k: secrets.get(k, ""))
    reports = probe.probe(now_ts=now_s, cfg=cfg)
    by_target = {r["target"]: r for r in reports}

    assert by_target["pia_account"]["status"] == "expiring_soon"
    assert by_target["pia_account"]["severity"] == "warning"
    assert by_target["pia_account"]["alert"] is True
    assert "auto-renew canceled" in by_target["pia_account"]["message"]

    assert by_target["pia_dip_frankfurt"]["status"] == "critical"
    assert by_target["pia_dip_frankfurt"]["severity"] == "critical"
    assert by_target["pia_dip_frankfurt"]["alert"] is True
    assert by_target["pia_dip_frankfurt"]["remaining_days"] == pytest.approx(2.0)

    assert by_target["pia_dip_belgium"]["status"] == "ok"
    assert by_target["pia_dip_belgium"]["alert"] is False

    # Verify secrets/tokens are NEVER echoed in any report payload.
    serialized = json.dumps(reports)
    assert "super-secret-pass" not in serialized
    assert "DIP_SECRET_DE_TOKEN" not in serialized
    assert "DIP_SECRET_BE_TOKEN" not in serialized
    assert "tok_xyz" not in serialized

    # Verify login 401 triggers critical auth_failed alert
    probe_401 = PiaVpnAccountProbe(
        http_fn=lambda *_a, **_kw: (401, b"{}"),
        secret_getter=lambda k: secrets.get(k, ""),
    )
    rep_401 = probe_401.probe(now_ts=now_s, cfg=cfg)
    assert len(rep_401) == 1
    assert rep_401[0]["status"] == "auth_failed"
    assert rep_401[0]["alert"] is True

    # Verify Cloudflare WAF 403 (error code: 1010) is treated as transient check_error, not false auth_failed
    probe_cf = PiaVpnAccountProbe(
        http_fn=lambda *_a, **_kw: (403, b"error code: 1010\n"),
        secret_getter=lambda k: secrets.get(k, ""),
    )
    rep_cf = probe_cf.probe(now_ts=now_s, cfg=cfg)
    assert len(rep_cf) == 1
    assert rep_cf[0]["status"] == "check_error"
    assert rep_cf[0]["alert"] is False


def test_ai_cli_login_probe_warns_before_expiry_and_on_a_missing_sign_in(tmp_path) -> None:
    now_s = 1_798_121_000.0
    cfg = load_credentials_health_config(_base_cfg())

    def _write(rel_path, payload):
        path = tmp_path / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def _reports():
        return {r["target"]: r for r in AiCliLoginProbe(home=tmp_path).probe(now_ts=now_s, cfg=cfg)}

    def _claude(days):
        _write(".claude/.credentials.json", {"claudeAiOauth": {
            "refreshToken": "secret-r", "expiresAt": int((now_s - 60) * 1000),
            "refreshTokenExpiresAt": int((now_s + days * 86400.0) * 1000),
        }})

    _claude(29.0)
    # Short-lived access tokens are renewed by the CLI itself: an expired one is not an alert.
    _write("agy_bot_home/.gemini/antigravity-cli/antigravity-oauth-token",
           {"token": {"refresh_token": "secret-a", "expiry": "2026-12-14T17:25:03+02:00"}})
    _write(".gemini/antigravity-cli/antigravity-oauth-token", {"token": {"refresh_token": "secret-u"}})
    _write(".qwen/subscription_credentials.json", {"tokens": {"refresh_token": "secret-q", "expiresAt": 1}})
    healthy = _reports()
    assert set(healthy) == {"claude_login", "agy_bot_login", "agy_ui_login", "qwen_login"}
    assert not any(r["alert"] for r in healthy.values())
    assert healthy["claude_login"]["remaining_days"] == pytest.approx(29.0)
    assert "secret-" not in json.dumps(healthy)

    _claude(10.0)
    assert (_reports()["claude_login"]["status"], _reports()["claude_login"]["severity"]) == ("expiring_soon", "warning")
    _claude(-1.0)
    assert _reports()["claude_login"]["severity"] == "critical"

    (tmp_path / ".qwen/subscription_credentials.json").unlink()
    assert _reports()["qwen_login"]["alert"] is True
    assert _reports()["qwen_login"]["severity"] == "critical"


def test_claude_token_probe_warns_before_the_stored_end_date(monkeypatch) -> None:
    now_s = 1_798_121_000.0  # 24 Dec 2026
    cfg = load_credentials_health_config(_base_cfg())

    def _reports(token, ends):
        monkeypatch.setenv("CLAUDE_CODE_TOKEN", token)
        monkeypatch.setenv("CLAUDE_CODE_TOKEN_EXPIRES", ends)
        return ClaudeTokenProbe().probe(now_ts=now_s, cfg=cfg)

    assert _reports("", "") == []
    for ends, severity in (("2027-12-24", "ok"), ("2027-01-03", "warning"), ("2026-12-20", "critical"), ("", "critical")):
        (report,) = _reports("secret-t", ends)
        assert (report["target"], report["severity"], report["alert"]) == ("claude_token", severity, severity != "ok"), ends
        assert "set_claude_token.py" in report["message"] and "secret-" not in json.dumps(report)


def test_all_venues_probe_resolves_market_api_providers_property(monkeypatch) -> None:
    """AllVenuesCredentialProbe must enumerate MarketApi.providers when exposed as a @property list."""
    from providers import market_api as mkt_mod

    fake_prov = SimpleNamespace(
        name="SyntheticVenue",
        check_execution_auth_health=lambda **kw: {"venue": "synthetic", "status": "ok", "severity": "ok", "alert": False},
    )
    monkeypatch.setattr(mkt_mod, "api", SimpleNamespace(providers=[fake_prov]))
    probe = AllVenuesCredentialProbe()
    reps = probe.probe(now_ts=1_796_570_000.0, cfg=load_credentials_health_config(_base_cfg()))
    assert len(reps) == 1
    assert reps[0]["target"] == "synthetic"
    assert reps[0]["status"] == "ok"


def test_coordinator_persistence_cooldown_recovery_and_passive_sre_visibility(tmp_path) -> None:
    from orchestratorOS.lib.technical_repair_ssot import gather_system_and_vpn_telemetry

    now_s = 1_796_570_000.0
    cfg_map = _base_cfg(CREDENTIALS_HEALTH_INTERVAL_SEC=3600)
    state_file = CredentialsHealthStateStore.default_state_path(str(tmp_path))

    current_reports = [
        {
            "target": "pia_account",
            "kind": "infra",
            "status": "critical",
            "severity": "critical",
            "alert": True,
            "remaining_days": 2.0,
            "message": "PIA VPN subscription expires in 2.0 day(s).",
        }
    ]

    class _FakeProbe:
        probe_id = "fake"
        kind = "infra"

        def probe(self, *, now_ts, cfg):
            del now_ts, cfg
            return list(current_reports)

    dispatched: list[dict] = []
    # 1. Dry-run does not persist or dispatch
    dry_res = run_credentials_health_check(
        str(tmp_path), now_ts=now_s, cfg=cfg_map, probes=[_FakeProbe()],
        dry_run=True, event_handler=dispatched.append, state_path=state_file,
    )
    assert dry_res["status"] == "degraded"
    assert not state_file.exists()
    assert len(dispatched) == 0

    # 2. Real run persists and dispatches critical alert
    res1 = run_credentials_health_check(
        str(tmp_path), now_ts=now_s, cfg=cfg_map, probes=[_FakeProbe()],
        event_handler=dispatched.append, state_path=state_file,
    )
    assert res1["status"] == "degraded"
    assert len(dispatched) == 1
    assert state_file.exists()

    # 3. Within interval -> not_due (no extra network probe or alert)
    res_skip = run_credentials_health_check(
        str(tmp_path), now_ts=now_s + 600.0, cfg=cfg_map, probes=[_FakeProbe()],
        event_handler=dispatched.append, state_path=state_file,
    )
    assert res_skip["status"] == "not_due"
    assert len(dispatched) == 1

    # 4. Passive reader exposes degraded summary to auto_technical_repair (and hides when stale)
    degraded = read_degraded_credentials_summary(str(tmp_path), now_ts=now_s + 300.0)
    assert len(degraded) == 1
    assert degraded[0]["target"] == "pia_account"
    assert read_degraded_credentials_summary(str(tmp_path), now_ts=now_s + 999_999.0) == []

    # 5. Recovery clears alert cooldown and removes SRE prompt noise (0 tokens when healthy)
    current_reports[:] = [{
        "target": "pia_account",
        "kind": "infra",
        "status": "ok",
        "severity": "ok",
        "alert": False,
    }]
    res_rec = run_credentials_health_check(
        str(tmp_path), now_ts=now_s + 4000.0, cfg=cfg_map, probes=[_FakeProbe()],
        event_handler=dispatched.append, state_path=state_file,
    )
    assert res_rec["status"] == "ok"
    assert read_degraded_credentials_summary(str(tmp_path), now_ts=now_s + 4010.0) == []

    # Verify gather_system_and_vpn_telemetry omits key when healthy
    with patch("orchestratorOS.lib.technical_repair_ssot.audit_llm_model_catalog_and_binaries", return_value=None):
        sv_ok = gather_system_and_vpn_telemetry(str(tmp_path), base_resources={})
    assert "credentials_health_alerts" not in sv_ok


def test_monitor_credentials_health_cli_main_json(monkeypatch, capsys) -> None:
    def _noisy_env_load():
        print("[18:00:00]   .env loaded from /tmp/config.env")

    monkeypatch.setattr(mch.botcore, "load_env_stack", _noisy_env_load)
    monkeypatch.setattr(
        mch,
        "run_credentials_health_check",
        lambda *a, **kw: {
            "status": "ok",
            "checked_ts": 1_796_570_000.0,
            "targets": {"hyperliquid": {"status": "ok", "remaining_days": 175.0}},
            "alerts_dispatched": [],
            "degraded_targets": [],
        },
    )
    rc = mch.main(["--dry-run", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert out["status"] == "ok"
    assert out["targets"]["hyperliquid"]["remaining_days"] == 175.0
    assert ".env loaded from /tmp/config.env" in captured.err


def test_hyperliquid_provider_loads_venue_env_isolated_without_mutating_os_environ(tmp_path, monkeypatch) -> None:
    import os
    from providers import hyperliquid_provider as hp_mod
    from providers.hyperliquid_provider import HyperliquidProvider

    hl_dir = tmp_path / "hyperliquid"
    hl_dir.mkdir()
    (hl_dir / "hyperliquid.conf").write_text("HL_MAINNET=true\n", encoding="utf-8")
    (hl_dir / "hl_bot.conf").write_text("STRAT_TEST_LEAK_KEY=should_not_leak\n", encoding="utf-8")
    (hl_dir / ".env").write_text(
        "HL_ACCOUNT_ADDRESS=0xBf48fd0c624c1ab06FDc87F919C0A9108bD90233\n"
        "HL_LIVE_ORDERS=true\n"
        "NTFY_TOPIC=hl_private_topic\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(hp_mod, "_HL_DIR", str(hl_dir))
    for k in ("HL_MAINNET", "HL_ACCOUNT_ADDRESS", "HL_LIVE_ORDERS", "STRAT_TEST_LEAK_KEY"):
        monkeypatch.delenv(k, raising=False)

    prov = HyperliquidProvider()
    prov._load_env()
    assert prov._hl_env_map()["HL_MAINNET"] == "true"
    assert prov._env_account_address(env=prov._hl_env_map()) == "0xBf48fd0c624c1ab06FDc87F919C0A9108bD90233"
    assert prov.execution_enabled() is True
    # Global os.environ must NOT be polluted by venue config.env/.env
    assert "STRAT_TEST_LEAK_KEY" not in os.environ
    assert "HL_ACCOUNT_ADDRESS" not in os.environ
    assert "HL_LIVE_ORDERS" not in os.environ
    assert os.environ.get("NTFY_TOPIC") != "hl_private_topic"
