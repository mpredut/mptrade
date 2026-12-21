#!/usr/bin/env python3
"""ntfymailer.py -- the single SMTP choke point for every email the fleet sends.

Owns two things and nothing else:
  * Delivery: ``send_email(subject, body)`` over SMTP (STARTTLS), with cross-process
    deduplication through the shared delivery policy in ``ntfypolicy``.
  * Mirror entry point for bash: the policy (``ntfyapi.should_mirror_to_email``) copies to
    email only the critical alerts of the ERROR and DEADMAN ("server down") channels;
    everything else is push-only unless a caller explicitly asks for email.

Environment (``.env`` / ``config.env`` in the repository root):
  SMTP_USERNAME / SMTP_PASSWORD / ALERT_TO_EMAIL  -- required to send
  SMTP_SERVER / SMTP_PORT                         -- default smtp.gmail.com:587
  DISABLE_EXTERNAL_NOTIFICATIONS                  -- global kill switch

CLI (used by the bash notifiers in orchestratorOS/):
  ntfymailer.py [--topic TOPIC] SUBJECT BODY
With ``--topic`` the email is sent only if that alert is mirrored, so the policy
stays here and the shell scripts never duplicate it.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import smtplib
import sys
from email.mime.text import MIMEText

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from botcore import _parse_bool_flag, load_env_stack, optional_env, safe_pos_int
from notify_engine.ntfyapi import (
    _external_notifications_disabled,
    is_email_suppressed_subject,
    should_mirror_to_email,
)
from notify_engine.ntfypolicy import (
    _GATE_ACCEPTED_REASONS,
    is_pure_trade_alert,
    pass_common_gate,
    sanitize_single_line,
)

_SMTP_TIMEOUT_SEC = 15
_VPN_SUBJECT_RE = re.compile(r"\b(?:PIA|VPN)\b", re.IGNORECASE)
_LAST_ERROR_IS_AUTH = False


def last_error_is_auth_failure() -> bool:
    return _LAST_ERROR_IS_AUTH


def _config() -> dict | None:
    if not optional_env("SMTP_USERNAME") or not optional_env("ALERT_TO_EMAIL"):
        load_env_stack()
    cfg = {
        "server": optional_env("SMTP_SERVER", "smtp.gmail.com"),
        "port": optional_env("SMTP_PORT", "587"),
        "username": optional_env("SMTP_USERNAME"),
        "password": optional_env("SMTP_PASSWORD"),
        "to": optional_env("ALERT_TO_EMAIL"),
    }
    missing = [k for k in ("username", "password", "to") if not cfg[k]]
    if missing:
        if len(missing) < 3:
            logging.warning(f"Email not configured (missing: {', '.join(missing)})")
        return None
    port_i = safe_pos_int(cfg["port"], default=None)
    if port_i is None or port_i > 65535:
        logging.warning(f"Email not configured (SMTP_PORT is not a valid TCP port: {cfg['port']!r})")
        return None
    cfg["port"] = port_i
    if "gmail" in cfg["server"]:
        # Google shows app passwords in 4-letter groups; the spaces are not part of it.
        cfg["password"] = cfg["password"].replace(" ", "")
    return cfg


def _smtp_send(msg: MIMEText, cfg: dict) -> None:
    with smtplib.SMTP(cfg["server"], cfg["port"], timeout=_SMTP_TIMEOUT_SEC) as smtp:
        smtp.starttls()
        smtp.ehlo()
        if "PLAIN" in smtp.esmtp_features.get("auth", ""):
            smtp.esmtp_features["auth"] = "PLAIN"
        smtp.login(cfg["username"], cfg["password"])
        smtp.sendmail(cfg["username"], [cfg["to"]], msg.as_string())


def _email_identity(subject: str, body: str) -> list[dict]:
    """How the common gate sees an email.

    A trade (a forced copy of a SELL on a tokenized pair, a manual BUY alert) keeps the rule trades have on the
    push channel: batched with its neighbours, never dropped as a repeat. Every other email is an ops alert,
    one per repeat window whatever numbers its subject carries (deploy notices, VPN and resource alerts).
    """
    trade = [{"type": "trade_email", "name": subject, "body": body, "source": "email"}]
    if is_pure_trade_alert(subject, trade):
        return trade
    return [{"type": "email", "name": subject, "body": body, "source": "mailer"}]


def _email_queue_priority(subject: str, identity: list[dict]) -> str:
    """Rank of an email in the bounded batch queue: a full queue drops or evicts its lowest rank first.

    A trade email (a manual BUY alert, a SELL on a tokenized pair) asks the owner to act and outranks everything;
    VPN alerts come in storms that fill the queue and rank last; any other ops email stays in between.
    """
    if identity[0]["type"] == "trade_email":
        return "urgent"
    return "low" if _VPN_SUBJECT_RE.search(subject) else "high"


def send_email(subject: str, body: str, *, dedup: bool = True) -> bool:
    """Send one email. Returns True on SMTP acceptance (or a suppressed duplicate)."""
    global _LAST_ERROR_IS_AUTH
    _LAST_ERROR_IS_AUTH = False
    if _external_notifications_disabled():
        return True
    subject = sanitize_single_line(subject, "Alert")
    if is_email_suppressed_subject(subject, body):
        logging.info(f"Email suppressed by subject policy (push-only): {subject}")
        return True
    cfg = _config()
    if cfg is None:
        return False
    body = "" if isinstance(body, bool) else str(body or "")
    if isinstance(dedup, str) and not dedup.strip():
        dedup_flag = False
    else:
        dedup_flag = _parse_bool_flag(dedup, True)
    if dedup_flag:
        identity = _email_identity(subject, body)
        allowed, reason, _, out_payload = pass_common_gate(
            "email", subject, body, _email_queue_priority(subject, identity), "email", identity, urgent=True,
        )
        if not allowed:
            logging.info(f"Email gated by common delivery policy ({reason}): {subject}")
            return reason in _GATE_ACCEPTED_REASONS
        if out_payload:
            subject, body, _, _ = out_payload
            subject = sanitize_single_line(subject, "Alert")
    msg = MIMEText(body, "plain", "utf-8")
    msg["From"] = sanitize_single_line(cfg["username"])
    msg["To"] = sanitize_single_line(cfg["to"])
    msg["Subject"] = subject
    try:
        _smtp_send(msg, cfg)
    except smtplib.SMTPAuthenticationError as e:
        _LAST_ERROR_IS_AUTH = True
        logging.warning(f"Email delivery skipped for {subject!r} (SMTP auth rejected): {e}")
        return False
    except Exception as e:  # noqa: BLE001 -- any SMTP/network failure is a soft failure
        logging.error(f"Email delivery failed for {subject!r}: {e}")
        return False
    logging.info(f"Dispatched email to {cfg['to']}: {subject}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send an alert email (SMTP).")
    parser.add_argument("--topic", help="Only send if an alert on this ntfy topic is email-mirrored.")
    parser.add_argument("subject")
    parser.add_argument("body", nargs="?", default="")
    args = parser.parse_args(argv)
    load_env_stack()
    if is_email_suppressed_subject(args.subject, args.body):
        return 0
    if args.topic is not None and not should_mirror_to_email(args.topic, args.subject, args.body):
        return 0
    return 0 if send_email(args.subject, args.body) else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] mailer: %(message)s")
    sys.exit(main())
