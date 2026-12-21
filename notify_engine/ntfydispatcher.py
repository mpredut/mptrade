#!/usr/bin/env python3
"""ntfydispatcher.py -- log-stream intent/regex router, ntfy HTTP transport, and retry queue flusher."""
import asyncio
import contextlib
import logging
import os
import re
import threading
import time
from collections import defaultdict
from typing import Any, Dict, List

import requests

_GATED_DISPATCH_TLS = threading.local()

from botcore import (
    check_cooldown_gate,
    http_requests_post,
    load_env_stack,
    obj_attr,
    optional_env,
    safe_float,
    safe_int,
    safe_nonneg_float,
    safe_nonneg_int,
)
from cachepaths import normalize_venue_name
from notify_engine.ntfymailer import (
    _config as _email_config,
    last_error_is_auth_failure,
    send_email,
)
from notify_engine.ntfyapi import (
    AlertNotifier,
    _PRICE_ALERT_SOURCES,
    _category_for_title_and_source,
    _clean_str,
    _external_notifications_disabled,
    _topic_for_category,
    format_ntfy_url,
    is_fake_alert_text,
    register_notification_dispatcher_cls,
    resolve_topic,
    should_mirror_to_email,
)
from notify_engine.ntfypolicy import (
    _AUTO_TOPIC_TAG_RE,
    _GATE_ACCEPTED_REASONS,
    _GATE_SUPPRESSED_REASONS,
    _alerts_are_urgent,
    _canonical_topic_key,
    _is_provider_daily_limit,
    _mark_provider_daily_limit,
    _queue_max_items,
    make_bot_event_alert,
    pass_common_gate,
    pop_due_bulk_batch,
    sanitize_single_line,
)
from state_io import (
    decode_embedded_json_dict,
    encode_json_payload,
    parse_json_payload,
    read_json_dict,
)
from state_stores.notify_queue_state import NotifyQueueStateStore

_MAX_QUEUE_RETRIES = 5

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] Orchestrator: %(message)s")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_PRICE_WATCHER_BOTS = ("pricewatcher", "pricewatcher.py", "price_watcher", "price_watcher.py", "price_alert")
_INTERNAL_LOG_MARKERS = (
    "Failed to send ntfy alert",
    "Email delivery failed",
    "[Notifier] File exception",
    "Error flushing notification queue",
    "ntfy daily limit reached",
)
_PROVIDER_LABELS = {
    "kraken": "Kraken",
    "hyperliquid": "Hyperliquid",
    "t212": "T212",
    "binance": "Binance",
}
_PROVIDER_HINT_SPECS = (
    ("kraken", ("kraken",), (), ("xstock",), (), ()),
    ("hyperliquid", ("hyperliquid",), ("hl",), (), ("hl",), ()),
    ("t212", ("t212",), ("trading212",), (), (), ()),
    ("binance", ("binance", "monitororder"), (), (), (), ("rtrade", "tradeall", "monitortrades", "order_retry")),
)
_STRIP_BOT_PREFIX_RE = re.compile(
    r"^\[(?:pricewatcher|price_watcher|macro_analyzer)(?:\.py)?\]\s*",
    flags=re.IGNORECASE,
)
_TRAILING_VENUE_TAG_RE = re.compile(
    r"\[(?:binance|kraken|hyperliquid|hl|t212)(?::[a-z0-9_]+)?\]\s*$",
    flags=re.IGNORECASE,
)


def _resolve_provider_label(bot_name: str = "", source: str = "") -> str:
    bot_str = _clean_str(bot_name)
    src_str = _clean_str(source)
    for cand in (normalize_venue_name(src_str), normalize_venue_name(bot_str)):
        if cand in _PROVIDER_LABELS:
            return _PROVIDER_LABELS[cand]
    s, b = src_str.lower(), bot_str.lower()
    combined = f"{s} {b}"
    for venue_key, comb_subs, src_subs, bot_subs, bot_pfxs, bot_exact in _PROVIDER_HINT_SPECS:
        if (
            any(tok in combined for tok in comb_subs)
            or any(tok in s for tok in src_subs)
            or any(tok in b for tok in bot_subs)
            or (bot_pfxs and b.startswith(bot_pfxs))
            or b in bot_exact
        ):
            return _PROVIDER_LABELS[venue_key]
    if "-" in bot_str:
        return bot_str.split("-")[0]
    return bot_str or (src_str.capitalize() if src_str else "")


class NtfyDispatcher:
    def __init__(self):
        load_env_stack()
        self.ntfy_token = self._load_ntfy_token()
        self.rules = self._load_rules()
        self.cooldowns: Dict[str, float] = {}
        self.traceback_buffers: Dict[str, List[str]] = defaultdict(list)

        # Persistent Queue File
        self.queue_file = optional_env("NOTIFICATION_QUEUE_FILE") or NotifyQueueStateStore.default_queue_file()
        os.makedirs(os.path.dirname(self.queue_file), exist_ok=True)

    def _load_ntfy_token(self) -> str:
        tok = optional_env("NTFY_TOKEN")
        if not tok:
            load_env_stack()
            tok = optional_env("NTFY_TOKEN")
        return tok

    def _load_rules(self) -> List[Dict[str, Any]]:
        rules_path = os.path.join(os.path.dirname(__file__), "rules.json")
        try:
            data = read_json_dict(rules_path)
            for rule in data.get("rules", []):
                rule["regex_obj"] = re.compile(rule["match_regex"])
            return data.get("rules", [])
        except Exception as e:
            logging.error(f"Failed to load rules.json: {e}")
            return []

    def _resolve_topic(self, category: str, default: str | None = None) -> str:
        try:
            return resolve_topic(category)
        except Exception:
            if default is not None:
                return default
            raise

    def _enqueue_payload(self, intent_type: str, data: dict):
        try:
            payload = dict(data) if isinstance(data, dict) else {}
            payload["__orchestrator_intent__"] = intent_type
            encoded = encode_json_payload(payload)
            max_q = _queue_max_items()
            with NotifyQueueStateStore.generation_lock(self.queue_file):
                existing = [ln.strip() for ln in NotifyQueueStateStore.read_lines_nolock(self.queue_file) if ln.strip()]
                if len(existing) >= max_q:
                    logging.warning(f"Retry queue full ({len(existing)} >= {max_q}); dropping oldest notification.")
                    existing = existing[-(max_q - 1):] if max_q > 1 else []
                existing.append(encoded)
                NotifyQueueStateStore.write_lines_nolock(self.queue_file, existing)
        except Exception as e:
            logging.error(f"Failed to enqueue notification: {e}")

    def _apply_ntfy_gate(
        self,
        title: str,
        body: str,
        priority: str,
        topic: str,
        alerts: list | None = None,
        *,
        urgent: bool = False,
        skip_email: bool = False,
    ) -> tuple[str, str, str, str] | None:
        _GATED_DISPATCH_TLS.last_gate_reason = ""
        allowed, reason, _, out_payload = pass_common_gate(
            "ntfy", title, body, priority, topic, alerts, urgent=urgent,
        )
        _GATED_DISPATCH_TLS.last_gate_reason = reason
        if allowed:
            return out_payload or (title, body, priority, topic)
        logging.info(f"ntfy delivery gated by common policy ({reason}): {title}")
        if reason in ("buffered_for_bulk", "topic_queue_full_dropped", "queue_full_dropped"):
            flushed = self.flush_pending_bulk()
            if flushed and reason in ("topic_queue_full_dropped", "queue_full_dropped"):
                allowed_retry, reason_retry, _, out_retry = pass_common_gate(
                    "ntfy", title, body, priority, topic, alerts, urgent=urgent,
                )
                _GATED_DISPATCH_TLS.last_gate_reason = reason_retry
                if allowed_retry:
                    return out_retry or (title, body, priority, topic)
                logging.info(f"ntfy delivery gated after due-batch flush ({reason_retry}): {title}")
        if (
            getattr(_GATED_DISPATCH_TLS, "last_gate_reason", reason) not in _GATE_SUPPRESSED_REASONS
            and not skip_email
            and should_mirror_to_email(topic, title, body)
        ):
            self._send_email(title, body)
        return None

    @staticmethod
    @contextlib.contextmanager
    def _gated_dispatch_scope(*, orig_email: tuple[str, str] | None = None, skip_email: bool | None = None):
        prev_active = getattr(_GATED_DISPATCH_TLS, "active", False)
        prev_orig = getattr(_GATED_DISPATCH_TLS, "orig_email", None)
        prev_skip = getattr(_GATED_DISPATCH_TLS, "skip_email", False)
        _GATED_DISPATCH_TLS.active = True
        if orig_email is not None:
            _GATED_DISPATCH_TLS.orig_email = orig_email
        if skip_email is not None:
            _GATED_DISPATCH_TLS.skip_email = skip_email
        try:
            yield
        finally:
            _GATED_DISPATCH_TLS.active = prev_active
            _GATED_DISPATCH_TLS.orig_email = prev_orig
            _GATED_DISPATCH_TLS.skip_email = prev_skip

    def _gate_and_send_ntfy(
        self,
        title: str,
        body: str,
        priority: str,
        topic: str,
        alerts: list | None = None,
        *,
        urgent: bool = False,
        skip_email: bool = False,
        is_retry: bool = False,
    ) -> bool:
        if is_retry:
            with self._gated_dispatch_scope(orig_email=(title, body), skip_email=True):
                return self._send_ntfy(title, body, priority, topic, True)
        gated = self._apply_ntfy_gate(title, body, priority, topic, alerts, urgent=urgent, skip_email=skip_email)
        if gated is None:
            return getattr(_GATED_DISPATCH_TLS, "last_gate_reason", "") in _GATE_ACCEPTED_REASONS
        out_title, out_body, out_prio, out_topic = gated
        with self._gated_dispatch_scope(orig_email=(title, body), skip_email=skip_email):
            return self._send_ntfy(out_title, out_body, out_prio, out_topic)

    def flush_pending_bulk(self, *, now: float | None = None, force: bool = False) -> bool:
        """Consumer: flush and synthesize the next due per-topic batch once the central gate opens."""
        flushed = False
        batch = pop_due_bulk_batch("ntfy", now=now, force=force)
        if batch:
            bulk_title, bulk_body, bulk_prio, bulk_topic = batch
            if not bulk_topic:
                bulk_topic = self._resolve_topic("ERROR", "ntfy-error-1978")
            with self._gated_dispatch_scope(skip_email=True):
                if self._send_ntfy(bulk_title, bulk_body, bulk_prio, bulk_topic):
                    flushed = True
        email_batch = pop_due_bulk_batch("email", now=now, force=force)
        if email_batch:
            email_subj, email_body, _, _ = email_batch
            if self._send_email(email_subj, email_body, is_retry=False, dedup=False):
                flushed = True
        return flushed

    def _send_ntfy(self, title: str, message: str, priority: str, topic: str, is_retry: bool = False, skip_email: bool = False) -> bool:
        topic_str = _clean_str(topic, strip=True)
        if not topic_str:
            return True
        title = _clean_str(title, "Alert", strip=True)
        message = _clean_str(message)
        raw_title, raw_message = title, message
        priority = _clean_str(priority, "default", strip=True)
        if _external_notifications_disabled():
            logging.debug(f"External notifications disabled: would send to {topic_str}: {title}")
            return True

        if is_fake_alert_text(title, message, topic_str):
            logging.info(f"Skipping test/fake alert in _send_ntfy: {title}")
            return True

        if (
            not is_retry
            and not getattr(_GATED_DISPATCH_TLS, "active", False)
            and not getattr(self, "_in_gated_dispatch", False)
        ):
            gated = self._apply_ntfy_gate(
                title, message, priority, topic_str, urgent=(priority == "urgent"), skip_email=skip_email
            )
            if gated is None:
                return getattr(_GATED_DISPATCH_TLS, "last_gate_reason", "") in _GATE_ACCEPTED_REASONS
            title, message, priority, topic_str = gated

        # Critical ERROR / DEADMAN alerts are mirrored to email (policy: ntfyapi.should_mirror_to_email).
        # Sent before the push so an ntfy outage or quota never swallows the email.
        if (
            not is_retry
            and not skip_email
            and not getattr(_GATED_DISPATCH_TLS, "skip_email", False)
        ):
            em_title, em_body = getattr(_GATED_DISPATCH_TLS, "orig_email", None) or (raw_title, raw_message)
            if should_mirror_to_email(topic_str, em_title, em_body):
                self._send_email(em_title, em_body)

        url = format_ntfy_url(topic_str)
        if not url:
            return True
        headers = {
            "Title": AlertNotifier.utf8_header(title, "Alert") or "Alert",
            "Priority": sanitize_single_line(priority, "default"),
        }
        if self.ntfy_token:
            headers["Authorization"] = f"Bearer {self.ntfy_token}"

        try:
            body_bytes = message.encode("utf-8")
            resp = http_requests_post(url, data=body_bytes, headers=headers, timeout=5, requests_mod=requests)
            if safe_int(getattr(resp, "status_code", None), default=200) == 429:
                if _is_provider_daily_limit(resp):
                    text = getattr(resp, "text", "") or ""
                    logging.warning(f"ntfy daily limit reached: {text}")
                    _mark_provider_daily_limit("ntfy")
                    return False
                retry_after = getattr(resp, "headers", {}).get("Retry-After")
                if retry_after:
                    ra_f = safe_nonneg_float(retry_after, default=None)
                    time.sleep(min(ra_f, 30.0) if ra_f is not None else 1.0)
                    resp = http_requests_post(url, data=body_bytes, headers=headers, timeout=5, requests_mod=requests)
                    if (
                        safe_int(getattr(resp, "status_code", None), default=200) == 429
                        and _is_provider_daily_limit(resp)
                    ):
                        text = getattr(resp, "text", "") or ""
                        logging.warning(f"ntfy daily limit reached: {text}")
                        _mark_provider_daily_limit("ntfy")
                        return False
            status_code = safe_int(getattr(resp, "status_code", None), default=200)
            if hasattr(resp, "raise_for_status"):
                resp.raise_for_status()
            elif status_code >= 400:
                raise requests.HTTPError(f"HTTP {status_code}")
            logging.info(f"Dispatched ntfy alert to [{topic_str}] (priority={priority}): {title}")
            return True
        except Exception as e:
            if not is_retry:
                logging.error(f"Failed to send ntfy alert (queueing): {e}")
                self._enqueue_payload("ntfy_webhook", {
                    "title": title,
                    "message": message,
                    "priority": priority,
                    "topic": topic_str,
                })
            return False

    def _send_email(self, subject: str, message: str, is_retry: bool = False, *, dedup: bool = True) -> bool:
        # Retries and synthesized bulk batches bypass dedup: the first attempt already reserved this fingerprint.
        ok = send_email(subject, message, dedup=(dedup and not is_retry))
        if not ok and not is_retry and _email_config() is not None and not last_error_is_auth_failure():
            self._enqueue_payload("email", {"subject": subject, "message": message})
        return ok

    def dispatch_alerts(
        self,
        alerts: list,
        webhook_url: str = None,
        bot_name: str = "",
        *,
        skip_email: bool = False,
        is_retry: bool = False,
    ) -> bool:
        if not isinstance(alerts, (list, tuple)) or not alerts:
            return False
        bot_name = _clean_str(bot_name)

        first = alerts[0]
        # Resolve title, body, and source intelligently based on alert payload type
        if isinstance(first, str):
            title = "Alert" if len(alerts) == 1 else f"Alerts ({len(alerts)})"
            body = "\n".join(str(a) for a in alerts)
            source = "price_alert" if "price" in body.lower() else "system"
        else:
            alert_type = first.get("type") if isinstance(first, dict) else None
            has_alert_type = ("alert_type" in first) if isinstance(first, dict) else hasattr(first, "alert_type")
            if alert_type in ("price_alert", "new_coin_discovered") or has_alert_type:
                is_new_coin = alert_type == "new_coin_discovered" and not has_alert_type
                if len(alerts) == 1:
                    sym = obj_attr(first, "symbol", "N/A")
                    if is_new_coin:
                        title = f"New Coin: {sym}"
                    else:
                        atype = obj_attr(first, "alert_type", "alert")
                        pchg = safe_float(obj_attr(first, "percent_change", 0.0), 0.0)
                        dir_str = "\u25b2" if atype == "up" else "\u25bc"
                        esc_tier = safe_int(obj_attr(first, "escalation_tier", 1), default=1)
                        esc_suffix = f" [ESC #{esc_tier}]" if esc_tier > 1 else ""
                        title = f"{sym} {dir_str} {pchg:+.2f}%{esc_suffix}"
                elif is_new_coin:
                    title = AlertNotifier._format_new_coins_batch_title(alerts)
                else:
                    title = AlertNotifier._format_price_alerts_batch_title(alerts)
                body = AlertNotifier.format_batch_message(alerts)
                source = obj_attr(first, "source") or "price_alert"
            else:
                base_name = obj_attr(first, "name") or obj_attr(first, "title") or "Alert"
                if len(alerts) == 1:
                    title = base_name
                    body = obj_attr(first, "body") or (
                        "" if alert_type == "bot_event" else (obj_attr(first, "message") or obj_attr(first, "symbol") or "")
                    )
                else:
                    title = f"{base_name} ({len(alerts)})"
                    body = AlertNotifier.format_batch_message(alerts)
                source = obj_attr(first, "source") or ""

        title = _clean_str(title, "Alert")
        body = _clean_str(body)
        source = _clean_str(source)

        topic = _canonical_topic_key(webhook_url) if isinstance(webhook_url, str) and webhook_url.strip() else None
        if not topic:
            topic = _topic_for_category(title, source)

        cat = _category_for_title_and_source(title, source)
        price_topic = self._resolve_topic("PRICE")
        trades_topic = self._resolve_topic("TRADES")

        # Strip any existing [price_watcher] or [macro_analyzer] prefix
        cleaned_title = _STRIP_BOT_PREFIX_RE.sub("", title).strip() or "Alert"

        has_auto_topic_tag = bool(_AUTO_TOPIC_TAG_RE.search(cleaned_title))
        is_macro_bot = bot_name.lower() in ("macro_analyzer", "macro_analyzer.py")
        is_price = (
            topic == price_topic
            or cat == "PRICE"
            or bot_name.lower() in _PRICE_WATCHER_BOTS
            or source.lower() in ("price_alert", *_PRICE_ALERT_SOURCES)
            or any(m in cleaned_title for m in ("\u25b2", "\u25bc"))
        )

        if is_price or is_macro_bot or has_auto_topic_tag:
            full_title = cleaned_title
        elif topic == trades_topic or cat == "TRADES":
            # For trade notifications, preserve trailing [venue:module] / [venue] tag or prepend [Provider]
            provider = _resolve_provider_label(bot_name, source)
            if bot_name and cleaned_title.startswith(f"[{bot_name}]"):
                cleaned_title = cleaned_title[len(f"[{bot_name}]"):].strip()
            if _TRAILING_VENUE_TAG_RE.search(cleaned_title):
                full_title = cleaned_title
            elif provider and not cleaned_title.startswith(f"[{provider}]"):
                full_title = f"[{provider}] {cleaned_title}"
            else:
                full_title = cleaned_title
        else:
            if (
                bot_name
                and source != "order_retry"  # its titles start with the coin and already name the origin
                and not cleaned_title.startswith(f"[{bot_name}]")
                and not _TRAILING_VENUE_TAG_RE.search(cleaned_title)
            ):
                full_title = f"[{bot_name}] {cleaned_title}"
            else:
                full_title = cleaned_title

        # Block synthetic/fake test instruments from ever leaking to external topics
        all_syms = " ".join(str(obj_attr(a, "symbol", "")) for a in alerts)
        if is_fake_alert_text(full_title, body, all_syms):
            logging.info(f"Skipping test/fake alert: {full_title}")
            return True

        urgent = _alerts_are_urgent(alerts)
        priority = "urgent" if urgent else "high"
        return self._gate_and_send_ntfy(
            full_title,
            body,
            priority,
            topic,
            alerts=alerts,
            urgent=urgent,
            skip_email=skip_email,
            is_retry=is_retry,
        )

    @staticmethod
    def _collapse_traceback(lines: list[str], *, threshold: int = 12) -> str:
        if len(lines) > threshold:
            return lines[0] + "\n  ...\n" + "\n".join(lines[-10:])
        return "\n".join(lines)

    def process_line(self, line: str, bot_name: str):
        if not isinstance(line, str) or isinstance(line, bool):
            return
        bot_name = _clean_str(bot_name)
        clean_stripped = line.strip()

        # Multi-line Python traceback buffering
        if self.traceback_buffers[bot_name]:
            is_log_prefix = (
                clean_stripped.startswith(("[", "{"))
                or (len(clean_stripped) >= 10 and clean_stripped[:4].isdigit() and clean_stripped[4] in ("-", "/", ":"))
            )
            if is_log_prefix:
                # Flush incomplete traceback buffer before processing new log line
                prev_tb = "\n".join(self.traceback_buffers[bot_name])
                self.traceback_buffers[bot_name] = []
                self.process_line(prev_tb, bot_name)
            else:
                is_indented = line.startswith(" ") or line.startswith("\t")
                is_chain_header = (
                    clean_stripped.startswith("During handling of the above exception")
                    or clean_stripped.startswith("The above exception was the direct cause")
                    or clean_stripped.startswith("Traceback (most recent call last):")
                )
                if clean_stripped == "":
                    return
                self.traceback_buffers[bot_name].append(clean_stripped)
                if (is_indented or is_chain_header) and len(self.traceback_buffers[bot_name]) < 40:
                    return
                line = self._collapse_traceback(self.traceback_buffers[bot_name])
                self.traceback_buffers[bot_name] = []
        elif "\n" not in clean_stripped and "Traceback (most recent call last):" in clean_stripped:
            self.traceback_buffers[bot_name] = [clean_stripped]
            return

        # 1. Check for Explicit AlertNotifier Intent (JSON)
        if "__orchestrator_intent__" in line:
            try:
                payload = decode_embedded_json_dict(line, anchor="__orchestrator_intent__")
                intent = payload.get("__orchestrator_intent__") if payload else None
                if intent == "ntfy_webhook":
                    intent_skip_email = bool(payload.get("skip_email"))
                    # Direct retry or pre-formatted [auto_...] topic payload
                    if "title" in payload:
                        t_val = _clean_str(payload.get("title"), "Alert", strip=True)
                        m_val = _clean_str(payload.get("message"))
                        p_val = _clean_str(payload.get("priority"), "default", strip=True)
                        top_val = _clean_str(payload.get("topic"), strip=True) or self._resolve_topic("ERROR")
                        self._gate_and_send_ntfy(
                            t_val,
                            m_val,
                            p_val,
                            top_val,
                            alerts=payload.get("alerts"),
                            urgent=(p_val == "urgent"),
                            skip_email=intent_skip_email,
                        )
                        return

                    # Standard alert formatting
                    alerts = payload.get("alerts", [])
                    webhook_url = payload.get("webhook_url")
                    self.dispatch_alerts(alerts, webhook_url=webhook_url, bot_name=bot_name, skip_email=intent_skip_email)

                elif intent == "email":
                    # Same schema as the retry queue; rendered by AlertNotifier.send_email_batch.
                    s_val = _clean_str(payload.get("subject"), "Alert", strip=True)
                    em_val = _clean_str(payload.get("message"))
                    if not em_val and isinstance(payload.get("alerts"), list) and payload["alerts"]:
                        em_val = AlertNotifier.format_batch_message(payload["alerts"])
                    self._send_email(s_val, em_val)
                return
            except ValueError as e:
                logging.warning(f"Failed to decode orchestrator intent JSON from {bot_name}: {e} (raw line: {line.strip()})")
                return
            except Exception as e:
                logging.error(f"Error processing orchestrator intent from {bot_name}: {e} (raw line: {line.strip()})", exc_info=True)
                return

        # 2. Check for the [NTFY] prefix shortcut
        if "[NTFY]" in line:
            if is_fake_alert_text(line):
                return
            parts = line.split("[NTFY]", 1)
            if len(parts) > 1:
                msg = parts[1].strip()
                if bot_name.lower() in ("pricewatcher", "pricewatcher.py", "price_watcher", "price_watcher.py"):
                    title = "Price Alert"
                else:
                    title = f"[{bot_name}] Alert" if bot_name else "Alert"
                ntfy_alert = make_bot_event_alert(title, msg, bot_name or "orchestrator")
                self._gate_and_send_ntfy(
                    title,
                    msg,
                    "high",
                    self._resolve_topic("ERROR"),
                    alerts=[ntfy_alert],
                    urgent=(title != "Price Alert"),
                )
                return

        # 3. Check Intelligent Rules (Regex)
        if is_fake_alert_text(line) or any(m in line for m in _INTERNAL_LOG_MARKERS):
            return
        for rule in self.rules:
            if rule["regex_obj"].search(line):
                rule_key = f"{bot_name}_{rule['name']}"
                now = time.time()
                cooldown_sec = safe_nonneg_float(rule.get("cooldown_minutes", 0), 0.0) * 60.0
                if check_cooldown_gate(self.cooldowns, rule_key, now, cooldown_sec, max_entries=200):
                    topic_cat = rule.get("topic_category", "ERROR").upper()
                    topic = self._resolve_topic(topic_cat)
                    if topic_cat == "PRICE" or bot_name.lower() in _PRICE_WATCHER_BOTS:
                        full_title = rule["name"]
                    elif topic_cat == "TRADES":
                        provider = _resolve_provider_label(bot_name)
                        full_title = f"[{provider}] {rule['name']}" if provider else rule["name"]
                    else:
                        full_title = f"[{bot_name}] {rule['name']}" if bot_name else rule["name"]

                    rule_alert = make_bot_event_alert(full_title, line.strip(), bot_name or "orchestrator")
                    self._gate_and_send_ntfy(
                        full_title,
                        line.strip(),
                        rule.get("priority", "default"),
                        topic,
                        alerts=[rule_alert],
                        urgent=(rule.get("priority") == "urgent" or topic_cat == "TRADES"),
                    )
                break

    async def flush_queue_loop(self):
        """Background task to flush synthesized bulk batches and resend delayed notifications."""
        while True:
            await asyncio.sleep(60)
            try:
                await asyncio.to_thread(self.flush_pending_bulk)
            except Exception as e:
                logging.error(f"Error flushing pending bulk notifications: {e}")

            try:
                with NotifyQueueStateStore.generation_lock(self.queue_file):
                    lines = NotifyQueueStateStore.read_lines_nolock(self.queue_file)
                if not lines:
                    continue

                snapshot_stripped = [ln.strip() for ln in lines if ln.strip()]
                remaining = []
                success_count = 0
                queue_dirty = False
                failed_intents: set[str] = set()

                for line in lines:
                    line = line.strip()
                    if not line:
                        queue_dirty = True
                        continue

                    payload = parse_json_payload(line, default=None)
                    if not isinstance(payload, dict):
                        queue_dirty = True
                        continue

                    intent = payload.get("__orchestrator_intent__")
                    if intent not in failed_intents:
                        success = False
                        if intent == "ntfy_webhook":
                            if "title" in payload:
                                raw_t = _clean_str(payload.get("title"), "Alert", strip=True)
                                title = raw_t if raw_t.startswith("[DELAYED]") else f"[DELAYED] {raw_t}"
                                msg = _clean_str(payload.get("message"))
                                prio = _clean_str(payload.get("priority"), "default", strip=True)
                                top = _clean_str(payload.get("topic"), strip=True) or self._resolve_topic("ERROR", "ntfy-error-1978")
                                success = await asyncio.to_thread(
                                    self._send_ntfy, title, msg, prio, top, True,
                                )
                            elif "alerts" in payload:
                                success = await asyncio.to_thread(
                                    self.dispatch_alerts,
                                    payload.get("alerts") or [],
                                    payload.get("webhook_url"),
                                    "",
                                    is_retry=True,
                                )
                            else:
                                success = True
                        elif intent == "email":
                            raw_s = _clean_str(payload.get("subject"), "Alert", strip=True)
                            subj = raw_s if raw_s.startswith("[DELAYED]") else f"[DELAYED] {raw_s}"
                            emsg = _clean_str(payload.get("message"))
                            success = await asyncio.to_thread(
                                self._send_email, subj, emsg, True,
                            )
                        else:
                            success = True  # Unknown intent, drop it

                        if success:
                            success_count += 1
                            queue_dirty = True
                            continue
                        failed_intents.add(intent)
                        queue_dirty = True
                        if intent == "email" and last_error_is_auth_failure():
                            logging.warning(
                                f"Dropping queued email due to permanent SMTP authentication failure: {payload.get('subject', '')!r}"
                            )
                            continue
                        retries = safe_nonneg_int(payload.get("retry_count", 0), default=0) + 1
                        if retries >= _MAX_QUEUE_RETRIES:
                            logging.warning(
                                f"Dropping queued {intent} notification after {retries} failed retries"
                            )
                        else:
                            payload["retry_count"] = retries
                            remaining.append(encode_json_payload(payload))
                    elif intent == "email" and last_error_is_auth_failure():
                        queue_dirty = True
                        logging.warning(
                            f"Dropping queued email due to permanent SMTP authentication failure: {payload.get('subject', '')!r}"
                        )
                    else:
                        remaining.append(line)

                if queue_dirty or success_count > 0 or len(remaining) != len(lines):
                    # Preserve any notifications appended concurrently while network I/O ran
                    with NotifyQueueStateStore.generation_lock(self.queue_file):
                        newly_appended = []
                        cur_stripped = [
                            l.strip()
                            for l in NotifyQueueStateStore.read_lines_nolock(self.queue_file)
                            if l.strip()
                        ]
                        if cur_stripped:
                            if cur_stripped[:len(snapshot_stripped)] == snapshot_stripped:
                                newly_appended = cur_stripped[len(snapshot_stripped):]
                            else:
                                snap_pool = list(snapshot_stripped)
                                for item_ln in cur_stripped:
                                    if item_ln in snap_pool:
                                        snap_pool.remove(item_ln)
                                    else:
                                        newly_appended.append(item_ln)
                        combined = (remaining + newly_appended)[-_queue_max_items():]
                        NotifyQueueStateStore.write_lines_nolock(self.queue_file, combined)
                    if success_count > 0:
                        logging.info(f"Flushed {success_count} delayed notifications from queue.")

            except Exception as e:
                logging.error(f"Error flushing notification queue: {e}")


register_notification_dispatcher_cls(NtfyDispatcher)
