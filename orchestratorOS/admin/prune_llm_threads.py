#!/usr/bin/env python3
"""Prune automated LLM threads from the isolated agy-bot Antigravity store.

Topic threads (orchestratorOS.agy.topics) are permanent and always protected; everything else the
autonomous callers left behind (one-off answers, legacy threads) is pruned by age and by a hard count cap.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import logging
import os
import sqlite3
import sys
from typing import List, Optional, Set, Tuple

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from botcore import (  # noqa: E402
    TOPIC_SPECS,
    _parse_bool_flag,
    exact_nonneg_int,
    load_env_stack,
    optional_env,
    parse_nonneg_cli_float,
    parse_nonneg_cli_int,
    required_env,
    required_float_env,
    required_int_env,
    safe_nonneg_float,
    safe_nonneg_int,
    split_csv,
)

load_env_stack()

from orchestratorOS.agy.paths import resolve_bot_cli_base, resolve_ui_cli_base  # noqa: E402
from orchestratorOS.agy.summary_store import (  # noqa: E402
    clean_orphan_summaries,
    delete_threads,
    parse_db_timestamp,
    resolve_project_ids,
    summaries_db,
)
from orchestratorOS.agy.topics import get_active_topic_cids, sync_all_topic_titles  # noqa: E402
from state_io import open_binary_read_file  # noqa: E402

logger = logging.getLogger("prune_llm_threads")

AGY_DEFAULT_PROJECT = "default-cli-project"   # project agy assigns to `-p` calls without --project
PROTECTED_PROJECT_NAMES = ["mptrade"]         # interactive user workspace: never pruned
INTERACTIVE_MIN_STEPS = 6                     # more steps than this without an automated marker = human session
DEFAULT_RETENTION_DAYS = required_float_env("CLI_THREAD_RETENTION_DAYS")
DEFAULT_MAX_AUTONOMOUS_THREADS = required_int_env("LLM_MAX_AUTONOMOUS_THREADS")

AUTONOMOUS_PROMPT_PATTERNS = [
    "ntfy macro veto alert",
    "macroeconomic and geopolitical risk officer",
    "principal quantitative crypto risk officer",
    "principal crypto quantitative risk strategist",
    "macroeconomic geopolitical risk assessment",
    "macroeconomic risk assessment",
    "macro geopolitical risk assessment",
    "macrogeopolitical risk assessment",
    "macroeconomic impact",
    "macroeconomic war",
    "macroeconomic shock",
    "macro shock",
    "shock assessment",
    "shock shield",
    "iran war",
    "middle east war",
    "geopolitical risk",
    "geopolitical macro",
    "crypto risk assessment",
    "crypto risk evaluation",
    "crypto bot trade risk",
    "crypto trade risk",
    "crypto macro",
    "crypto quantitative macro",
    "macro risk",
    "re-entry risk",
    "re-entry evaluation",
    "post-stop re-entry",
    "reconciliation audit",
    "morning reconciliation",
    "diagnostic audit",
    "acknowledge confirmation request",
    "acknowledge instruction test",
    "analiz\u0103 risc tranzac\u021bie",
    "analiza risc tranzactie",
    "evaluated by gemini",
    "automated reasoning",
    "ntfy-macro",
    "ntfy-guard",
    "high-stake",
    "high-value",
    "trade review",
    "trade evaluation",
    "risk evaluation",
    "risk assessment",
    "autonomous trade decisions",
    "lead sre and quantitative trading systems architect",
    "auto_macro_news_shield",
    *[spec.title.lower() for spec in TOPIC_SPECS.values()],
    *[f"[{key}]" for key in TOPIC_SPECS],
]


_TOPIC_TITLE_MARKERS: Tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            *[spec.title.lower() for spec in TOPIC_SPECS.values()],
            *[f"[{key.lower()}]" for key in TOPIC_SPECS],
        ]
    )
)
_SQLITE_WAL_MAGIC = (b"\x37\x7f\x06\x82", b"\x37\x7f\x06\x83")
_SQLITE_WAL_HEADER_BYTES = 32
_ACTIVE_WAL_GRACE_SEC = 3600.0


def is_automated_thread(title: str, preview: str) -> bool:
    """Check if thread content matches automated LLM reasoning tasks."""
    t_str = title if isinstance(title, str) else ""
    p_str = preview if isinstance(preview, str) else ""
    combined = f"{t_str} {p_str}".lower()
    return any(pattern in combined for pattern in AUTONOMOUS_PROMPT_PATTERNS)


def _is_topic_titled_thread(title: str, preview: str) -> bool:
    """Return True when title/preview matches a permanent autonomous topic marker."""
    t_str = title if isinstance(title, str) else ""
    p_str = preview if isinstance(preview, str) else ""
    combined = f"{t_str} {p_str}".lower()
    return any(marker in combined for marker in _TOPIC_TITLE_MARKERS)


def _has_active_wal_or_lock(cli_base: Optional[str], cid: str, now_ts: float) -> bool:
    """Return True when a conversation holds a live presence lock or an actively written SQLite WAL."""
    if not cli_base or not cid:
        return False
    if os.path.exists(os.path.join(cli_base, "presence", f"{cid}.lock")):
        return True
    wal_path = os.path.join(cli_base, "conversations", f"{cid}.db-wal")
    try:
        if os.path.exists(wal_path):
            st = os.stat(wal_path)
            if st.st_size >= _SQLITE_WAL_HEADER_BYTES and -60.0 <= (now_ts - st.st_mtime) < _ACTIVE_WAL_GRACE_SEC:
                with open_binary_read_file(wal_path) as fh:
                    if fh.read(4) in _SQLITE_WAL_MAGIC:
                        return True
    except OSError:
        return True
    return False


def _partition_prune_candidates(
    rows: List[sqlite3.Row],
    *,
    protected: Set[str],
    autonomous_projects: Set[str],
    all_threads_in_project: bool,
    cutoff: datetime,
    require_match: bool = True,
    cli_base: Optional[str] = None,
    allow_unknown_dt: bool = False,
    now_ts: Optional[float] = None,
) -> Tuple[Set[str], List[Tuple[datetime, str]]]:
    eff_now_ts = now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()
    candidates: Set[str] = set()
    kept: List[Tuple[datetime, str]] = []
    for row in rows:
        row_keys = set(row.keys())
        cid = str(row["conversation_id"] or "").strip()
        if not cid or cid in protected:
            continue
        status_s = str(row["status"] or "").strip().upper() if "status" in row_keys else ""
        not_idle = bool(row["not_fully_idle"]) if "not_fully_idle" in row_keys else False
        if status_s == "CASCADE_RUN_STATUS_RUNNING" or not_idle or _has_active_wal_or_lock(cli_base, cid, eff_now_ts):
            continue  # actively running / writing conversation: never unlink mid-turn
        steps = safe_nonneg_int(row["step_count"] if "step_count" in row_keys else 0, default=0)
        title_str = (row["title"] if "title" in row_keys else None) or ""
        preview_str = (row["preview"] if "preview" in row_keys else None) or ""
        automated = is_automated_thread(title_str, preview_str)
        if not automated and steps > INTERACTIVE_MIN_STEPS:
            continue  # multi-turn interactive conversation: never pruned, even with --all
        if require_match:
            proj = row["project_id"] if "project_id" in row_keys else None
            short_autonomous = proj in autonomous_projects and steps <= INTERACTIVE_MIN_STEPS
            if not (all_threads_in_project or automated or short_autonomous):
                continue
        dt = parse_db_timestamp(row["last_modified_time"] if "last_modified_time" in row_keys else None)
        if dt is not None and dt.timestamp() > eff_now_ts + 60.0:
            dt = None
        if dt is None and cli_base:
            db_file = os.path.join(cli_base, "conversations", f"{cid}.db")
            try:
                if os.path.exists(db_file):
                    db_mtime = os.path.getmtime(db_file)
                    if 0.0 < db_mtime <= eff_now_ts + 60.0:
                        dt = datetime.fromtimestamp(db_mtime, tz=timezone.utc)
            except OSError:
                pass
        if dt is None:
            # Fail-safe: never delete a thread whose age cannot be proven unless retention_days == 0
            if allow_unknown_dt:
                candidates.add(cid)
            continue
        if dt < cutoff:
            candidates.add(cid)
        elif not _is_topic_titled_thread(title_str, preview_str):
            # Topic-titled threads are never evicted early by max_threads before retention_days elapses
            kept.append((dt, cid))
    return candidates, kept


def prune_old_cli_threads(
    cli_base: Optional[str] = None,
    retention_days: float = DEFAULT_RETENTION_DAYS,
    project_id: Optional[str] = None,
    all_threads_in_project: bool = False,
    exclude_cids: Optional[Set[str]] = None,
    dry_run: bool = False,
    max_threads: Optional[int] = DEFAULT_MAX_AUTONOMOUS_THREADS,
) -> Tuple[int, int]:
    """Delete automated LLM threads older than retention_days or beyond max_threads. Returns (count, bytes)."""
    dry_run = _parse_bool_flag(dry_run, False)
    all_threads_in_project = _parse_bool_flag(all_threads_in_project, False)
    base = resolve_bot_cli_base(cli_base)
    if not dry_run and cli_base is None:
        try:
            sync_all_topic_titles(cli_base=base)
        except Exception as e:
            logger.debug("Topic title sync skipped: %s", e)
    db_path = summaries_db(base)
    if not os.path.exists(db_path):
        logger.info("conversation_summaries.db not found at %s. Nothing to prune.", db_path)
        return (0, 0)

    project_bases = [base, resolve_ui_cli_base()]
    if isinstance(exclude_cids, str):
        excl_set = set(split_csv(exclude_cids))
    elif isinstance(exclude_cids, (set, list, tuple, frozenset)):
        excl_set = {str(c).strip() for c in exclude_cids if isinstance(c, str) and c.strip()}
    else:
        excl_set = set()
    protected = excl_set | get_active_topic_cids()
    active_env_cid = optional_env("CURRENT_CONVERSATION_ID", "")
    if active_env_cid:
        protected.add(active_env_cid)

    protected_projects = resolve_project_ids(PROTECTED_PROJECT_NAMES, project_bases)
    norm_project_id = (
        project_id.strip()
        if isinstance(project_id, str) and project_id.strip()
        else None
    )
    if norm_project_id:
        resolved_req = resolve_project_ids([norm_project_id], project_bases)
        if norm_project_id in protected_projects or bool(resolved_req & protected_projects):
            logger.warning("Project '%s' is a protected user workspace and cannot be pruned.", norm_project_id)
            return (0, 0)
    autonomous_projects = resolve_project_ids([required_env("AGY_PROJECT")], project_bases)
    targets = (resolve_project_ids([norm_project_id], project_bases) if norm_project_id
               else autonomous_projects | {AGY_DEFAULT_PROJECT}) - protected_projects
    if not targets:
        logger.info("No non-protected target projects found to prune.")
        return (0, 0)

    conn = sqlite3.connect(db_path, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            f"SELECT * FROM conversation_summaries WHERE project_id IN ({','.join('?' for _ in targets)})",
            list(targets),
        ).fetchall()
        all_summary_cids = {
            str(r[0]).strip() for r in conn.execute("SELECT conversation_id FROM conversation_summaries").fetchall() if r[0] and str(r[0]).strip()
        }
    finally:
        conn.close()

    retention_days = safe_nonneg_float(retention_days, default=None)
    if retention_days is None:
        retention_days = DEFAULT_RETENTION_DAYS

    now_utc = datetime.now(timezone.utc)
    now_ts = now_utc.timestamp()
    allow_unknown_dt = retention_days <= 0.0
    try:
        cutoff = now_utc - timedelta(days=retention_days)
    except OverflowError:
        cutoff = datetime.min.replace(tzinfo=timezone.utc)
    candidates, kept = _partition_prune_candidates(
        rows,
        protected=protected,
        autonomous_projects=autonomous_projects,
        all_threads_in_project=all_threads_in_project,
        cutoff=cutoff,
        require_match=True,
        cli_base=base,
        allow_unknown_dt=allow_unknown_dt,
        now_ts=now_ts,
    )

    if norm_project_id is None:
        conv_dir = os.path.join(base, "conversations")
        orphan_grace = timedelta(minutes=10) if allow_unknown_dt else timedelta(hours=6)
        orphan_cutoff = min(cutoff, now_utc - orphan_grace)
        if os.path.isdir(conv_dir):
            for fname in os.listdir(conv_dir):
                if not fname.endswith(".db"):
                    continue
                fcid = fname[:-3].strip()
                if not fcid or fcid in protected or fcid in all_summary_cids:
                    continue
                if _has_active_wal_or_lock(base, fcid, now_ts):
                    continue
                try:
                    mtime_dt = datetime.fromtimestamp(os.path.getmtime(os.path.join(conv_dir, fname)), tz=timezone.utc)
                except OSError:
                    continue
                if mtime_dt <= orphan_cutoff:
                    candidates.add(fcid)

    # Hard count cap so autonomous threads never approach agy's conversation eviction limit
    max_threads_i: Optional[int] = (
        exact_nonneg_int(max_threads, default=DEFAULT_MAX_AUTONOMOUS_THREADS)
        if max_threads is not None
        else None
    )
    if max_threads_i is not None and 0 <= max_threads_i < len(kept):
        kept.sort(reverse=True)
        candidates.update(cid for _, cid in kept[max_threads_i:])

    ui_candidates: Set[str] = set()
    ui_base = resolve_ui_cli_base() if cli_base is None else ""
    if ui_base and os.path.abspath(ui_base) != os.path.abspath(base) and autonomous_projects:
        ui_db_path = summaries_db(ui_base)
        if os.path.exists(ui_db_path):
            try:
                uconn = sqlite3.connect(ui_db_path, timeout=5.0)
                uconn.row_factory = sqlite3.Row
                try:
                    urows = uconn.execute(
                        f"SELECT * FROM conversation_summaries WHERE project_id IN ({','.join('?' for _ in autonomous_projects)})",
                        list(autonomous_projects),
                    ).fetchall()
                finally:
                    uconn.close()
                ui_candidates, ui_kept = _partition_prune_candidates(
                    urows,
                    protected=protected,
                    autonomous_projects=autonomous_projects,
                    all_threads_in_project=False,
                    cutoff=cutoff,
                    require_match=True,
                    cli_base=ui_base,
                    allow_unknown_dt=allow_unknown_dt,
                    now_ts=now_ts,
                )
                if max_threads_i is not None and 0 <= max_threads_i < len(ui_kept):
                    ui_kept.sort(reverse=True)
                    ui_candidates.update(ucid for _, ucid in ui_kept[max_threads_i:])
            except sqlite3.Error:
                pass

    if candidates or ui_candidates:
        fresh_protected = protected | get_active_topic_cids()
        fresh_now_ts = datetime.now(timezone.utc).timestamp()
        candidates = {
            c
            for c in candidates
            if c not in fresh_protected and not _has_active_wal_or_lock(base, c, fresh_now_ts)
        }
        if ui_candidates and ui_base:
            ui_candidates = {
                c
                for c in ui_candidates
                if c not in fresh_protected and not _has_active_wal_or_lock(ui_base, c, fresh_now_ts)
            }

    if not candidates and not ui_candidates:
        logger.info("No candidate threads older than %.1f days found in %s.", retention_days, sorted(targets))
        return (0, 0)

    count, freed = delete_threads(candidates, base, dry_run=dry_run) if candidates else (0, 0)
    if ui_candidates and ui_base:
        u_cnt, u_freed = delete_threads(
            ui_candidates, ui_base, dry_run=dry_run, defer_active_ui_files=True
        )
        count += u_cnt
        freed += u_freed
    pruned_preview = sorted(c[:12] for c in (candidates | ui_candidates))[:10]
    logger.info("%s %d automated threads (cutoff %s UTC, max_threads=%s, cids=%s), %.2f MB.",
                "[DRY RUN] Would prune" if dry_run else "Pruned", count,
                cutoff.strftime("%Y-%m-%d %H:%M:%S"), max_threads, pruned_preview, freed / (1024 * 1024))
    return (count, freed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prune automated LLM threads from the agy-bot Antigravity store.")
    parser.add_argument("--clean-orphans", action="store_true",
                        help="Remove summary rows whose conversation file no longer exists.")
    parser.add_argument("--days", type=parse_nonneg_cli_float, default=DEFAULT_RETENTION_DAYS,
                        help=f"Retention age in days (default: {DEFAULT_RETENTION_DAYS}).")
    parser.add_argument("--cli-base", type=str, default=None,
                        help="Antigravity store to prune (default: AGY_BOT_HOME store).")
    parser.add_argument("--project", type=str, default=None,
                        help="Project name/ID to prune (default: AGY_PROJECT and agy's default project).")
    parser.add_argument("--all", action="store_true",
                        help="Prune all short threads older than retention in the project, not only automated ones.")
    parser.add_argument("--max-threads", type=parse_nonneg_cli_int, default=DEFAULT_MAX_AUTONOMOUS_THREADS,
                        help=f"Maximum automated threads to retain (default: {DEFAULT_MAX_AUTONOMOUS_THREADS}).")
    parser.add_argument("--dry-run", action="store_true", help="Simulate without modifying files or database.")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose DEBUG logging.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    if args.clean_orphans:
        n = clean_orphan_summaries(resolve_bot_cli_base(args.cli_base), dry_run=args.dry_run)
        logger.info("%s %d orphan summaries.", "[DRY RUN] Would remove" if args.dry_run else "Removed", n)
        return
    prune_old_cli_threads(
        cli_base=args.cli_base,
        retention_days=args.days,
        project_id=args.project,
        all_threads_in_project=args.all,
        dry_run=args.dry_run,
        max_threads=args.max_threads,
    )


if __name__ == "__main__":
    main()
