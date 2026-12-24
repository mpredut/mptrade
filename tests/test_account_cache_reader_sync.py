"""Focused tests for cross-process Binance account-cache reader versions."""

import account_cache_health as health
import cacheManager as cm
import cacheaccount
import cacheintegrity
import gzip
import inspect
import json
import os
import sys
import threading
import time
from binance_api import (
    bapi_allorders as allorders,
    bapi_placeorder as placeorder,
    bapi_trades as trades_mod,
    bapi_ws_bridge,
)
from providers.strategy_executor import SubmissionRefused
from state_io import stage_previous_generation
from tests.conftest import TempDirTestCase
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch




def _order(order_id, timestamp):
    return {
        "orderId": order_id,
        "price": "100",
        "quantity": "1",
        "timestamp": timestamp,
        "side": "BUY",
    }


def _trade(trade_id, timestamp):
    return {
        "symbol": "BTCUSDC",
        "id": trade_id,
        "orderId": trade_id,
        "price": "100",
        "qty": "1",
        "time": timestamp,
        "isBuyer": True,
    }


class AccountCacheReaderSyncTest(TempDirTestCase):
    def _reset_temp(self):
        self.tmp.cleanup()
        self.setUp()

    def _order_manager(self, items, fetchtime):
        path = os.path.join(self.tmp, "orders.json")
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(
                    {"items": {"BTCUSDC": items},
                     "fetchtime": {"BTCUSDC": fetchtime}},
                    handle,
                )
        return cm.CacheOrderFilledManager(
            3600, ["BTCUSDC"], path, api_client=cm.api
        )

    def _trade_manager(self, items, fetchtime):
        path = os.path.join(self.tmp, "trades.jsonl")
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as handle:
                for item in items:
                    handle.write(json.dumps(
                        {"s": "BTCUSDC", "i": item},
                        separators=(",", ":"),
                    ) + "\n")
            with open(path + ".meta", "w", encoding="utf-8") as handle:
                json.dump({"fetchtime": {"BTCUSDC": fetchtime}}, handle)
        return cm.CacheTradeManager(
            3600, ["BTCUSDC"], path, api_client=cm.api
        )

    def test_order_reader_versions_and_reloads(self):
        with self.subTest(msg="reloads_new_version_and_new_fill"):
            self._reset_temp()
            first = _order(1, 1000)
            second = _order(2, 2000)
            writer = self._order_manager([first], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            first_version = writer._persisted_data_version

            reader = self._order_manager([], 0)
            reader.ensure_persisted_version(first_version)
            self.assertEqual([first], reader.cache["BTCUSDC"])

            with writer.lock:
                writer.cache["BTCUSDC"].append(second)
                writer.fetchtime_per_symbol["BTCUSDC"] = 2000
            self.assertTrue(writer.save_state_to_file())
            reader.ensure_persisted_version(writer._persisted_data_version)
            self.assertEqual([first, second], reader.cache["BTCUSDC"])

        with self.subTest(msg="same_version_performs_no_reload"):
            self._reset_temp()
            writer = self._order_manager([_order(1, 1000)], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            reader = self._order_manager([], 0)
            reader.ensure_persisted_version(writer._persisted_data_version)

            with patch.object(
                    reader, "_ensure_account_version") as reload_snapshot:
                reader.ensure_persisted_version(writer._persisted_data_version)
            reload_snapshot.assert_not_called()

        with self.subTest(msg="identical_snapshot_keeps_stable_version"):
            self._reset_temp()
            writer = self._order_manager([_order(1, 1000)], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            first_version = writer._persisted_data_version
            self.assertTrue(writer.save_state_to_file())
            self.assertEqual(first_version, writer._persisted_data_version)

        with self.subTest(
            msg="empty_poll_advancing_fetchtime_keeps_stable_order_version"
        ):
            self._reset_temp()
            writer = self._order_manager([_order(1, 1000)], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            first_version = writer._persisted_data_version
            with writer.lock:
                writer.fetchtime_per_symbol["BTCUSDC"] = 2000
                writer._mark_account_cache_dirty_locked()
            self.assertTrue(writer.save_state_to_file())
            self.assertEqual(first_version, writer._persisted_data_version)
            reader = self._order_manager([], 0)
            reader.ensure_persisted_version(writer._persisted_data_version)
            self.assertEqual([_order(1, 1000)], reader.cache["BTCUSDC"])
            self.assertEqual(2000, reader.fetchtime_per_symbol["BTCUSDC"])

        with self.subTest(msg="corruption_refuses_and_preserves_memory"):
            self._reset_temp()
            first = _order(1, 1000)
            writer = self._order_manager([first], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            reader = self._order_manager([], 0)
            reader.ensure_persisted_version(writer._persisted_data_version)
            previous = list(reader.cache["BTCUSDC"])

            with writer.lock:
                writer.cache["BTCUSDC"].append(_order(2, 2000))
                writer.fetchtime_per_symbol["BTCUSDC"] = 2000
            self.assertTrue(writer.save_state_to_file())
            new_version = writer._persisted_data_version
            with open(writer.filename, "w", encoding="utf-8") as handle:
                handle.write("{broken")

            with self.assertRaises(health.AccountCacheNotReady) as raised:
                reader.ensure_persisted_version(new_version)
            self.assertEqual(
                "order_cache_reader_not_current", raised.exception.reason
            )
            self.assertEqual(previous, reader.cache["BTCUSDC"])

        with self.subTest(msg="marker_manifest_mismatch_refuses"):
            self._reset_temp()
            writer = self._order_manager([_order(1, 1000)], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            reader = self._order_manager([], 0)
            with self.assertRaises(health.AccountCacheNotReady):
                reader.ensure_persisted_version("snapshot:not-the-manifest")

    def test_trade_reader_versions_and_reloads(self):
        with self.subTest(msg="uses_only_new_suffix"):
            self._reset_temp()
            first = _trade(1, 1000)
            second = _trade(2, 2000)
            writer = self._trade_manager([first], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            reader = self._trade_manager([], 0)
            first_boundary = reader._loaded_committed_bytes

            with writer.lock:
                writer.cache["BTCUSDC"].append(second)
                writer.fetchtime_per_symbol["BTCUSDC"] = 2000
            self.assertTrue(writer.save_state_to_file())
            new_boundary = writer._persisted_committed_bytes
            with patch.object(
                    reader, "_read_trade_records_strict",
                    wraps=reader._read_trade_records_strict) as read_range:
                reader.ensure_persisted_version(writer._persisted_data_version)
            read_range.assert_called_once_with(first_boundary, new_boundary)
            self.assertEqual([first, second], reader.cache["BTCUSDC"])

        with self.subTest(msg="changed_stream_forces_full_reload"):
            self._reset_temp()
            writer = self._trade_manager([_trade(1, 1000)], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            reader = self._trade_manager([], 0)
            old_stream = reader._loaded_stream_id

            self.assertTrue(writer.compact_jsonl())
            self.assertNotEqual(old_stream, writer._persisted_stream_id)
            with patch.object(
                    reader, "_read_trade_snapshot_strict",
                    wraps=reader._read_trade_snapshot_strict) as full_reload:
                reader.ensure_persisted_version(writer._persisted_data_version)
            full_reload.assert_called_once()

        with self.subTest(msg="corrupt_committed_content_refuses_and_preserves_memory"):
            self._reset_temp()
            first = _trade(1, 1000)
            writer = self._trade_manager([first], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            reader = self._trade_manager([], 0)
            previous = list(reader.cache["BTCUSDC"])

            with writer.lock:
                writer.cache["BTCUSDC"].append(_trade(2, 2000))
                writer.fetchtime_per_symbol["BTCUSDC"] = 2000
            self.assertTrue(writer.save_state_to_file())
            new_version = writer._persisted_data_version
            with open(writer.filename, "wb") as handle:
                handle.write(b"{broken\n")

            with self.assertRaises(health.AccountCacheNotReady) as raised:
                reader.ensure_persisted_version(new_version)
            self.assertEqual(
                "trade_cache_reader_not_current", raised.exception.reason
            )
            self.assertEqual(previous, reader.cache["BTCUSDC"])

        with self.subTest(msg="uncommitted_partial_tail_is_ignored"):
            self._reset_temp()
            first = _trade(1, 1000)
            writer = self._trade_manager([first], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            committed = writer._persisted_committed_bytes
            with open(writer.filename, "ab") as handle:
                handle.write(b"{partial-uncommitted")
            self.assertGreater(os.path.getsize(writer.filename), committed)

            reader = self._trade_manager([], 0)
            self.assertEqual([first], reader.cache["BTCUSDC"])
            self.assertEqual(committed, reader._loaded_committed_bytes)

        with self.subTest(msg="dirty_reader_reloads_same_version_then_resumes_suffix"):
            self._reset_temp()
            first = _trade(1, 1000)
            second = _trade(2, 2000)
            local_only = _trade(999, 1500)
            writer = self._trade_manager([first], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            reader = self._trade_manager([], 0)
            version = writer._persisted_data_version

            with reader.lock:
                reader.cache["BTCUSDC"].extend([first, local_only])
                reader._mark_account_cache_dirty_locked()
            with patch.object(
                    reader, "_read_trade_snapshot_strict",
                    wraps=reader._read_trade_snapshot_strict) as full_reload:
                reader.ensure_persisted_version(version)
            full_reload.assert_called_once()
            self.assertEqual([first], reader.cache["BTCUSDC"])

            old_boundary = reader._loaded_committed_bytes
            with writer.lock:
                writer.cache["BTCUSDC"].append(second)
                writer.fetchtime_per_symbol["BTCUSDC"] = 2000
            self.assertTrue(writer.save_state_to_file())
            with patch.object(
                    reader, "_read_trade_records_strict",
                    wraps=reader._read_trade_records_strict) as suffix_read:
                reader.ensure_persisted_version(writer._persisted_data_version)
            suffix_read.assert_called_once_with(
                old_boundary, writer._persisted_committed_bytes
            )
            self.assertEqual([first, second], reader.cache["BTCUSDC"])

    def test_trade_compaction_and_rotation_behaviors(self):
        with self.subTest(msg="health_publish_failure_keeps_trade_data_and_meta_coherent"):
            self._reset_temp()
            writer = self._trade_manager([_trade(1, 1000)], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            with writer.lock:
                writer.cache["BTCUSDC"].append(_trade(2, 2000))
                writer.fetchtime_per_symbol["BTCUSDC"] = 2000

            with (
                patch.object(
                    writer, "_is_canonical_account_cache", return_value=True
                ),
                patch.object(
                    cm.account_cache_health,
                    "record_persisted_version",
                    side_effect=RuntimeError("marker unavailable"),
                ),
            ):
                self.assertTrue(writer.save_state_to_file())

            with open(writer.filename + ".meta", encoding="utf-8") as handle:
                metadata = json.load(handle)
            self.assertEqual(
                metadata["committed_bytes"], os.path.getsize(writer.filename)
            )
            reader = self._trade_manager([], 0)
            self.assertEqual(
                [_trade(1, 1000), _trade(2, 2000)],
                reader.cache["BTCUSDC"],
            )

        with self.subTest(msg="failed_trade_compaction_restores_prior_certified_generation"):
            self._reset_temp()
            first = _trade(1, 1000)
            writer = self._trade_manager([first], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            reader = self._trade_manager([], 0)
            old_version = writer._persisted_data_version
            old_memory = list(reader.cache["BTCUSDC"])

            with writer.lock:
                writer.cache["BTCUSDC"][0] = {
                    **writer.cache["BTCUSDC"][0],
                    "price": "200",
                }
                writer._mark_account_cache_dirty_locked()
            with patch.object(writer, "_write_meta", return_value=False):
                self.assertFalse(writer.compact_jsonl())

            with reader.lock:
                reader._mark_account_cache_dirty_locked()
            reader.ensure_persisted_version(old_version)
            self.assertEqual(old_memory, reader.cache["BTCUSDC"])
            restarted = cm.CacheTradeManager(
                3600, ["BTCUSDC"], writer.filename, api_client=cm.api
            )
            self.assertEqual(old_memory, restarted.cache["BTCUSDC"])
            self.assertFalse(os.path.exists(writer.filename + ".previous"))

        with self.subTest(msg="oversized_trade_rotation_publishes_readable_generation"):
            self._reset_temp()
            now_ms = 2_000_000_000_000
            trades = [_trade(index, now_ms + index) for index in range(1, 7)]
            writer = self._trade_manager(trades, now_ms)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            old_version = writer._persisted_data_version
            writer.MAX_FILE_BYTES = 1
            writer.ROTATE_KEEP_FRACTION = 0.5

            with (
                patch.object(
                    writer, "_is_canonical_account_cache", return_value=True
                ),
                patch.object(
                    cm.account_cache_health, "record_persisted_version"
                ) as publish,
            ):
                writer.maintain_append_persist()

            with open(writer.filename + ".meta", encoding="utf-8") as handle:
                metadata = json.load(handle)
            self.assertTrue(os.path.exists(writer.filename))
            self.assertEqual(
                metadata["committed_bytes"], os.path.getsize(writer.filename)
            )
            self.assertEqual(
                metadata["data_version"], writer._persisted_data_version
            )
            self.assertNotEqual(old_version, metadata["data_version"])
            publish.assert_called_once_with(
                "CacheTradeManager", metadata["data_version"]
            )
            self.assertFalse(os.path.exists(writer.filename + ".previous"))

            restarted = cm.CacheTradeManager(
                3600, ["BTCUSDC"], writer.filename, api_client=cm.api
            )
            self.assertEqual(trades[-3:], restarted.cache["BTCUSDC"])
            restarted.ensure_persisted_version(metadata["data_version"])

            archives = [
                path for path in os.listdir(self.tmp)
                if path.startswith(os.path.basename(writer.filename) + ".")
                and path.endswith(".archive.gz")
            ]
            self.assertEqual(1, len(archives))
            with gzip.open(
                    os.path.join(self.tmp, archives[0]),
                    "rt", encoding="utf-8") as handle:
                archived = [json.loads(line)["i"] for line in handle]
            self.assertEqual(trades, archived)

        with self.subTest(msg="failed_oversized_trade_rotation_preserves_certified_generation"):
            self._reset_temp()
            now_ms = 2_000_000_000_000
            trades = [_trade(index, now_ms + index) for index in range(1, 5)]
            writer = self._trade_manager(trades, now_ms)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            writer.MAX_FILE_BYTES = 1
            writer.ROTATE_KEEP_FRACTION = 0.5
            old_version = writer._persisted_data_version
            old_cache = list(writer.cache["BTCUSDC"])
            with open(writer.filename, "rb") as handle:
                old_data = handle.read()
            with open(writer.filename + ".meta", "rb") as handle:
                old_meta = handle.read()

            with (
                patch.object(writer, "_write_meta", return_value=False),
                patch.object(
                    cm.account_cache_health, "record_persisted_version"
                ) as publish,
            ):
                writer.maintain_append_persist()

            publish.assert_not_called()
            self.assertEqual(old_version, writer._persisted_data_version)
            self.assertEqual(old_cache, writer.cache["BTCUSDC"])
            with open(writer.filename, "rb") as handle:
                self.assertEqual(old_data, handle.read())
            with open(writer.filename + ".meta", "rb") as handle:
                self.assertEqual(old_meta, handle.read())
            self.assertFalse(os.path.exists(writer.filename + ".previous"))
            self.assertFalse(any(
                ".archive" in path for path in os.listdir(self.tmp)
            ))

            restarted = cm.CacheTradeManager(
                3600, ["BTCUSDC"], writer.filename, api_client=cm.api
            )
            self.assertEqual(trades, restarted.cache["BTCUSDC"])
            restarted.ensure_persisted_version(old_version)

    def test_periodic_trade_persist_waits_for_generation_without_manager_lock(self):
        now_ms = 2_000_000_000_000
        writer = self._trade_manager([_trade(1, now_ms)], now_ms)
        writer.save_state = True
        self.assertTrue(writer.save_state_to_file())

        generation_held = threading.Event()
        allow_generation_owner = threading.Event()
        owner_has_manager_lock = threading.Event()
        periodic_attempted_generation = threading.Event()
        periodic_done = threading.Event()
        errors = []
        real_generation_lock = writer._generation_lock

        def generation_owner():
            try:
                with real_generation_lock():
                    generation_held.set()
                    if not allow_generation_owner.wait(10):
                        raise RuntimeError(
                            "test did not release generation owner"
                        )
                    with writer.lock:
                        owner_has_manager_lock.set()
            except Exception as exc:  # pragma: no cover - diagnostic capture
                errors.append(exc)

        def observed_generation_lock():
            periodic_attempted_generation.set()
            return real_generation_lock()

        def periodic_persist():
            try:
                writer._persist_periodic_state(False)
            except Exception as exc:  # pragma: no cover - diagnostic capture
                errors.append(exc)
            finally:
                periodic_done.set()

        owner_thread = threading.Thread(
            target=generation_owner, name="generation-owner"
        )
        owner_thread.start()
        self.assertTrue(generation_held.wait(10))

        periodic_thread = threading.Thread(
            target=periodic_persist, name="periodic-persist"
        )
        try:
            with patch.object(
                    writer, "_generation_lock",
                    side_effect=observed_generation_lock):
                periodic_thread.start()
                self.assertTrue(periodic_attempted_generation.wait(10))
                manager_lock_acquired = writer.lock.acquire(timeout=0.5)
                try:
                    self.assertTrue(
                        manager_lock_acquired,
                        "periodic persistence held the manager lock while "
                        "waiting for the Trade generation lock",
                    )
                finally:
                    if manager_lock_acquired:
                        writer.lock.release()
                allow_generation_owner.set()
                owner_thread.join(10)
                periodic_thread.join(10)
        finally:
            allow_generation_owner.set()
            owner_thread.join(10)
            periodic_thread.join(10)

        self.assertFalse(owner_thread.is_alive())
        self.assertFalse(periodic_thread.is_alive())
        self.assertTrue(owner_has_manager_lock.is_set())
        self.assertTrue(periodic_done.is_set())
        self.assertEqual([], errors)

    def test_equal_timestamp_stale_writer_cannot_replace_newer_trade_generation(self):
        first = _trade(1, 1000)
        second = _trade(2, 1000)
        stale_only = _trade(3, 1000)
        stale_writer = self._trade_manager([first], 1000)
        stale_writer.save_state = True
        self.assertTrue(stale_writer.save_state_to_file())
        first_version = stale_writer._persisted_data_version

        current_writer = cm.CacheTradeManager(
            3600, ["BTCUSDC"], stale_writer.filename, api_client=cm.api
        )
        current_writer.save_state = True
        self.assertEqual(
            first_version, current_writer._persisted_data_version
        )
        with current_writer.lock:
            current_writer.cache["BTCUSDC"].append(second)
            current_writer.fetchtime_per_symbol["BTCUSDC"] = 1000
            current_writer._mark_account_cache_dirty_locked()
        self.assertTrue(current_writer.save_state_to_file())
        current_version = current_writer._persisted_data_version
        self.assertNotEqual(first_version, current_version)
        with open(stale_writer.filename, "rb") as handle:
            current_data = handle.read()
        with open(stale_writer.filename + ".meta", "rb") as handle:
            current_meta = handle.read()

        with stale_writer.lock:
            stale_writer.cache["BTCUSDC"].append(stale_only)
            stale_writer.fetchtime_per_symbol["BTCUSDC"] = 1000
            stale_writer._mark_account_cache_dirty_locked()
        self.assertFalse(stale_writer.save_state_to_file())

        with open(stale_writer.filename, "rb") as handle:
            self.assertEqual(current_data, handle.read())
        with open(stale_writer.filename + ".meta", "rb") as handle:
            self.assertEqual(current_meta, handle.read())
        restarted = cm.CacheTradeManager(
            3600, ["BTCUSDC"], stale_writer.filename, api_client=cm.api
        )
        self.assertEqual([first, second], restarted.cache["BTCUSDC"])
        restarted.ensure_persisted_version(current_version)

    def test_latest_opposite_fill_uses_exchange_time_not_arrival_order(self):
        newer = {
            **_trade(101, 200),
            "price": "200",
        }
        older = {
            **_trade(100, 100),
            "price": "100",
        }
        manager = self._trade_manager([newer], 200)
        manager._persist_items("BTCUSDC", [older])
        self.assertEqual(
            [newer, older], manager.cache["BTCUSDC"]
        )
        self.assertEqual(
            200.0, manager.get_last_opposite_fill_price("BTCUSDC", "SELL")
        )

        manager.save_state = True
        self.assertTrue(manager.save_state_to_file())
        restarted = cm.CacheTradeManager(
            3600, ["BTCUSDC"], manager.filename, api_client=cm.api
        )
        self.assertEqual(
            200.0, restarted.get_last_opposite_fill_price("BTCUSDC", "SELL")
        )

    def test_order_aggregation_and_deduplication(self):
        with self.subTest(msg="rest_tranche_updates_existing_aggregate_atomically"):
            self._reset_temp()
            partial = {
                **_order(7, 1000),
                "price": 100.0,
                "quantity": 1.0,
                "status": "PARTIALLY_FILLED",
            }
            final_tranche = {
                **_order(7, 2000),
                "price": 120.0,
                "quantity": 1.0,
            }
            manager = self._order_manager([partial], 1000)
            manager._persist_items("BTCUSDC", [final_tranche])

            self.assertEqual(1, len(manager.cache["BTCUSDC"]))
            aggregate = manager.cache["BTCUSDC"][0]
            self.assertEqual(2.0, aggregate["quantity"])
            self.assertEqual(110.0, aggregate["price"])
            self.assertEqual(2000, aggregate["timestamp"])
            self.assertTrue(manager._account_cache_dirty)

        with self.subTest(msg="ws_partial_to_filled_uses_cumulative_order_aggregate"):
            self._reset_temp()
            manager = self._order_manager([], 0)
            base = {
                "s": "BTCUSDC",
                "i": 7,
                "x": "TRADE",
                "S": "BUY",
                "p": "100",
                "q": "2",
                "E": 1000,
                "t": 101,
            }
            partial = {
                **base, "X": "PARTIALLY_FILLED", "T": 1000,
                "l": "1", "L": "100", "z": "1", "Z": "100",
            }
            filled = {
                **base, "X": "FILLED", "T": 2000, "t": 102,
                "l": "1", "L": "120", "z": "2", "Z": "220",
            }
            with patch.object(cm, "get_cache_manager", return_value=manager):
                bapi_ws_bridge.upsert_order_from_execution_report(partial)
                bapi_ws_bridge.upsert_order_from_execution_report(filled)

            self.assertEqual(1, len(manager.cache["BTCUSDC"]))
            aggregate = manager.cache["BTCUSDC"][0]
            self.assertEqual(2.0, aggregate["quantity"])
            self.assertEqual(110.0, aggregate["price"])
            self.assertEqual("FILLED", aggregate["status"])
            self.assertTrue(manager._account_cache_dirty)

        with self.subTest(msg="rest_fill_is_deduplicated_after_concurrent_ws_update"):
            self._reset_temp()
            partial = {
                **_order(7, 1000),
                "price": 100.0,
                "quantity": 1.0,
                "_fillIds": ["101"],
            }
            manager = self._order_manager([partial], 1000)
            filled_event = {
                "s": "BTCUSDC", "i": 7, "t": 102, "x": "TRADE",
                "X": "FILLED", "S": "BUY", "T": 2000, "E": 2000,
                "p": "100", "q": "2", "l": "1", "L": "120",
                "z": "2", "Z": "220",
            }
            with patch.object(cm, "get_cache_manager", return_value=manager):
                bapi_ws_bridge.upsert_order_from_execution_report(filled_event)

            manager._persist_items("BTCUSDC", [{
                **_order(7, 2000),
                "price": 120.0,
                "quantity": 1.0,
                "_fillId": "102",
            }])
            aggregate = manager.cache["BTCUSDC"][0]
            self.assertEqual(2.0, aggregate["quantity"])
            self.assertEqual(110.0, aggregate["price"])
            self.assertEqual(["101", "102"], aggregate["_fillIds"])

        with self.subTest(msg="poll_overlap_is_idempotent_by_fill_id"):
            self._reset_temp()
            manager = self._order_manager([], 0)
            fill = {
                **_order(7, 1000),
                "price": 100.0,
                "quantity": 1.0,
                "_fillId": "101",
            }
            manager._persist_items("BTCUSDC", [fill])
            first_snapshot = [dict(item) for item in manager.cache["BTCUSDC"]]
            manager._persist_items("BTCUSDC", [fill])
            self.assertEqual(first_snapshot, manager.cache["BTCUSDC"])

        with self.subTest(msg="ws_reconnect_then_rest_backfill_does_not_double_count"):
            self._reset_temp()
            manager = self._order_manager([], 0)
            later_fill_event = {
                "s": "BTCUSDC", "i": 7, "t": 102, "x": "TRADE",
                "X": "FILLED", "S": "BUY", "T": 2000, "E": 2000,
                "p": "100", "q": "2", "l": "1", "L": "120",
                "z": "2", "Z": "220",
            }
            with patch.object(cm, "get_cache_manager", return_value=manager):
                bapi_ws_bridge.upsert_order_from_execution_report(later_fill_event)

            manager._persist_items("BTCUSDC", [
                {
                    **_order(7, 1000), "price": 100.0, "quantity": 1.0,
                    "_fillId": "101",
                },
                {
                    **_order(7, 2000), "price": 120.0, "quantity": 1.0,
                    "_fillId": "102",
                },
            ])

            aggregate = manager.cache["BTCUSDC"][0]
            self.assertEqual(2.0, aggregate["quantity"])
            self.assertEqual(110.0, aggregate["price"])
            self.assertEqual({"101", "102"}, set(aggregate["_fillIds"]))

    def test_malformed_rest_rows_abort_the_sync(self):
        trade_manager = self._trade_manager([_trade(1, 1000)], 1000)
        malformed_trade = {**_trade(2, 2000), "qty": "0"}
        with patch(
            "binance_api.bapi_allorders.paginate_my_trades",
            return_value=[malformed_trade],
        ):
            with self.assertRaises(RuntimeError):
                trade_manager.get_remote_items("BTCUSDC", 1001)

        order_manager = self._order_manager([_order(1, 1000)], 1000)
        malformed_fill = {**_trade(2, 2000), "isBuyer": "not-a-boolean"}
        with patch(
            "binance_api.bapi_allorders.paginate_my_trades",
            return_value=[malformed_fill],
        ):
            with self.assertRaises(RuntimeError):
                order_manager.get_remote_items("BTCUSDC", 1001)

    def test_malformed_ws_order_does_not_mutate_cache(self):
        manager = self._order_manager([], 0)
        malformed = {
            "s": "BTCUSDC", "i": 7, "x": "TRADE", "X": "FILLED",
            "S": "UNKNOWN", "T": 1000, "z": "1", "Z": "100",
            "l": "1", "L": "100", "t": 101,
        }
        with patch.object(cm, "get_cache_manager", return_value=manager):
            bapi_ws_bridge.upsert_order_from_execution_report(malformed)
        self.assertEqual([], manager.cache["BTCUSDC"])
        self.assertFalse(manager._account_cache_dirty)

    def test_trade_rest_fill_is_deduplicated_after_concurrent_ws_append(self):
        manager = self._trade_manager([_trade(1, 1000)], 1000)
        ws_fill = {**_trade(2, 2000), "id": "2"}
        rest_fill = {**_trade(2, 2000), "id": 2}
        with manager.lock:
            manager.cache["BTCUSDC"].append(ws_fill)
            manager._mark_account_cache_dirty_locked()

        manager._persist_items("BTCUSDC", [rest_fill])
        self.assertEqual(
            ["1", "2"],
            [str(item["id"]) for item in manager.cache["BTCUSDC"]],
        )

    def test_account_poll_cursor_uses_request_start_high_water(self):
        manager = self._trade_manager([_trade(1, 1000)], 1000)
        with (
            patch.object(manager, "get_remote_items", return_value=[]),
            patch.object(cm.time, "time", return_value=2.0),
        ):
            self.assertTrue(manager.query_remote_and_update_cache())
        self.assertEqual(1999, manager.fetchtime_per_symbol["BTCUSDC"])
        self.assertTrue(manager._account_cache_dirty)

    def test_wrong_symbol_trade_row_is_rejected(self):
        manager = self._trade_manager([_trade(1, 1000)], 1000)
        wrong_symbol = {**_trade(2, 2000), "symbol": "ETHUSDC"}
        with patch(
            "binance_api.bapi_allorders.paginate_my_trades",
            return_value=[wrong_symbol],
        ):
            with self.assertRaises(RuntimeError):
                manager.get_remote_items("BTCUSDC", 1001)

    def test_live_trade_duplicate_requires_same_financial_signature(self):
        first = _trade(2, 2000)
        manager = self._trade_manager([first], 2000)
        equivalent = {
            **first,
            "id": "2", "orderId": "2", "price": 100.0, "qty": "1.00",
        }
        manager._persist_items("BTCUSDC", [equivalent])
        self.assertEqual([first], manager.cache["BTCUSDC"])

        conflicting = {**equivalent, "qty": "2"}
        with self.assertRaises(RuntimeError):
            manager._persist_items("BTCUSDC", [conflicting])
        self.assertEqual([first], manager.cache["BTCUSDC"])

    def test_restart_recovers_previous_generation_after_compaction_crash(self):
        first = _trade(1, 1000)
        writer = self._trade_manager([first], 1000)
        writer.save_state = True
        self.assertTrue(writer.save_state_to_file())
        old_version = writer._persisted_data_version
        backup_path = stage_previous_generation(writer.filename)

        changed = {**first, "price": "200"}
        with cm.atomic_text_writer(writer.filename) as handle:
            handle.write(json.dumps(
                {"s": "BTCUSDC", "i": changed},
                separators=(",", ":"),
            ) + "\n")
        self.assertTrue(os.path.exists(backup_path))

        restarted = cm.CacheTradeManager(
            3600, ["BTCUSDC"], writer.filename, api_client=cm.api
        )
        self.assertEqual([first], restarted.cache["BTCUSDC"])
        self.assertEqual(old_version, restarted._loaded_data_version)
        self.assertFalse(os.path.exists(backup_path))
        restarted.ensure_persisted_version(old_version)

    def test_reader_cannot_restore_previous_generation_during_compaction(self):
        first = _trade(1, 1000)
        writer = self._trade_manager([first], 1000)
        writer.save_state = True
        self.assertTrue(writer.save_state_to_file())
        old_version = writer._persisted_data_version
        changed = {**first, "price": "200"}
        with writer.lock:
            writer.cache["BTCUSDC"] = [changed]
            writer._mark_account_cache_dirty_locked()

        manifest_reached = threading.Event()
        allow_manifest = threading.Event()
        reader_finished = threading.Event()
        compact_result = []
        reader_result = []
        errors = []
        real_write_meta = writer._write_meta

        def paused_write_meta(metadata):
            manifest_reached.set()
            if not allow_manifest.wait(10):
                raise RuntimeError("test did not release manifest publication")
            return real_write_meta(metadata)

        def compact():
            try:
                with patch.object(
                        writer, "_write_meta", side_effect=paused_write_meta):
                    compact_result.append(writer.compact_jsonl())
            except Exception as exc:  # pragma: no cover - diagnostic capture
                errors.append(exc)

        def load_reader():
            try:
                reader_result.append(cm.CacheTradeManager(
                    3600, ["BTCUSDC"], writer.filename, api_client=cm.api
                ))
            except Exception as exc:  # pragma: no cover - diagnostic capture
                errors.append(exc)
            finally:
                reader_finished.set()

        compact_thread = threading.Thread(target=compact)
        compact_thread.start()
        self.assertTrue(manifest_reached.wait(10))
        self.assertEqual(old_version, writer._loaded_data_version)

        reader_thread = threading.Thread(target=load_reader)
        reader_thread.start()
        self.assertFalse(
            reader_finished.wait(0.1),
            "reader crossed an in-progress Trade generation publication",
        )

        allow_manifest.set()
        compact_thread.join(10)
        reader_thread.join(10)
        self.assertFalse(compact_thread.is_alive())
        self.assertFalse(reader_thread.is_alive())
        self.assertEqual([], errors)
        self.assertEqual([True], compact_result)
        self.assertEqual(1, len(reader_result))
        self.assertEqual([changed], reader_result[0].cache["BTCUSDC"])
        self.assertNotEqual(
            old_version, reader_result[0]._loaded_data_version
        )
        self.assertFalse(os.path.exists(writer.filename + ".previous"))

    def test_late_legacy_migrator_cannot_replace_winner_or_new_append(self):
        path = os.path.join(self.tmp, "migration-race.jsonl")
        legacy_path = path[:-1]
        first = _trade(1, 1000)
        second = _trade(2, 2000)
        with open(legacy_path, "w", encoding="utf-8") as handle:
            json.dump({
                "items": {"BTCUSDC": [first]},
                "fetchtime": {"BTCUSDC": 1000},
            }, handle)

        with patch.object(
                cm.CacheManagerInterface, "load_state", return_value=None):
            winner = cm.CacheTradeManager(
                3600, ["BTCUSDC"], path, api_client=cm.api
            )
            late = cm.CacheTradeManager(
                3600, ["BTCUSDC"], path, api_client=cm.api
            )
        self.assertFalse(os.path.exists(path))

        winner_locked = threading.Event()
        allow_winner = threading.Event()
        late_finished = threading.Event()
        results = []
        errors = []

        def migrate_and_append():
            try:
                with winner._generation_lock():
                    winner_locked.set()
                    if not allow_winner.wait(10):
                        raise RuntimeError("test did not release migration")
                    winner._migrate_legacy_json_generation_locked()
                    with winner.lock:
                        winner.cache["BTCUSDC"].append(second)
                        winner.fetchtime_per_symbol["BTCUSDC"] = 2000
                        winner._mark_account_cache_dirty_locked()
                    results.append(
                        winner._save_account_trade_append_generation_locked()
                    )
            except Exception as exc:  # pragma: no cover - diagnostic capture
                errors.append(exc)

        def late_migrate():
            try:
                late._migrate_legacy_json_if_needed()
            except Exception as exc:  # pragma: no cover - diagnostic capture
                errors.append(exc)
            finally:
                late_finished.set()

        winner_thread = threading.Thread(target=migrate_and_append)
        winner_thread.start()
        self.assertTrue(winner_locked.wait(10))
        late_thread = threading.Thread(target=late_migrate)
        late_thread.start()
        self.assertFalse(
            late_finished.wait(0.1),
            "late migrator crossed the winner's generation lock",
        )

        allow_winner.set()
        winner_thread.join(10)
        late_thread.join(10)
        self.assertFalse(winner_thread.is_alive())
        self.assertFalse(late_thread.is_alive())
        self.assertEqual([], errors)
        self.assertEqual([True], results)

        restarted = cm.CacheTradeManager(
            3600, ["BTCUSDC"], path, api_client=cm.api
        )
        self.assertEqual(
            [first, second], restarted.cache["BTCUSDC"]
        )
        with open(path + ".meta", encoding="utf-8") as handle:
            metadata = json.load(handle)
        self.assertEqual({"BTCUSDC": 2}, metadata["counts"])

    def test_legacy_trade_data_handling(self):
        with self.subTest(msg="corrupt_legacy_trade_row_fails_closed"):
            self._reset_temp()
            path = os.path.join(self.tmp, "corrupt-legacy.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(
                    {"s": "BTCUSDC", "i": _trade(1, 1000)},
                    separators=(",", ":"),
                ) + "\n")
                handle.write("{broken\n")
            with open(path + ".meta", "w", encoding="utf-8") as handle:
                json.dump({"fetchtime": {"BTCUSDC": 1000}}, handle)

            with self.assertRaises(health.AccountCacheNotReady):
                cm.CacheTradeManager(
                    3600, ["BTCUSDC"], path, api_client=cm.api
                )

        with self.subTest(msg="uncommitted_tail_is_recovered_by_exact_counts"):
            self._reset_temp()
            first = _trade(1, 1000)
            path = os.path.join(self.tmp, "legacy-tail.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(
                    {"s": "BTCUSDC", "i": first},
                    separators=(",", ":"),
                ) + "\n")
                handle.write("{partial")
            with open(path + ".meta", "w", encoding="utf-8") as handle:
                json.dump({
                    "fetchtime": {"BTCUSDC": 1000},
                    "counts": {"BTCUSDC": 1},
                }, handle)

            manager = cm.CacheTradeManager(
                3600, ["BTCUSDC"], path, api_client=cm.api
            )
            self.assertEqual([first], manager.cache["BTCUSDC"])
            self.assertTrue(manager._legacy_jsonl_needs_rewrite)
            manager.save_state = True
            self.assertTrue(manager.save_state_to_file())
            self.assertEqual(os.path.getsize(path), manager._persisted_committed_bytes)

        with self.subTest(msg="equivalent_duplicate_ids_collapse"):
            self._reset_temp()
            path = os.path.join(self.tmp, "legacy-duplicates.jsonl")
            first = {
                **_trade("2", 2000),
                "orderId": "2", "price": "100.0", "qty": "1.00",
            }
            equivalent = {
                **_trade(2, 2000),
                "orderId": 2, "price": 100, "qty": 1,
            }
            with open(path, "w", encoding="utf-8") as handle:
                for item in (first, equivalent):
                    handle.write(json.dumps(
                        {"s": "BTCUSDC", "i": item},
                        separators=(",", ":"),
                    ) + "\n")
            with open(path + ".meta", "w", encoding="utf-8") as handle:
                json.dump({
                    "fetchtime": {"BTCUSDC": 2000},
                    "counts": {"BTCUSDC": 2},
                }, handle)

            manager = cm.CacheTradeManager(
                3600, ["BTCUSDC"], path, api_client=cm.api
            )
            self.assertEqual([first], manager.cache["BTCUSDC"])
            self.assertTrue(manager._legacy_jsonl_needs_rewrite)
            manager.save_state = True
            self.assertTrue(manager.save_state_to_file())
            with open(path + ".meta", encoding="utf-8") as handle:
                self.assertEqual(
                    {"BTCUSDC": 1}, json.load(handle)["counts"]
                )

        with self.subTest(msg="conflicting_duplicate_id_fails_closed"):
            self._reset_temp()
            path = os.path.join(self.tmp, "legacy-conflict.jsonl")
            first = _trade(2, 2000)
            conflicting = {**first, "qty": "2"}
            with open(path, "w", encoding="utf-8") as handle:
                for item in (first, conflicting):
                    handle.write(json.dumps(
                        {"s": "BTCUSDC", "i": item},
                        separators=(",", ":"),
                    ) + "\n")
            with open(path + ".meta", "w", encoding="utf-8") as handle:
                json.dump({
                    "fetchtime": {"BTCUSDC": 2000},
                    "counts": {"BTCUSDC": 1},
                }, handle)

            with self.assertRaises(health.AccountCacheNotReady):
                cm.CacheTradeManager(
                    3600, ["BTCUSDC"], path, api_client=cm.api
                )

        with self.subTest(msg="semantically_invalid_legacy_tail_is_not_recoverable"):
            self._reset_temp()
            path = os.path.join(self.tmp, "semantic-tail.jsonl")
            valid = _trade(1, 1000)
            invalid = {**_trade(2, 2000), "qty": "0"}
            with open(path, "w", encoding="utf-8") as handle:
                for item in (valid, invalid):
                    handle.write(json.dumps(
                        {"s": "BTCUSDC", "i": item},
                        separators=(",", ":"),
                    ) + "\n")
            with open(path + ".meta", "w", encoding="utf-8") as handle:
                json.dump({
                    "fetchtime": {"BTCUSDC": 1000},
                    "counts": {"BTCUSDC": 1},
                }, handle)

            with self.assertRaises(health.AccountCacheNotReady):
                cm.CacheTradeManager(
                    3600, ["BTCUSDC"], path, api_client=cm.api
                )

        with self.subTest(msg="invalid_legacy_full_json_migration_fails_closed"):
            self._reset_temp()
            jsonl_path = os.path.join(self.tmp, "legacy-trades.jsonl")
            legacy_path = jsonl_path[:-1]
            valid = _trade(1, 1000)
            invalid = {**_trade(2, 2000), "qty": "0"}
            with open(legacy_path, "w", encoding="utf-8") as handle:
                json.dump({
                    "items": {"BTCUSDC": [valid, invalid]},
                    "fetchtime": {"BTCUSDC": 9_999_999},
                }, handle)
            with open(legacy_path, "rb") as handle:
                legacy_before = handle.read()

            with patch.object(
                    cm.account_cache_health, "record_persisted_version") as publish:
                with self.assertRaisesRegex(
                        RuntimeError, "Cannot migrate legacy cache"):
                    cm.CacheTradeManager(
                        3600, ["BTCUSDC"], jsonl_path, api_client=cm.api
                    )

            publish.assert_not_called()
            with open(legacy_path, "rb") as handle:
                self.assertEqual(legacy_before, handle.read())
            self.assertFalse(os.path.exists(jsonl_path))
            self.assertFalse(os.path.exists(jsonl_path + ".meta"))

    def test_legacy_order_cutoff_survives_new_fill_and_restart(self):
        legacy = {
            **_order(7, 2000), "price": 100.0, "quantity": 2.0,
        }
        manager = self._order_manager([legacy], 2000)
        manager._persist_items("BTCUSDC", [{
            **_order(7, 3000), "price": 130.0, "quantity": 1.0,
            "_fillId": "103",
        }])
        aggregate = manager.cache["BTCUSDC"][0]
        self.assertEqual(3.0, aggregate["quantity"])
        self.assertEqual(110.0, aggregate["price"])
        self.assertEqual(2000, aggregate["_legacyCoveredThrough"])
        manager.save_state = True
        self.assertTrue(manager.save_state_to_file())

        reloaded = cm.CacheOrderFilledManager(
            3600, ["BTCUSDC"], manager.filename, api_client=cm.api
        )
        reloaded._persist_items("BTCUSDC", [
            {
                **_order(7, 1000), "price": 80.0, "quantity": 1.0,
                "_fillId": "101",
            },
            {
                **_order(7, 2000), "price": 120.0, "quantity": 1.0,
                "_fillId": "102",
            },
            {
                **_order(7, 3000), "price": 130.0, "quantity": 1.0,
                "_fillId": "103",
            },
        ])
        aggregate = reloaded.cache["BTCUSDC"][0]
        self.assertEqual(3.0, aggregate["quantity"])
        self.assertEqual(110.0, aggregate["price"])
        self.assertEqual(["103"], aggregate["_fillIds"])

    def test_rest_trade_id_zero_is_a_valid_immutable_fill(self):
        first_trade = {**_trade(0, 1000), "orderId": 1}
        manager = self._trade_manager([first_trade], 1000)

        self.assertTrue(manager._is_valid_item(first_trade))
        self.assertEqual([first_trade], manager.cache["BTCUSDC"])

    def test_websocket_trade_id_zero_updates_both_account_caches(self):
        order_manager = self._order_manager([], 0)
        trade_manager = self._trade_manager([_trade(1, 500)], 500)
        with trade_manager.lock:
            trade_manager.cache["BTCUSDC"] = []
        event = {
            "e": "executionReport",
            "x": "TRADE",
            "X": "FILLED",
            "s": "BTCUSDC",
            "S": "BUY",
            "i": 99,
            "t": 0,
            "l": "0.1",
            "L": "100",
            "q": "0.1",
            "p": "100",
            "T": 1000,
            "E": 1000,
        }

        def manager_for(cache_name, *args, **kwargs):
            if cache_name == "BinanceOrderFilled":
                return order_manager
            if cache_name == "BinanceTrade":
                return trade_manager
            raise AssertionError(f"unexpected cache lookup: {cache_name}")

        with patch.object(cm, "get_cache_manager", side_effect=manager_for):
            bapi_ws_bridge.upsert_order_from_execution_report(event)
            bapi_ws_bridge.append_trade_from_execution_report(event)

        self.assertEqual(
            ["0"], order_manager.cache["BTCUSDC"][0]["_fillIds"]
        )
        self.assertEqual(
            "0", str(trade_manager.cache["BTCUSDC"][0]["id"])
        )

    def test_multi_symbol_health_time_uses_earliest_request_start(self):

        manager = self._trade_manager([_trade(1, 1000)], 1000)
        manager.symbols = ["BTCUSDC", "ETHUSDC"]
        manager.fetchtime_per_symbol["ETHUSDC"] = 1000
        clock = SimpleNamespace(now=2.0)

        def fetch(*_args, **_kwargs):
            clock.now = 13.0
            return []

        with (
            patch.object(manager, "get_remote_items", side_effect=fetch),
            # Replace only this module's clock, not the logging module's time source.
            patch.object(cm, "time", SimpleNamespace(time=lambda: clock.now)),
        ):
            self.assertTrue(manager.query_remote_and_update_cache())

        self.assertEqual(2000, manager._last_complete_sync_at_ms)
        self.assertEqual(1999, manager.fetchtime_per_symbol["BTCUSDC"])
        self.assertEqual(12999, manager.fetchtime_per_symbol["ETHUSDC"])

        marker = os.path.join(self.tmp, "slow-cycle-health.json")
        with patch.object(
                health, "_pid_started_at_ms", return_value=500):
            health.enable_writer(path=marker, pid=123, now_ms=1000)
        try:
            self.assertTrue(health.record_successful_sync(
                "BinanceOrderFilled", "order-v1",
                now_ms=manager._last_complete_sync_at_ms))
            self.assertTrue(health.record_successful_sync(
                "BinanceTrade", "trade-v1",
                now_ms=manager._last_complete_sync_at_ms))
            status = health.inspect_health(
                path=marker, now_ms=13000, max_age_sec=10,
                pid_is_alive=lambda _pid: True,
                pid_started_at_ms=lambda _pid: 500,
            )
            self.assertFalse(status.ready)
            self.assertEqual("order_cache_stale", status.reason)
        finally:
            health.disable_writer(now_ms=13000)

    def test_failed_multi_symbol_cycle_preserves_last_health_marker(self):
        manager = self._trade_manager([_trade(1, 1000)], 1000)
        manager.symbols = ["BTCUSDC", "ETHUSDC"]
        manager.fetchtime_per_symbol["ETHUSDC"] = 1000
        manager._last_complete_sync_at_ms = 2000
        marker = os.path.join(self.tmp, "failed-cycle-health.json")
        with patch.object(
                health, "_pid_started_at_ms", return_value=500):
            health.enable_writer(path=marker, pid=123, now_ms=1000)
        health.record_successful_sync("BinanceOrderFilled", "order-v1", now_ms=2000)
        health.record_successful_sync("BinanceTrade", "trade-v1", now_ms=2000)
        with open(marker, "rb") as handle:
            marker_before = handle.read()
        try:
            with (
                patch.object(
                    manager, "get_remote_items",
                    side_effect=[[], RuntimeError("second symbol failed")]),
                # The cycle reads time.time() more than once per symbol (the request
                # high-water plus the empty-result log's timestamp formatter). Values
                # are irrelevant here: the cycle raises on the second symbol, so this
                # only needs to never exhaust before that RuntimeError.
                patch.object(cm.time, "time", side_effect=lambda: 3.0),
            ):
                with self.assertRaisesRegex(RuntimeError, "second symbol failed"):
                    manager.query_remote_and_update_cache()
            self.assertEqual(2000, manager._last_complete_sync_at_ms)
            with open(marker, "rb") as handle:
                self.assertEqual(marker_before, handle.read())
        finally:
            health.disable_writer(now_ms=4000)

    def test_main_claims_single_writer_before_health_and_cache_touch(self):
        with open(cm.__file__, encoding="utf-8") as handle:
            source = handle.read()
        main = source.split('if __name__ == "__main__":', 1)[1]
        lock_position = main.index('single_instance("cacheManager")')
        daemon_position = main.index("start_account_cache_daemon(")
        cache_position = main.index("get_cache_manager(")
        self.assertLess(lock_position, daemon_position)
        self.assertLess(lock_position, cache_position)

        daemon_src = inspect.getsource(cacheaccount.start_account_cache_daemon)
        self.assertLess(
            daemon_src.index(".enable_writer()"),
            daemon_src.index("getter(account_cache_name"),
        )
    def test_invalid_legacy_order_cannot_receive_a_durable_version(self):
        invalid = {**_order(1, 1000), "side": "UNKNOWN"}
        manager = self._order_manager([invalid], 1000)
        manager.save_state = True
        with patch.object(
            cm.account_cache_health, "record_persisted_version"
        ) as publish:
            self.assertFalse(manager.save_state_to_file())
        publish.assert_not_called()
        self.assertEqual("", manager._persisted_data_version)

    def test_duplicate_order_aggregate_cannot_receive_durable_version(self):
        first = _order(7, 1000)
        duplicate = {**_order(7, 2000), "price": "110"}
        manager = self._order_manager([first, duplicate], 2000)
        manager.save_state = True
        with patch.object(
                cm.account_cache_health, "record_persisted_version") as publish:
            self.assertFalse(manager.save_state_to_file())

        publish.assert_not_called()
        self.assertEqual("", manager._persisted_data_version)

    def test_fill_id_cannot_belong_to_two_order_aggregates(self):
        first = {
            **_order(7, 1000),
            "_fillIds": ["101"],
        }
        conflicting = {
            **_order(8, 2000),
            "_fillIds": ["101"],
        }
        manager = self._order_manager([first, conflicting], 2000)
        manager.save_state = True
        with patch.object(
                cm.account_cache_health, "record_persisted_version") as publish:
            self.assertFalse(manager.save_state_to_file())

        publish.assert_not_called()
        self.assertEqual("", manager._persisted_data_version)

    def test_running_writer_cannot_be_demoted_by_reader_style_start(self):
        manager = self._order_manager([_order(1, 1000)], 1000)
        manager._first_sleep = True
        try:
            writer_thread = manager.periodic_sync(3600, True)
            reader_thread = manager.periodic_sync(3600, False)
            self.assertIs(writer_thread, reader_thread)
            self.assertTrue(manager.save_state)
        finally:
            manager.shutdown()

    def test_consumer_get_trade_orders_auto_syncs_new_writer_generation(self):
        now_ms = int(cm.time.time() * 1000)
        first_order = _order(1, now_ms - 5000)
        second_order = {**_order(2, now_ms - 1000), "price": "125"}
        order_writer = self._order_manager([first_order], now_ms - 5000)
        order_writer.save_state = True
        self.assertTrue(order_writer.save_state_to_file())
        order_reader = cm.CacheOrderFilledManager(
            3600, ["BTCUSDC"], order_writer.filename, api_client=cm.api
        )

        first_trade = _trade(10, now_ms - 5000)
        second_trade = {**_trade(11, now_ms - 1000), "price": "125"}
        trade_writer = self._trade_manager([first_trade], now_ms - 5000)
        trade_writer.save_state = True
        self.assertTrue(trade_writer.save_state_to_file())
        trade_reader = cm.CacheTradeManager(
            3600, ["BTCUSDC"], trade_writer.filename, api_client=cm.api
        )

        with order_writer.lock:
            order_writer.cache["BTCUSDC"].append(second_order)
            order_writer.fetchtime_per_symbol["BTCUSDC"] = now_ms - 1000
        self.assertTrue(order_writer.save_state_to_file())

        with trade_writer.lock:
            trade_writer.cache["BTCUSDC"].append(second_trade)
            trade_writer.fetchtime_per_symbol["BTCUSDC"] = now_ms - 1000
        self.assertTrue(trade_writer.save_state_to_file())

        with patch.object(cm, "get_cache_manager", return_value=order_reader):
            observed_orders = allorders.get_trade_orders("BUY", "BTCUSDC", 60)
        self.assertEqual([1, 2], [o["orderId"] for o in observed_orders])

        with patch.object(
            trades_mod, "init_cache_trade_manager", return_value=trade_reader
        ):
            observed_trades = trades_mod.get_trade_orders("BUY", "BTCUSDC", 60)
        self.assertEqual([10, 11], [int(t["id"]) for t in observed_trades])
        self.assertEqual(
            125.0, trade_reader.get_last_opposite_fill_price("BTCUSDC", "SELL")
        )

    def test_order_startup_validates_meta_and_never_rebuilds_when_file_exists(self):
        now_ms = 2_000_000_000_000
        first_order = _order(1, now_ms)
        second_order = _order(2, now_ms + 1000)

        with self.subTest("missing order row against v2 meta fails closed on startup"):
            self._reset_temp()
            writer = self._order_manager([first_order, second_order], now_ms + 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            with open(writer.filename, encoding="utf-8") as handle:
                payload = json.load(handle)
            payload["items"]["BTCUSDC"] = [first_order]
            with open(writer.filename, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            with patch.object(
                cm.CacheOrderFilledManager, "query_remote_and_update_cache"
            ) as remote_mock:
                with self.assertRaises(health.AccountCacheNotReady):
                    cm.CacheOrderFilledManager(
                        3600, ["BTCUSDC"], writer.filename, api_client=cm.api
                    )
                remote_mock.assert_not_called()

        with self.subTest("corrupt order json fails closed instead of 30d remote rebuild"):
            self._reset_temp()
            writer = self._order_manager([first_order], now_ms)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            with open(writer.filename, "w", encoding="utf-8") as handle:
                handle.write("{corrupt-json")
            with patch.object(
                cm.CacheOrderFilledManager, "query_remote_and_update_cache"
            ) as remote_mock:
                with self.assertRaises(health.AccountCacheNotReady):
                    cm.CacheOrderFilledManager(
                        3600, ["BTCUSDC"], writer.filename, api_client=cm.api
                    )
                remote_mock.assert_not_called()

        with self.subTest("versioned order payload missing meta fails closed on startup"):
            self._reset_temp()
            writer = self._order_manager([first_order], now_ms)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            os.remove(writer.filename + ".meta")
            with patch.object(
                cm.CacheOrderFilledManager, "query_remote_and_update_cache"
            ) as remote_mock:
                with self.assertRaises(health.AccountCacheNotReady):
                    cm.CacheOrderFilledManager(
                        3600, ["BTCUSDC"], writer.filename, api_client=cm.api
                    )
                remote_mock.assert_not_called()

    def test_restart_preserves_rest_sync_cursor_and_recovers_ws_gap_before_ready(self):
        t0 = 2_000_000_000_000
        fill_1_order = {**_order(1, t0), "_fillIds": ["1"]}
        fill_2_order = {**_order(2, t0 + 1000), "_fillId": "2"}
        fill_3_order = {**_order(3, t0 + 3000), "_fillId": "3"}
        trade_1 = _trade(1, t0)
        trade_2 = _trade(2, t0 + 1000)
        trade_3 = _trade(3, t0 + 3000)

        order_path = os.path.join(self.tmp, "orders_gap.json")
        trade_path = os.path.join(self.tmp, "trades_gap.jsonl")
        health_path = os.path.join(self.tmp, "health_gap.json")

        with patch.object(
            cm.CacheOrderFilledManager, "get_remote_items", return_value=[fill_1_order]
        ), patch.object(
            cm.CacheTradeManager, "get_remote_items", return_value=[trade_1]
        ), patch.object(
            cm.time, "time", return_value=t0 / 1000.0
        ):
            order_writer = cm.CacheOrderFilledManager(
                3600, ["BTCUSDC"], order_path, api_client=cm.api
            )
            trade_writer = cm.CacheTradeManager(
                3600, ["BTCUSDC"], trade_path, api_client=cm.api
            )
            order_writer.save_state = True
            trade_writer.save_state = True
            self.assertTrue(order_writer.query_remote_and_update_cache())
            self.assertTrue(trade_writer.query_remote_and_update_cache())
            self.assertTrue(order_writer.save_state_to_file())
            self.assertTrue(trade_writer.save_state_to_file())

        self.assertEqual(
            order_writer._rest_sync_cursor_per_symbol["BTCUSDC"], t0 - 1
        )
        self.assertEqual(
            trade_writer._rest_sync_cursor_per_symbol["BTCUSDC"], t0 - 1
        )

        # Fill 2 at T0+1s is missed by WS; Fill 3 at T0+3s arrives via WS and is saved.
        with patch.object(cm.time, "time", return_value=(t0 + 3000) / 1000.0):
            order_writer.on_items_update("BTCUSDC", [fill_3_order])
            trade_writer.on_items_update("BTCUSDC", [trade_3])
            self.assertTrue(order_writer.save_state_to_file())
            self.assertTrue(trade_writer.save_state_to_file())

        self.assertEqual(
            order_writer.fetchtime_per_symbol["BTCUSDC"], t0 + 3000
        )
        self.assertEqual(
            trade_writer.fetchtime_per_symbol["BTCUSDC"], t0 + 3000
        )
        self.assertEqual(
            order_writer._rest_sync_cursor_per_symbol["BTCUSDC"], t0 - 1
        )
        self.assertEqual(
            trade_writer._rest_sync_cursor_per_symbol["BTCUSDC"], t0 - 1
        )

        # Simulate process restart: reload from disk before any new REST call.
        restarted_order = cm.CacheOrderFilledManager(
            3600, ["BTCUSDC"], order_path, api_client=cm.api
        )
        restarted_trade = cm.CacheTradeManager(
            3600, ["BTCUSDC"], trade_path, api_client=cm.api
        )
        restarted_order.save_state = True
        restarted_trade.save_state = True
        self.assertEqual(
            restarted_order._rest_sync_cursor_per_symbol["BTCUSDC"], t0 - 1
        )
        self.assertEqual(
            restarted_trade._rest_sync_cursor_per_symbol["BTCUSDC"], t0 - 1
        )

        order_poll_starts = []
        trade_poll_starts = []

        def fake_order_remote(symbol, startTime):
            order_poll_starts.append(startTime)
            all_fills = [fill_1_order, fill_2_order, fill_3_order]
            return [f for f in all_fills if int(f["timestamp"]) >= startTime]

        def fake_trade_remote(symbol, startTime):
            trade_poll_starts.append(startTime)
            all_trades = [trade_1, trade_2, trade_3]
            return [t for t in all_trades if int(t["time"]) >= startTime]

        with patch.object(
            restarted_order, "get_remote_items", side_effect=fake_order_remote
        ), patch.object(
            restarted_trade, "get_remote_items", side_effect=fake_trade_remote
        ), patch.object(
            restarted_order, "_is_canonical_account_cache", return_value=True
        ), patch.object(
            restarted_trade, "_is_canonical_account_cache", return_value=True
        ), patch.object(
            cm.time, "time", return_value=(t0 + 5000) / 1000.0
        ):
            health.enable_writer(path=health_path, now_ms=t0 + 5000)
            try:
                self.assertTrue(restarted_order.query_remote_and_update_cache())
                self.assertTrue(restarted_order._persist_periodic_state(True))
                self.assertTrue(restarted_trade.query_remote_and_update_cache())
                self.assertTrue(restarted_trade._persist_periodic_state(True))
                status = health.inspect_health(
                    now_ms=t0 + 5000, path=health_path
                )
            finally:
                health.disable_writer(now_ms=t0 + 5000)

        self.assertEqual(order_poll_starts, [t0 - 1])
        self.assertEqual(trade_poll_starts, [t0 - 1])
        self.assertEqual(
            sorted(int(o["orderId"]) for o in restarted_order.cache["BTCUSDC"]),
            [1, 2, 3],
        )
        self.assertEqual(
            sorted(int(t["id"]) for t in restarted_trade.cache["BTCUSDC"]),
            [1, 2, 3],
        )
        self.assertTrue(status.ready)
        self.assertEqual(
            restarted_order._rest_sync_cursor_per_symbol["BTCUSDC"],
            t0 + 5000 - 1,
        )
        self.assertEqual(
            restarted_trade._rest_sync_cursor_per_symbol["BTCUSDC"],
            t0 + 5000 - 1,
        )

    def test_interrupted_order_save_recovers_previous_certified_generation(self):
        now_ms = 2_000_000_000_000
        first_order = _order(1, now_ms)
        second_order = _order(2, now_ms + 1000)

        with self.subTest("failed _write_meta rolls back Order data to prior generation"):
            self._reset_temp()
            writer = self._order_manager([first_order], now_ms)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            v1 = writer._persisted_data_version

            writer.on_items_update(
                "BTCUSDC", [{**second_order, "_fillId": "2"}]
            )
            with patch.object(writer, "_write_meta", return_value=False):
                self.assertFalse(writer.save_state_to_file())

            self.assertFalse(
                os.path.exists(writer._previous_generation_path())
            )
            restarted_writer = cm.CacheOrderFilledManager(
                3600, ["BTCUSDC"], writer.filename, api_client=cm.api
            )
            restarted_reader = cm.CacheOrderFilledManager(
                3600,
                ["BTCUSDC"],
                writer.filename,
                api_client=cm.api,
                read_only=True,
            )
            restarted_reader.ensure_persisted_version(v1)
            self.assertEqual(
                [int(o["orderId"]) for o in restarted_writer.cache["BTCUSDC"]],
                [1],
            )
            self.assertEqual(
                [int(o["orderId"]) for o in restarted_reader.cache["BTCUSDC"]],
                [1],
            )

        with self.subTest("crash between Order data write and meta write recovers from .previous"):
            self._reset_temp()
            writer = self._order_manager([first_order], now_ms)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            v1 = writer._persisted_data_version

            # Stage .previous and overwrite main file with v2 while leaving .meta at v1.
            cm.atomic_snapshot_file(
                writer.filename, writer._previous_generation_path()
            )
            v2_items = {"BTCUSDC": [first_order, second_order]}
            v2_ft = {"BTCUSDC": now_ms + 1000}
            v2_version = cacheintegrity.snapshot_data_version(v2_items)
            with cm.atomic_text_writer(writer.filename) as handle:
                json.dump(
                    {
                        "data_version": v2_version,
                        "fetchtime": v2_ft,
                        "rest_sync_cursor": {"BTCUSDC": now_ms},
                        "items": v2_items,
                    },
                    handle,
                )

            restarted_reader = cm.CacheOrderFilledManager(
                3600,
                ["BTCUSDC"],
                writer.filename,
                api_client=cm.api,
                read_only=True,
            )
            restarted_reader.ensure_persisted_version(v1)
            self.assertTrue(
                os.path.exists(writer._previous_generation_path())
            )
            self.assertEqual(
                [int(o["orderId"]) for o in restarted_reader.cache["BTCUSDC"]],
                [1],
            )
            restarted_writer = cm.CacheOrderFilledManager(
                3600, ["BTCUSDC"], writer.filename, api_client=cm.api
            )
            self.assertFalse(
                os.path.exists(writer._previous_generation_path())
            )
            self.assertEqual(
                [int(o["orderId"]) for o in restarted_writer.cache["BTCUSDC"]],
                [1],
            )

        with self.subTest(msg="crashed_trade_compaction_recovered_by_live_reader_and_restart"):
            self._reset_temp()
            writer = self._trade_manager([_trade(1, 1000)], 1000)
            writer.save_state = True
            self.assertTrue(writer.save_state_to_file())
            v1 = writer._persisted_data_version

            reader = cm.CacheTradeManager(
                3600, ["BTCUSDC"], writer.filename, api_client=cm.api, read_only=True
            )
            reader.ensure_persisted_version(v1)

            with writer.lock:
                writer.cache["BTCUSDC"].append(_trade(2, 2000))
                writer.fetchtime_per_symbol["BTCUSDC"] = 2000
                writer._mark_account_cache_dirty_locked()
            self.assertTrue(writer.save_state_to_file())
            certified_version = writer._persisted_data_version

            # Simulate a process crash during compaction after replacing JSONL
            # with a truncated/uncommitted payload before .meta update.
            cm.atomic_snapshot_file(writer.filename, writer._previous_generation_path())
            with cm.atomic_text_writer(writer.filename) as handle:
                handle.write(
                    json.dumps({"s": "BTCUSDC", "i": _trade(1, 1000)}, separators=(",", ":"))
                    + "\n"
                )
            self.assertTrue(os.path.exists(writer._previous_generation_path()))

            # Live reader ensure_persisted_version must recover .previous in memory passively,
            # and producer restart repairs disk and cleans up .previous.
            reader.ensure_persisted_version(certified_version)
            self.assertTrue(os.path.exists(writer._previous_generation_path()))
            self.assertEqual(
                [int(t["id"]) for t in reader.cache["BTCUSDC"]],
                [1, 2],
            )
            restarted_trade_writer = cm.CacheTradeManager(
                3600, ["BTCUSDC"], writer.filename, api_client=cm.api
            )
            self.assertFalse(os.path.exists(writer._previous_generation_path()))
            self.assertEqual(
                [int(t["id"]) for t in restarted_trade_writer.cache["BTCUSDC"]],
                [1, 2],
            )


class AccountCacheReaderConfirmationTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self._placeorder = placeorder
        self.trade_enabled = patch.object(
            placeorder.cfg, "is_trade_enabled", return_value=True)
        self.trade_enabled.start()

    def tearDown(self):
        self.trade_enabled.stop()
        super().tearDown()

    @staticmethod
    def _status(order_version, trade_version, *, age=1.0):
        return health.CacheHealthStatus(
            True, "", age, age, order_version, trade_version)

    def test_reader_is_confirmed_against_a_post_load_marker(self):
        requested = self._status("order-1", "trade-1")
        confirmed = self._status("order-1", "trade-1", age=2.0)
        cache_module = SimpleNamespace(
            ensure_account_cache_readers=MagicMock())
        with patch.dict(sys.modules, {"cacheManager": cache_module}), \
             patch.object(
                 self._placeorder.account_cache_health,
                 "require_fresh_account_cache",
                 side_effect=[requested, confirmed],
             ):
            result = self._placeorder.require_account_cache_for_submit()

        self.assertIs(result, confirmed)
        cache_module.ensure_account_cache_readers.assert_called_once_with(
            requested)

    def test_one_bounded_retry_loads_a_marker_that_advanced(self):
        first = self._status("order-1", "trade-1")
        advanced = self._status("order-2", "trade-2")
        cache_module = SimpleNamespace(
            ensure_account_cache_readers=MagicMock())
        with patch.dict(sys.modules, {"cacheManager": cache_module}), \
             patch.object(
                 self._placeorder.account_cache_health,
                 "require_fresh_account_cache",
                 side_effect=[first, advanced, advanced, advanced],
             ):
            result = self._placeorder.require_account_cache_for_submit()

        self.assertIs(result, advanced)
        self.assertEqual(
            cache_module.ensure_account_cache_readers.call_args_list,
            [call(first), call(advanced)],
        )

    def test_marker_becoming_stale_during_reader_load_refuses(self):
        requested = self._status("order-1", "trade-1")
        cache_module = SimpleNamespace(
            ensure_account_cache_readers=MagicMock())
        with patch.dict(sys.modules, {"cacheManager": cache_module}), \
             patch.object(
                 self._placeorder.account_cache_health,
                 "require_fresh_account_cache",
                 side_effect=[
                     requested,
                     health.AccountCacheNotReady("trade_cache_stale"),
                 ],
             ):
            with self.assertRaisesRegex(
                    SubmissionRefused, "account_cache_not_fresh") as raised:
                self._placeorder.require_account_cache_for_submit()

        self.assertEqual(raised.exception.__cause__.reason, "trade_cache_stale")
        cache_module.ensure_account_cache_readers.assert_called_once_with(
            requested)

    def test_data_sync_mode_reader_resync_regressions(self):
        with self.subTest("non_append_trade_cache_get_last_opposite_fill_price_resyncs_disk_state"):
            trade_file = os.path.join(self.tmp, "cache_trade_kraken.json")
            t1_ms = int((time.time() - 600) * 1000)
            t2_ms = int((time.time() - 60) * 1000)
            initial_snap = {
                "items": {
                    "BTC": [
                        {
                            "symbol": "BTCUSDC",
                            "id": "k-1",
                            "orderId": "o-1",
                            "price": "60000.0",
                            "qty": "0.1",
                            "time": t1_ms,
                            "isBuyer": True,
                            "side": "BUY",
                        }
                    ]
                },
                "fetchtime": {"BTC": int(t1_ms / 1000)},
            }
            with open(trade_file, "w", encoding="utf-8") as fh:
                json.dump(initial_snap, fh)
            mgr = cm.CacheTradeManager(
                9999,
                ["BTC"],
                trade_file,
                venue="kraken",
                append_persist=False,
                data_sync_mode="disk_reader",
            )
            self.assertEqual(mgr.get_last_opposite_fill_price("BTC", "SELL"), 60000.0)
            updated_snap = {
                "items": {
                    "BTC": [
                        initial_snap["items"]["BTC"][0],
                        {
                            "symbol": "BTCUSDC",
                            "id": "k-2",
                            "orderId": "o-2",
                            "price": "61500.0",
                            "qty": "0.1",
                            "time": t2_ms,
                            "isBuyer": True,
                            "side": "BUY",
                        },
                    ]
                },
                "fetchtime": {"BTC": int(t2_ms / 1000)},
            }
            with open(trade_file, "w", encoding="utf-8") as fh:
                json.dump(updated_snap, fh)
            self.assertEqual(mgr.get_last_opposite_fill_price("BTC", "SELL"), 61500.0)

        with self.subTest("short_trend_disk_reader_refreshes_stale_mem_from_disk_and_tracks_mode"):
            st_file = os.path.join(self.tmp, "cache_short_trend.json")
            now_ts = time.time()
            stale_ts = now_ts - 120.0
            with open(st_file, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "BTC": {
                            "direction": "UP",
                            "score": 0.4,
                            "current_price": 60000.0,
                            "ts": stale_ts,
                            "updated_at": stale_ts,
                        }
                    },
                    fh,
                )
            st_mgr = cm.CacheShortTrendManager(
                ["BTC"], st_file, data_sync_mode="disk_reader"
            )
            self.assertEqual(st_mgr.data_sync_mode, "disk_reader")
            self.assertTrue(st_mgr.read_only)
            self.assertFalse(st_mgr.save_state)
            st_mgr.resync_mem_file()
            self.assertIsNone(st_mgr.get_fresh_snapshot("BTC", now=now_ts))
            with open(st_file, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "BTC": {
                            "direction": "DOWN",
                            "score": -0.7,
                            "current_price": 59500.0,
                            "ts": now_ts - 2.0,
                            "updated_at": now_ts - 2.0,
                        }
                    },
                    fh,
                )
            fresh = st_mgr.get_fresh_snapshot("BTC", now=now_ts)
            self.assertIsNotNone(fresh)
            self.assertEqual(fresh["direction"], "DOWN")
            self.assertEqual(fresh["current_price"], 59500.0)

        with self.subTest("factory_discards_stale_sync_started_when_recreating_popped_instance"):
            cm.CacheFactory.shutdown_all()
            cm.CacheFactory._sync_started.add("BinanceOrderFilled")
            with patch.object(cm.CacheOrderFilledManager, "load_state", return_value=None), \
                 patch.object(cm.CacheOrderFilledManager, "periodic_sync") as periodic:
                mgr = cm.CacheFactory.get(
                    "BinanceOrderFilled", symbols=["BTC"], data_sync_mode="live_reader"
                )
                self.assertEqual(mgr.data_sync_mode, "live_reader")
                periodic.assert_called_once_with(cm.ORDER_SYNC_INTERVAL_SEC, False)
            cm.CacheFactory.shutdown_all()

        with self.subTest("all_leaf_cache_classes_accept_data_sync_mode_and_readonly_preserves_previous"):
            for cls, fname in (
                (cm.CacheOrderFilledManager, "o.json"),
                (cm.CacheAssetValueManager, "av.jsonl"),
                (cm.CacheSparsePriceManager, "sp.jsonl"),
                (cm.Cache24PriceManager, "p24.json"),
                (cm.Cache365PriceManager, "p365.jsonl"),
                (cm.CacheLongTrendManager, "lt.json"),
            ):
                p = os.path.join(self.tmp, fname)
                inst = cls(9999, ["BTC"], p, data_sync_mode="disk_reader")
                self.assertEqual(inst.data_sync_mode, "disk_reader")
                self.assertTrue(inst.read_only)
                self.assertFalse(inst.save_state)

            sp_path = os.path.join(self.tmp, "sp_prev.jsonl")
            with open(sp_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"s": "BTC", "i": [1700000000000, 60000.0]}) + "\n")
            with open(sp_path + ".previous", "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"s": "BTC", "i": [1699999000000, 59000.0]}) + "\n")
            reader_sp = cm.CacheSparsePriceManager(
                9999, ["BTC"], sp_path, data_sync_mode="disk_reader"
            )
            self.assertEqual(reader_sp.cache.get("BTC"), [[1700000000000, 60000.0]])
            self.assertTrue(os.path.exists(sp_path + ".previous"))

    def test_nonblocking_binance_account_resync_isolation_hard_timeout_ws_preemption_and_backoff(self):
        """CacheAccountManagerBase non-blocking per-symbol REST resync isolates hung/failing symbols,
        evicts wedged slots on hard_timeout, preserves fail-closed cycle health/verified_ts,
        discards pre-WS open-order snapshots, and wakes periodic_sync immediately on completion."""
        now_ms = int(time.time() * 1000)

        with self.subTest("order_filled_isolates_wedged_symbol_preserves_health_and_recovers_on_hard_timeout"):
            order_path = os.path.join(self.tmp, "nb_order_filled.json")
            with open(order_path, "w", encoding="utf-8") as fh:
                json.dump({"items": {}, "fetchtime": {}}, fh)
            mgr = cm.CacheOrderFilledManager(
                sync_ts=10.0,
                symbols=["BTCUSDC", "ETHUSDC"],
                filename=order_path,
                read_only=False,
                data_sync_mode=cm.CacheManagerInterface.MODE_PRODUCER,
            )
            mgr._nonblocking_rest_sync_enabled = True
            mgr._rest_hard_timeout_sec = 0.12
            wedged_ev = threading.Event()
            btc_started = threading.Event()
            calls = {"BTCUSDC": 0, "ETHUSDC": 0}

            def _fake_remote(*, symbol, startTime):
                calls[symbol] += 1
                if symbol == "BTCUSDC":
                    if calls[symbol] == 1:
                        btc_started.set()
                        wedged_ev.wait(timeout=5.0)
                        return [{"orderId": 999, "price": 1.0, "quantity": 1.0, "timestamp": now_ms - 5000, "side": "BUY", "_fillId": "999"}]
                    return [{"orderId": 101, "price": 62000.0, "quantity": 0.1, "timestamp": now_ms, "side": "BUY", "_fillId": "101"}]
                return [{"orderId": 201, "price": 3200.0, "quantity": 0.5, "timestamp": now_ms, "side": "BUY", "_fillId": "201"}]

            mgr.get_remote_items = _fake_remote
            try:
                t0 = time.monotonic()
                done1 = mgr.query_remote_and_update_cache()
                self.assertLess(time.monotonic() - t0, 0.8)
                self.assertTrue(btc_started.wait(timeout=1.0))
                self.assertFalse(done1, "partial cycle with wedged BTCUSDC must not claim complete sync")
                self.assertEqual(mgr._last_complete_sync_at_ms, 0)
                self.assertEqual(len(mgr.cache.get("ETHUSDC") or ()), 1)
                self.assertNotIn("BTCUSDC", mgr.cache)

                # While BTCUSDC is still in-flight before hard_timeout, duplicate call does not re-submit BTCUSDC
                self.assertFalse(mgr.query_remote_and_update_cache())
                self.assertEqual(calls["BTCUSDC"], 1)

                # After hard_timeout, wedged slot is evicted and fresh retry completes the cycle
                time.sleep(0.15)
                done2 = mgr.query_remote_and_update_cache()
                if not done2 and "BTCUSDC" in mgr._rest_slot_tracker.slots:
                    mgr._rest_slot_tracker.slots["BTCUSDC"].future.result(timeout=2.0)
                    done2 = mgr.query_remote_and_update_cache()
                self.assertTrue(done2)
                self.assertEqual(calls["BTCUSDC"], 2)
                self.assertGreater(mgr._last_complete_sync_at_ms, 0)
                self.assertEqual(mgr.cache["BTCUSDC"][0]["orderId"], 101)
                self.assertEqual(mgr.cache["ETHUSDC"][0]["orderId"], 201)
            finally:
                wedged_ev.set()
                mgr.shutdown(timeout=2.0)

        with self.subTest("order_open_advances_symbol_verified_ts_and_discards_pre_ws_rest_snapshot"):
            open_path = os.path.join(self.tmp, "nb_order_open.json")
            with open(open_path, "w", encoding="utf-8") as fh:
                json.dump({"items": {}, "fetchtime": {}}, fh)
            omgr = cm.CacheOrderOpenManager(
                sync_ts=10.0,
                symbols=["BTCUSDC", "ETHUSDC"],
                filename=open_path,
                read_only=False,
                data_sync_mode=cm.CacheManagerInterface.MODE_PRODUCER,
            )
            omgr._nonblocking_rest_sync_enabled = True
            omgr.replace_symbol_open_orders(
                "BTCUSDC",
                [{"orderId": "501", "side": "BUY", "type": "LIMIT", "price": 60000.0, "origQty": 0.1, "executedQty": 0.0, "status": "NEW"}],
                now_ms=now_ms - 5000,
            )
            omgr.verified_ts = 0.0
            btc_entered = threading.Event()
            btc_release = threading.Event()
            open_calls = {"BTCUSDC": 0, "ETHUSDC": 0}

            def _fake_open(*, symbol, startTime):
                open_calls[symbol] += 1
                if symbol == "BTCUSDC":
                    if open_calls[symbol] == 1:
                        btc_entered.set()
                        btc_release.wait(timeout=3.0)
                        # Stale snapshot taken before WS removal of #501
                        return [{"orderId": "501", "side": "BUY", "type": "LIMIT", "price": 60000.0, "origQty": 0.1, "executedQty": 0.0, "status": "NEW"}]
                    return []
                return [{"orderId": "601", "side": "SELL", "type": "LIMIT", "price": 3500.0, "origQty": 0.5, "executedQty": 0.0, "status": "NEW"}]

            omgr.get_remote_items = _fake_open
            try:
                self.assertFalse(omgr.query_remote_and_update_cache())
                self.assertTrue(btc_entered.wait(timeout=1.0))
                # ETHUSDC updated & verified independently; venue-wide verified_ts still 0.0
                self.assertEqual([r["orderId"] for r in omgr.cache.get("ETHUSDC") or ()], ["601"])
                self.assertGreater(omgr.symbol_verified_ts.get("ETHUSDC", 0.0), 0.0)
                self.assertEqual(omgr.verified_ts, 0.0)

                # Live WS executionReport removes #501 while REST call #1 is in-flight
                self.assertTrue(omgr.apply_ws_order_update("BTCUSDC", "remove", {"orderId": "501"}))
                self.assertEqual(omgr.cache.get("BTCUSDC"), [])

                # Release stale pre-WS REST call #1: must be discarded, never resurrecting #501, and triggers fresh call #2
                btc_release.set()
                slot1 = omgr._rest_slot_tracker.slots.get("BTCUSDC")
                if slot1 is not None:
                    slot1.future.result(timeout=2.0)
                done_open = omgr.query_remote_and_update_cache()
                if not done_open and "BTCUSDC" in omgr._rest_slot_tracker.slots:
                    omgr._rest_slot_tracker.slots["BTCUSDC"].future.result(timeout=2.0)
                    done_open = omgr.query_remote_and_update_cache()
                self.assertTrue(done_open)
                self.assertEqual(open_calls["BTCUSDC"], 2)
                self.assertEqual(omgr.cache.get("BTCUSDC"), [])
                self.assertGreater(omgr.verified_ts, 0.0)
            finally:
                btc_release.set()
                omgr.shutdown(timeout=2.0)

        with self.subTest("trade_cache_isolates_429_error_backoff_without_aborting_sibling_symbols"):
            tr_path = os.path.join(self.tmp, "nb_trades.jsonl")
            with open(tr_path, "w", encoding="utf-8"):
                pass
            tmgr = cm.CacheTradeManager(
                sync_ts=10.0,
                symbols=["BTCUSDC", "ETHUSDC"],
                filename=tr_path,
                api_client=MagicMock(),
                read_only=False,
                data_sync_mode=cm.CacheManagerInterface.MODE_PRODUCER,
            )
            tmgr._nonblocking_rest_sync_enabled = True
            tr_calls = {"BTCUSDC": 0, "ETHUSDC": 0}
            fail_btc = [True]

            def _fake_trades(*, symbol, startTime):
                tr_calls[symbol] += 1
                if symbol == "BTCUSDC" and fail_btc[0]:
                    raise RuntimeError("HTTP 429 too many requests")
                return [{**_trade(301 if symbol == "BTCUSDC" else 302, now_ms), "symbol": symbol}]

            tmgr.get_remote_items = _fake_trades
            try:
                self.assertFalse(tmgr.query_remote_and_update_cache())
                self.assertEqual(len(tmgr.cache.get("ETHUSDC") or ()), 1)
                self.assertNotIn("BTCUSDC", tmgr.cache)
                self.assertEqual(tmgr._rest_err_streaks.get("BTCUSDC"), 1)
                self.assertGreater(tmgr._sym_next_due_mono.get("BTCUSDC", 0.0) - time.monotonic(), 10.0)

                # Immediate re-call honors 429 backoff without re-hammering BTCUSDC
                self.assertFalse(tmgr.query_remote_and_update_cache())
                self.assertEqual(tr_calls["BTCUSDC"], 1)

                # Once backoff expires and BTCUSDC recovers, cycle completes and clears error streak
                fail_btc[0] = False
                tmgr._sym_next_due_mono["BTCUSDC"] = 0.0
                self.assertTrue(tmgr.query_remote_and_update_cache())
                self.assertEqual(tr_calls["BTCUSDC"], 2)
                self.assertNotIn("BTCUSDC", tmgr._rest_err_streaks)
                self.assertGreater(tmgr._last_complete_sync_at_ms, 0)
            finally:
                tmgr.shutdown(timeout=2.0)

        with self.subTest("periodic_sync_wakes_immediately_on_slow_symbol_completion_and_shuts_down_cleanly"):
            loop_path = os.path.join(self.tmp, "nb_periodic_wake.json")
            with open(loop_path, "w", encoding="utf-8") as fh:
                json.dump({"items": {}, "fetchtime": {}}, fh)
            lmgr = cm.CacheOrderFilledManager(
                sync_ts=60.0,
                symbols=["BTCUSDC", "ETHUSDC"],
                filename=loop_path,
                read_only=False,
                data_sync_mode=cm.CacheManagerInterface.MODE_PRODUCER,
            )
            lmgr._first_sleep = False
            loop_waits = threading.Event()
            real_wait = lmgr._wait_for_next_sync

            def _announce_wait(wait_sec):
                loop_waits.set()
                return real_wait(wait_sec)

            lmgr._wait_for_next_sync = _announce_wait

            def _slow_btc(*, symbol, startTime):
                if symbol == "BTCUSDC":
                    # Finish only once the loop sleeps, so nothing but the done callback can wake it in time.
                    loop_waits.wait(timeout=30.0)
                    time.sleep(0.2)
                    return [{"orderId": 701, "price": 62500.0, "quantity": 0.1, "timestamp": now_ms, "side": "BUY", "_fillId": "701"}]
                return [{"orderId": 702, "price": 3250.0, "quantity": 0.2, "timestamp": now_ms, "side": "BUY", "_fillId": "702"}]

            lmgr.get_remote_items = _slow_btc
            try:
                t0 = time.monotonic()
                lmgr.periodic_sync(sync_ts=60.0, save_state=True)
                # The loop saves its state to disk between the two harvests, so a busy disk can take seconds.
                # 30 s stays below both ways to finish without the wake-up: sync_ts and the REST hard timeout.
                wake_limit_sec = 30.0
                self.assertLess(wake_limit_sec, min(60.0, lmgr._rest_hard_timeout_sec))
                deadline = time.monotonic() + wake_limit_sec
                while time.monotonic() < deadline and lmgr._last_complete_sync_at_ms <= 0:
                    time.sleep(0.02)
                elapsed = time.monotonic() - t0
                self.assertGreater(lmgr._last_complete_sync_at_ms, 0)
                self.assertLess(elapsed, wake_limit_sec, "periodic_sync must wake on done callback, not sleep sync_ts=60s")
                self.assertEqual(lmgr.cache["BTCUSDC"][0]["orderId"], 701)
                self.assertEqual(lmgr.cache["ETHUSDC"][0]["orderId"], 702)
            finally:
                self.assertTrue(lmgr.shutdown(timeout=30.0))
                self.assertIsNone(lmgr._rest_sync_pool)
