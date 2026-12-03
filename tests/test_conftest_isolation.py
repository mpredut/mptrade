"""The autouse isolation fixtures in conftest must outlive a test's own monkeypatch.undo()."""

import os

import credentials
import order_retry


def test_monkeypatch_undo_drops_only_the_tests_own_patches(monkeypatch, tmp_path):
    monkeypatch.setenv("MPTRADE_CACHEDB_DIR", str(tmp_path / "test_owned"))
    monkeypatch.undo()

    assert os.environ["MPTRADE_CACHEDB_DIR"] == str(tmp_path / "cachedb")
    assert order_retry.QUEUE_FILE == str(tmp_path / "order_retry_queue.jsonl")
    assert credentials.api_key == "" and credentials.api_secret == ""
