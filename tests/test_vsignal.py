"""VSignal: legs and reversals are one formula in both directions."""
import numpy as np
import pytest

import vsignal

NOW = 1_800_000_000.0
ANCHOR_PCT = 4.0
CFG = vsignal.VSignalConfig(anchor_window_min=60.0, windows_min=(60.0, 240.0), max_gap_sec=90.0, reversal_share=0.5)


def _series(points):
    """``points``: (minutes_ago, price) pairs, oldest first."""
    return np.array([NOW - m * 60.0 for m, _ in points]), np.array([p for _, p in points])


def test_a_rise_is_the_mirror_of_a_fall():
    falling, rising = _series([(61, 100.0), (0, 95.0)]), _series([(61, 100.0), (0, 105.0)])
    fall = vsignal.detect_leg(*falling, NOW, ANCHOR_PCT, CFG, vsignal.FALL)
    rise = vsignal.detect_leg(*rising, NOW, ANCHOR_PCT, CFG, vsignal.RISE)
    assert fall == {"kind": "FALL", "window_min": 60.0, "move_pct": pytest.approx(5.0), "price": 95.0}
    assert rise == {"kind": "RISE", "window_min": 60.0, "move_pct": pytest.approx(5.0), "price": 105.0}
    # Neither series is a leg in the other direction, and a move under the threshold is no leg at all.
    assert vsignal.detect_leg(*falling, NOW, ANCHOR_PCT, CFG, vsignal.RISE) is None
    assert vsignal.detect_leg(*rising, NOW, ANCHOR_PCT, CFG, vsignal.FALL) is None
    assert vsignal.detect_leg(*_series([(61, 100.0), (0, 103.0)]), NOW, ANCHOR_PCT, CFG, vsignal.RISE) is None


def test_widest_triggered_window_wins_and_a_gap_or_a_stale_series_never_triggers():
    rise = vsignal.detect_leg(*_series([(241, 100.0), (61, 105.0), (0, 110.0)]), NOW, ANCHOR_PCT, CFG, vsignal.RISE)
    assert rise["window_min"] == 240.0 and rise["move_pct"] == pytest.approx(10.0)
    # No sample near the start of either window: an old price must not stand in for it.
    assert vsignal.detect_leg(*_series([(300, 100.0), (0, 110.0)]), NOW, ANCHOR_PCT, CFG, vsignal.RISE) is None
    ts, px = _series([(61, 100.0), (0, 110.0)])
    assert vsignal.detect_leg(ts, px, NOW + 3600.0, ANCHOR_PCT, CFG, vsignal.RISE) is None
    assert vsignal.detect_leg(np.array([]), np.array([]), NOW, ANCHOR_PCT, CFG, vsignal.RISE) is None


def test_a_v_needs_the_fall_leg_and_the_configured_share_of_it_back():
    v = vsignal.detect_reversal(*_series([(181, 100.0), (120, 95.0), (0, 98.0)]), NOW, ANCHOR_PCT, CFG, vsignal.FALL)
    assert v["kind"] == "V" and v["window_min"] == 60.0 and v["move_pct"] == pytest.approx(5.0)
    assert v["retraced"] == pytest.approx(0.6) and v["extreme_price"] == 95.0 and v["price"] == 98.0
    assert v["extreme_age_sec"] == pytest.approx(7200.0)
    # Less than half of the fall back, a fall under the threshold, or a low that is still the last price: no V.
    for points in (
        [(181, 100.0), (120, 95.0), (0, 97.0)],
        [(181, 100.0), (120, 97.0), (0, 100.0)],
        [(61, 100.0), (0, 95.0)],
    ):
        assert vsignal.detect_reversal(*_series(points), NOW, ANCHOR_PCT, CFG, vsignal.FALL) is None


def test_an_inverted_v_is_the_mirror_of_a_v():
    points = [(181, 100.0), (120, 105.0), (0, 102.0)]
    inverted = vsignal.detect_reversal(*_series(points), NOW, ANCHOR_PCT, CFG, vsignal.RISE)
    assert inverted["kind"] == "INVERTED_V" and inverted["move_pct"] == pytest.approx(5.0)
    assert inverted["retraced"] == pytest.approx(0.6) and inverted["extreme_price"] == 105.0
    # The same series holds no V, and a pullback of a fifth of the rise is not a reversal yet.
    assert vsignal.detect_reversal(*_series(points), NOW, ANCHOR_PCT, CFG, vsignal.FALL) is None
    shallow = [(181, 100.0), (120, 105.0), (0, 104.0)]
    assert vsignal.detect_reversal(*_series(shallow), NOW, ANCHOR_PCT, CFG, vsignal.RISE) is None


def test_trigger_lookback_catches_brief_crossings_between_polls_unless_already_reversed():
    cfg = vsignal.VSignalConfig(
        anchor_window_min=60.0, windows_min=(60.0, 240.0), max_gap_sec=90.0,
        reversal_share=0.5, trigger_lookback_sec=60.0,
    )
    # Brief crossings 20s ago (inside the 60s lookback) that have retraced only 20% by NOW still trigger.
    ts_fall = np.array([NOW - 3630.0, NOW - 3600.0, NOW - 20.0, NOW - 10.0, NOW])
    px_fall = np.array([100.0, 100.0, 95.5, 95.0, 96.0])
    fall = vsignal.detect_leg(ts_fall, px_fall, NOW, ANCHOR_PCT, cfg, vsignal.FALL)
    assert fall == {"kind": "FALL", "window_min": 60.0, "move_pct": pytest.approx(5.0), "price": 95.0}

    px_rise = np.array([100.0, 100.0, 104.5, 105.0, 104.0])
    rise = vsignal.detect_leg(ts_fall, px_rise, NOW, ANCHOR_PCT, cfg, vsignal.RISE)
    assert rise == {"kind": "RISE", "window_min": 60.0, "move_pct": pytest.approx(5.0), "price": 105.0}

    # Once the current price has already retraced half the move, it is a reversal, not a live leg.
    assert vsignal.detect_leg(ts_fall, np.array([100.0, 100.0, 95.5, 95.0, 97.5]), NOW, ANCHOR_PCT, cfg, vsignal.FALL) is None
    assert vsignal.detect_leg(ts_fall, np.array([100.0, 100.0, 104.5, 105.0, 102.5]), NOW, ANCHOR_PCT, cfg, vsignal.RISE) is None

    # A brief crossing older than trigger_lookback_sec is ignored.
    ts_old = np.array([NOW - 3700.0, NOW - 3600.0, NOW - 90.0, NOW])
    assert vsignal.detect_leg(ts_old, np.array([100.0, 100.0, 95.0, 96.5]), NOW, ANCHOR_PCT, cfg, vsignal.FALL) is None
    # With trigger_lookback_sec=0 (default), only the poll instant is checked.
    assert vsignal.detect_leg(ts_fall, np.array([100.0, 100.0, 95.5, 95.0, 96.5]), NOW, ANCHOR_PCT, CFG, vsignal.FALL) is None
