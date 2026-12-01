"""An executor must not size a position from information that is no longer current.

Neither executor looked at how old its bars were. Both took ``bars["close"].iloc[-1]`` as
the mark and ``weights(bars).iloc[-1]`` as the signal whatever the timestamp on it, and
``latest_ts`` was the *maximum* across the book — so one fresh symbol made a step look
current while another was weeks behind.

Weeks, literally. The 5m-to-1d resampler deleted any day missing a single base bar, so
USD/JPY's daily series stopped updating on 2026-11-02 while its hourly series stayed
live; by 2026-11-30 the newest daily bar was 29 intervals old. A champion on that series
would have been sized from a 29-day-old price and marked at it, and nothing anywhere
would have said a word. The resampler is fixed; this is the part that says so next time.

The design choice worth pinning down is what "stale" does. Flattening would itself be a
trade decided on a stale price, so a stale symbol keeps its mark (the last price anyone
has, which the position must be carried at), contributes no target weight, and is named
in the step's note. The one exception is the kill switch: flattening reduces risk, and a
position nobody is pricing is precisely what it exists to close.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.core.killswitch import engage
from engine.data.store import OHLCVStore
from engine.orchestration.champions import Allocation, Champions, save_champions
from engine.orchestration.freshness import (
    MAX_BAR_AGE_MULTIPLE,
    bar_age_intervals,
    is_stale,
)
from engine.orchestration.orchestrator import run_step

HOUR = 3_600_000
DAY = 86_400_000
NOW = 1_800_000_000_000  # a fixed "now" so nothing here depends on the wall clock


# -- the measurement -------------------------------------------------------------------


def test_a_just_closed_bar_is_one_interval_old():
    """Timestamps are bar *opens*, so a fresh bar already reads as one interval."""
    assert bar_age_intervals(NOW - HOUR, "1h", NOW) == pytest.approx(1.0)
    assert not is_stale(NOW - HOUR, "1h", NOW)


@pytest.mark.parametrize("timeframe,step", [("1h", HOUR), ("4h", 4 * HOUR), ("1d", DAY)])
def test_the_threshold_allows_two_missed_intervals_and_no_more(timeframe, step):
    assert not is_stale(NOW - 3 * step, timeframe, NOW)
    assert is_stale(NOW - 3 * step - 1, timeframe, NOW)


def test_the_threshold_is_per_timeframe_not_wall_clock():
    """Twelve hours is nothing to a daily bar and fatal to an hourly one."""
    twelve_hours_ago = NOW - 12 * HOUR
    assert not is_stale(twelve_hours_ago, "1d", NOW)
    assert is_stale(twelve_hours_ago, "1h", NOW)


def test_the_production_failure_reads_as_stale():
    """USD/JPY 1d on 2026-11-30: newest daily bar 2026-11-02."""
    assert bar_age_intervals(NOW - 29 * DAY, "1d", NOW) == pytest.approx(29.0)
    assert is_stale(NOW - 29 * DAY, "1d", NOW)


def test_the_threshold_is_configurable():
    assert is_stale(NOW - 5 * HOUR, "1h", NOW, max_age_intervals=4.0)
    assert not is_stale(NOW - 5 * HOUR, "1h", NOW, max_age_intervals=6.0)


def test_a_future_bar_is_not_stale():
    """Clock skew between the feed and this machine must not read as a dead feed."""
    assert not is_stale(NOW + HOUR, "1h", NOW)


def test_the_default_threshold_is_what_the_executors_use():
    assert MAX_BAR_AGE_MULTIPLE == 3.0


# -- what the executor does about it ---------------------------------------------------


def _seed(settings, *, last_ts: int, timeframe: str = "1h") -> None:
    n = 200
    step = HOUR if timeframe == "1h" else DAY
    close = 100.0 * (1.01 ** np.arange(n))  # uptrend -> tsmom goes long
    ts = last_ts - (n - 1 - np.arange(n)) * step
    OHLCVStore(settings.data_dir / "ohlcv").upsert(
        "bitbank",
        "BTC/JPY",
        timeframe,
        pd.DataFrame(
            {
                "ts": ts,
                "open": close,
                "high": close * 1.001,
                "low": close * 0.999,
                "close": close,
                "volume": 1.0,
            }
        ),
    )
    save_champions(
        settings.state_dir / "champions.json",
        Champions(
            allocations=[
                Allocation("tsmom", "BTC/JPY", "bitbank", timeframe, 1.0, {"lookback": 20})
            ],
            updated="test",
        ),
    )


def test_a_stale_symbol_gets_no_order(paper_settings):
    _seed(paper_settings, last_ts=NOW - 30 * HOUR)
    r = run_step(paper_settings, mode="paper", now_ms=NOW)
    assert r.stale == ["BTC/JPY"]
    assert r.n_orders == 0, "no position may be opened on a 30-hour-old hourly bar"
    assert r.note == "stale: BTC/JPY"


def test_a_fresh_symbol_trades_normally(paper_settings):
    _seed(paper_settings, last_ts=NOW - HOUR)
    r = run_step(paper_settings, mode="paper", now_ms=NOW)
    assert r.stale == []
    assert r.n_orders == 1 and r.positions["BTC/JPY"] > 0.0
    assert r.note == "ok"


def test_a_position_already_held_is_kept_not_flattened(paper_settings):
    """Exiting on a stale price is as much a decision on stale data as entering."""
    _seed(paper_settings, last_ts=NOW - HOUR)
    opened = run_step(paper_settings, mode="paper", now_ms=NOW)
    assert opened.positions["BTC/JPY"] > 0.0

    # The feed stops; the next run happens two days later.
    later = NOW + 2 * DAY
    r = run_step(paper_settings, mode="paper", now_ms=later)
    assert r.stale == ["BTC/JPY"]
    assert r.n_orders == 0
    assert r.positions["BTC/JPY"] == pytest.approx(opened.positions["BTC/JPY"])


def test_equity_is_still_marked_on_the_last_known_price(paper_settings):
    """A carried position has to be valued at something, and that is all there is."""
    _seed(paper_settings, last_ts=NOW - HOUR)
    run_step(paper_settings, mode="paper", now_ms=NOW)
    r = run_step(paper_settings, mode="paper", now_ms=NOW + 2 * DAY)
    assert r.equity.get("JPY", 0.0) > 0.0


def test_the_kill_switch_still_flattens_a_stale_symbol(paper_settings):
    """The one trade worth making on a stale mark is the one that removes the risk."""
    _seed(paper_settings, last_ts=NOW - HOUR)
    run_step(paper_settings, mode="paper", now_ms=NOW)
    engage(paper_settings.state_dir, reason="test")
    r = run_step(paper_settings, mode="paper", now_ms=NOW + 2 * DAY)
    assert r.killed is True
    assert r.n_orders == 1 and r.positions == {}
    assert r.note == "flattened (kill switch)"


def test_a_daily_bar_at_the_same_wall_clock_age_is_fine(paper_settings):
    """The guard must not refuse a daily strategy for being a day old."""
    _seed(paper_settings, last_ts=NOW - 30 * HOUR, timeframe="1d")
    r = run_step(paper_settings, mode="paper", now_ms=NOW)
    assert r.stale == [] and r.n_orders == 1


def test_the_live_executor_applies_the_same_rule():
    """Checked at the seam both executors share rather than by driving a broker."""
    import inspect

    from engine.orchestration import live

    source = inspect.getsource(live)
    assert "is_stale(" in source, "the live path no longer consults the freshness rule"
    assert "stale=sorted(stale)" in source, "and must report which symbols it declined"
    params = inspect.signature(live.run_live_step).parameters
    assert "now_ms" in params
