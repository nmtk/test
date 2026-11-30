"""A gap inside a finished bucket is a gap, not an unfinished bucket.

``resample_ohlcv`` kept a target bucket only when it held exactly ``ratio`` base bars.
That one test was answering two questions: *is this bar still forming?* and *is there
enough data here to aggregate?* The first is about time, the second about coverage, and
collapsing them deleted real bars.

The damage was confined to the ratios large enough for a gap to be likely. 1h from 5m
(ratio 12) held all 12 bars in 99.8% of USD/JPY hours, so it looked fine. 1d from 5m
(ratio 288) needs every five-minute bar of the day, and the Dukascopy feed has no bar in
a minute with no ticks: only 48.7% of days ever held all 288, so the stored daily series
carried **501 bars where its own base covered ~840 days**. Research, the validation gate
and the forward test all read that series.

Then US daylight saving ended on 2026-11-01, the trading window shifted an hour inside
the UTC day, and no day reached 288 again. USD/JPY 1d froze at **2026-11-02** while 1h
stayed current — and ``ensemble:USD/JPY:1d`` had begun incubating on exactly that date, so
the forward window (bars newer than the incubation clock) stayed empty for four weeks. The
engine was not waiting for a slow verdict; it was waiting for a verdict that could not
arrive. With the fix the same base produces 853 daily bars ending 2026-11-27.

So the tests below pin the two questions apart: a forming bucket must still never be
emitted, and an elapsed bucket must survive a gap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.data.resample import MIN_BUCKET_COVERAGE, min_bucket_bars, resample_ohlcv
from engine.data.schema import OHLCV_COLUMNS
from engine.data.store import OHLCVStore
from engine.data.sync import derive_series

M5 = 300_000  # five minutes in ms
H = 3_600_000
DAY = 86_400_000


def _bars(step_ms: int, n: int, start: int = 0) -> pd.DataFrame:
    rows = [[start + i * step_ms, i + 1, i + 1, i + 1, i + 1, 1.0] for i in range(n)]
    return pd.DataFrame(rows, columns=OHLCV_COLUMNS)


def _drop(df: pd.DataFrame, *indices: int) -> pd.DataFrame:
    return df.drop(index=list(indices)).reset_index(drop=True)


# -- the forming bar: the property the old rule got right ------------------------------


def test_a_forming_bucket_is_never_emitted():
    """Six hourly bars make one finished 4h bucket; the next is still open."""
    out = resample_ohlcv(_bars(H, 6), "1h", "4h")
    assert list(out["ts"]) == [0]


def test_a_bucket_is_finished_the_moment_its_window_closes():
    out = resample_ohlcv(_bars(H, 8), "1h", "4h")
    assert list(out["ts"]) == [0, 4 * H], "both windows have elapsed"


def test_a_sparse_trailing_bucket_is_still_withheld():
    """One bar into a fresh window is a forming bar, however the coverage floor reads."""
    bars = _bars(H, 5)  # 4 complete + 1 opening the next bucket
    out = resample_ohlcv(bars, "1h", "4h")
    assert list(out["ts"]) == [0]


# -- the gap: the property it got wrong ------------------------------------------------


def test_an_elapsed_bucket_survives_a_missing_base_bar():
    """The exact shape of a Dukascopy day: finished, nearly full, previously deleted."""
    bars = _drop(_bars(H, 8), 2)  # bucket 0 holds 3 of 4 bars
    out = resample_ohlcv(bars, "1h", "4h")
    assert list(out["ts"]) == [0, 4 * H]


def test_the_aggregate_of_a_gapped_bucket_is_the_bars_that_are_there():
    bars = _drop(_bars(H, 4), 1)  # closes 1, 3, 4
    out = resample_ohlcv(bars, "1h", "4h")
    assert (out["open"].iloc[0], out["high"].iloc[0], out["close"].iloc[0]) == (1, 4, 4)
    assert out["volume"].iloc[0] == 3, "volume sums what was traded, not what was expected"


def test_a_stub_bucket_is_still_excluded():
    """An FX weekend edge — a couple of hours of a 24-hour window — is not a daily bar."""
    bars = pd.concat([_bars(H, 2), _bars(H, 24, start=DAY)], ignore_index=True)
    out = resample_ohlcv(bars, "1h", "1d")
    assert list(out["ts"]) == [DAY], "the 2-of-24 stub must not become a day"


def _gapped_day(held: int) -> pd.DataFrame:
    """A day holding its first ``held`` hours, followed by a bar that closes its window.

    The trailing bar matters: "elapsed" means the base series reaches the end of the
    bucket, so a day truncated mid-window is withheld as forming however full it is, and
    only a day the feed has moved past is a coverage decision at all.
    """
    return pd.concat([_bars(H, held), _bars(H, 1, start=DAY)], ignore_index=True)


@pytest.mark.parametrize("held", [24, 23, 13, 12])
def test_at_or_above_the_floor_an_elapsed_day_is_emitted(held):
    out = resample_ohlcv(_gapped_day(held), "1h", "1d")
    assert held >= min_bucket_bars(24)
    assert list(out["ts"]) == [0]


@pytest.mark.parametrize("held", [11, 5, 1])
def test_below_the_floor_nothing_is_emitted(held):
    assert len(resample_ohlcv(_gapped_day(held), "1h", "1d")) == 0


def test_the_floor_is_configurable_per_call():
    bars = _gapped_day(6)  # 6 of 24
    assert len(resample_ohlcv(bars, "1h", "1d", min_coverage=0.25)) == 1
    assert len(resample_ohlcv(bars, "1h", "1d", min_coverage=0.5)) == 0


def test_a_full_day_is_still_withheld_until_its_window_closes():
    """Coverage and elapsedness are independent: 24 of 24 bars, window not yet past."""
    assert len(resample_ohlcv(_bars(H, 23), "1h", "1d")) == 0
    assert len(resample_ohlcv(_bars(H, 24), "1h", "1d")) == 1


def test_min_bucket_bars_never_falls_to_zero():
    """A zero floor would admit a bucket aggregated from nothing."""
    assert min_bucket_bars(288, 0.0) == 1
    assert min_bucket_bars(288, MIN_BUCKET_COVERAGE) == 144


# -- the production failure, reproduced ------------------------------------------------


def _fx_day(day: int, *, hours: range) -> pd.DataFrame:
    """A day of 5m bars covering only ``hours`` — a feed that sleeps when the market does."""
    frames = []
    for hour in hours:
        start = day * DAY + hour * H
        frames.append(_bars(M5, 12, start=start))
    return pd.concat(frames, ignore_index=True)


def test_a_daylight_saving_shift_no_longer_kills_the_daily_series():
    """Days 0-1 cover all 24 hours; from day 2 the window shifts and one hour is lost.

    Under the old rule the series stopped dead at the shift — which is what happened to
    USD/JPY on 2026-11-02 and went unnoticed for four weeks.
    """
    before = [_fx_day(d, hours=range(0, 24)) for d in (0, 1)]
    after = [_fx_day(d, hours=range(1, 24)) for d in (2, 3, 4)]
    bars = pd.concat(before + after, ignore_index=True)

    out = resample_ohlcv(bars, "5m", "1d")
    assert list(out["ts"]) == [0, DAY, 2 * DAY, 3 * DAY, 4 * DAY], (
        "the shifted days are 276/288 covered — real days, not forming bars"
    )
    # The old rule is what the fix is against, so state what it did to the same input.
    strict = resample_ohlcv(bars, "5m", "1d", min_coverage=1.0)
    assert list(strict["ts"]) == [0, DAY], "the series used to stop dead at the shift"


def test_the_hourly_series_was_never_the_one_affected():
    """1h from 5m needs 12 bars, which a live feed almost always has — hence the silence."""
    bars = _fx_day(0, hours=range(0, 24))
    strict = resample_ohlcv(bars, "5m", "1h", min_coverage=1.0)
    assert len(resample_ohlcv(bars, "5m", "1h")) == len(strict) == 24, (
        "a complete feed resamples identically either way, which is why 1h looked healthy"
    )


# -- the count that would have raised the alarm ----------------------------------------


def test_derive_series_reports_thin_buckets(tmp_path):
    store = OHLCVStore(tmp_path)
    # Three elapsed days: two covered, one a 2-hour stub.
    bars = pd.concat(
        [_bars(H, 24), _bars(H, 2, start=DAY), _bars(H, 25, start=2 * DAY)],
        ignore_index=True,
    )
    store.upsert("dukascopy", "USD/JPY", "1h", bars)
    result = derive_series(store, "dukascopy", "USD/JPY", "1h", "1d")
    assert result.ok
    assert result.rows_total == 2, "the stub day is not a day"
    assert result.thin_buckets == 1, "and the engine must say so rather than go quiet"


def test_an_empty_bucket_is_not_reported_as_thin(tmp_path):
    """A closed market is not a degraded feed.

    A resampled range spans every bucket between the first and last base bar, so for FX a
    third of hourly buckets are weekend and overnight closes. Counting those put 9,260
    "thin" hours against a series in perfect health — a number nobody would read, hiding
    the two that meant something.
    """
    store = OHLCVStore(tmp_path)
    bars = pd.concat([_bars(H, 24), _bars(H, 24, start=3 * DAY)], ignore_index=True)
    store.upsert("dukascopy", "USD/JPY", "1h", bars)
    result = derive_series(store, "dukascopy", "USD/JPY", "1h", "1d")
    assert result.rows_total == 2, "the two covered days"
    assert result.thin_buckets == 0, "days 1 and 2 held no data at all — not thin, closed"


def test_a_healthy_series_reports_no_thin_buckets(tmp_path):
    store = OHLCVStore(tmp_path)
    store.upsert("bitbank", "BTC/JPY", "1h", _bars(H, 48))
    for target, rows in (("4h", 12), ("1d", 2)):
        result = derive_series(store, "bitbank", "BTC/JPY", "1h", target)
        assert (result.rows_total, result.thin_buckets) == (rows, 0)


def test_identity_and_empty_inputs_are_unchanged(tmp_path):
    bars = _bars(H, 5)
    assert len(resample_ohlcv(bars, "1h", "1h")) == len(bars)
    empty = pd.DataFrame(np.empty((0, len(OHLCV_COLUMNS))), columns=OHLCV_COLUMNS)
    assert len(resample_ohlcv(empty, "1h", "4h")) == 0
