"""Resample OHLCV bars to a higher timeframe.

Used to derive 4h/1d (and similar) from 1h on venues where the native higher-timeframe
candle endpoint is unreliable — notably bitbank, whose ccxt 4h/1d requests return error
10000 — and 1h/1d from the 5m bars built off the Dukascopy tick feed. Deriving from a
single base timeframe also guarantees the timeframes are mutually consistent. Buckets are
epoch-anchored (matching :func:`engine.core.clock.floor_to_timeframe`) and only *elapsed*
buckets are emitted, so no partial/forming bar ever leaks in.

**"Elapsed" used to be implemented as "no base bar is missing", and that silently killed
the daily FX series.** A bucket was kept only when it held exactly ``ratio`` base bars, so
one absent base bar deleted the whole aggregate. For 1h from 5m (ratio 12) that is almost
never triggered: 99.8% of USD/JPY hours hold all 12 bars. For 1d from 5m (ratio 288) it is
triggered constantly — a Dukascopy day has no 5m bar in a minute with no ticks, so only
48.7% of days ever held all 288, and the stored daily series carried 501 bars where the
base covers ~840 days. Then US daylight saving ended on 2026-11-01, the trading window
moved an hour inside the UTC day, and **no day reached 288 again**: USD/JPY 1d froze at
2026-11-02 while 1h stayed current. ``ensemble:USD/JPY:1d`` had been incubating since that
very date, so its forward window — bars newer than the clock — stayed empty for four
weeks, and the verdict it was waiting for could never have arrived.

Two separate questions were being answered by one test, which is the same conflation that
produced the no-trade-band bug. *Has this bucket's window finished?* decides whether a bar
is forming, and is a question about **time**: a bucket is done when the base series covers
its end. *Is there enough data in it to aggregate?* is a question about **coverage**, and
deserves a threshold, not a demand for perfection — the OHLC of the bars that are present
is still the right aggregate for the period. The measured coverage distribution for
USD/JPY days is bimodal: real trading days sit at 79-100% and the weekly-edge stubs
(Friday close, Sunday open) at 8%, so :data:`MIN_BUCKET_COVERAGE` separates them cleanly.

Thin buckets are *counted* rather than dropped in silence — see
:func:`engine.data.sync.derive_series`. A coverage collapse took four weeks to notice
because nothing reported it.
"""

from __future__ import annotations

import math

import pandas as pd

from engine.core.clock import timeframe_seconds
from engine.data.schema import OHLCV_COLUMNS, empty_ohlcv, normalize_ohlcv

#: Minimum fraction of a bucket's base bars required before it is aggregated at all.
#: A bucket whose window has elapsed but which holds less than this is a stub (an FX
#: weekend edge, a feed outage) and would misrepresent the period as a full bar.
MIN_BUCKET_COVERAGE = 0.5


def bucket_coverage(df: pd.DataFrame, source_tf: str, target_tf: str) -> pd.DataFrame:
    """Per-bucket aggregate with a ``count`` of contributing base bars and an ``elapsed`` flag.

    Split out of :func:`resample_ohlcv` so the sync layer can report how many elapsed
    buckets were too thin to emit without recomputing the aggregation.
    """
    src = timeframe_seconds(source_tf)
    tgt = timeframe_seconds(target_tf)
    if tgt % src != 0:
        raise ValueError(f"target timeframe {target_tf} is not a multiple of {source_tf}")

    indexed = df.copy()
    indexed.index = pd.to_datetime(indexed["ts"], unit="ms", utc=True)
    agg = indexed.resample(f"{tgt}s", label="left", closed="left", origin="epoch").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        count=("close", "size"),
    )
    # Epoch-ms, robust to the index's datetime resolution (ns vs ms differs across pandas).
    epoch = pd.Timestamp(0, tz="UTC")
    agg["ts"] = ((agg.index - epoch) // pd.Timedelta(milliseconds=1)).astype("int64")
    agg = agg.reset_index(drop=True)  # drop the datetime index (named "ts") to avoid clash

    # The base series covers up to the end of its own last bar; a target bucket is finished
    # once its window ends no later than that. This is what keeps a forming bar out, and it
    # is a statement about time only — a gap inside a finished window does not unfinish it.
    covered_to_ms = int(df["ts"].iloc[-1]) + src * 1_000
    agg["elapsed"] = agg["ts"] + tgt * 1_000 <= covered_to_ms
    return agg


def resample_ohlcv(
    df: pd.DataFrame,
    source_tf: str,
    target_tf: str,
    *,
    min_coverage: float = MIN_BUCKET_COVERAGE,
) -> pd.DataFrame:
    """Aggregate ``source_tf`` bars into ``target_tf`` bars (target must be a multiple)."""
    df = normalize_ohlcv(df)
    src = timeframe_seconds(source_tf)
    tgt = timeframe_seconds(target_tf)
    if tgt % src != 0:
        raise ValueError(f"target timeframe {target_tf} is not a multiple of {source_tf}")
    ratio = tgt // src
    if ratio == 1 or len(df) == 0:
        return df

    agg = bucket_coverage(df, source_tf, target_tf)
    agg = agg[agg["elapsed"] & (agg["count"] >= min_bucket_bars(ratio, min_coverage))]
    if len(agg) == 0:
        return empty_ohlcv()
    return normalize_ohlcv(agg[OHLCV_COLUMNS].reset_index(drop=True))


def min_bucket_bars(ratio: int, min_coverage: float = MIN_BUCKET_COVERAGE) -> int:
    """Base bars a bucket needs to be aggregated: at least one, at least the fraction."""
    return max(1, math.ceil(min_coverage * ratio))
