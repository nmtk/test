"""Refuse to act on information that is no longer current.

Neither executor checked how old its bars were. Both took ``bars["close"].iloc[-1]`` as
the mark and ``weights(bars).iloc[-1]`` as the signal, whatever the timestamp on it, and
``latest_ts`` was the *maximum* across the book — so one fresh symbol made a step look
current while another was weeks behind.

Weeks is not an exaggeration. The 5m-to-1d resampler deleted any day missing a single
base bar, so USD/JPY's daily series stopped updating on 2026-11-02 while its hourly
series stayed live. By 2026-11-30 the newest daily bar was 29 intervals old. Nothing in
the engine noticed, nothing reported it, and a champion on that series would have been
sized from a 29-day-old price and marked at it. The resampler is fixed and the series is
current again; this module is the part that would have *said so* at the time, and it is
the reason the same failure cannot be silent twice.

The staleness that remains is not a bug but a property of the deployment, and it is worth
stating plainly because it decides which timeframes this engine can honestly trade. The
crons ask for 48 data syncs and 24 executor runs a day; GitHub's scheduler has delivered
about three of each per day since September, five to seven hours after the nominal time
(it managed 22 in a day as recently as August, so the ceiling is the platform's, not the
configuration's). Against :data:`MAX_BAR_AGE_MULTIPLE` that means daily bars are
comfortably fresh, four-hour bars sit at the edge, and hourly bars are routinely a dozen
intervals old. An hourly strategy is therefore not executable here, and the right
behaviour is to decline the trade and say which symbol was stale — not to size a position
from last night's price and call the result a rehearsal.
"""

from __future__ import annotations

import time

from engine.core.clock import timeframe_seconds

#: How many bar intervals old the newest bar may be before a symbol is treated as stale.
#: A bar that has only just closed is already one interval old by its open timestamp, so
#: this allows two fully missed intervals and no more.
MAX_BAR_AGE_MULTIPLE = 3.0


def bar_age_intervals(last_ts_ms: int, timeframe: str, now_ms: int | None = None) -> float:
    """Age of the newest bar, measured in bar intervals from its own open timestamp."""
    now = time.time() * 1_000.0 if now_ms is None else float(now_ms)
    step_ms = timeframe_seconds(timeframe) * 1_000.0
    return (now - float(last_ts_ms)) / step_ms


def is_stale(
    last_ts_ms: int,
    timeframe: str,
    now_ms: int | None = None,
    *,
    max_age_intervals: float = MAX_BAR_AGE_MULTIPLE,
) -> bool:
    """Whether the newest bar is too old to size a position from."""
    return bar_age_intervals(last_ts_ms, timeframe, now_ms) > max_age_intervals
