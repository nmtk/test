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
from dataclasses import dataclass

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


#: Days without a new bar before a series is called stalled rather than merely late.
#: This is deliberately NOT :data:`MAX_BAR_AGE_MULTIPLE`. That threshold answers "is this
#: bar too old to size a position from", where two missed intervals already matter. This
#: one answers "has the feed stopped", which is a question about the feed's own cadence,
#: and the two are not the same number: at three syncs a day a 4h bar is routinely three
#: intervals old, so the executor's rule would report a healthy 4h series as stalled every
#: time it was asked between syncs. Using one threshold for both questions is the mistake
#: this file already documents twice (the no-trade band, the resampler's bucket test).
#:
#: Five days is the floor because an FX series legitimately does not advance over a weekend
#: — a Friday bar read on Monday is three days old — and a holiday can stretch that to
#: four. Five clears both and still catches a real freeze in five days rather than the four
#: weeks the daily FX series went unnoticed for.
STALL_AFTER_DAYS = 5.0


def is_stalled(
    last_ts_ms: int,
    timeframe: str,
    now_ms: int | None = None,
    *,
    stall_after_days: float = STALL_AFTER_DAYS,
) -> bool:
    """Whether a series has stopped advancing, as opposed to being a bar or two behind."""
    now = time.time() * 1_000.0 if now_ms is None else float(now_ms)
    age_days = (now - float(last_ts_ms)) / 86_400_000.0
    # A timeframe longer than the floor gets twice its own interval instead, so a weekly
    # series is not called stalled five days after its bar opened.
    floor = max(stall_after_days, 2.0 * timeframe_seconds(timeframe) / 86_400.0)
    return age_days > floor


#: Scheduled runs per day this deployment actually receives per workflow. Measured, not
#: configured: over 2026-11-19..11-30 both ``executor-paper`` (cron: hourly, 24 asked)
#: and ``data-sync`` (cron: every 30 minutes, 48 asked) were delivered 2-4 times a day.
#: August managed 22 in a day, so the ceiling is the platform's and not the cron's.
OBSERVED_RUNS_PER_DAY = 3.0

#: Timeframes the engine may actually trade on, worked out below rather than listed.
#: A venue rule belongs to the venue and is read from it (see risk.can_short); this one
#: belongs to the deployment and cannot be read from anywhere, so it is derived from the
#: measured delivery rate and pinned by a test.
EXECUTABLE_TIMEFRAMES = frozenset()  # populated below


def worst_case_bar_age(timeframe: str, runs_per_day: float = OBSERVED_RUNS_PER_DAY) -> float:
    """Age in intervals of the newest bar at a typical executor run.

    A bar that has only just closed is one interval old by its open timestamp, and the
    data sync that fetched it ran, on average, ``24 / runs_per_day`` hours ago.
    """
    interval_h = timeframe_seconds(timeframe) / 3_600.0
    return (interval_h + 24.0 / runs_per_day) / interval_h


def is_executable(
    timeframe: str,
    *,
    runs_per_day: float = OBSERVED_RUNS_PER_DAY,
    max_age_intervals: float = MAX_BAR_AGE_MULTIPLE,
) -> bool:
    """Whether this deployment fires often enough to trade a timeframe at all.

    At three deliveries a day the gap between runs is about eight hours, so:

        1d   (24 + 8) / 24 = 1.3 intervals  -- comfortable
        4h   ( 4 + 8) /  4 = 3.0 intervals  -- exactly at the limit
        1h   ( 1 + 8) /  1 = 9.0 intervals  -- hopeless
        5m   (observed 100+)                -- hopeless

    which matches what the store shows: on 2026-11-30 the newest 1h bar was 12 intervals
    old and the newest 4h bar 3.9. Four-hour bars therefore sit on the boundary and will
    intermittently be declined by the freshness guard; hourly and five-minute bars are
    never current enough to act on, so a strategy on one of them cannot be traded here
    however well it validates.

    Research still searches them. The 5m regime is the only one where a WEMOF-class
    strategy is judgeable at all, and a verdict that cannot be acted on today is still a
    verdict. What must not happen is a row sitting in ``incubating`` — read as "on its way
    to trading" — awaiting a promotion this deployment can never grant it.
    """
    return worst_case_bar_age(timeframe, runs_per_day) <= max_age_intervals


EXECUTABLE_TIMEFRAMES = frozenset(
    tf for tf in ("5m", "15m", "1h", "4h", "1d", "1w") if is_executable(tf)
)


@dataclass(frozen=True, slots=True)
class Orphans:
    """Positions held for a symbol that is no longer in the book."""

    instruments: dict
    marks: dict
    unpriceable: tuple[str, ...]

    def __bool__(self) -> bool:
        return bool(self.instruments) or bool(self.unpriceable)

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(sorted(self.instruments))


def orphan_marks(store, current: dict, book_instruments: dict, universe, venue=None) -> Orphans:
    """Instruments and marks for held positions whose symbol has left the book.

    ``reconcile_orders`` skips any symbol it has no instrument for, and the executors
    build their instrument map from the book, so a position left behind by a book change
    was untouched *and* unmarked: frozen at whatever price the broker last saw, still
    counted in equity, and never closed. The promotion FSM shrinks the book routinely —
    on decay, on a released champion, and now on a timeframe this deployment cannot
    execute — so this is the normal case, not an edge one.

    Leaving the book is what "no longer a champion" means, so an orphan is closed rather
    than carried. Closing reduces risk, which is why it is done on the last known price
    even when that price is stale, exactly as the kill switch is. A symbol the universe
    does not carry cannot be priced or ordered at all; those are named in
    ``unpriceable`` so a position that can only be closed by hand is visible instead of
    silently immortal.

    ``venue`` restricts the candidates to symbols the universe places at that venue. The
    live executor walks one venue at a time, and without this a position belonging to the
    *next* venue in the walk reads as an orphan of the current one and gets closed — which
    is what happened the first time this was written, caught by a live test whose broker
    stands in for every venue. The paper executor passes no venue: its single book holds
    every symbol, so every position of it is a candidate.
    """
    instruments: dict = {}
    marks: dict = {}
    unpriceable: list[str] = []
    for symbol, position in current.items():
        if symbol in book_instruments or position.qty == 0.0:
            continue
        entry = next((e for e in universe.entries if e.instrument.symbol == symbol), None)
        if venue is not None and (entry is None or entry.instrument.venue is not venue):
            continue  # another venue's position, or not ours to price
        price = None
        if entry is not None:
            for timeframe in sorted(entry.timeframes, key=timeframe_seconds):
                bars = store.read(entry.live_source.source, symbol, timeframe)
                if len(bars):
                    price = float(bars["close"].iloc[-1])
                    break
        if entry is None or price is None or price <= 0.0:
            unpriceable.append(symbol)
            continue
        # The universe entry carries the instrument, so no venue is guessed here. A symbol
        # that is not in the universe has no instrument to guess from either, which is the
        # whole reason it lands in `unpriceable`.
        instruments[symbol] = entry.instrument
        marks[symbol] = price
    return Orphans(instruments, marks, tuple(sorted(unpriceable)))
