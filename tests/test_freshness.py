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
    EXECUTABLE_TIMEFRAMES,
    MAX_BAR_AGE_MULTIPLE,
    bar_age_intervals,
    is_executable,
    is_stale,
    is_stalled,
    worst_case_bar_age,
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


# -- which timeframes this deployment can trade at all ---------------------------------


def test_the_executable_set_is_derived_from_the_measured_delivery_rate():
    """Pinned, because the arithmetic is the argument and a silent change would hide it."""
    assert sorted(EXECUTABLE_TIMEFRAMES) == ["1d", "1w", "4h"]


@pytest.mark.parametrize(
    "timeframe,expected",
    [("1d", 1.3333), ("4h", 3.0), ("1h", 9.0), ("5m", 97.0)],
)
def test_the_worst_case_bar_age_per_timeframe(timeframe, expected):
    assert worst_case_bar_age(timeframe) == pytest.approx(expected, rel=1e-3)


def test_four_hour_bars_sit_exactly_on_the_boundary():
    """Executable, and therefore intermittently declined by the guard. Both are true."""
    assert is_executable("4h")
    assert worst_case_bar_age("4h") == MAX_BAR_AGE_MULTIPLE


def test_better_scheduling_would_make_hourly_executable():
    """The limit is the deployment's, not the strategy's — so it is a parameter."""
    assert not is_executable("1h")
    assert is_executable("1h", runs_per_day=24.0)


def test_a_pass_on_a_non_executable_timeframe_stays_a_candidate():
    """`incubating` means "awaiting a verdict"; no verdict is coming for an hourly row."""
    import types

    from engine.search.research import _record_for

    report = types.SimpleNamespace(
        passed=True,
        best_params={"lookback": 20},
        dsr=0.99,
        pbo=0.05,
        spa_p=0.01,
        cpcv_median=1.5,
        sharpe_annual=2.0,
        sharpe_per_bar=0.1,
        mean_per_bar=0.001,
        std_per_bar=0.01,
        skew=0.0,
        kurtosis=3.0,
        max_drawdown=-0.05,
        n_bars=1200,
    )
    kwargs = dict(
        strat_name="tsmom",
        symbol="BTC/JPY",
        source="bitbank",
        ppy=365.0,
        last_ts=1_000,
        existing=None,
        research_only=False,
    )
    hourly = _record_for(report, family="tsmom:BTC/JPY:1h", tf="1h", **kwargs)
    assert hourly.status == "candidate"
    assert hourly.incubation_start_ts is None, "no clock, because no verdict is coming"
    assert hourly.metrics["passed"] is True, "the pass itself must not be lost"
    assert hourly.metrics["executable"] is False

    daily = _record_for(report, family="tsmom:BTC/JPY:1d", tf="1d", **kwargs)
    assert daily.status == "incubating" and daily.metrics["executable"] is True


def test_an_existing_hourly_row_is_released_by_the_fsm(tmp_path):
    """Rows written before the rule existed must be let go, not left to sit forever."""
    import dataclasses

    from engine.core.config import load_settings
    from engine.orchestration.population import Population, StrategyRecord
    from engine.orchestration.promotion import PromotionConfig, promote_step

    base = load_settings()
    settings = dataclasses.replace(base, state_dir=tmp_path / "state")
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    population = Population(settings.state_dir / "population.db")
    population.upsert(
        StrategyRecord(
            family="ensemble:XRP/JPY:1h",
            strategy="tsmom",
            symbol="XRP/JPY",
            source="bitbank",
            timeframe="1h",
            params={"lookback": 20},
            status="incubating",
            metrics={"ppy": 8760.0, "n": 30000, "sharpe_per_bar": 0.05, "research_only": False},
            incubation_start_ts=1_700_000_000_000,
        )
    )
    population.close()

    summary = promote_step(settings, cfg=PromotionConfig())
    assert summary.n_unexecutable == 1
    assert (summary.n_promoted, summary.n_rejected, summary.n_invalidated) == (0, 0, 0)

    population = Population(settings.state_dir / "population.db")
    try:
        row = population.get("ensemble:XRP/JPY:1h")
    finally:
        population.close()
    assert row["status"] == "candidate" and row["incubation_start_ts"] is None


def test_the_report_counts_non_executable_passes_separately(tmp_path):
    """Three different facts, three different numbers."""
    from engine.orchestration.population import Population, StrategyRecord
    from engine.reporting.report import _pipeline_section

    population = Population(tmp_path / "population.db")
    rows = [
        ("ensemble:DEXJPUS:1d", "DEXJPUS", "1d", True, True),  # research-only pass
        ("ensemble:XRP/JPY:1h", "XRP/JPY", "1h", True, False),  # not executable here
        ("ensemble:BTC/JPY:1d", "BTC/JPY", "1d", False, False),  # a real reject
    ]
    for family, symbol, timeframe, passed, research_only in rows:
        population.upsert(
            StrategyRecord(
                family=family,
                strategy="ensemble",
                symbol=symbol,
                source="fred" if research_only else "bitbank",
                timeframe=timeframe,
                params={},
                status="candidate",
                metrics={"passed": passed, "research_only": research_only, "ppy": 365.0},
            )
        )
    population.close()

    headline = _pipeline_section(tmp_path)[0]
    assert "rejected: 1" in headline
    assert "research-only passes: 1" in headline
    assert "non-executable passes: 1" in headline


def test_the_live_executor_applies_the_same_rule():
    """Checked at the seam both executors share rather than by driving a broker."""
    import inspect

    from engine.orchestration import live

    source = inspect.getsource(live)
    assert "is_stale(" in source, "the live path no longer consults the freshness rule"
    assert "stale=sorted(stale)" in source, "and must report which symbols it declined"
    params = inspect.signature(live.run_live_step).parameters
    assert "now_ms" in params


# -- positions left behind when the book shrinks ---------------------------------------


def test_a_position_whose_strategy_left_the_book_is_closed(paper_settings):
    """The book shrinking is routine — decay, a released champion, this timeframe rule.

    reconcile_orders skips any symbol it has no instrument for, and the executors built
    their instrument map from the book, so the position was left untouched *and* unmarked:
    frozen at its last price, still counted in equity, and never closed.
    """
    _seed(paper_settings, last_ts=NOW - HOUR)
    opened = run_step(paper_settings, mode="paper", now_ms=NOW)
    assert opened.positions["BTC/JPY"] > 0.0

    # The strategy is released: the book no longer carries BTC/JPY.
    save_champions(
        paper_settings.state_dir / "champions.json",
        Champions(allocations=[], updated="released"),
    )
    r = run_step(paper_settings, mode="paper", now_ms=NOW)
    assert r.n_orders == 1, "the orphan must be closed, not stranded"
    assert r.positions == {}
    assert r.note == "closed (left book): BTC/JPY"


def test_an_orphan_is_closed_even_on_a_stale_price(paper_settings):
    """Closing reduces risk, so it is done on the last known price — as the kill switch is."""
    _seed(paper_settings, last_ts=NOW - HOUR)
    run_step(paper_settings, mode="paper", now_ms=NOW)
    save_champions(
        paper_settings.state_dir / "champions.json",
        Champions(allocations=[], updated="released"),
    )
    r = run_step(paper_settings, mode="paper", now_ms=NOW + 30 * DAY)
    assert r.positions == {}
    assert "closed (left book): BTC/JPY" in r.note


def test_a_symbol_still_in_the_book_is_never_treated_as_an_orphan(paper_settings):
    _seed(paper_settings, last_ts=NOW - HOUR)
    run_step(paper_settings, mode="paper", now_ms=NOW)
    r = run_step(paper_settings, mode="paper", now_ms=NOW)
    assert "left book" not in r.note
    assert r.positions["BTC/JPY"] > 0.0


def test_an_orphan_the_universe_does_not_carry_is_named_not_hidden(paper_settings, tmp_path):
    """It cannot be priced or ordered, so the one useful thing is to say so out loud."""
    from engine.core.config import load_universe
    from engine.data.store import OHLCVStore as _Store
    from engine.orchestration.freshness import orphan_marks

    class _Pos:
        qty = 1.0

    universe = load_universe(paper_settings.universe_path)
    orphans = orphan_marks(_Store(tmp_path), {"DOGE/JPY": _Pos()}, {}, universe)
    assert orphans.unpriceable == ("DOGE/JPY",)
    assert orphans.symbols == ()
    assert bool(orphans) is True


def test_no_positions_means_no_orphans(paper_settings, tmp_path):
    from engine.core.config import load_universe
    from engine.data.store import OHLCVStore as _Store
    from engine.orchestration.freshness import orphan_marks

    orphans = orphan_marks(_Store(tmp_path), {}, {}, load_universe(paper_settings.universe_path))
    assert bool(orphans) is False and orphans.symbols == ()


def test_the_live_executor_visits_every_venue_not_only_booked_ones():
    """Otherwise the last position at a venue is stranded when its allocation is released."""
    import inspect

    from engine.orchestration import live

    source = inspect.getsource(live.run_live_step)
    assert "by_venue.setdefault(entry.instrument.venue, [])" in source
    assert "orphan_marks(" in source


# -- a feed that has stopped, as opposed to one that is a bar behind -------------------


def test_stalled_and_stale_are_different_questions():
    """One threshold for both is the mistake this repo keeps making.

    "Too old to size a position from" is two missed intervals. "The feed has stopped" is
    days of silence. The first version of the stall detector used the executor's threshold
    and immediately reported both healthy 4h families as stalled, because at three syncs a
    day a 4h bar is normally three intervals old.
    """
    four_h_normal = NOW - 13 * HOUR  # a 4h bar between syncs: late, not dead
    assert is_stale(four_h_normal, "4h", NOW), "the executor must decline to trade on it"
    assert not is_stalled(four_h_normal, "4h", NOW), "but the feed is plainly alive"


def test_the_production_freeze_is_detected():
    """USD/JPY 1d stopped on 2026-11-02 and nothing noticed for four weeks."""
    assert is_stalled(NOW - 29 * DAY, "1d", NOW)


def test_a_detection_within_days_not_weeks():
    assert not is_stalled(NOW - 4 * DAY, "1d", NOW)
    assert is_stalled(NOW - 6 * DAY, "1d", NOW)


def test_an_fx_weekend_is_not_a_stall():
    """A Friday daily bar read on Monday is three days old and perfectly healthy."""
    assert not is_stalled(NOW - 3 * DAY, "1d", NOW)


def test_a_long_timeframe_gets_its_own_interval_not_the_floor():
    """Five days after a weekly bar opened, nothing is wrong."""
    assert not is_stalled(NOW - 6 * DAY, "1w", NOW)
    assert is_stalled(NOW - 20 * DAY, "1w", NOW)


def test_the_floor_is_configurable():
    assert is_stalled(NOW - 3 * DAY, "1d", NOW, stall_after_days=2.0)


# -- what the FSM does with a stalled row ---------------------------------------------


def _seed_incubating(
    settings,
    *,
    family: str,
    timeframe: str,
    last_ts: int,
    n: int = 400,
    clock_at: int = 300,
):
    """An incubating row over a series whose newest bar is ``last_ts``."""
    from engine.data.store import OHLCVStore as _Store
    from engine.orchestration.population import Population, StrategyRecord

    step = DAY if timeframe == "1d" else HOUR
    close = 100.0 * (1.01 ** np.arange(n))
    ts = last_ts - (n - 1 - np.arange(n)) * step
    _Store(settings.data_dir / "ohlcv").upsert(
        "bitbank",
        "BTC/JPY",
        timeframe,
        pd.DataFrame(
            {
                "ts": ts,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": 1.0,
            }
        ),
    )
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    population = Population(settings.state_dir / "population.db")
    bars = _Store(settings.data_dir / "ohlcv").read("bitbank", "BTC/JPY", timeframe)
    clock = int(bars["ts"].iloc[clock_at])
    population.upsert(
        StrategyRecord(
            family=family,
            strategy="tsmom",
            symbol="BTC/JPY",
            source="bitbank",
            timeframe=timeframe,
            params={"lookback": 5},
            status="incubating",
            metrics={
                "ppy": 365.0,
                # Bars at or before the clock, as the gate would have recorded. A
                # fabricated value reads as a rewritten history and voids the verdict
                # before the stall is ever reached (tests/test_history_drift.py).
                "n": clock_at + 1,
                "sharpe_per_bar": 0.05,
                "research_only": False,
                "fee_bps": 0.0,
                "slippage_bps": 0.0,
            },
            incubation_start_ts=clock,
        )
    )
    population.close()


def test_a_stalled_row_is_counted_and_named_but_left_incubating(tmp_path):
    """The window is counted in bars, so an outage delays the verdict, not corrupts it.

    Demoting would discard the forward evidence already gathered for what may be a
    transient feed failure — on 2026-12-11 the Dukascopy endpoint simply stopped answering
    the runner. So the row stays, and the engine says so out loud.
    """
    import dataclasses
    import time

    from engine.core.config import load_settings
    from engine.orchestration.population import Population
    from engine.orchestration.promotion import PromotionConfig, promote_step

    base = load_settings()
    settings = dataclasses.replace(base, state_dir=tmp_path / "state", data_dir=tmp_path / "data")
    dead = int(time.time() * 1000) - 30 * DAY
    # The clock is set near the end of the series, so only a handful of forward bars
    # exist: the row is waiting, and the stall is why it will go on waiting. A row whose
    # window is already full and passing is promoted regardless — the feed stopping is no
    # reason to withhold a verdict the evidence already supports.
    _seed_incubating(
        settings,
        family="tsmom:BTC/JPY:1d",
        timeframe="1d",
        last_ts=dead,
        clock_at=395,
    )

    summary = promote_step(settings, cfg=PromotionConfig(min_incubation_bars=60))
    assert summary.n_stalled == 1
    assert summary.stalled_families == ["tsmom:BTC/JPY:1d"]

    population = Population(settings.state_dir / "population.db")
    try:
        row = population.get("tsmom:BTC/JPY:1d")
    finally:
        population.close()
    assert row["status"] == "incubating", "a feed outage is not a verdict"
    assert row["incubation_start_ts"] is not None, "the clock must survive the outage"


def test_a_live_row_is_not_counted_as_stalled(tmp_path):
    import dataclasses
    import time

    from engine.core.config import load_settings
    from engine.orchestration.promotion import PromotionConfig, promote_step

    base = load_settings()
    settings = dataclasses.replace(base, state_dir=tmp_path / "state", data_dir=tmp_path / "data")
    fresh = int(time.time() * 1000) // DAY * DAY - DAY
    _seed_incubating(
        settings,
        family="tsmom:BTC/JPY:1d",
        timeframe="1d",
        last_ts=fresh,
        clock_at=395,
    )
    summary = promote_step(settings, cfg=PromotionConfig(min_incubation_bars=60))
    assert (summary.n_stalled, summary.stalled_families) == (0, [])


# -- context inputs that stop, which no stall check used to watch ----------------------


def _context_augmenter(tmp_path, specs):
    """An augmenter over a hand-written context config, backed by ``tmp_path``."""
    import dataclasses

    import yaml

    from engine.core.config import load_settings, load_universe

    base = load_settings()
    # context_path is derived from config_dir, so the whole directory is replaced and the
    # real universe copied in beside the hand-written context.
    config = tmp_path / "config"
    config.mkdir(parents=True, exist_ok=True)
    (config / "context.yaml").write_text(yaml.safe_dump({"series": specs}))
    (config / "universe.yaml").write_text(base.universe_path.read_text())
    settings = dataclasses.replace(base, data_dir=tmp_path / "data", config_dir=config)
    from engine.features.context import ContextAugmenter

    return settings, ContextAugmenter.from_settings(settings, load_universe(settings.universe_path))


def _write_context(settings, source, symbol, timeframe, last_ts, n=120):
    from engine.data.store import OHLCVStore as _Store

    step = DAY if timeframe == "1d" else DAY
    close = 100.0 + np.arange(n) * 0.1
    _Store(settings.data_dir / "ohlcv").upsert(
        source,
        symbol,
        timeframe,
        pd.DataFrame(
            {
                "ts": last_ts - (n - 1 - np.arange(n)) * step,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": 1.0,
            }
        ),
    )


def test_a_frozen_context_series_is_reported(tmp_path):
    """The executors compute signals from ctx_* columns; a frozen input is invisible.

    forward_stalled watches a row's *own* price series, which keeps advancing while its
    context does not. On 2026-12-19 FRED began returning 403 for every keyless series and
    DEXJPUS stopped at 12-11, while all seven incubating families read these columns.
    """
    import time

    settings, aug = _context_augmenter(
        tmp_path, [{"key": "spx", "source": "fred", "symbol": "SP500", "timeframe": "1d"}]
    )
    now = int(time.time() * 1000) // DAY * DAY
    _write_context(settings, "fred", "SP500", "1d", now - 30 * DAY)
    assert aug.stalled_series() == ["fred:SP500:1d"]


def test_a_live_context_series_is_not_reported(tmp_path):
    import time

    settings, aug = _context_augmenter(
        tmp_path, [{"key": "spx", "source": "fred", "symbol": "SP500", "timeframe": "1d"}]
    )
    now = int(time.time() * 1000) // DAY * DAY
    _write_context(settings, "fred", "SP500", "1d", now - DAY)
    assert aug.stalled_series() == []


def test_a_series_that_never_arrived_is_not_an_alarm(tmp_path):
    """context.yaml documents gold-on-stooq as permanently 404 from a runner.

    Folding a designed, permanent absence into this list would put a standing entry in a
    list whose whole value is being empty.
    """
    _settings, aug = _context_augmenter(
        tmp_path, [{"key": "gold", "source": "stooq", "symbol": "xauusd", "timeframe": "1d"}]
    )
    assert aug.stalled_series() == []


def test_monthly_statistics_are_not_an_alarm(tmp_path):
    """A release lag of weeks is what a monthly print is, not a feed that died."""
    import time

    settings, aug = _context_augmenter(
        tmp_path,
        [{"key": "jp_exports", "source": "fred", "symbol": "EXPJP", "timeframe": "1mo"}],
    )
    now = int(time.time() * 1000) // DAY * DAY
    _write_context(settings, "fred", "EXPJP", "1mo", now - 60 * DAY)
    assert aug.stalled_series() == []


def test_promote_step_carries_the_stale_context_list(tmp_path):
    import dataclasses

    from engine.core.config import load_settings
    from engine.orchestration.promotion import PromotionConfig, promote_step

    base = load_settings()
    settings = dataclasses.replace(base, state_dir=tmp_path / "state")
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    summary = promote_step(settings, cfg=PromotionConfig())
    assert isinstance(summary.stalled_context, list)


def test_a_weekly_released_series_is_not_called_stalled(tmp_path):
    """The false positive that made this alarm fire every week.

    DEXJPUS and DEXUSEU come from the Federal Reserve's weekly H.10 release: their content
    is complete to the business day and simply ends on a Friday until the next Monday
    release delivers a whole week at once. Standing ten days behind just before that
    release is where the series belongs. The five-day floor used for a price feed read
    that as a dead feed, and an alarm that cries wolf weekly is how the first
    twenty-eight-day freeze went unnoticed.
    """
    import time

    from engine.features.context import CONTEXT_STALL_AFTER_DAYS

    settings, aug = _context_augmenter(
        tmp_path, [{"key": "usdjpy", "source": "fred", "symbol": "DEXJPUS", "timeframe": "1d"}]
    )
    now = int(time.time() * 1000) // DAY * DAY
    # Friday's print, read on the Monday the next release is due: ten days.
    _write_context(settings, "fred", "DEXJPUS", "1d", now - 10 * DAY)
    assert aug.stalled_series() == [], "a weekly release cycle is not an outage"
    # And the holiday-stretched worst case.
    _write_context(settings, "fred", "DEXJPUS", "1d", now - 13 * DAY)
    assert aug.stalled_series() == []
    assert CONTEXT_STALL_AFTER_DAYS == 14.0


def test_two_missed_release_cycles_still_fire(tmp_path):
    """Slower than five days, and far faster than the twenty-eight that went unnoticed."""
    import time

    settings, aug = _context_augmenter(
        tmp_path, [{"key": "usdjpy", "source": "fred", "symbol": "DEXJPUS", "timeframe": "1d"}]
    )
    now = int(time.time() * 1000) // DAY * DAY
    _write_context(settings, "fred", "DEXJPUS", "1d", now - 20 * DAY)
    assert aug.stalled_series() == ["fred:DEXJPUS:1d"]


def test_a_price_feed_keeps_the_tighter_floor():
    """Two thresholds, because a venue feed and a publisher's release are not alike."""
    from engine.features.context import CONTEXT_STALL_AFTER_DAYS
    from engine.orchestration.freshness import STALL_AFTER_DAYS

    assert STALL_AFTER_DAYS < CONTEXT_STALL_AFTER_DAYS
    assert is_stalled(NOW - 6 * DAY, "1d", NOW), "a venue feed six days quiet is dead"
