"""A verdict is about a series. Rewrite the series and there is no verdict.

``metrics["n"]`` is the length of the series the gate scored, and the store only grows
forward, so for an untouched row

    n + (bars newer than the incubation clock) == len(series today)

holds exactly — measured across the whole live population, every healthy row sat at a
difference of zero. A non-zero difference means bars appeared in or disappeared from the
*historical* part of the series after the verdict was reached.

That is not a hypothetical. The 5m-to-1d resampler deleted any day missing a single base
bar, so USD/JPY's daily series held 501 bars where its base covered ~840 days; repairing
it put 333 bars back **inside** the validated window of ``ensemble:USD/JPY:1d``. Its
params had been fitted on the broken series, and so had the reference Sharpe that its
forward test is judged against — so continuing would have compared forward returns
measured on correct bars against a band measured on corrupt ones. The same repair moved
``ensemble:USD/JPY:1h`` by 39 bars out of 19,538, which changes nothing anyone could
measure. Hence a threshold rather than a demand for exactness.

This is the sixth member of one family of defect in this engine: the gate measuring one
thing while the executor — or in this case the world — does another. The others were the
nightly incubation-clock reset, the missing context augmentation (twice), the forward
window counted in bars instead of duration, and the venue short constraint.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from engine.core.config import load_settings
from engine.data.store import OHLCVStore
from engine.orchestration.population import Population, StrategyRecord
from engine.orchestration.promotion import PromotionConfig, history_drift, promote_step

DAY = 86_400_000


def _bars(n: int, *, start: int = 1_700_000_000_000, step: int = DAY) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    close = 1_000_000.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, n))
    return pd.DataFrame(
        {
            "ts": np.arange(n, dtype="int64") * step + start,
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": 1.0,
        }
    )


def _store(tmp_path, n: int) -> tuple[OHLCVStore, pd.DataFrame]:
    store = OHLCVStore(tmp_path / "data" / "ohlcv")
    bars = _bars(n)
    path = store.path("bitbank", "BTC/JPY", "1d")
    path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(path, index=False)
    return store, bars


def _record(validated: int) -> dict:
    return {
        "family": "ensemble:BTC/JPY:1d",
        "source": "bitbank",
        "symbol": "BTC/JPY",
        "timeframe": "1d",
        "metrics": {"n": validated, "sharpe_per_bar": 0.05, "ppy": 365.0},
    }


# -- the measurement -------------------------------------------------------------------


def test_an_untouched_series_has_no_drift(tmp_path):
    """The invariant, as it holds for every healthy row in the live population."""
    store, bars = _store(tmp_path, 300)
    clock = int(bars["ts"].iloc[240])  # 59 bars accrued forward since
    assert history_drift(store, _record(241), clock) == 0.0


def test_bars_filled_into_the_validated_window_are_drift(tmp_path):
    """The USD/JPY:1d shape: the history grew where it was supposed to be settled."""
    store, bars = _store(tmp_path, 300)
    clock = int(bars["ts"].iloc[240])
    # The gate saw only 161 of the 241 bars at or before the clock; 80 were restored.
    drift = history_drift(store, _record(161), clock)
    assert drift == pytest.approx(80 / 161)


def test_bars_removed_from_the_validated_window_are_drift_too(tmp_path):
    store, bars = _store(tmp_path, 300)
    clock = int(bars["ts"].iloc[240])
    assert history_drift(store, _record(300), clock) == pytest.approx(59 / 300)


def test_forward_bars_are_not_drift(tmp_path):
    """Growth at the live end is the whole point of incubation, not a rewrite."""
    store, bars = _store(tmp_path, 300)
    for cut in (100, 200, 299):
        clock = int(bars["ts"].iloc[cut])
        assert history_drift(store, _record(cut + 1), clock) == 0.0


@pytest.mark.parametrize(
    "record,clock",
    [
        ({"metrics": {}}, 1_700_000_000_000),  # nothing recorded to compare against
        ({"metrics": {"n": 100}}, None),  # no clock, so no forward/historical split
    ],
)
def test_nothing_to_compare_is_not_drift(tmp_path, record, clock):
    store, _ = _store(tmp_path, 300)
    assert history_drift(store, {**_record(100), **record}, clock) is None


def test_an_empty_series_is_not_drift(tmp_path):
    """Absent data is a different problem and must not be reported as a rewrite."""
    store = OHLCVStore(tmp_path / "data" / "ohlcv")
    assert history_drift(store, _record(100), 1_700_000_000_000) is None


# -- what the FSM does about it --------------------------------------------------------


def _settings(tmp_path):
    base = load_settings()
    return dataclasses.replace(base, state_dir=tmp_path / "state", data_dir=tmp_path / "data")


def _seed(settings, status: str, validated: int, clock: int) -> None:
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    population = Population(settings.state_dir / "population.db")
    population.upsert(
        StrategyRecord(
            family="tsmom:BTC/JPY:1d",
            strategy="tsmom",
            symbol="BTC/JPY",
            source="bitbank",
            timeframe="1d",
            params={"lookback": 5},
            status=status,
            metrics={
                "ppy": 365.0,
                "n": validated,
                "sharpe_per_bar": 0.05,
                "skew": 0.0,
                "kurtosis": 3.0,
                "max_drawdown": -0.05,
                "fee_bps": 0.0,
                "slippage_bps": 0.0,
                "research_only": False,
            },
            incubation_start_ts=clock,
            champion_start_ts=clock if status == "champion" else None,
        )
    )
    population.close()


def _row(settings) -> dict:
    population = Population(settings.state_dir / "population.db")
    try:
        return population.get("tsmom:BTC/JPY:1d")
    finally:
        population.close()


def test_an_incubating_row_whose_history_was_rewritten_is_released(tmp_path):
    settings = _settings(tmp_path)
    _, bars = _store(tmp_path, 400)
    clock = int(bars["ts"].iloc[300])
    _seed(settings, "incubating", validated=200, clock=clock)  # 101 bars appeared under it

    summary = promote_step(settings, cfg=PromotionConfig(min_incubation_bars=60))
    assert summary.n_invalidated == 1
    assert (summary.n_promoted, summary.n_rejected) == (0, 0), "no verdict either way"
    row = _row(settings)
    assert row["status"] == "candidate", "the family must be searchable again"
    assert row["incubation_start_ts"] is None


def test_a_trivial_rewrite_leaves_the_row_incubating(tmp_path):
    """39 bars in 19,538 is the real case this must not fire on."""
    settings = _settings(tmp_path)
    _, bars = _store(tmp_path, 400)
    clock = int(bars["ts"].iloc[390])
    _seed(settings, "incubating", validated=389, clock=clock)  # 2 bars in 389: 0.5%

    summary = promote_step(settings, cfg=PromotionConfig(min_incubation_bars=60))
    assert summary.n_invalidated == 0
    assert _row(settings)["status"] == "incubating"


def test_the_threshold_is_configurable(tmp_path):
    settings = _settings(tmp_path)
    _, bars = _store(tmp_path, 400)
    clock = int(bars["ts"].iloc[390])
    _seed(settings, "incubating", validated=389, clock=clock)
    cfg = PromotionConfig(min_incubation_bars=60, max_history_drift=0.001)
    assert promote_step(settings, cfg=cfg).n_invalidated == 1


def test_a_champion_is_released_and_loses_its_allocation(tmp_path):
    """A champion holds capital on the strength of a verdict; without one it must stop."""
    import json

    settings = _settings(tmp_path)
    _, bars = _store(tmp_path, 400)
    clock = int(bars["ts"].iloc[300])
    _seed(settings, "champion", validated=200, clock=clock)

    summary = promote_step(settings, cfg=PromotionConfig(min_incubation_bars=60))
    assert summary.n_invalidated == 1 and summary.n_retired == 0
    row = _row(settings)
    assert row["status"] == "candidate"
    assert row["champion_start_ts"] is None
    book = json.loads((settings.state_dir / "champions.json").read_text())
    assert book["allocations"] == [], "a released champion must not keep an allocation"


def test_a_research_only_row_is_not_touched_by_this(tmp_path):
    """It is skipped before the check, so a rewritten FRED series cannot churn it."""
    settings = _settings(tmp_path)
    _, bars = _store(tmp_path, 400)
    clock = int(bars["ts"].iloc[300])
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    population = Population(settings.state_dir / "population.db")
    population.upsert(
        StrategyRecord(
            family="tsmom:BTC/JPY:1d",
            strategy="tsmom",
            symbol="BTC/JPY",
            source="bitbank",
            timeframe="1d",
            params={"lookback": 5},
            status="incubating",
            metrics={"ppy": 365.0, "n": 200, "sharpe_per_bar": 0.05, "research_only": True},
            incubation_start_ts=clock,
        )
    )
    population.close()
    assert promote_step(settings, cfg=PromotionConfig(min_incubation_bars=60)).n_invalidated == 0
    assert _row(settings)["status"] == "incubating"
