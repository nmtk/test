import time

import numpy as np
import pandas as pd
import pytest

from engine.core.config import Settings, load_settings
from engine.data.store import OHLCVStore
from engine.orchestration.champions import Allocation, Champions, save_champions

HOUR_MS = 3_600_000
DAY_MS = 86_400_000


def _recent_hours(n: int) -> np.ndarray:
    """``n`` hourly timestamps ending at the most recently closed hour."""
    last = int(time.time() * 1_000) // HOUR_MS * HOUR_MS - HOUR_MS
    return last - (n - 1 - np.arange(n)) * HOUR_MS


def _recent_days(n: int) -> np.ndarray:
    """``n`` daily timestamps ending at the most recently closed UTC day."""
    last = int(time.time() * 1_000) // DAY_MS * DAY_MS - DAY_MS
    return last - (n - 1 - np.arange(n)) * DAY_MS


@pytest.fixture
def paper_settings(tmp_path):
    """A Settings pointing at tmp data/state (real config), seeded with synthetic BTC/JPY
    bars and a one-allocation champions.json — enough to drive the paper executor E2E."""
    base = load_settings()
    settings = Settings(
        repo_root=base.repo_root,
        data_dir=tmp_path / "data",
        state_dir=tmp_path / "state",
        config_dir=base.config_dir,
        live_enabled=False,
        alpaca_paper=True,
        bitbank=base.bitbank,
        alpaca=base.alpaca,
    )
    n = 200
    close = 100.0 * (1.01 ** np.arange(n))  # steady uptrend -> tsmom goes long
    # Anchored so the newest bar is the hour just gone. An executor refuses to size a
    # position from a bar more than a few intervals old (engine.orchestration.freshness),
    # so a series parked in 2020 is not "synthetic data" to it — it is a dead feed, and
    # the correct response is the one the guard gives: hold, place nothing, say so.
    ts = _recent_hours(n)
    df = pd.DataFrame(
        {
            "ts": ts,
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": 1.0,
        }
    )
    store = OHLCVStore(settings.data_dir / "ohlcv")
    store.upsert("bitbank", "BTC/JPY", "1h", df)
    # The same series on a daily timeframe. Research and promotion tests need a timeframe
    # this deployment can actually execute — at three scheduled runs a day an hourly bar is
    # nine intervals stale, so a pass on 1h never reaches `incubating` (see
    # engine.orchestration.freshness). The 1h series stays for the executor tests, which
    # are about the order path and not about promotion.
    daily = df.copy()
    daily["ts"] = _recent_days(n)
    store.upsert("bitbank", "BTC/JPY", "1d", daily)
    save_champions(
        settings.state_dir / "champions.json",
        Champions(
            allocations=[Allocation("tsmom", "BTC/JPY", "bitbank", "1h", 1.0, {"lookback": 20})],
            updated="test",
        ),
    )
    return settings


def _synthetic_ticks(
    hours: float = 30.0,
    seed: int = 0,
    start_ms: int = 1_704_067_200_000,  # 2024-01-01T00:00Z
    jump_rate: float = 0.002,
    wide_rate: float = 0.002,
) -> pd.DataFrame:
    """USD/JPY-like ticks in integer feed points (1 point = 0.001 = 0.1 pip).

    A random walk of 1-3 point steps every 0.2-4s, with occasional multi-pip jumps and
    occasional spread blow-outs, so intrabar tests see gaps, wide quotes and minutes that
    touch both a take-profit and a stop.
    """
    rng = np.random.default_rng(seed)
    n = int(hours * 3600 / 2.1)
    ts = start_ms + np.cumsum(rng.integers(200, 4000, n)).astype("int64")
    step = rng.integers(-3, 4, n)
    jumps = rng.random(n) < jump_rate
    step[jumps] = rng.integers(-60, 61, int(jumps.sum()))
    bid = 150_000 + np.cumsum(step)
    spread = rng.integers(2, 7, n)
    wide = rng.random(n) < wide_rate
    spread[wide] = rng.integers(20, 60, int(wide.sum()))
    return pd.DataFrame({"ts": ts, "bid": bid / 1000.0, "ask": (bid + spread) / 1000.0})


@pytest.fixture
def make_ticks():
    return _synthetic_ticks
