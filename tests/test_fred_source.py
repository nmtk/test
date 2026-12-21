"""FRED has two endpoints, and which one is used decided a ten-day outage.

``fredgraph.csv`` needs no key and was the primary path because it served datacenter IPs,
which is what a GitHub runner is. On 2026-12-19 it began answering 403 to every request
from the runner: ten consecutive data-sync runs failed, DEXJPUS and DEXUSEU stopped
advancing on 12-11, and all seven incubating families went on computing signals from the
``ctx_*`` columns those series feed.

With a key the fetch goes to the documented API instead, where the caller is identified
rather than relying on an unauthenticated endpoint's tolerance. Without one the CSV
endpoint is still tried, so a deployment with no key keeps working exactly as before — it
just stays exposed to the same refusal.
"""

from __future__ import annotations

import pandas as pd
import pytest

from engine.data.sources import FredSource

OBSERVATIONS = {
    "observations": [
        {"date": "2026-12-01", "value": "155.10"},
        {"date": "2026-12-02", "value": "."},  # a missing print
        {"date": "2026-12-03", "value": "156.40"},
    ]
}
CSV = "DATE,DEXJPUS\n2026-12-01,155.10\n2026-12-02,.\n2026-12-03,156.40\n"


class _Resp:
    def __init__(self, text="", payload=None, status=200):
        self.text = text
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"{self.status_code} Client Error")


def _capture(monkeypatch, resp):
    """Record what requests.get was asked for, and answer with ``resp``."""
    calls: list[dict] = []
    import requests

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append({"url": url, "params": params or {}, "headers": headers or {}})
        return resp

    monkeypatch.setattr(requests, "get", fake_get)
    return calls


# -- which endpoint ---------------------------------------------------------------------


def test_without_a_key_the_csv_endpoint_is_used(monkeypatch):
    calls = _capture(monkeypatch, _Resp(text=CSV))
    FredSource().fetch_ohlcv("DEXJPUS", "1d")
    assert calls[0]["url"] == FredSource.BASE
    assert "api_key" not in calls[0]["params"]


def test_with_a_key_the_documented_api_is_used(monkeypatch):
    calls = _capture(monkeypatch, _Resp(payload=OBSERVATIONS))
    FredSource(api_key="secret").fetch_ohlcv("DEXJPUS", "1d")
    assert calls[0]["url"] == FredSource.API
    assert calls[0]["params"]["series_id"] == "DEXJPUS"
    assert calls[0]["params"]["api_key"] == "secret"
    assert calls[0]["params"]["file_type"] == "json"


def test_both_paths_identify_the_client(monkeypatch):
    """Sending no User-Agent is itself a common reason to be refused."""
    for source, resp in (
        (FredSource(), _Resp(text=CSV)),
        (FredSource("k"), _Resp(payload=OBSERVATIONS)),
    ):
        calls = _capture(monkeypatch, resp)
        source.fetch_ohlcv("DEXJPUS", "1d")
        agent = calls[0]["headers"].get("User-Agent", "")
        assert agent, "no User-Agent was sent"
        assert "trade-engine" in agent


# -- the two paths must agree -------------------------------------------------------------


def test_the_api_and_the_csv_produce_the_same_series(monkeypatch):
    """A source swap that changed the values would rewrite the context history."""
    calls = _capture(monkeypatch, _Resp(text=CSV))
    from_csv = FredSource().fetch_ohlcv("DEXJPUS", "1d")
    _capture(monkeypatch, _Resp(payload=OBSERVATIONS))
    from_api = FredSource(api_key="k").fetch_ohlcv("DEXJPUS", "1d")
    assert calls  # the csv path really was exercised
    pd.testing.assert_frame_equal(from_csv.reset_index(drop=True), from_api.reset_index(drop=True))


def test_a_missing_print_is_dropped_not_zeroed(monkeypatch):
    _capture(monkeypatch, _Resp(payload=OBSERVATIONS))
    out = FredSource(api_key="k").fetch_ohlcv("DEXJPUS", "1d")
    assert len(out) == 2, 'the "." observation must not become a price'
    assert list(out["close"]) == [155.10, 156.40]


def test_an_empty_payload_is_an_empty_frame(monkeypatch):
    _capture(monkeypatch, _Resp(payload={"observations": []}))
    assert len(FredSource(api_key="k").fetch_ohlcv("DEXJPUS", "1d")) == 0
    _capture(monkeypatch, _Resp(payload={}))
    assert len(FredSource(api_key="k").fetch_ohlcv("DEXJPUS", "1d")) == 0


def test_a_403_still_fails_loudly(monkeypatch):
    """fred is in KEYLESS_SOURCES: its failure must stay a real failure, not a no-op."""
    _capture(monkeypatch, _Resp(status=403))
    with pytest.raises(RuntimeError, match="403"):
        FredSource().fetch_ohlcv("DEXJPUS", "1d")


def test_since_filters_on_either_path(monkeypatch):
    cutoff = int(pd.Timestamp("2026-12-03", tz="UTC").timestamp() * 1000)
    _capture(monkeypatch, _Resp(payload=OBSERVATIONS))
    out = FredSource(api_key="k").fetch_ohlcv("DEXJPUS", "1d", since_ms=cutoff)
    assert list(out["close"]) == [156.40]


def test_an_unsupported_timeframe_is_a_configuration_error():
    with pytest.raises(ValueError, match="1d"):
        FredSource().fetch_ohlcv("DEXJPUS", "4h")


# -- wiring --------------------------------------------------------------------------------


def test_make_source_passes_the_configured_key():
    import dataclasses

    from engine.core.config import load_settings
    from engine.data.sources import make_source

    settings = dataclasses.replace(load_settings(), fred_api_key="from-settings")
    assert make_source("fred", settings).api_key == "from-settings"


def test_the_key_is_optional_everywhere():
    """A deployment without one keeps the previous behaviour rather than breaking."""
    from engine.core.config import load_settings
    from engine.data.sources import make_source

    assert make_source("fred", load_settings()).api_key in (None, load_settings().fred_api_key)
