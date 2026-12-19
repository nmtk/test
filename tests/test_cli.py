from engine.cli import main


def test_version(capsys):
    assert main(["version"]) == 0
    assert "trade" in capsys.readouterr().out


def test_show_universe(capsys):
    assert main(["show-universe"]) == 0
    out = capsys.readouterr().out
    assert "BTC/JPY" in out
    assert "SPY" in out


def test_list_strategies_includes_archetypes(capsys):
    assert main(["list-strategies"]) == 0
    out = capsys.readouterr().out
    assert "tsmom" in out
    assert "xs_momentum" in out


def test_sync_data_goes_red_when_a_keyless_source_fails(monkeypatch, capsys):
    """A keyless feed failing is a real breakage, not a missing-secret no-op.

    The first FX deployment reported job success while fetching nothing, because every
    per-series exception was swallowed and the exit code only cared about total failure.
    """
    import engine.cli as cli_mod
    from engine.data.sync import SyncResult

    monkeypatch.setattr(
        cli_mod,
        "sync_universe",
        lambda *a, **k: [
            SyncResult("bitbank", "BTC/JPY", "1h", 100, ok=True),
            SyncResult("dukascopy", "USD/JPY", "5m", 0, ok=False, error="connect timeout"),
        ],
    )
    monkeypatch.setattr(cli_mod, "sync_context", lambda *a, **k: [])
    monkeypatch.setattr(cli_mod, "sync_intrabar", lambda *a, **k: [])

    code = cli_mod.main(["sync-data"])
    out = capsys.readouterr().out
    assert code == 1, "a keyless failure must fail the job"
    assert "dukascopy:USD/JPY:5m" in out


def test_sync_data_goes_red_when_the_intrabar_path_fails(monkeypatch, capsys):
    """The path comes from the same keyless feed, so its failure is just as real."""
    import engine.cli as cli_mod
    from engine.data.intrabar import PATH_LABEL
    from engine.data.sync import SyncResult

    monkeypatch.setattr(
        cli_mod,
        "sync_universe",
        lambda *a, **k: [SyncResult("dukascopy", "USD/JPY", "5m", 100, ok=True)],
    )
    monkeypatch.setattr(cli_mod, "sync_context", lambda *a, **k: [])
    monkeypatch.setattr(
        cli_mod,
        "sync_intrabar",
        lambda *a, **k: [
            SyncResult("dukascopy", "USD/JPY", PATH_LABEL, 0, ok=False, error="timeout")
        ],
    )

    assert cli_mod.main(["sync-data"]) == 1
    assert f"dukascopy:USD/JPY:{PATH_LABEL}" in capsys.readouterr().out


def test_sync_data_tolerates_an_unconfigured_credentialed_venue(monkeypatch, capsys):
    """Running without Alpaca keys is the normal state, not a failure."""
    import engine.cli as cli_mod
    from engine.data.sync import SyncResult

    monkeypatch.setattr(
        cli_mod,
        "sync_universe",
        lambda *a, **k: [
            SyncResult("bitbank", "BTC/JPY", "1h", 100, ok=True),
            SyncResult("alpaca", "SPY", "1h", 0, ok=False, error="must supply authentication"),
        ],
    )
    monkeypatch.setattr(cli_mod, "sync_context", lambda *a, **k: [])
    monkeypatch.setattr(cli_mod, "sync_intrabar", lambda *a, **k: [])
    assert cli_mod.main(["sync-data"]) == 0


def test_stooq_stays_best_effort(monkeypatch):
    """stooq 404s runners by design here, so it must not hold the job red."""
    from engine.data.sources import KEYLESS_SOURCES

    assert "stooq" not in KEYLESS_SOURCES
    assert {"fred", "dukascopy"} <= KEYLESS_SOURCES


def _recording_sync(monkeypatch, rows):
    """Stub sync_universe/sync_context the way the real ones behave, and record the asks.

    The previous version of these tests stubbed sync_universe with a lambda that ignored
    `wanted` and returned every row, then asserted on the printed output. That could not
    tell "the source was never contacted" from "the source was contacted and its line was
    dropped from the report" — which is exactly the difference the --only-source and
    --skip-source flags are for, and exactly the bug that hid behind them until
    2026-12-19. So the stub now filters like the real function, and the tests assert on
    the sources it was asked for.
    """
    import engine.cli as cli_mod

    contacted: list[str] = []

    def fake_universe(*_a, wanted=None, **_k):
        out = []
        for row in rows:
            if wanted is not None and not wanted(row.source):
                continue
            contacted.append(row.source)
            out.append(row)
        return out

    def fake_context(*_a, wanted=None, **_k):
        return []

    monkeypatch.setattr(cli_mod, "sync_universe", fake_universe)
    monkeypatch.setattr(cli_mod, "sync_context", fake_context)
    return contacted


def test_sync_data_can_skip_an_expensive_source(monkeypatch, capsys):
    """Sources are not equally cheap, so the cron that runs often must be able to drop one.

    Dukascopy is one HTTP request per instrument-hour; leaving it on the frequent cron
    cost ~3,200 Actions minutes a month against a private repo's 2,000, which stopped the
    whole pipeline for ten days.
    """
    import engine.cli as cli_mod
    from engine.data.sync import SyncResult

    contacted = _recording_sync(
        monkeypatch,
        [
            SyncResult("bitbank", "BTC/JPY", "1h", 100, ok=True),
            SyncResult("dukascopy", "USD/JPY", "5m", 500, ok=True),
        ],
    )
    intrabar_calls = []
    monkeypatch.setattr(cli_mod, "sync_intrabar", lambda *a, **k: intrabar_calls.append(1) or [])

    assert cli_mod.main(["sync-data", "--skip-source", "dukascopy"]) == 0
    assert contacted == ["bitbank"], "the skipped source must not be fetched at all"
    out = capsys.readouterr().out
    assert "bitbank" in out
    assert "dukascopy" not in out
    assert intrabar_calls == [], "the intrabar path belongs to the skipped source"


def test_sync_data_can_run_only_the_expensive_source(monkeypatch, capsys):
    """The other half of the split: the slow cron syncs that source and nothing else."""
    import engine.cli as cli_mod
    from engine.data.sync import SyncResult

    contacted = _recording_sync(
        monkeypatch,
        [
            SyncResult("bitbank", "BTC/JPY", "1h", 100, ok=True),
            SyncResult("dukascopy", "USD/JPY", "5m", 500, ok=True),
            SyncResult("fred", "DEXJPUS", "1d", 10, ok=True),
        ],
    )
    intrabar_calls = []
    monkeypatch.setattr(cli_mod, "sync_intrabar", lambda *a, **k: intrabar_calls.append(1) or [])

    assert cli_mod.main(["sync-data", "--only-source", "dukascopy"]) == 0
    assert contacted == ["dukascopy"], "only the named source may be fetched"
    out = capsys.readouterr().out
    assert "dukascopy" in out
    assert "bitbank" not in out and "fred" not in out
    assert intrabar_calls == [1], "the intrabar path must ride with its own source"


def test_every_source_still_syncs_by_default(monkeypatch, capsys):
    import engine.cli as cli_mod
    from engine.data.sync import SyncResult

    monkeypatch.setattr(
        cli_mod,
        "sync_universe",
        lambda *a, **k: [
            SyncResult("bitbank", "BTC/JPY", "1h", 100, ok=True),
            SyncResult("dukascopy", "USD/JPY", "5m", 500, ok=True),
        ],
    )
    monkeypatch.setattr(cli_mod, "sync_context", lambda *a, **k: [])
    monkeypatch.setattr(cli_mod, "sync_intrabar", lambda *a, **k: [])

    assert cli_mod.main(["sync-data"]) == 0
    out = capsys.readouterr().out
    assert "bitbank" in out and "dukascopy" in out


def test_the_sync_functions_themselves_take_the_filter():
    """Checked against the real signatures, because a stub can only prove so much.

    The flags were cosmetic for months: the CLI fetched everything and dropped the
    unwanted rows from its result list. Filtering has to happen where the request is
    made, so the functions that make the requests must accept the predicate.
    """
    import inspect

    from engine.data.sync import sync_context, sync_universe

    for fn in (sync_universe, sync_context):
        params = inspect.signature(fn).parameters
        assert "wanted" in params, f"{fn.__name__} cannot filter what it fetches"


def test_an_unwanted_source_is_never_contacted(tmp_path, monkeypatch):
    """End to end through the real sync_universe: the client is never even constructed."""
    import dataclasses

    import engine.data.sync as sync_mod
    from engine.core.config import load_settings, load_universe
    from engine.data.store import OHLCVStore

    made: list[str] = []

    def fake_make_source(source, settings):
        made.append(source)
        raise AssertionError(f"{source} must not be contacted")

    monkeypatch.setattr(sync_mod, "make_source", fake_make_source)
    base = load_settings()
    settings = dataclasses.replace(base, data_dir=tmp_path / "data")
    universe = load_universe(settings.universe_path)

    results = sync_mod.sync_universe(
        settings,
        universe,
        OHLCVStore(settings.data_dir / "ohlcv"),
        wanted=lambda source: False,
    )
    assert results == []
    assert made == [], "no source client may be built for a source nobody asked for"
