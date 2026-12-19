"""Every workflow that commits ``state/`` must be serialized against the others.

Regression suite for two discarded nightly research runs (2026-10-31 and 2026-11-06).
Three workflows run ``trade promote`` and commit ``state/``: executor-paper on an hourly
cron, executor-live, and research-nightly. They each had their own concurrency group, so
they could and did overlap. When they do, the second push is rejected and the rebase hits
the files they both wrote:

  * ``state/champions.json`` — fixed at the source as well (see test_champions.py), but
  * ``state/population.db`` is a **binary SQLite file**, and no rebase can merge one.

The nightly's push guard refuses to guess at a conflict and exits, so the whole
twenty-minute research run — search, GP evolution, the population update — is thrown away.
A shared concurrency group with ``cancel-in-progress: false`` makes the overlap impossible
by queueing instead.

This is checked as a test rather than left to the comments because the failure is silent:
the research simply never lands, and the only trace is a red workflow among hundreds of
green ones.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
SHARED_GROUP = "state-writers"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def _all_workflows() -> dict[str, dict]:
    return {p.name: yaml.safe_load(p.read_text()) for p in sorted(WORKFLOWS.glob("*.yml"))}


def _commits_state(workflow: dict) -> bool:
    for job in (workflow.get("jobs") or {}).values():
        for step in job.get("steps") or []:
            if "state/" in str(step.get("run", "")):
                return True
    return False


def test_the_state_writers_are_exactly_the_ones_we_think():
    """If a new workflow starts committing state/, this test is how we find out."""
    writers = {name for name, wf in _all_workflows().items() if _commits_state(wf)}
    assert writers == {
        "executor-live.yml",
        "executor-paper.yml",
        "research-nightly.yml",
    }, f"a workflow began committing state/ without joining the shared group: {writers}"


@pytest.mark.parametrize(
    "name", ["research-nightly.yml", "executor-paper.yml", "executor-live.yml"]
)
def test_every_state_writer_shares_one_concurrency_group(name):
    concurrency = _load(name).get("concurrency")
    assert concurrency, f"{name} has no concurrency block"
    assert concurrency["group"] == SHARED_GROUP, (
        f"{name} can overlap the other state writers; an overlap discards "
        "the nightly research run on a binary population.db conflict"
    )


@pytest.mark.parametrize(
    "name", ["research-nightly.yml", "executor-paper.yml", "executor-live.yml"]
)
def test_a_queued_state_writer_waits_rather_than_cancelling_the_running_one(name):
    """``cancel-in-progress: true`` would kill the nightly mid-run instead of queueing."""
    assert _load(name)["concurrency"]["cancel-in-progress"] is False


def test_the_data_syncs_stay_out_of_the_shared_group():
    """They only write data/, so serializing them behind a 20-minute research run would
    stall the feeds for nothing."""
    for name in ("data-sync.yml", "data-sync-fx.yml"):
        assert _load(name)["concurrency"]["group"] != SHARED_GROUP


def test_the_nightly_still_runs_the_shadow_step():
    """The step that measures the gate's false-negative rate is easy to lose in an edit."""
    runs = [
        str(step.get("run", ""))
        for job in _load("research-nightly.yml")["jobs"].values()
        for step in job["steps"]
    ]
    assert any("trade shadow" in r for r in runs)
    assert any("trade research" in r for r in runs)
    assert any("trade promote" in r for r in runs)


def test_the_executors_sync_bars_before_deciding():
    """Scheduled delivery is sparse and independent, so "the last sync" can be 12h old.

    data-sync asks for 48 runs a day and executor-paper for 24; GitHub delivers about
    three of each, on unrelated schedules. An executor run therefore routinely read bars
    half a day old and the freshness guard declined every order — correctly, and
    uselessly. Syncing inside the executor run makes the bars current at the moment the
    decision is made, which is what makes a 4h strategy executable on this deployment.
    """
    import yaml

    for name in ("executor-paper.yml", "executor-live.yml"):
        workflow = yaml.safe_load((WORKFLOWS / name).read_text())
        steps = [s for job in workflow["jobs"].values() for s in job["steps"]]
        runs = [s.get("run", "") for s in steps]
        sync = next((i for i, r in enumerate(runs) if "sync-data" in r), None)
        decide = next(
            (i for i, r in enumerate(runs) if "paper-step" in r or "live-step" in r), None
        )
        assert sync is not None, f"{name} does not sync bars before trading"
        assert decide is not None and sync < decide, f"{name} syncs after it trades"
        assert "--only-source" in runs[sync], (
            f"{name} must name the sources it wants rather than skip the ones it does not: "
            "a narrow list keeps an unrelated feed's outage out of the trading path, and a "
            "keyless failure anywhere in the sync fails the whole step"
        )
        assert "dukascopy" not in runs[sync], (
            f"{name} must leave the per-instrument-hour feed to data-sync-fx"
        )


def test_the_executors_do_not_commit_bars():
    """Two writers on the same binary files from two concurrency groups cannot be rebased."""
    for name in ("executor-paper.yml", "executor-live.yml"):
        text = (WORKFLOWS / name).read_text()
        assert "git add state/" in text
        assert "git add data/" not in text, f"{name} would race data-sync on parquet"


def test_the_executors_skip_of_the_fx_feed_still_holds():
    """The executors skip dukascopy in their pre-trade sync. That rests on one fact.

    Dukascopy costs an HTTP request per instrument-hour (1.6-7.6 minutes per incremental
    run, measured), so the executors do not fetch it before deciding. What makes that safe
    is that its only *executable* timeframe is 1d: a daily bar closes at 00:00 UTC, is
    already committed by data-sync-fx, and the freshness guard tolerates three intervals,
    so roughly one FX sync a day is enough for it.

    A shorter executable FX timeframe would break that — 4h tolerates 12 hours, which one
    sync a day does not reliably give — and the skip would have to go. This test is the
    tripwire, because the prose version of this argument was wrong once already: it claimed
    dukascopy served no executable timeframe at all, and one night later the engine put
    ensemble:USD/JPY:1d into the paper book.
    """
    from engine.core.clock import timeframe_seconds
    from engine.core.config import load_settings, load_universe
    from engine.orchestration.freshness import is_executable

    universe = load_universe(load_settings().universe_path)
    skipped_source = "dukascopy"
    executable = {
        tf
        for entry in universe.entries
        if entry.live_source.source == skipped_source
        for tf in entry.timeframes
        if is_executable(tf)
    }
    assert executable, (
        f"{skipped_source} now serves no executable timeframe; the executors' skip is "
        "harmless, but the comment explaining it is no longer accurate"
    )
    shortest = min(executable, key=timeframe_seconds)
    assert timeframe_seconds(shortest) >= timeframe_seconds("1d"), (
        f"{skipped_source} now has an executable {shortest} timeframe. One sync a day "
        "cannot keep it inside the freshness guard, so the executors must stop skipping "
        "this source — see the comment in .github/workflows/executor-paper.yml"
    )


def test_a_job_that_writes_data_clears_it_before_pushing():
    """A dirty working tree silently disarms the push-retry loop.

    `git pull --rebase` refuses to run on a dirty tree ("cannot pull with rebase: You have
    unstaged changes"), and every commit step here reads a pull failure as an unresolvable
    conflict and aborts the run. So the executors, which sync bars they deliberately do not
    commit, threw away their entire step whenever a concurrent write beat them to the push.
    It took thirteen days and a lost race to surface.
    """
    import yaml

    for name in ("executor-paper.yml", "executor-live.yml"):
        workflow = yaml.safe_load((WORKFLOWS / name).read_text())
        steps = [s for job in workflow["jobs"].values() for s in job["steps"]]
        runs = [s.get("run", "") for s in steps]
        syncs = next(i for i, r in enumerate(runs) if "sync-data" in r)
        commits = next(i for i, r in enumerate(runs) if "git commit" in r)
        cleans = next(
            (i for i, r in enumerate(runs) if "git checkout -- data/" in r),
            None,
        )
        assert cleans is not None, f"{name} syncs bars it never commits and never clears"
        assert syncs < cleans < commits, (
            f"{name} must clear the synced bars after using them and before pushing"
        )


def test_every_push_retry_survives_a_dirty_tree():
    """Belt and braces: the next step that writes a file must not disarm the retry again.

    Clearing data/ fixes today's instance. --autostash fixes the class, so a future step
    that leaves anything behind cannot turn a lost push race into a discarded run.
    """
    for path in sorted(WORKFLOWS.glob("*.yml")):
        text = path.read_text()
        if "git pull --rebase" not in text:
            continue
        assert "git pull --rebase --autostash" in text, (
            f"{path.name} rebases without --autostash, so a dirty tree aborts the run"
        )


def test_the_data_syncs_commit_what_they_fetched_even_when_a_source_is_down():
    """One dead feed must not freeze the whole store.

    A keyless series that 403s is a real failure and still fails the job, but the sync
    exits 1 before reaching the commit step, so everything it fetched was discarded. When
    FRED began refusing every request on 2026-12-19, six consecutive data-sync runs
    fetched bitbank fine and committed none of it.
    """
    import yaml

    for name in ("data-sync.yml", "data-sync-fx.yml"):
        workflow = yaml.safe_load((WORKFLOWS / name).read_text())
        steps = [s for job in workflow["jobs"].values() for s in job["steps"]]
        commit = next(s for s in steps if (s.get("name") or "").startswith("Commit"))
        assert commit.get("if") == "always()", (
            f"{name} drops its fetched bars whenever any series fails"
        )
