"""Promotion & protection FSM: shadow-incubate, promote, and retire on decay.

This is the guardrail that must exist *before* a prolific generator (GP, M6) is connected.
A strategy that clears the backtest gate enters ``incubating`` and is **shadow-tested on
genuinely forward data** (bars that arrived after discovery — never seen by the search).
Only if its forward performance stays within the backtest's Sharpe confidence band for long
enough is it promoted to ``champion`` and allocated. Champions are continuously watched; if
forward behavior decays (Page-Hinkley downshift, Sharpe below band, or drawdown beyond a
multiple of backtest), they are retired and de-allocated.

Forward returns are *recomputed deterministically from stored bars* (shadow), so no
per-strategy executed sub-account is needed.

Incubation is time-boxed and ends in a verdict. Once ``min_incubation_bars`` of forward
data exist, the row is either promoted or demoted back to ``candidate`` — it never waits
indefinitely. This FSM is the *only* thing allowed to move an incubating or champion row:
the nightly search holds off on those families entirely (see
``engine.search.research.held_incumbent``), because a re-discovery that overwrote the row
would also reset the very clock this module measures forward bars against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import ceil

import numpy as np

import engine.gp.strategy  # noqa: F401  -- registers the "gp" strategy for get_strategy
from engine.backtest import run_backtest
from engine.backtest.metrics import max_drawdown
from engine.core.clock import timeframe_seconds
from engine.core.config import Settings, load_universe
from engine.data.store import OHLCVStore
from engine.features.context import ContextAugmenter
from engine.monitor.decay import page_hinkley, sharpe_lower_band
from engine.orchestration.champions import (
    PAPER_CHAMPIONS_FILE,
    Allocation,
    Champions,
    save_champions,
)
from engine.orchestration.freshness import is_executable, is_stalled
from engine.orchestration.population import Population
from engine.orchestration.risk import can_short
from engine.portfolio.allocate import AllocationConfig, AllocInput, allocate
from engine.portfolio.regime import RegimeConfig, exposure_scale
from engine.strategies import get_strategy
from engine.validation.stats import return_moments


@dataclass(frozen=True, slots=True)
class PromotionConfig:
    min_incubation_bars: int = 60  # forward bars required before promotion
    min_incubation_days: float = 60.0  # ...and this much wall-clock, whichever is longer
    min_decay_bars: int = 30  # forward bars required before judging decay
    band_z: float = 1.645  # one-sided 95% lower band on backtest Sharpe
    max_dd_multiple: float = 1.5  # forward DD beyond this x backtest DD => decay
    ph_threshold: float = 8.0  # Page-Hinkley trigger on standardized forward returns
    fee_bps: float = 10.0
    slippage_bps: float = 5.0
    max_champions: int = 8
    gross: float = 1.0
    # Fraction of a row's validated history that may change under it before its gate
    # verdict is treated as void. See :func:`history_drift`.
    max_history_drift: float = 0.01


# How many recent bars of forward returns to estimate allocation stats / correlations from.
RECENT_ALLOC_BARS = 90


def history_drift(store: OHLCVStore, record: dict, start_ts: int | None) -> float | None:
    """How much of a row's validated history is no longer the series it validated on.

    ``metrics["n"]`` is the length of the series the gate scored, and the store grows
    forward, so for a healthy row

        n + (bars newer than the clock) == len(series today)

    holds *exactly* — measured across the whole live population, every untouched row sits
    at a difference of zero. A non-zero difference means bars appeared in or vanished from
    the historical part of the series since the verdict was reached, and the verdict was
    about a series that no longer exists.

    This is not hypothetical bookkeeping. The 5m-to-1d resampler used to delete any day
    with a single missing base bar, so USD/JPY's daily series carried 501 bars where its
    base covered ~840 days; repairing it added 333 bars *inside* the validated window of
    ``ensemble:USD/JPY:1d``, whose params had been fitted — and whose reference Sharpe,
    the band its forward test is judged against, had been measured — on the broken series.
    Letting it continue would have compared forward returns on correct bars against a
    band computed from corrupt ones, in either direction. Re-searching the family is the
    only answer that means anything.

    Returns the drift as a fraction of the validated bar count, or ``None`` when there is
    nothing to compare (no recorded ``n``, no clock, or no stored bars).

    Caveat, stated rather than papered over: bars *prepended* to a series — a deep history
    backfill — count as drift too, although they cannot invalidate a measurement taken on
    bars that are still there unchanged. Discriminating needs the first validated
    timestamp, which older records do not carry. For the series that can actually be
    promoted this does not arise: live venues are seeded once and then synced
    incrementally, and the sources that *are* re-fetched whole (monthly statistics) are
    research-only and never reach this check. A false positive costs one incubation cycle;
    a false negative trades real capital on a verdict about different data.
    """
    metrics = record.get("metrics") or {}
    validated = metrics.get("n")
    if not validated or start_ts is None:
        return None
    bars = store.read(record["source"], record["symbol"], record["timeframe"])
    if len(bars) == 0:
        return None
    forward = int((bars["ts"] > start_ts).sum())
    return abs(int(validated) + forward - len(bars)) / float(validated)


def forward_stalled(store: OHLCVStore, record: dict) -> bool:
    """Whether this row's series has stopped advancing, so its window cannot grow.

    Incubation is measured over bars newer than the clock, so a feed that stops delivering
    freezes the window wherever it stands. Nothing about the row looks wrong: it stays
    `incubating`, which reads as "awaiting a verdict", and waits for one that cannot
    arrive. ensemble:USD/JPY:1d did exactly that for four weeks after the 5m-to-1d
    resampler killed the daily FX series on 2026-11-02.

    The resampler is fixed, but the shape recurs for any reason a feed stops — on
    2026-12-11 the Dukascopy endpoint stopped answering the runner altogether. So this is
    a detector rather than another fix.

    It uses :func:`is_stalled`, not the executor's :func:`is_stale`. "Too old to size a
    position from" is two missed intervals; "the feed has stopped" is days of silence. The
    first version of this function used the executor's threshold and immediately reported
    both healthy 4h families as stalled, because at three syncs a day a 4h bar is normally
    three intervals old.
    """
    last = store.last_ts(record["source"], record["symbol"], record["timeframe"])
    if last is None:
        return True
    return is_stalled(int(last), record["timeframe"])


def venue_long_only(record: dict, universe) -> bool:
    """Whether the executor would clamp this record's shorts to zero.

    The same question ``apply_limits`` asks at execution time. A record whose symbol is
    not in the universe has no venue, so no constraint applies — and it is barred from
    promotion anyway (see ``promote_step``).
    """
    for entry in universe.entries:
        if entry.instrument.symbol == record["symbol"]:
            return not can_short(entry.instrument)
    return False


def required_forward_bars(timeframe: str, cfg: PromotionConfig) -> int:
    """Forward bars needed before a verdict, as a *duration* rather than a bar count.

    ``min_incubation_bars`` alone is a trap on fine timeframes. Sixty bars of 5m data is
    five hours. The standard error of a Sharpe estimated from 144 observations is about
    1/sqrt(144) = 0.083 per bar, so a measured 0.055 per bar is indistinguishable from
    zero — and then annualising it by sqrt(105120) prints "+15.1", which reads like a
    spectacular result and is in fact noise. Five hours cannot settle anything, and the
    first batch of shadow verdicts produced exactly that number before this existed.

    So the requirement is whichever is longer: ``min_incubation_bars`` bars, or
    ``min_incubation_days`` of wall clock. On daily bars the two coincide at 60, which is
    what the bar count always meant; on 1h it becomes 1,440 bars and on 5m 17,280.
    """
    step_s = timeframe_seconds(timeframe)
    by_time = ceil(cfg.min_incubation_days * 86_400.0 / step_s) if step_s > 0 else 0
    return max(int(cfg.min_incubation_bars), int(by_time))


@dataclass(slots=True)
class PromotionSummary:
    n_incubating: int = 0
    n_promoted: int = 0
    n_rejected: int = 0
    n_untradeable: int = 0
    n_invalidated: int = 0  # released because the series changed under them
    n_unexecutable: int = 0  # released because this deployment cannot trade the timeframe
    n_stalled: int = 0  # incubating, but their series has stopped advancing
    stalled_families: list[str] = field(default_factory=list)
    #: Context series that stopped advancing. Every incubating family reads the ctx_*
    #: columns these feed, so a frozen one means forward evidence is accumulating from
    #: inputs the gate never validated against.
    stalled_context: list[str] = field(default_factory=list)
    n_paper: int = 0
    n_champions_checked: int = 0
    n_retired: int = 0
    n_champions: int = 0


def _record_costs(record: dict, cfg: PromotionConfig) -> tuple[float, float]:
    """The cost assumption this strategy was validated under, falling back to ``cfg``.

    Forward performance must be judged against the same costs the gate used, or an FX
    strategy validated at ~1bps gets re-measured at crypto's 15bps and is retired as
    "decayed" when nothing about it changed. Records written before costs were tracked
    simply fall back to the config defaults.
    """
    metrics = record.get("metrics") or {}
    return (
        float(metrics.get("fee_bps", cfg.fee_bps)),
        float(metrics.get("slippage_bps", cfg.slippage_bps)),
    )


def forward_returns(
    store: OHLCVStore,
    record: dict,
    cfg: PromotionConfig,
    start_ts: int,
    augmenter: ContextAugmenter | None,
    long_only: bool,
):
    """Recompute the strategy's net returns on bars strictly after ``start_ts`` (forward/OOS).

    ``augmenter`` stamps the ``ctx_*`` and ``mac_*`` columns, and passing it is not
    optional in practice: research computes weights on augmented bars, and so do the paper
    and live executors, so a forward test on raw bars measures *a different strategy than
    the gate validated*. For anything reading a context feature the difference is total —
    the column is missing, the signal reads neutral, and the strategy returns flat. All
    three ``gp:*`` rows incubating on 2026-11-11 had zero exposure across the entire
    series on raw bars and 14-20% once augmented, so their forward Sharpe was structurally
    0.0, which can never satisfy ``incubation_passed``'s ``fwd.sharpe > 0.0``. They were
    not slow to promote; they were unpromotable. Eight of the other rows differed too.

    The parameter is required rather than defaulted so that a caller must decide. ``None``
    is accepted, and means "this strategy uses no context features" — correct only for a
    pure price archetype.
    """
    bars = store.read(record["source"], record["symbol"], record["timeframe"])
    if len(bars) == 0 or start_ts is None:
        return None
    if augmenter is not None:
        bars = augmenter.augment(
            bars,
            source=record["source"],
            symbol=record["symbol"],
            timeframe=record["timeframe"],
        )
    ppy = float(record["metrics"].get("ppy", 365.0))
    weights = get_strategy(record["strategy"])(**record["params"]).weights(bars)
    if long_only:
        # The venue cannot be shorted, so short exposure is not a forward result: the
        # executor would have held nothing. See venue_long_only.
        weights = weights.clip(lower=0.0)
    fee_bps, slippage_bps = _record_costs(record, cfg)
    result = run_backtest(
        bars["close"],
        weights,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        periods_per_year=ppy,
    )
    mask = (bars["ts"] > start_ts).to_numpy()
    return result.returns[mask]


def incubation_passed(
    forward, ref: dict, cfg: PromotionConfig, timeframe: str | None = None
) -> bool:
    """Forward Sharpe must be positive and within the backtest's lower confidence band.

    ``timeframe`` sets how much forward data counts as enough (see
    :func:`required_forward_bars`). It is optional only so existing callers keep working;
    pass it, or a 5m strategy is judged on five hours.
    """
    needed = cfg.min_incubation_bars if timeframe is None else required_forward_bars(timeframe, cfg)
    if forward is None or len(forward) < needed:
        return False
    fwd = return_moments(forward)
    lower = sharpe_lower_band(
        ref.get("sharpe_per_bar", 0.0),
        int(ref.get("n", 0)),
        ref.get("skew", 0.0),
        ref.get("kurtosis", 3.0),
        z=cfg.band_z,
    )
    return fwd.sharpe > 0.0 and fwd.sharpe >= lower


def decay_detected(forward, ref: dict, cfg: PromotionConfig) -> list[str]:
    """Return the list of decay reasons (empty == healthy)."""
    if forward is None or len(forward) < cfg.min_decay_bars:
        return []
    reasons: list[str] = []
    fwd = return_moments(forward)

    lower = sharpe_lower_band(
        ref.get("sharpe_per_bar", 0.0),
        int(ref.get("n", 0)),
        ref.get("skew", 0.0),
        ref.get("kurtosis", 3.0),
        z=cfg.band_z,
    )
    if fwd.sharpe < lower:
        reasons.append("below_sharpe_band")

    ref_std = ref.get("std_per_bar", 0.0)
    ref_mean = ref.get("mean_per_bar", 0.0)
    if ref_std > 0:
        standardized = (np.asarray(forward, dtype=float) - ref_mean) / ref_std
        if page_hinkley(standardized, threshold=cfg.ph_threshold):
            reasons.append("page_hinkley")

    ref_dd = ref.get("max_drawdown", 0.0)
    fwd_dd = max_drawdown((1.0 + forward).cumprod())
    if ref_dd < 0 and fwd_dd < cfg.max_dd_multiple * ref_dd:
        reasons.append("drawdown")
    return reasons


def _strategy_returns(
    store: OHLCVStore,
    record: dict,
    cfg: PromotionConfig,
    augmenter: ContextAugmenter | None,
    long_only: bool,
):
    """Full net-return series for a champion (used to estimate allocation stats).

    Needs the same augmentation as ``forward_returns``, and for the same reason: these
    returns set the allocation weights and the correlation matrix, so measuring a
    context-reading strategy as flat would size it from a series of zeros.
    """
    bars = store.read(record["source"], record["symbol"], record["timeframe"])
    if len(bars) < 2:
        return None
    if augmenter is not None:
        bars = augmenter.augment(
            bars,
            source=record["source"],
            symbol=record["symbol"],
            timeframe=record["timeframe"],
        )
    ppy = float(record["metrics"].get("ppy", 365.0))
    weights = get_strategy(record["strategy"])(**record["params"]).weights(bars)
    if long_only:
        weights = weights.clip(lower=0.0)
    fee_bps, slippage_bps = _record_costs(record, cfg)
    result = run_backtest(
        bars["close"],
        weights,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        periods_per_year=ppy,
    )
    return result.returns


def allocate_champions(
    population: Population,
    store: OHLCVStore,
    *,
    promo_cfg: PromotionConfig,
    alloc_cfg: AllocationConfig | None = None,
    regime_cfg: RegimeConfig | None = None,
    recent_bars: int = RECENT_ALLOC_BARS,
    augmenter: ContextAugmenter | None = None,
    statuses: tuple[str, ...] = ("champion",),
    tradeable: set[str] | None = None,
    universe=None,
) -> Champions:
    """Confidence-weighted, correlation-aware, regime-scaled allocation.

    ``statuses`` selects which population rows are eligible. It defaults to champions
    alone, which is what the live executor must ever see. The paper rehearsal passes
    ``("champion", "incubating")`` — see ``promote_step``.
    """
    alloc_cfg = alloc_cfg or AllocationConfig()
    regime_cfg = regime_cfg or RegimeConfig()

    champs = [rec for status in statuses for rec in population.list(status)]
    if tradeable is not None:
        champs = [c for c in champs if c["symbol"] in tradeable]
    champs = [c for c in champs if not (c.get("metrics") or {}).get("research_only")]
    champs.sort(
        key=lambda r: (r["metrics"].get("dsr", 0.0), r["metrics"].get("cpcv_median", 0.0)),
        reverse=True,
    )
    champs = champs[: promo_cfg.max_champions]

    # Recent forward returns per champion -> allocation stats + correlation matrix.
    recent: dict[str, np.ndarray] = {}
    for rec in champs:
        series = _strategy_returns(
            store, rec, promo_cfg, augmenter, venue_long_only(rec, universe) if universe else False
        )
        if series is not None and len(series) >= 10:
            recent[rec["family"]] = np.asarray(series.tail(recent_bars), dtype=float)
    champs = [c for c in champs if c["family"] in recent]
    if not champs:
        return Champions(allocations=[], updated=datetime.now(UTC).isoformat())

    length = min(len(recent[c["family"]]) for c in champs)
    matrix = np.vstack([recent[c["family"]][-length:] for c in champs])
    inputs = [
        AllocInput(
            family=c["family"],
            vol=float(np.std(row, ddof=1)) if length > 1 else 0.0,
            mean=float(np.mean(row)),
            se=(float(np.std(row, ddof=1)) / np.sqrt(length)) if length > 1 else 0.0,
            is_gp=(c["strategy"] == "gp"),
        )
        for c, row in zip(champs, matrix, strict=True)
    ]
    # A strategy that held no position across the window has zero return variance, so
    # corrcoef divides by it and yields NaN for that row and column. nan_to_num then reads
    # it as "uncorrelated", which is the right default, and the allocator separately gives
    # it zero weight for having no recent evidence. errstate only keeps the expected
    # division out of the logs, where it would otherwise look like a fault worth chasing.
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (
            np.nan_to_num(np.corrcoef(matrix), nan=0.0)
            if (len(champs) >= 2 and length >= 3)
            else None
        )
    weights = allocate(inputs, corr, alloc_cfg)

    allocations = []
    for c in champs:
        bars = store.read(c["source"], c["symbol"], c["timeframe"])
        scale = exposure_scale(bars["close"], regime_cfg) if len(bars) else 1.0
        allocations.append(
            Allocation(
                strategy=c["strategy"],
                symbol=c["symbol"],
                source=c["source"],
                timeframe=c["timeframe"],
                weight=round(weights.get(c["family"], 0.0) * scale, 4),
                params=c["params"],
            )
        )
    return Champions(allocations=allocations, updated=datetime.now(UTC).isoformat())


def _last_ts(store: OHLCVStore, record: dict) -> int | None:
    return store.last_ts(record["source"], record["symbol"], record["timeframe"])


def promote_step(settings: Settings, *, cfg: PromotionConfig | None = None) -> PromotionSummary:
    """One pass of the FSM: incubating->champion on forward evidence, champion->retired on decay."""
    cfg = cfg or PromotionConfig()
    store = OHLCVStore(settings.data_dir / "ohlcv")
    population = Population(settings.state_dir / "population.db")
    universe = load_universe(settings.universe_path)
    # The same augmentation research and both executors apply. Built once: it loads the
    # context series from disk.
    augmenter = ContextAugmenter.from_settings(settings, universe)
    summary = PromotionSummary()
    summary.stalled_context = augmenter.stalled_series()
    try:
        tradeable = {e.instrument.symbol for e in universe.entries}
        for rec in population.list("incubating"):
            summary.n_incubating += 1
            if (rec.get("metrics") or {}).get("research_only"):
                # Validated on a series that is not a tradeable venue (see
                # ResearchSeries). Promoting it would hand the executor a symbol no
                # broker can fill — _resolve_instrument would fabricate an instrument and
                # try to trade "DEXJPUS". It informs research; it never trades.
                continue
            if rec["symbol"] not in tradeable:
                # The same refusal, decided from the universe instead of the metadata.
                # research_only is a flag the search writes, and a flag can be wrong: the
                # ensemble branch of run_research omitted it entirely, so
                # ensemble:DEXJPUS:1d sat in `incubating` with research_only=False,
                # eligible for promotion to a symbol no venue carries. That is fixed at
                # the source, but a promotion hands an order path real capital, so it does
                # not rest on one flag being right. The universe is the ground truth for
                # what can be filled.
                summary.n_untradeable += 1
                continue
            if not is_executable(rec["timeframe"]):
                # This deployment never receives bars on this timeframe fresh enough to
                # act on, so the forward test is measuring a rebalancing cadence the
                # executor cannot perform — and the freshness guard already declines every
                # order on it. Research is free to keep searching the family; what it must
                # not do is hold a slot labelled "awaiting promotion" when no promotion is
                # possible here. (Rows written before the rule existed come through this
                # path once and are released.)
                population.update_fields(
                    rec["family"], status="candidate", incubation_start_ts=None
                )
                summary.n_unexecutable += 1
                continue
            if forward_stalled(store, rec):
                # The series feeding this row has stopped advancing, so its forward window
                # cannot grow and no verdict can be reached while that lasts. The row is
                # deliberately *left* incubating: the window is counted in bars, not in
                # elapsed days (see required_forward_bars), so an outage delays the verdict
                # rather than corrupting it, and demoting would discard the forward
                # evidence already gathered for what may be a transient feed failure.
                #
                # What it must not do is sit there silently. The daily FX series stopped
                # updating on 2026-11-02 and ensemble:USD/JPY:1d waited four weeks for a
                # verdict that could not arrive, because nothing counted the rows whose
                # clock had stopped. This is that counter.
                summary.n_stalled += 1
                summary.stalled_families.append(rec["family"])
            drift = history_drift(store, rec, rec.get("incubation_start_ts"))
            if drift is not None and drift > cfg.max_history_drift:
                # The series was rewritten under this row, so its gate verdict and the
                # reference band its forward test is judged against describe data that is
                # no longer there. Release the family to be searched again.
                population.update_fields(
                    rec["family"], status="candidate", incubation_start_ts=None
                )
                summary.n_invalidated += 1
                continue
            fwd = forward_returns(
                store,
                rec,
                cfg,
                rec.get("incubation_start_ts"),
                augmenter,
                venue_long_only(rec, universe),
            )
            if incubation_passed(fwd, rec["metrics"], cfg, rec["timeframe"]):
                population.update_fields(
                    rec["family"], status="champion", champion_start_ts=_last_ts(store, rec)
                )
                summary.n_promoted += 1
            elif fwd is not None and len(fwd) >= required_forward_bars(rec["timeframe"], cfg):
                # The window is full and the forward evidence did not hold up. Incubation
                # is a test with a verdict, not an open-ended wait: demote the row so the
                # family is searchable again. Research holds off while a row incubates
                # (see engine.search.research.held_incumbent), so without this verdict a
                # failed incumbent would freeze its family permanently.
                population.update_fields(
                    rec["family"], status="candidate", incubation_start_ts=None
                )
                summary.n_rejected += 1

        for rec in population.list("champion"):
            summary.n_champions_checked += 1
            drift = history_drift(store, rec, rec.get("incubation_start_ts"))
            if drift is not None and drift > cfg.max_history_drift:
                # A champion holds real capital on the strength of a verdict. If the data
                # behind that verdict has been rewritten there is no verdict, so the row
                # goes back to candidate and its allocation disappears on this same pass —
                # the executors then flatten it, which is the conservative direction.
                population.update_fields(
                    rec["family"],
                    status="candidate",
                    incubation_start_ts=None,
                    champion_start_ts=None,
                )
                summary.n_invalidated += 1
                continue
            fwd = forward_returns(
                store,
                rec,
                cfg,
                rec.get("champion_start_ts"),
                augmenter,
                venue_long_only(rec, universe),
            )
            if decay_detected(fwd, rec["metrics"], cfg):
                population.update_fields(rec["family"], status="retired")
                summary.n_retired += 1

        # champions.json is the live book: champions only. The live executor reads this and
        # nothing else, so promotion stays the only door to real capital.
        champions = allocate_champions(
            population,
            store,
            promo_cfg=cfg,
            augmenter=augmenter,
            tradeable=tradeable,
            universe=universe,
        )
        save_champions(settings.state_dir / "champions.json", champions)

        # paper_champions.json is the rehearsal book: champions *plus* the gate-passers
        # still incubating. Paper trading costs nothing and tests what the forward test
        # cannot. Incubation recomputes returns from stored bars, so it measures the edge
        # and nothing else; it never places an order, never pays a spread, never rounds a
        # position to a lot size and never has an order rejected. Waiting for promotion
        # before exercising any of that means the first order this engine ever sends would
        # go out with eight strategies at once, on the day capital is at stake. The
        # executor has run over 1,200 times and placed zero orders; fills.parquet does not
        # exist. So the rehearsal runs in parallel with incubation, not after it.
        #
        # It cannot affect a verdict: incubation and decay are measured from bars, not from
        # this account. research_only and non-universe rows are excluded by
        # allocate_champions, so nothing unfillable reaches even the paper broker.
        paper = allocate_champions(
            population,
            store,
            promo_cfg=cfg,
            augmenter=augmenter,
            statuses=("champion", "incubating"),
            tradeable=tradeable,
            universe=universe,
        )
        save_champions(settings.state_dir / PAPER_CHAMPIONS_FILE, paper)
        summary.n_paper = len(paper.allocations)
        summary.n_champions = len(champions.allocations)
    finally:
        population.close()
    return summary
