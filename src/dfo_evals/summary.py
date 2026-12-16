"""Score run records: per-trial outcomes, per-group rates and change between runs.

Change between two runs is paired: it compares the ``(case_id, trial)`` pairs both runs
scored on the same input, counts the pairs that went from pass to fail and from fail to
pass, and tests those counts with an exact McNemar test. Runs of one suite are close to
deterministic, so a few flips a night is the noise floor and the flip counts measure
change better than an interval on either run's rate.

Scoring rules, applied to each trial in this order:

1. A trial whose fault is grader, infra or reference is excluded: setup or grading
   failed, not the system under test.
2. A trial whose fault is agent or upstream fails, whatever its checks say.
3. A trial whose task raised, recorded as a FAIL ``task`` check, fails.
4. Otherwise a trial passes when its headline verdict is PASS and fails otherwise. The
   headline verdict is the verdict of the check the run's manifest names as headline;
   with no headline check, a trial passes when no check is FAIL and at least one check
   is PASS.

A case with any excluded trial is left out of the per-case reliability counts, since
its remaining trials cannot show whether it passes every time.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from typing import Final

from dfo_evals.records import (
    CaseResult,
    FaultClass,
    Run,
    RunManifest,
    Verdict,
    task_raised,
)

EXCLUDED_FAULTS: Final = frozenset({FaultClass.GRADER, FaultClass.INFRA, FaultClass.REFERENCE})
FAILING_FAULTS: Final = frozenset({FaultClass.AGENT, FaultClass.UPSTREAM})
PERCENT: Final = 100.0
PERCENT_DECIMALS: Final = 1
_SINGLE_TRIAL: Final = 1
SIGNIFICANCE_LEVEL: Final = 0.05
"""A paired change is called a change only when its McNemar p-value is below this."""
# Manifest environment keys that change what a run samples, so two runs that differ in
# any of them are not compared. A key no run sets compares equal; a key one run sets and
# the other does not is a change.
SCORING_ENVIRONMENT_KEYS: Final = ("skip_cache", "sampling")
# Manifest environment key naming the commit of the code that ran the eval. A change is a
# run note, not a reason to refuse the comparison: a suite's runner can record the commit
# of its whole repository, which changes almost every run.
EVAL_COMMIT_KEY: Final = "eval_commit"
# Manifest environment key naming the case set a run of its suite took, such as a core
# or a full tier. Runs of different tiers are shown and compared apart.
TIER_KEY: Final = "tier"
# The reason two runs scored by different headline checks are not compared.
HEADLINE_CHANGED: Final = "headline changed"


class TrialOutcome(StrEnum):
    """How one trial counts towards scores."""

    PASS = "pass"
    FAIL = "fail"
    EXCLUDED = "excluded"


class MissingHeadlineCheckError(ValueError):
    """A scored trial lacks the suite's headline check."""


@dataclass(frozen=True)
class GroupSummary:
    """Scores for one group of trials in one run.

    A case is fully scored when none of its trials is excluded.

    Attributes:
        trials_per_case: Trials every case in the run has.
        cases: Distinct cases in the group.
        scored_trials: Trials that are not excluded.
        passes: Scored trials that passed.
        excluded_trials: Trials excluded by a grader, infra or reference fault.
        cases_with_excluded_trial: Cases with at least one excluded trial.
        fully_scored_passes: Passing trials of fully scored cases.
        cases_passing_all: Fully scored cases whose trials all pass.
        scored_outcomes: ``(case_id, trial, passed)`` for every scored trial.
        pass_distribution: Count of fully scored cases by number of passing trials,
            index 0 to ``trials_per_case``; None for single-trial runs.
    """

    trials_per_case: int
    cases: int
    scored_trials: int
    passes: int
    excluded_trials: int
    cases_with_excluded_trial: int
    fully_scored_passes: int
    cases_passing_all: int
    scored_outcomes: frozenset[tuple[str, int, bool]]
    pass_distribution: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        """Reject counts that cannot come from real trials."""
        self._check_counts()
        self._check_rates()
        self._check_distribution()

    @property
    def cases_fully_scored(self) -> int:
        """Cases with no excluded trial."""
        return self.cases - self.cases_with_excluded_trial

    @property
    def success_rate(self) -> float | None:
        """Passes over scored trials, or None with no scored trials."""
        return _share(self.passes, self.scored_trials)

    @property
    def reliability_share(self) -> float | None:
        """Share of fully scored cases passing every trial, or None with none."""
        return _share(self.cases_passing_all, self.cases_fully_scored)

    def _check_counts(self) -> None:
        """Check counts are non-negative and consistent with each other."""
        if self.trials_per_case < _SINGLE_TRIAL:
            raise ValueError(f"trials_per_case must be at least 1, got {self.trials_per_case}")
        counts = (
            self.cases,
            self.scored_trials,
            self.passes,
            self.excluded_trials,
            self.cases_with_excluded_trial,
            self.fully_scored_passes,
            self.cases_passing_all,
        )
        if any(count < 0 for count in counts):
            raise ValueError(f"negative count in {self}")
        if self.scored_trials + self.excluded_trials != self.cases * self.trials_per_case:
            raise ValueError(
                f"scored {self.scored_trials} plus excluded {self.excluded_trials} trials is "
                f"not {self.cases} cases of {self.trials_per_case} trials"
            )
        pairs = {(case_id, trial) for case_id, trial, _ in self.scored_outcomes}
        if len(pairs) != len(self.scored_outcomes):
            raise ValueError("a scored (case_id, trial) pair has two outcomes")
        if len(pairs) != self.scored_trials:
            raise ValueError(
                f"{len(pairs)} scored (case_id, trial) pairs, "
                f"not {self.scored_trials} scored trials"
            )
        if self.passes > self.scored_trials:
            raise ValueError(f"passes {self.passes} exceed scored trials {self.scored_trials}")
        if (passed := sum(1 for *_, ok in self.scored_outcomes if ok)) != self.passes:
            raise ValueError(f"{passed} scored outcomes passed, not {self.passes} passes")
        if self.cases_with_excluded_trial > min(self.cases, self.excluded_trials):
            raise ValueError(
                f"{self.cases_with_excluded_trial} cases with an excluded trial, but only "
                f"{self.cases} cases and {self.excluded_trials} excluded trials"
            )
        if self.scored_trials < self.cases_fully_scored * self.trials_per_case:
            raise ValueError(
                f"scored trials {self.scored_trials} fewer than the "
                f"{self.cases_fully_scored} fully scored cases hold"
            )
        if self.fully_scored_passes > self.passes:
            raise ValueError(
                f"fully scored passes {self.fully_scored_passes} exceed passes {self.passes}"
            )
        if self.cases_passing_all > self.cases_fully_scored:
            raise ValueError(
                f"cases passing all {self.cases_passing_all} exceed fully scored cases "
                f"{self.cases_fully_scored}"
            )
        if self.cases_passing_all * self.trials_per_case > self.fully_scored_passes:
            raise ValueError(
                f"{self.cases_passing_all} cases passing all {self.trials_per_case} trials "
                f"need more than {self.fully_scored_passes} passes"
            )

    def _check_rates(self) -> None:
        """Check rates lie within [0, 1]."""
        for name, rate in (
            ("success rate", self.success_rate),
            ("reliability share", self.reliability_share),
        ):
            if rate is not None and not 0.0 <= rate <= 1.0:
                raise ValueError(f"{name} {rate} outside [0, 1]")

    def _check_distribution(self) -> None:
        """Check the pass distribution agrees with the case and pass counts."""
        distribution = self.pass_distribution
        if distribution is None:
            if self.trials_per_case > _SINGLE_TRIAL:
                raise ValueError("a multi-trial group needs a pass distribution")
            return
        if len(distribution) != self.trials_per_case + 1:
            raise ValueError(
                f"pass distribution {distribution} needs {self.trials_per_case + 1} buckets"
            )
        if any(count < 0 for count in distribution):
            raise ValueError(f"negative count in pass distribution {distribution}")
        if sum(distribution) != self.cases_fully_scored:
            raise ValueError(
                f"pass distribution {distribution} sums to {sum(distribution)}, "
                f"not {self.cases_fully_scored} fully scored cases"
            )
        weighted = sum(passes * cases for passes, cases in enumerate(distribution))
        if weighted != self.fully_scored_passes:
            raise ValueError(
                f"pass distribution {distribution} holds {weighted} passes, "
                f"not {self.fully_scored_passes}"
            )
        if distribution[-1] != self.cases_passing_all:
            raise ValueError(
                f"top bucket {distribution[-1]} is not cases passing all {self.cases_passing_all}"
            )


@dataclass(frozen=True)
class RunSummary:
    """Scores for one run: every case together and each tag on its own.

    Attributes:
        manifest: The run's manifest.
        trials_per_case: Trials every case in the run has.
        all_cases: Scores over every trial in the run.
        by_tag: Scores per tag, keyed by tag in sorted order.
        input_digests: Each case's input digest, keyed by case id.
        tags: Each case's tags in record order, keyed by case id.
    """

    manifest: RunManifest
    trials_per_case: int
    all_cases: GroupSummary
    by_tag: dict[str, GroupSummary]
    input_digests: Mapping[str, str] = field(default_factory=dict)
    tags: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def multi_trial(self) -> bool:
        """Whether each case runs more than once."""
        return self.trials_per_case > _SINGLE_TRIAL


def headline_passes(*, result: CaseResult, headline_check: str | None) -> bool:
    """Decide whether a trial's headline verdict is a pass.

    Args:
        result: The trial.
        headline_check: Name of the check that decides the trial, or None to require
            no FAIL and at least one PASS across all checks.

    Returns:
        True when the headline verdict is PASS.

    Raises:
        MissingHeadlineCheckError: The trial has no check named ``headline_check``.
    """
    if headline_check is None:
        verdicts = {check.verdict for check in result.checks}
        return Verdict.FAIL not in verdicts and Verdict.PASS in verdicts
    for check in result.checks:
        if check.name == headline_check:
            return check.verdict is Verdict.PASS
    raise MissingHeadlineCheckError(
        f"case {result.case_id!r} trial {result.trial} has no headline check {headline_check!r}"
    )


def trial_outcome(*, result: CaseResult, headline_check: str | None) -> TrialOutcome:
    """Classify one trial as excluded, passing or failing.

    The first rule that applies decides: a grader, infra or reference fault excludes
    the trial; an agent or upstream fault fails it; a task that raised fails it;
    otherwise the headline verdict decides.

    Args:
        result: The trial.
        headline_check: Name of the suite's headline check, or None.

    Returns:
        EXCLUDED, PASS or FAIL by the first rule that applies.

    Raises:
        MissingHeadlineCheckError: A completed trial has no headline check.
    """
    if result.fault in EXCLUDED_FAULTS:
        return TrialOutcome.EXCLUDED
    if result.fault in FAILING_FAULTS or task_raised(result):
        return TrialOutcome.FAIL
    if headline_passes(result=result, headline_check=headline_check):
        return TrialOutcome.PASS
    return TrialOutcome.FAIL


def summarise_group(
    *, outcomes: Sequence[tuple[str, int, TrialOutcome]], trials_per_case: int
) -> GroupSummary:
    """Score one group of trials.

    Args:
        outcomes: One ``(case_id, trial, outcome)`` triple per trial in the group.
        trials_per_case: Trials every case in the run has; above one, the summary
            carries the distribution of cases by passing trials.

    Returns:
        The group's scores.

    Raises:
        ValueError: A case does not have ``trials_per_case`` trials.
    """
    by_case: defaultdict[str, Counter[TrialOutcome]] = defaultdict(Counter)
    for case_id, _, outcome in outcomes:
        by_case[case_id][outcome] += 1
    uneven = sorted(case for case, counts in by_case.items() if counts.total() != trials_per_case)
    if uneven:
        raise ValueError(f"cases without {trials_per_case} trials: {uneven}")

    fully_scored = [counts for counts in by_case.values() if not counts[TrialOutcome.EXCLUDED]]
    distribution = None
    if trials_per_case > _SINGLE_TRIAL:
        passes_per_case = Counter(counts[TrialOutcome.PASS] for counts in fully_scored)
        distribution = tuple(passes_per_case[count] for count in range(trials_per_case + 1))

    totals = Counter(outcome for _, _, outcome in outcomes)
    return GroupSummary(
        trials_per_case=trials_per_case,
        cases=len(by_case),
        scored_trials=totals[TrialOutcome.PASS] + totals[TrialOutcome.FAIL],
        passes=totals[TrialOutcome.PASS],
        excluded_trials=totals[TrialOutcome.EXCLUDED],
        cases_with_excluded_trial=len(by_case) - len(fully_scored),
        fully_scored_passes=sum(counts[TrialOutcome.PASS] for counts in fully_scored),
        cases_passing_all=sum(1 for counts in fully_scored if not counts[TrialOutcome.FAIL]),
        scored_outcomes=frozenset(
            (case_id, trial, outcome is TrialOutcome.PASS)
            for case_id, trial, outcome in outcomes
            if outcome is not TrialOutcome.EXCLUDED
        ),
        pass_distribution=distribution,
    )


def summarise_run(*, run: Run) -> RunSummary:
    """Score a run as a whole and per tag, by the headline check its manifest names.

    Args:
        run: The run to score.

    Returns:
        The run's scores.

    Raises:
        ValueError: Cases in the run have different numbers of trials.
    """
    where = f"suite {run.manifest.suite!r} run {run.manifest.run_id!r}"
    headline_check = run.manifest.headline_check
    trials_per_case = max(
        Counter(result.case_id for result in run.results).values(), default=_SINGLE_TRIAL
    )

    all_outcomes: list[tuple[str, int, TrialOutcome]] = []
    tag_outcomes: defaultdict[str, list[tuple[str, int, TrialOutcome]]] = defaultdict(list)
    for result in run.results:
        # Run rejects a trial lacking its headline check, so this cannot raise.
        outcome = trial_outcome(result=result, headline_check=headline_check)
        triple = (result.case_id, result.trial, outcome)
        all_outcomes.append(triple)
        for tag in dict.fromkeys(result.tags):
            tag_outcomes[tag].append(triple)

    # Every tag group's cases are a subset of all cases, so checking here covers them.
    try:
        all_cases = summarise_group(outcomes=all_outcomes, trials_per_case=trials_per_case)
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error
    return RunSummary(
        manifest=run.manifest,
        trials_per_case=trials_per_case,
        all_cases=all_cases,
        by_tag={
            tag: summarise_group(outcomes=tag_outcomes[tag], trials_per_case=trials_per_case)
            for tag in sorted(tag_outcomes)
        },
        input_digests={result.case_id: result.input_digest for result in run.results},
        tags={result.case_id: tuple(dict.fromkeys(result.tags)) for result in run.results},
    )


def display_percent(rate: float | None) -> float | None:
    """Convert a share to a percentage rounded as the page shows it, or None."""
    return None if rate is None else round(rate * PERCENT, PERCENT_DECIMALS)


def mcnemar_p(*, newly_failing: int, newly_passing: int) -> float:
    """Two-sided exact McNemar p-value for paired pass/fail outcomes.

    Under no change, each discordant pair is equally likely to have gone either way, so
    the smaller count follows Binomial(n, 1/2) with n the discordant pairs.

    Args:
        newly_failing: Pairs that passed before and fail now.
        newly_passing: Pairs that failed before and pass now.

    Returns:
        The p-value in [0, 1]; 1.0 with no discordant pairs.

    Raises:
        ValueError: A count is negative.
    """
    if newly_failing < 0 or newly_passing < 0:
        raise ValueError(f"negative discordant count: {newly_failing}, {newly_passing}")
    discordant = newly_failing + newly_passing
    smaller = min(newly_failing, newly_passing)
    # Each binomial coefficient follows from the one before, so the tail costs one
    # multiply and divide per term instead of a fresh comb() each.
    term = tail = 1
    for k in range(smaller):
        term = term * (discordant - k) // (k + 1)
        tail += term
    return min(1.0, 2 * tail / 2**discordant)


def _min_testable_flips(level: float) -> int:
    """Fewest discordant pairs whose most uneven split has a p-value below ``level``.

    With n pairs all flipped one way, the exact two-sided p-value is ``2 / 2**n``, the
    smallest it can be. Fewer pairs than this can never be significant.
    """
    flips = 1
    while mcnemar_p(newly_failing=flips, newly_passing=0) >= level:
        flips += 1
    return flips


MIN_TESTABLE_FLIPS: Final = _min_testable_flips(SIGNIFICANCE_LEVEL)
"""Fewest flips in total whose p-value can fall below ``SIGNIFICANCE_LEVEL`` (6 at 0.05)."""


@dataclass(frozen=True)
class SharedChange:
    """Change between two runs of a group over the trials both scored on the same input.

    Attributes:
        change_pp: Success rate over the shared trials in the later run minus that in
            the earlier run, in percentage points, or None with no shared trials.
        trials: ``(case_id, trial)`` pairs both runs scored.
        partial: Whether either run scored a trial the other did not, or a scored pair
            was left out by ``exclude_cases``.
        newly_failing: Shared pairs that passed before and fail now, sorted.
        newly_passing: Shared pairs that failed before and pass now, sorted.
    """

    change_pp: float | None
    trials: int
    partial: bool
    newly_failing: tuple[tuple[str, int], ...] = ()
    newly_passing: tuple[tuple[str, int], ...] = ()

    @property
    def flips(self) -> int:
        """Shared pairs that flipped either way."""
        return len(self.newly_failing) + len(self.newly_passing)

    @property
    def testable(self) -> bool:
        """Whether there are enough flips for the p-value to fall below the level."""
        return self.flips >= MIN_TESTABLE_FLIPS

    @cached_property
    def p_value(self) -> float:
        """Exact McNemar p-value of the flip counts."""
        return mcnemar_p(
            newly_failing=len(self.newly_failing), newly_passing=len(self.newly_passing)
        )

    @property
    def significant(self) -> bool:
        """Whether the flips are unlikely under no change, at ``SIGNIFICANCE_LEVEL``."""
        return self.p_value < SIGNIFICANCE_LEVEL


def changed_inputs(*, current: RunSummary, previous: RunSummary) -> frozenset[str]:
    """Cases both runs hold whose input digest differs, so their outcomes do not pair."""
    return frozenset(
        case_id
        for case_id, digest in current.input_digests.items()
        if previous.input_digests.get(case_id, digest) != digest
    )


def shared_change(
    *,
    current: GroupSummary,
    previous: GroupSummary,
    exclude_cases: frozenset[str] = frozenset(),
) -> SharedChange:
    """Change between two runs over the trials both scored, with the pairs that flipped.

    When both runs scored the same pairs, each run's rate is its group's success rate,
    rounded as the page shows it before taking the difference, so the change agrees with
    the rates on the page. Otherwise neither shared rate is shown, so the difference of
    the unrounded rates is rounded once.

    Args:
        current: The group in the later run.
        previous: The same group in the earlier run.
        exclude_cases: Cases to leave out of the shared trials, such as those whose
            input changed between the runs (``changed_inputs``).

    Returns:
        The change, the number of shared trials, whether they fall short of either
        run's scored trials, and the shared pairs that flipped each way.
    """
    now = _passed_by_pair(current)
    before = _passed_by_pair(previous)
    shared = {pair for pair in now.keys() & before.keys() if pair[0] not in exclude_cases}
    partial = len(shared) < len(now) or len(shared) < len(before)
    now_share = _share(sum(now[pair] for pair in shared), len(shared))
    before_share = _share(sum(before[pair] for pair in shared), len(shared))
    if now_share is None or before_share is None:
        return SharedChange(change_pp=None, trials=0, partial=partial)
    if partial:
        change = (now_share - before_share) * PERCENT
    else:
        change = round(now_share * PERCENT, PERCENT_DECIMALS) - round(
            before_share * PERCENT, PERCENT_DECIMALS
        )
    return SharedChange(
        change_pp=round(change, PERCENT_DECIMALS),
        trials=len(shared),
        partial=partial,
        newly_failing=tuple(sorted(pair for pair in shared if before[pair] and not now[pair])),
        newly_passing=tuple(sorted(pair for pair in shared if now[pair] and not before[pair])),
    )


def _passed_by_pair(group: GroupSummary) -> dict[tuple[str, int], bool]:
    """Whether each scored ``(case_id, trial)`` pair of a group passed."""
    return {(case_id, trial): passed for case_id, trial, passed in group.scored_outcomes}


def chronological(summaries: Iterable[RunSummary]) -> list[RunSummary]:
    """Order run summaries oldest first by start time, then run id.

    Args:
        summaries: Summaries of one suite's runs.

    Returns:
        The summaries in run order.

    Raises:
        ValueError: The summaries span more than one suite.
    """
    ordered = sorted(summaries, key=lambda s: (s.manifest.started_at, s.manifest.run_id))
    suites = {summary.manifest.suite for summary in ordered}
    if len(suites) > 1:
        raise ValueError(f"summaries span several suites: {sorted(suites)}")
    return ordered


def _share(part: int, whole: int) -> float | None:
    """Return ``part / whole``, or None when ``whole`` is zero."""
    return part / whole if whole else None


FLAKY_MIN_FLIPS: Final = 2
"""A trial that changed result this many times across consecutive runs is listed as flaky."""


@dataclass(frozen=True)
class TrialFlips:
    """One ``(case_id, trial)`` pair's results across a suite's runs.

    Attributes:
        case_id: The case.
        trial: The trial number.
        flips: Times its result changed between consecutive comparable runs.
        outcomes: Its result in each run, oldest first: True for a pass, False for a
            fail, None when the run did not score it.
    """

    case_id: str
    trial: int
    flips: int
    outcomes: tuple[bool | None, ...]


def flaky_trials(
    runs: Sequence[RunSummary], *, min_flips: int = FLAKY_MIN_FLIPS
) -> tuple[TrialFlips, ...]:
    """Trials whose result changed at least ``min_flips`` times across ``runs``.

    A flip counts between two consecutive runs that both scored the trial, under the
    same scoring rule (``scoring_change``), on the same corpus and input. A trial that flips once has most likely
    changed for good; one that flips back and forth is noise the paired counts carry.

    Args:
        runs: One suite's runs, oldest first.
        min_flips: Fewest flips to list a trial.

    Returns:
        The trials, most flips first, then by case id and trial.
    """
    outcomes = [_passed_by_pair(run.all_cases) for run in runs]
    pairs = sorted(set().union(*(by_pair.keys() for by_pair in outcomes)))
    found = []
    for pair in pairs:
        flips = sum(
            1
            for i in range(1, len(runs))
            if pair in outcomes[i]
            and pair in outcomes[i - 1]
            and outcomes[i][pair] != outcomes[i - 1][pair]
            and _comparable(runs[i], runs[i - 1], case_id=pair[0])
        )
        if flips >= min_flips:
            found.append(
                TrialFlips(
                    case_id=pair[0],
                    trial=pair[1],
                    flips=flips,
                    outcomes=tuple(by_pair.get(pair) for by_pair in outcomes),
                )
            )
    return tuple(sorted(found, key=lambda t: (-t.flips, t.case_id, t.trial)))


def scoring_change(current: RunSummary, previous: RunSummary) -> str | None:
    """Say what changed the rule two runs were scored by, or None when it is the same.

    Runs scored by different headline checks pass trials by different rules, and runs
    whose ``SCORING_ENVIRONMENT_KEYS`` differ, a key one run sets and the other does not
    included, sampled or graded the system differently.

    Returns:
        ``HEADLINE_CHANGED``, or ``"<key> changed"`` for the first key that differs.
    """
    if current.manifest.headline_check != previous.manifest.headline_check:
        return HEADLINE_CHANGED
    for key in SCORING_ENVIRONMENT_KEYS:
        if current.manifest.environment.get(key) != previous.manifest.environment.get(key):
            return f"{key} changed"
    return None


def _comparable(current: RunSummary, previous: RunSummary, *, case_id: str) -> bool:
    """Whether a case's results in two runs pair: same scoring rule, same corpus, same
    input. A corpus change can edit a case's expectations, which no per-case digest shows."""
    return (
        scoring_change(current, previous) is None
        and current.manifest.dataset_digest == previous.manifest.dataset_digest
        and current.input_digests.get(case_id) == previous.input_digests.get(case_id)
    )
