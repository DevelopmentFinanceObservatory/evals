"""Build one static HTML page showing how each suite is doing over time.

Run as ``python -m dfo_evals.page --root runs --out site/index.html``. Each run is
scored by the headline check its manifest names. A suite whose runs name a tier in
their environment (``summary.TIER_KEY``) gets one section per tier, so each run is
compared only with runs that took the same case set. The page holds no generated-at
time, so the same runs always build the same bytes.
"""

import argparse
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape
from itertools import pairwise
from operator import attrgetter
from pathlib import Path
from typing import Final

from dfo_evals.records import RecordSchemaError, iter_runs, read_run
from dfo_evals.summary import (
    EVAL_COMMIT_KEY,
    MIN_TESTABLE_FLIPS,
    PERCENT_DECIMALS,
    SCORING_ENVIRONMENT_KEYS,
    SIGNIFICANCE_LEVEL,
    TIER_KEY,
    GroupSummary,
    RunSummary,
    SharedChange,
    TrialFlips,
    changed_inputs,
    chronological,
    display_percent,
    flaky_trials,
    scoring_change,
    shared_change,
    summarise_run,
)

logger = logging.getLogger(__name__)

PAGE_TITLE: Final = "DFO eval results"
HISTORY_LIMIT: Final = 30
ALL_CASES_LABEL: Final = "All cases"
NO_VALUE: Final = "n/a"
# A change cell with nothing to compare against: a new group or the suite's first run.
NO_PREVIOUS: Final = "new"
# A run note: the previous run scored another corpus (dataset digest). The change is
# still taken, over the cases both runs scored on the same input.
CORPUS_CHANGED: Final = "corpus changed"
# A run note: the previous run tested the same revision, so the change is noise or a
# change outside the code (data, model, corpus).
SAME_REVISION: Final = "same revision as the previous run"
# A run note: the previous run ran the eval from other code, so flips can come from it.
EVAL_CHANGED: Final = "eval code changed"
# A run note: a run names no clean commit of its eval code (none while the other run
# names one, "unknown", or a commit with uncommitted changes), so whether the eval code
# changed is unknown.
EVAL_UNKNOWN: Final = "eval code unknown"
_UNKNOWN_COMMIT: Final = "unknown"
_DIRTY_SUFFIX: Final = "+dirty"
# The heading suffix of a suite's runs that name no tier, beside sections that do.
NO_TIER: Final = "no tier"
# A change cell whose group shares no scored (case_id, trial) pair with the previous run.
NO_SHARED_TRIALS: Final = "no trials scored in both on the same input"
# Follows a change taken over only some of either run's scored trials.
SHARED_TRIALS_PREFIX: Final = "over"
SHARED_TRIAL: Final = "trial"
SHARED_TRIALS: Final = "trials"
UNREADABLE_HEADING: Final = "Unreadable runs"
CHANGED_HEADING: Final = "Changed since the previous run"
FLAKY_HEADING: Final = "Flaky cases"
# The last group of flipped cases: flips no tag row counts, such as an untagged case or
# one whose tags differ between the runs. Plain text, so no tag can be mistaken for it.
NO_TAG_GROUP: Final = "Not counted in any tag row"
P_VALUE_DECIMALS: Final = 3
P_VALUE_FLOOR: Final = 10**-P_VALUE_DECIMALS
P_VALUE_MAX_DECIMALS: Final = 20
# A p cell for a change with fewer flips than any significant result needs, where a
# p-value of 1.000 would read as a verdict rather than a lack of evidence.
TOO_FEW_FLIPS: Final = "too few flips"
PASS_MARK: Final = "P"
FAIL_MARK: Final = "F"
UNSCORED_MARK: Final = "\N{MIDDLE DOT}"
MINUS_SIGN: Final = "\N{MINUS SIGN}"
RANGE_SEPARATOR: Final = "\N{EN DASH}"
DISTRIBUTION_SEPARATOR: Final = " \N{MIDDLE DOT} "
# Run, start time and revision are text; the rest of the history columns are numbers,
# except the notes column at the end.
_HISTORY_TEXT_COLUMNS: Final = 3
_CHANGE_HEADERS: Final = ("Newly failing", "Newly passing", "p")
_SCORING_KEYS_TEXT: Final = " and ".join(SCORING_ENVIRONMENT_KEYS)
_NUM_CLASS: Final = ' class="num"'

_CSS: Final = """
:root {
  --bg: #ffffff;
  --fg: #1a1a1a;
  --muted: #5c5c5c;
  --rule: #d6d6d6;
  --head-bg: #f2f2f2;
  --up: #1b6e3a;
  --down: #a3261b;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #121212;
    --fg: #ececec;
    --muted: #a8a8a8;
    --rule: #3a3a3a;
    --head-bg: #1f1f1f;
    --up: #6fd08f;
    --down: #ff8a80;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0 auto;
  max-width: 64rem;
  padding: 1rem;
  background: var(--bg);
  color: var(--fg);
  font: 16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
}
h1 { font-size: 1.5rem; margin: 0 0 1rem; }
h2 { font-size: 1.25rem; margin: 2rem 0 0.5rem; }
p { margin: 0.25rem 0; }
.meta, .note, footer { color: var(--muted); font-size: 0.875rem; }
.table-wrap { overflow-x: auto; margin: 0.75rem 0; }
table { border-collapse: collapse; min-width: 100%; }
caption { text-align: left; font-weight: 600; padding: 0.25rem 0; }
th, td { padding: 0.375rem 0.625rem; border-bottom: 1px solid var(--rule); text-align: left;
  white-space: nowrap; }
thead th { background: var(--head-bg); }
.num { text-align: right; font-variant-numeric: tabular-nums; }
ul.cases { margin: 0.25rem 0 0.5rem; padding-left: 1.25rem; }
ul.cases li { overflow-wrap: anywhere; }
details.flips { margin: 0.125rem 0; }
details.flips > summary { cursor: pointer; }
h3 { font-size: 1rem; margin: 1rem 0 0.25rem; }
.up { color: var(--up); }
.down { color: var(--down); }
code { font-size: 0.9em; }
footer { margin-top: 2rem; border-top: 1px solid var(--rule); padding-top: 0.5rem; }
"""


@dataclass(frozen=True)
class Page:
    """A built results page and the runs it left out, as ``<suite>/<run_id>``."""

    html: str
    unreadable: tuple[str, ...]


def build_page(*, root: Path) -> Page:
    """Build the results page from every run under a root.

    Args:
        root: Directory holding ``<suite>/<run_id>/`` run records.

    A run that fails to read, such as one of a newer schema version or one whose results
    file is missing or cannot be opened, is left out and listed at the end of the page, so one bad run leaves
    every other run on the page. The log names it by suite and run directory only, since
    a validation error can quote record contents. Callers report a page that left runs
    out as a failure once it is written.

    Returns:
        One self-contained HTML document and the runs it left out.

    Raises:
        ValueError: The root holds no readable runs.
        FileNotFoundError: The root does not exist.
    """
    by_suite: defaultdict[tuple[str, str], list[RunSummary]] = defaultdict(list)
    unreadable: list[str] = []
    for run_dir in iter_runs(root=root):
        try:
            run = read_run(run_dir)
        except (RecordSchemaError, OSError) as error:
            name = f"{run_dir.parent.name}/{run_dir.name}"
            logger.warning("left out unreadable run %s (%s)", name, type(error).__name__)
            unreadable.append(name)
            continue
        tier = run.manifest.environment.get(TIER_KEY, "")
        by_suite[run.manifest.suite, tier].append(summarise_run(run=run))
    if not by_suite:
        raise ValueError(f"no readable runs under {root}; unreadable: {unreadable}")
    logger.info(
        "read %d runs across %d suites",
        sum(len(runs) for runs in by_suite.values()),
        len({suite for suite, _ in by_suite}),
    )

    tiered = {suite for suite, tier in by_suite if tier}
    # A suite's tiers in order, then its runs that name none, which stop once it names tiers.
    sections = [
        _suite_section(
            suite=suite,
            tier=tier,
            runs=chronological(by_suite[suite, tier]),
            beside_tiers=suite in tiered,
        )
        for suite, tier in sorted(by_suite, key=lambda key: (key[0], not key[1], key[1]))
    ]
    if unreadable:
        sections.append(_unreadable_section(unreadable))
    return Page(html=_document("\n".join(sections)), unreadable=tuple(unreadable))


def _unreadable_section(names: Sequence[str]) -> str:
    """List the runs left out because they failed to read."""
    items = "".join(f"<li><code>{escape(name)}</code></li>" for name in names)
    return (
        "<section>"
        f"<h2>{escape(UNREADABLE_HEADING)}</h2>"
        '<p class="note">These runs failed to read with this version of dfo-evals and are '
        "left out of the tables above.</p>"
        f"<ul>{items}</ul>"
        "</section>"
    )


def format_rate(rate: float | None) -> str:
    """Format a share as a percentage with one decimal, or "n/a" when None."""
    percent = display_percent(rate)
    if percent is None:
        return NO_VALUE
    return f"{percent:.{PERCENT_DECIMALS}f}%"


def format_change(change_pp: float | None) -> str:
    """Format a change in percentage points with an explicit sign and a real minus.

    Returns "n/a" when the change is None because a rate is missing.
    """
    if change_pp is None:
        return NO_VALUE
    rounded = round(change_pp, PERCENT_DECIMALS)
    magnitude = f"{abs(rounded):.{PERCENT_DECIMALS}f} pp"
    if rounded > 0:
        return f"+{magnitude}"
    if rounded < 0:
        return f"{MINUS_SIGN}{magnitude}"
    return magnitude


def format_time(moment: datetime) -> str:
    """Format a timestamp as ISO 8601 in UTC, to the minute."""
    return moment.astimezone(UTC).isoformat(timespec="minutes")


def _suite_section(*, suite: str, tier: str, runs: Sequence[RunSummary], beside_tiers: bool) -> str:
    """Render one suite's runs of one tier, or its runs that name none when ``tier`` is
    empty, headed as such when ``beside_tiers``: latest run, group table and history."""
    section_id = _suite_id(suite, tier)
    heading = suite
    if tier:
        heading = f"{suite} ({tier} tier)"
    elif beside_tiers:
        heading = f"{suite} ({NO_TIER})"
    latest = runs[-1]
    previous = runs[-2] if len(runs) > 1 else None
    manifest = latest.manifest
    headline_check = manifest.headline_check
    scoring = (
        f"the headline check <code>{escape(headline_check)}</code> passes"
        if headline_check is not None
        else "no check fails and at least one passes"
    )
    return "\n".join(
        (
            f'<section aria-labelledby="{section_id}">',
            f'<h2 id="{section_id}">{escape(heading)}</h2>',
            '<p class="meta">Latest run <code>'
            f"{escape(manifest.run_id)}</code>, started {escape(format_time(manifest.started_at))}"
            f", revision <code>{escape(manifest.revision)}</code>"
            f"{_meta_notes(latest, previous)}.</p>",
            f'<p class="note">In the latest run a trial passes when {scoring}. Excluded trials are grader, '
            "infra or reference faults and do not count towards scores.</p>",
            _groups_table(suite=heading, latest=latest, previous=previous),
            _changed_section(latest=latest, previous=previous),
            _history_table(suite=heading, runs=runs),
            _flaky_section(runs=runs[-HISTORY_LIMIT:]),
            "</section>",
        )
    )


def _groups_table(*, suite: str, latest: RunSummary, previous: RunSummary | None) -> str:
    """Render the latest run's scores per group, with change since the previous run.

    Per-case columns appear for multi-trial suites only; with one trial per case they
    repeat the success rate.
    """
    headers = ["Group", "Scored trials", "Success rate", "Change since previous run"]
    headers += _CHANGE_HEADERS
    if latest.multi_trial:
        headers += [
            "Cases passing every trial",
            f"Cases by passing trials (0{RANGE_SEPARATOR}{latest.trials_per_case})",
        ]
    headers.append("Excluded trials")

    incomparable = _incomparable(latest, previous)
    exclude = changed_inputs(current=latest, previous=previous) if previous else frozenset()
    corpus_changed = _corpus_changed(latest, previous)
    rows: list[tuple[str, GroupSummary, GroupSummary | None]] = [
        (ALL_CASES_LABEL, latest.all_cases, previous.all_cases if previous else None)
    ]
    rows.extend(
        (tag, group, previous.by_tag.get(tag) if previous else None)
        for tag, group in latest.by_tag.items()
    )

    body = []
    for label, group, before in rows:
        cells = [
            _num(str(group.scored_trials)),
            _num(format_rate(group.success_rate)),
            *_change_cells(
                current=group,
                previous=before,
                incomparable=incomparable,
                exclude=exclude,
                corpus_changed=corpus_changed,
            ),
        ]
        if latest.multi_trial:
            cells += [
                _num(f"{group.cases_passing_all} of {group.cases_fully_scored}"),
                _num(_format_distribution(group.pass_distribution)),
                _num(_format_excluded(group)),
            ]
        else:
            cells.append(_num(str(group.excluded_trials)))
        body.append(f'<tr><th scope="row">{escape(label)}</th>{"".join(cells)}</tr>')
    return _table(caption=f"Latest run of {suite} by group", headers=headers, rows=body)


def _history_table(*, suite: str, runs: Sequence[RunSummary]) -> str:
    """Render the last runs, newest first, with all-cases success rate and change."""
    previous_runs: list[RunSummary | None] = [None, *runs[:-1]]
    recent = list(zip(runs, previous_runs, strict=True))[-HISTORY_LIMIT:]
    body = [
        f'<tr><th scope="row"><code>{escape(run.manifest.run_id)}</code></th>'
        f"<td>{escape(format_time(run.manifest.started_at))}</td>"
        f"<td><code>{escape(run.manifest.revision)}</code></td>"
        f"{_num(format_rate(run.all_cases.success_rate))}"
        + "".join(
            _change_cells(
                current=run.all_cases,
                previous=before.all_cases if before else None,
                incomparable=_incomparable(run, before),
                exclude=changed_inputs(current=run, previous=before) if before else frozenset(),
                corpus_changed=_corpus_changed(run, before),
            )
        )
        + f"<td>{escape('; '.join(_run_notes(run, before)))}</td>"
        + "</tr>"
        for run, before in reversed(recent)
    ]
    shown = f"last {len(recent)} runs" if len(recent) > 1 else "1 run"
    return _table(
        caption=f"History of {suite}, {shown}, newest first",
        headers=[
            "Run",
            "Started (UTC)",
            "Revision",
            "Success rate",
            "Change",
            *_CHANGE_HEADERS,
            "Notes",
        ],
        rows=body,
        text_columns=_HISTORY_TEXT_COLUMNS,
        trailing_text_columns=1,
    )


def _run_notes(run: RunSummary, previous: RunSummary | None) -> list[str]:
    """Say what besides the system differs from the previous run: corpus or revision."""
    if previous is None:
        return []
    notes = []
    if _corpus_changed(run, previous):
        now, before = run.input_digests.keys(), previous.input_digests.keys()
        changed = changed_inputs(current=run, previous=previous)
        notes.append(
            f"{CORPUS_CHANGED}: {len(now - before)} added, {len(before - now)} removed, "
            f"{len(changed)} with a new input"
        )
    eval_note = _eval_note(
        run.manifest.environment.get(EVAL_COMMIT_KEY),
        previous.manifest.environment.get(EVAL_COMMIT_KEY),
    )
    if eval_note:
        notes.append(eval_note)
    if run.manifest.revision == previous.manifest.revision:
        notes.append(SAME_REVISION)
    return notes


def _eval_note(now: str | None, before: str | None) -> str | None:
    """Note a change of eval code between two runs' commits: unknown when either names no
    clean commit (none, ``"unknown"`` or uncommitted changes) and the other names one,
    changed when two clean commits differ, and None when they match or neither run
    records one."""
    if now is None and before is None:
        return None
    if not (_clean_commit(now) and _clean_commit(before)):
        return EVAL_UNKNOWN
    return EVAL_CHANGED if now != before else None


def _clean_commit(commit: str | None) -> bool:
    """Whether a run's eval commit names one commit with no uncommitted changes."""
    return commit is not None and commit != _UNKNOWN_COMMIT and not commit.endswith(_DIRTY_SUFFIX)


def _corpus_changed(run: RunSummary, previous: RunSummary | None) -> bool:
    """Whether the previous run scored another corpus (dataset digest)."""
    return previous is not None and run.manifest.dataset_digest != previous.manifest.dataset_digest


def _meta_notes(run: RunSummary, previous: RunSummary | None) -> str:
    """The run notes as a clause for the latest-run line, or empty."""
    notes = _run_notes(run, previous)
    return f" ({escape('; '.join(notes))})" if notes else ""


def _changed_section(*, latest: RunSummary, previous: RunSummary | None) -> str:
    """List the cases whose result flipped since the previous run, each way."""
    if previous is None or _incomparable(latest, previous) is not None:
        return ""
    exclude = changed_inputs(current=latest, previous=previous)
    change = shared_change(
        current=latest.all_cases, previous=previous.all_cases, exclude_cases=exclude
    )
    since = f"<code>{escape(previous.manifest.run_id)}</code>"
    if change.trials == 0:
        return f'<p class="note">No trials scored in both runs on the same input, so none compare with {since}.</p>'
    if not change.newly_failing and not change.newly_passing:
        return f'<p class="note">No case changed result since {since}.</p>'
    if not change.testable:
        verdict = f"too few flips to tell from run-to-run noise; it takes {MIN_TESTABLE_FLIPS}"
    elif _corpus_changed(latest, previous):
        verdict = f"{format_p_clause(change.p_value)}, but"
    elif change.significant:
        verdict = f"{format_p_clause(change.p_value)}, more than the run-to-run noise"
    else:
        verdict = f"{format_p_clause(change.p_value)}, within the run-to-run noise"
    if _corpus_changed(latest, previous):
        # Holds however many flips there are: no digest shows edited expectations.
        joiner = " " if change.testable else "; "
        verdict += f"{joiner}the corpus changed, so expectations may differ and the flips need not be the system"
    parts = [
        f"<h3>{escape(CHANGED_HEADING)}</h3>",
        f'<p class="note">Against {since}, '
        f"{len(change.newly_failing)} trials went from pass to fail and "
        f"{len(change.newly_passing)} from fail to pass ({escape(verdict)}).</p>",
    ]
    tag_changes = {
        tag: shared_change(current=group, previous=previous.by_tag[tag], exclude_cases=exclude)
        for tag, group in latest.by_tag.items()
        if tag in previous.by_tag
    }
    for title, pairs, flips_of in (
        ("Newly failing", change.newly_failing, attrgetter("newly_failing")),
        ("Newly passing", change.newly_passing, attrgetter("newly_passing")),
    ):
        if not pairs:
            continue
        by_tag = sorted(
            ((tag, flips_of(c)) for tag, c in tag_changes.items() if flips_of(c)),
            key=lambda item: (-len(item[1]), item[0]),
        )
        counted = {pair for _, grouped in by_tag for pair in grouped}
        parts.append(f"<p>{escape(title)} ({len(pairs)})</p>")
        parts.extend(
            _flips_group(run=latest, heading=f"<code>{escape(tag)}</code>", pairs=grouped)
            for tag, grouped in by_tag
        )
        if rest := [pair for pair in pairs if pair not in counted]:
            parts.append(_flips_group(run=latest, heading=escape(NO_TAG_GROUP), pairs=rest))
    return "\n".join(parts)


def _flips_group(*, run: RunSummary, heading: str, pairs: Sequence[tuple[str, int]]) -> str:
    """Render flipped pairs as a collapsed list under an HTML ``heading`` and their count.

    Each tag's group holds the flips its row in the group table counts, so the counts
    agree. A case with several tags appears under each.
    """
    items = "".join(f"<li>{_case_id_label(run, case_id, trial)}</li>" for case_id, trial in pairs)
    return (
        f'<details class="flips"><summary>{heading} ({len(pairs)})</summary>'
        f'<ul class="cases">{items}</ul></details>'
    )


def _case_id_label(run: RunSummary, case_id: str, trial: int) -> str:
    """Render a case id, with its trial in a multi-trial run."""
    label = f"<code>{escape(case_id)}</code>"
    return f"{label} trial {trial}" if run.multi_trial else label


def _case_label(run: RunSummary, case_id: str, trial: int) -> str:
    """Render a case id, its trial in a multi-trial run, and its tags."""
    label = _case_id_label(run, case_id, trial)
    tags = run.tags.get(case_id, ())
    if tags:
        label += f' <span class="note">{escape(", ".join(tags))}</span>'
    return label


def _flaky_section(*, runs: Sequence[RunSummary]) -> str:
    """List trials that changed result more than once across the shown runs."""
    flaky = flaky_trials(runs)
    shown = f"the last {len(runs)} runs" if len(runs) > 1 else "1 run"
    if len(runs) > 1 and all(
        scoring_change(run, before) is not None for before, run in pairwise(runs)
    ):
        return (
            f'<p class="note">No two consecutive runs in {shown} were scored by the same '
            "rule, so no flips are counted.</p>"
        )
    if not flaky:
        return f'<p class="note">No case changed result more than once in {shown}.</p>'
    latest = runs[-1]
    body = [
        f'<tr><th scope="row">{_case_label(latest, item.case_id, item.trial)}</th>'
        f"{_num(str(item.flips))}"
        f"<td><code>{escape(_format_outcomes(item))}</code></td></tr>"
        for item in flaky
    ]
    return _table(
        caption=f"{FLAKY_HEADING}: changed result more than once in {shown}",
        headers=["Case", "Flips", "Results, oldest first"],
        rows=body,
        trailing_text_columns=1,
    )


def _format_outcomes(item: TrialFlips) -> str:
    """Render a trial's results as P, F, or a dot for a run that did not score it."""
    marks = {True: PASS_MARK, False: FAIL_MARK, None: UNSCORED_MARK}
    return "".join(marks[outcome] for outcome in item.outcomes)


def format_p(p_value: float) -> str:
    """Format a p-value to three decimals, or as below the floor.

    A value that would round onto ``SIGNIFICANCE_LEVEL`` gets more decimals, so the
    shown value always falls on the same side of it as the colour.
    """
    if p_value < P_VALUE_FLOOR:
        return f"<{P_VALUE_FLOOR:.{P_VALUE_DECIMALS}f}"
    decimals = P_VALUE_DECIMALS
    # A p equal to the level is not significant and reads as the level itself. Any other
    # float leaves it within 17 significant digits, so the cap is never what stops it.
    if p_value != SIGNIFICANCE_LEVEL:
        while decimals < P_VALUE_MAX_DECIMALS and round(p_value, decimals) == SIGNIFICANCE_LEVEL:
            decimals += 1
    return f"{p_value:.{decimals}f}"


def format_p_clause(p_value: float) -> str:
    """Render a p-value as a clause: ``p = 0.031``, or ``p < 0.001`` below the floor."""
    text = format_p(p_value)
    return f"p < {text[1:]}" if text.startswith("<") else f"p = {text}"


def _table(
    *,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[str],
    text_columns: int = 1,
    trailing_text_columns: int = 0,
) -> str:
    """Render a table in a scrolling wrapper.

    The first ``text_columns`` and the last ``trailing_text_columns`` headers are text;
    the rest are numeric.
    """
    numeric_end = len(headers) - trailing_text_columns
    head = "".join(
        f'<th scope="col"{_NUM_CLASS if text_columns <= index < numeric_end else ""}>'
        f"{escape(header)}</th>"
        for index, header in enumerate(headers)
    )
    return (
        f'<div class="table-wrap" role="region" tabindex="0" aria-label="{escape(caption)}">'
        f"<table><caption>{escape(caption)}</caption>"
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _num(text: str) -> str:
    """Render a right-aligned numeric cell."""
    return f'<td class="num">{escape(text)}</td>'


def _incomparable(run: RunSummary, previous: RunSummary | None) -> str | None:
    """Say why a run's rates cannot be compared with the run before it, or None.

    Runs scored by another rule (``summary.scoring_change``) are not compared. A change of
    corpus is no reason: the change is taken over the cases both runs scored on the same
    input, and the run notes name the corpus change.
    """
    if previous is None:
        return None
    return scoring_change(run, previous)


def _change_cells(
    *,
    current: GroupSummary,
    previous: GroupSummary | None,
    incomparable: str | None,
    exclude: frozenset[str],
    corpus_changed: bool,
) -> list[str]:
    """Render the change, newly failing, newly passing and p cells.

    A change against a run it cannot be compared with shows the reason. Otherwise the
    change is taken over the ``(case_id, trial)`` pairs both runs of the group scored on
    the same input. When those fall short of either run's scored trials, the change cell
    names how many trials it compares, or shows ``NO_SHARED_TRIALS`` when there are none.
    Colour backs up the sign, never replaces it, and marks only a change whose McNemar
    p-value is below ``SIGNIFICANCE_LEVEL`` between runs of one corpus. The record has no
    digest of a case's expectations, so after a corpus change flips can come from edited
    expectations, and the change stays uncoloured.
    """
    blank = [_num(NO_VALUE)] * len(_CHANGE_HEADERS)
    if previous is None:
        return [_num(NO_PREVIOUS), *blank]
    if incomparable is not None:
        return [_num(incomparable), *blank]
    change = shared_change(current=current, previous=previous, exclude_cases=exclude)
    if change.trials == 0:
        return [_num(NO_SHARED_TRIALS if change.partial else NO_VALUE), *blank]
    return [
        _change_text_cell(change, colour=change.significant and not corpus_changed),
        _num(str(len(change.newly_failing))),
        _num(str(len(change.newly_passing))),
        _num(format_p(change.p_value) if change.testable else TOO_FEW_FLIPS),
    ]


def _change_text_cell(change: SharedChange, *, colour: bool) -> str:
    """Render the change in percentage points, coloured by its sign when ``colour``."""
    text = format_change(change.change_pp)
    if change.partial:
        noun = SHARED_TRIAL if change.trials == 1 else SHARED_TRIALS
        text = f"{text} {SHARED_TRIALS_PREFIX} {change.trials} {noun}"
    if colour and text.startswith("+"):
        return f'<td class="num up">{escape(text)}</td>'
    if colour and text.startswith(MINUS_SIGN):
        return f'<td class="num down">{escape(text)}</td>'
    return _num(text)


def _format_excluded(group: GroupSummary) -> str:
    """Render excluded trials with the cases they fall in, as ``k in n cases``."""
    noun = "case" if group.cases_with_excluded_trial == 1 else "cases"
    return f"{group.excluded_trials} in {group.cases_with_excluded_trial} {noun}"


def _format_distribution(distribution: tuple[int, ...] | None) -> str:
    """Render a pass-count distribution as ``0: a · 1: b · ...``."""
    if distribution is None:
        return NO_VALUE
    return DISTRIBUTION_SEPARATOR.join(
        f"{passes}: {cases}" for passes, cases in enumerate(distribution)
    )


def _suite_id(suite: str, tier: str) -> str:
    """Return the element id for a suite and tier heading.

    Suite names are safe directory names, which never hold ``~``, so ``~`` parts a suite
    from its tier. A tier is any text: each character outside ``[A-Za-z0-9-]``, ``_``
    included, becomes ``_<hex code point>_``, so different tiers give different ids.
    """
    if not tier:
        return escape(f"suite-{suite}")
    safe = "".join(
        char if char.isascii() and (char.isalnum() or char == "-") else f"_{ord(char):x}_"
        for char in tier
    )
    return escape(f"suite-{suite}~tier-{safe}")


def _document(body: str) -> str:
    """Wrap section markup in a complete HTML document."""
    return "\n".join(
        (
            "<!DOCTYPE html>",
            '<html lang="en-GB">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{escape(PAGE_TITLE)}</title>",
            f"<style>{_CSS}</style>",
            "</head>",
            "<body>",
            "<main>",
            f"<h1>{escape(PAGE_TITLE)}</h1>",
            body,
            "</main>",
            "<footer><p>Success rate is passes over scored trials. Change is in percentage "
            "points against the previous run of the same suite and tier, shown only when both "
            f"runs used the same headline check and the same {_SCORING_KEYS_TEXT} values; a "
            "value one run records and the other does not counts as a change. A note says when "
            f"the eval code changed ({EVAL_COMMIT_KEY}), or when either run names no clean "
            "commit of it, and the change is still taken. It compares the trials both runs scored on the same input, "
            "and says how many trials that is when either run scored others. Newly failing and "
            "newly passing count those trials that flipped each way, and p is the exact McNemar "
            "p-value of the two counts: the chance of a split at least this uneven if nothing "
            f"changed. Below {MIN_TESTABLE_FLIPS} flips in total p cannot fall below "
            f'{SIGNIFICANCE_LEVEL}, so the p column reads "{TOO_FEW_FLIPS}": that is a lack '
            "of evidence either way, not a verdict of no change. A change is coloured only when "
            f"p is below {SIGNIFICANCE_LEVEL} and the corpus is "
            "unchanged, since the record holds no digest of a case's expectations. A few "
            "flips each way between runs is normal noise; flaky cases are those that flipped "
            "more than once in the runs shown, counting only flips between consecutive runs with the same "
            "scoring rule, the same corpus and the same input for the case. "
            "Tags can overlap, so group rows need not add up to All cases.</p></footer>",
            "</body>",
            "</html>",
            "",
        )
    )


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="dfo-evals-page", description="Build the DFO eval results page."
    )
    parser.add_argument("--root", type=Path, required=True, help="directory of run records")
    parser.add_argument("--out", type=Path, required=True, help="HTML file to write")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Build the page and write it to ``--out``.

    Args:
        argv: Command-line arguments, or None for ``sys.argv``.

    Returns:
        Process exit code: 0 on success, 1 when the page left out unreadable runs.

    Raises:
        ValueError: The root holds no runs.
        FileNotFoundError: The root does not exist.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parser().parse_args(argv)
    page = build_page(root=args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(page.html)
    logger.info("wrote %s", args.out)
    if page.unreadable:
        logger.error("the page left out unreadable runs: %s", ", ".join(page.unreadable))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
