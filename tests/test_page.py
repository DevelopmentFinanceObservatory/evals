"""Tests for the static results page."""

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dfo_evals import page as page_module
from dfo_evals.page import (
    CHANGED_HEADING,
    CORPUS_CHANGED,
    EVAL_CHANGED,
    EVAL_UNKNOWN,
    FLAKY_HEADING,
    HISTORY_LIMIT,
    MINUS_SIGN,
    NO_PREVIOUS,
    NO_SHARED_TRIALS,
    NO_TAG_GROUP,
    RANGE_SEPARATOR,
    SAME_REVISION,
    TOO_FEW_FLIPS,
    UNREADABLE_HEADING,
    build_page,
    main,
)
from dfo_evals.records import (
    CaseResult,
    CheckResult,
    FaultClass,
    Run,
    RunManifest,
    Verdict,
    write_run,
)
from dfo_evals.summary import HEADLINE_CHANGED

STARTED_AT = datetime(2026, 11, 1, 2, 0, tzinfo=UTC)
HEADLINES = {"apis-search": "answer"}
DAC = "corpus/dac.yaml"
IMF = "corpus/imf.yaml"


def make_case(
    *,
    case_id: str,
    passed: bool | None,
    tags: tuple[str, ...],
    trial: int = 1,
    check: str = "answer",
    input_digest: str = "sha256:input",
) -> CaseResult:
    """Make a trial; ``passed=None`` makes an infra-excluded trial."""
    verdict = Verdict.PASS if passed else Verdict.FAIL
    return CaseResult(
        case_id=case_id,
        trial=trial,
        input_digest=input_digest,
        checks=(CheckResult(name=check, verdict=verdict),),
        fault=FaultClass.INFRA if passed is None else None,
        duration_s=1.0,
        cost_usd=None,
        tags=tags,
    )


def save_run(
    root: Path,
    *,
    day: int,
    passes: dict[str, list[bool | None]],
    suite: str = "apis-search",
    dataset_digest: str = "sha256:dataset",
    headline_check: str | None = None,
    environment: dict[str, str] | None = None,
) -> None:
    """Write a run on day ``day`` with one case per entry in ``passes[tag]``.

    The headline check defaults to the suite's entry in ``HEADLINES``.
    """
    results = tuple(
        make_case(
            case_id=f"{tag}-{index}", passed=passed, tags=(tag,), check=headline_check or "answer"
        )
        for tag, outcomes in passes.items()
        for index, passed in enumerate(outcomes)
    )
    save_results(
        root,
        day=day,
        results=results,
        suite=suite,
        dataset_digest=dataset_digest,
        headline_check=headline_check,
        environment=environment,
    )


def save_results(
    root: Path,
    *,
    day: int,
    results: tuple[CaseResult, ...],
    suite: str = "apis-search",
    dataset_digest: str = "sha256:dataset",
    headline_check: str | None = None,
    revision: str | None = None,
    environment: dict[str, str] | None = None,
) -> None:
    """Write a run of ``results`` on day ``day``, at revision ``rev<day>`` by default."""
    manifest = RunManifest(
        suite=suite,
        run_id=f"night-{day:03d}",
        started_at=STARTED_AT + timedelta(days=day),
        finished_at=None,
        revision=revision or f"rev{day}",
        environment=environment or {},
        dataset_digest=dataset_digest,
        headline_check=headline_check or HEADLINES.get(suite),
    )
    write_run(root=root, run=Run(manifest=manifest, results=results))


def group_row(page: str, label: str) -> list[str]:
    """Return the cell texts of the first table row headed ``label``."""
    match = re.search(rf'<tr><th scope="row">{re.escape(label)}</th>(.*?)</tr>', page)
    assert match, f"no row for {label}"
    return re.findall(r"<td[^>]*>(.*?)</td>", match.group(1))


@pytest.fixture
def two_runs(tmp_path: Path) -> Path:
    save_run(tmp_path, day=1, passes={DAC: [True, False, False, False], IMF: [True, True]})
    save_run(tmp_path, day=2, passes={DAC: [True, True, False, False], IMF: [True, False]})
    return tmp_path


def test_the_group_table_lists_all_cases_first_then_tags_sorted(two_runs: Path) -> None:
    page = build_page(root=two_runs).html

    positions = [page.index(f'<th scope="row">{label}</th>') for label in ("All cases", DAC, IMF)]
    assert positions == sorted(positions)


def test_group_rows_show_rates_and_signed_change(two_runs: Path) -> None:
    page = build_page(root=two_runs).html

    assert group_row(page, "All cases") == ["6", "50.0%", "0.0 pp", "1", "1", TOO_FEW_FLIPS, "0"]
    assert group_row(page, DAC) == ["4", "50.0%", "+25.0 pp", "0", "1", TOO_FEW_FLIPS, "0"]
    assert group_row(page, IMF) == [
        "2",
        "50.0%",
        f"{MINUS_SIGN}50.0 pp",
        "1",
        "0",
        TOO_FEW_FLIPS,
        "0",
    ]
    # One flip each way is noise, so no change is coloured.
    assert 'class="num up"' not in page
    assert 'class="num down"' not in page
    assert "Cases passing every trial" not in page


def test_a_group_new_in_the_latest_run_is_marked_new(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True]})
    save_run(tmp_path, day=2, passes={DAC: [True], IMF: [False]})

    page = build_page(root=tmp_path).html

    assert group_row(page, IMF)[2] == NO_PREVIOUS


def test_a_group_with_no_scored_trials_shows_n_a(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [None]})
    save_run(tmp_path, day=2, passes={DAC: [None]})

    page = build_page(root=tmp_path).html

    first = re.search(r"night-001</code></th>(.*?)</tr>", page)
    second = re.search(r"night-002</code></th>(.*?)</tr>", page)
    assert first
    assert second
    assert re.findall(r"<td[^>]*>(.*?)</td>", first.group(1))[2:4] == ["n/a", NO_PREVIOUS]
    assert re.findall(r"<td[^>]*>(.*?)</td>", second.group(1))[2:4] == ["n/a", "n/a"]


def test_a_change_of_corpus_keeps_the_change_over_cases_on_the_same_input(
    tmp_path: Path,
) -> None:
    save_results(
        tmp_path,
        day=1,
        results=(
            make_case(case_id="kept", passed=True, tags=(DAC,)),
            make_case(case_id="edited", passed=True, tags=(DAC,)),
            make_case(case_id="dropped", passed=False, tags=(DAC,)),
        ),
    )
    save_results(
        tmp_path,
        day=2,
        results=(
            make_case(case_id="kept", passed=False, tags=(DAC,)),
            make_case(case_id="edited", passed=False, tags=(DAC,), input_digest="sha256:new"),
            make_case(case_id="added", passed=True, tags=(DAC,)),
        ),
        dataset_digest="sha256:other",
    )

    page = build_page(root=tmp_path).html

    # Only "kept" pairs: "edited" has a new input, "dropped" and "added" are in one run each.
    assert group_row(page, "All cases")[2:6] == [
        f"{MINUS_SIGN}100.0 pp over 1 trial",
        "1",
        "0",
        TOO_FEW_FLIPS,
    ]
    note = f"{CORPUS_CHANGED}: 1 added, 1 removed, 1 with a new input"
    assert history_row(page, "night-002")[-1] == note
    assert f"({note})." in page


def test_history_is_newest_first_and_capped(tmp_path: Path) -> None:
    for day in range(HISTORY_LIMIT + 2):
        save_run(tmp_path, day=day, passes={DAC: [day % 2 == 0]})

    page = build_page(root=tmp_path).html

    assert f"last {HISTORY_LIMIT} runs, newest first" in page
    history = page[page.index("History of") :]
    run_ids = re.findall(r"(night-\d{3})</code></th>", history)
    assert run_ids == [f"night-{day:03d}" for day in reversed(range(2, HISTORY_LIMIT + 2))]
    # The oldest shown run still has a change, computed against a run not shown.
    oldest_row = history[history.index("night-002") :]
    assert "+100.0 pp" in oldest_row.split("</tr>")[0]


def test_hostile_tags_are_escaped(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={"<script>alert(1)</script>": [True]})

    page = build_page(root=tmp_path).html

    assert "<script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page


def test_the_page_is_deterministic(two_runs: Path) -> None:
    assert build_page(root=two_runs).html == build_page(root=two_runs).html


def test_the_page_is_a_self_contained_document(two_runs: Path) -> None:
    page = build_page(root=two_runs).html

    assert '<html lang="en-GB">' in page
    assert "<title>DFO eval results</title>" in page
    assert '<meta name="viewport"' in page
    assert "<script" not in page
    assert "http" not in page
    assert "Latest run <code>night-002</code>, started 2026-11-03T02:00+00:00" in page
    assert "History of apis-search, last 2 runs, newest first" in page
    assert "Tags can overlap, so group rows need not add up to All cases." in page


def test_a_single_run_history_says_one_run(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True]})

    page = build_page(root=tmp_path).html

    assert "History of apis-search, 1 run, newest first" in page


def test_the_scoring_note_names_the_headline_check_or_every_check(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True]})
    save_run(tmp_path, day=1, passes={DAC: [True]}, suite="ai-chat")

    page = build_page(root=tmp_path).html

    assert "headline check <code>answer</code> passes" in page
    assert "In the latest run a trial passes when no check fails and at least one passes" in page
    assert page.index("ai-chat") < page.index("apis-search")


def test_a_multi_trial_suite_shows_cases_by_passing_trials(tmp_path: Path) -> None:
    results = tuple(
        make_case(case_id=case_id, passed=passed, tags=(DAC,), trial=trial)
        for case_id, outcomes in {
            "a": (True, True, True),
            "b": (True, False, False),
            "c": (True, True, None),
        }.items()
        for trial, passed in enumerate(outcomes, start=1)
    )
    manifest = RunManifest(
        suite="ai-chat",
        run_id="night-001",
        started_at=STARTED_AT,
        finished_at=None,
        revision="rev1",
        environment={},
        dataset_digest="sha256:dataset",
        headline_check="answer",
    )
    write_run(root=tmp_path, run=Run(manifest=manifest, results=results))

    page = build_page(root=tmp_path).html

    assert f"Cases by passing trials (0{RANGE_SEPARATOR}3)" in page
    assert group_row(page, "All cases") == [
        "8",
        "75.0%",
        NO_PREVIOUS,
        "n/a",
        "n/a",
        "n/a",
        "1 of 2",
        "0: 0 \N{MIDDLE DOT} 1: 1 \N{MIDDLE DOT} 2: 0 \N{MIDDLE DOT} 3: 1",
        "1 in 1 case",
    ]


def test_the_cli_writes_the_page(two_runs: Path, tmp_path: Path) -> None:
    out = tmp_path / "site" / "index.html"

    code = main(["--root", str(two_runs), "--out", str(out)])

    assert code == 0
    assert out.read_text(encoding="utf-8") == build_page(root=two_runs).html


def test_the_cli_errors_on_an_empty_root(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()

    with pytest.raises(ValueError, match="no readable runs"):
        main(["--root", str(root), "--out", str(tmp_path / "index.html")])


def test_a_change_of_headline_check_is_marked_and_each_run_keeps_its_own(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True, False]})
    save_run(tmp_path, day=2, passes={DAC: [True, False]}, headline_check="answer_v2")

    page = build_page(root=tmp_path).html

    assert group_row(page, "All cases")[:3] == ["2", "50.0%", HEADLINE_CHANGED]
    assert "headline check <code>answer_v2</code> passes" in page


def test_an_unreadable_run_is_listed_and_every_other_run_is_shown(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True]})
    save_run(tmp_path, day=1, passes={DAC: [True]}, suite="other")
    manifest = tmp_path / "other" / "night-001" / "manifest.json"
    manifest.write_text(manifest.read_text().replace('"revision"', '"added_field": 1, "revision"'))

    built = build_page(root=tmp_path)
    page = built.html

    assert built.unreadable == ("other/night-001",)
    assert 'id="suite-apis-search"' in page
    assert 'id="suite-other"' not in page
    assert f"<h2>{UNREADABLE_HEADING}</h2>" in page
    assert "<li><code>other/night-001</code></li>" in page


def test_a_root_of_only_unreadable_runs_raises_naming_them(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True]})
    (tmp_path / "apis-search" / "night-001" / "results.jsonl").unlink()

    with pytest.raises(ValueError, match="apis-search/night-001"):
        build_page(root=tmp_path)


def test_the_cli_writes_the_page_and_fails_when_it_left_a_run_out(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    save_run(root, day=1, passes={DAC: [True]})
    save_run(root, day=2, passes={DAC: [True]})
    (root / "apis-search" / "night-002" / "results.jsonl").unlink()
    out = tmp_path / "index.html"

    assert main(["--root", str(root), "--out", str(out)]) == 1
    assert "<li><code>apis-search/night-002</code></li>" in out.read_text(encoding="utf-8")


def history_row(page: str, run_id: str) -> list[str]:
    """Return the cell texts of the history table row for ``run_id``."""
    history = page[page.index("History of") :]
    row = history[history.index(f"{run_id}</code></th>") :].split("</tr>")[0]
    return re.findall(r"<td[^>]*>(.*?)</td>", row)


def test_a_trial_newly_excluded_leaves_the_change_over_the_trials_both_runs_scored(
    tmp_path: Path,
) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True, False, True]})
    save_run(tmp_path, day=2, passes={DAC: [True, None, False]})

    page = build_page(root=tmp_path).html

    # The whole rate reads 66.7% then 50.0%; over DAC-0 and DAC-2 it falls from 100% to 50%.
    expected = f"{MINUS_SIGN}50.0 pp over 2 trials"
    assert group_row(page, "All cases")[1:3] == ["50.0%", expected]
    assert group_row(page, DAC)[2] == expected
    assert history_row(page, "night-002")[3] == expected


def test_an_excluded_failing_trial_shows_no_false_gain(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True, False]})
    save_run(tmp_path, day=2, passes={DAC: [True, None]})

    page = build_page(root=tmp_path).html

    assert group_row(page, "All cases")[1:3] == ["100.0%", "0.0 pp over 1 trial"]
    assert 'class="num up"' not in page


def test_a_tag_that_gained_a_case_shows_the_change_over_its_shared_trials(tmp_path: Path) -> None:
    save_results(
        tmp_path,
        day=1,
        results=(
            make_case(case_id="a", passed=False, tags=(DAC,)),
            make_case(case_id="b", passed=True, tags=(IMF,)),
        ),
    )
    save_results(
        tmp_path,
        day=2,
        results=(
            make_case(case_id="a", passed=True, tags=(DAC,)),
            make_case(case_id="b", passed=True, tags=(DAC,)),
        ),
    )

    page = build_page(root=tmp_path).html

    assert group_row(page, "All cases")[2] == "+50.0 pp"
    assert group_row(page, DAC)[1:3] == ["100.0%", "+100.0 pp over 1 trial"]
    assert history_row(page, "night-002")[3] == "+50.0 pp"


def test_a_group_sharing_no_scored_trial_shows_a_flag(tmp_path: Path) -> None:
    save_results(
        tmp_path,
        day=1,
        results=(
            make_case(case_id="a", passed=True, tags=(DAC,)),
            make_case(case_id="b", passed=False, tags=(IMF,)),
        ),
    )
    save_results(
        tmp_path,
        day=2,
        results=(
            make_case(case_id="a", passed=True, tags=(IMF,)),
            make_case(case_id="b", passed=False, tags=(DAC,)),
        ),
    )

    page = build_page(root=tmp_path).html

    assert group_row(page, "All cases")[2] == "0.0 pp"
    assert group_row(page, DAC)[2] == NO_SHARED_TRIALS
    assert group_row(page, IMF)[2] == NO_SHARED_TRIALS


def test_a_history_run_sharing_no_scored_trial_shows_a_flag(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True]})
    save_run(tmp_path, day=2, passes={IMF: [True]})

    page = build_page(root=tmp_path).html

    assert history_row(page, "night-002")[3] == NO_SHARED_TRIALS


def test_a_change_of_headline_outranks_a_change_of_scored_trials(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True, False]})
    save_run(tmp_path, day=2, passes={DAC: [True]}, headline_check="answer_v2")

    page = build_page(root=tmp_path).html

    assert history_row(page, "night-002")[3:7] == [HEADLINE_CHANGED, "n/a", "n/a", "n/a"]
    assert CHANGED_HEADING not in page


def test_the_footer_says_how_a_change_is_taken(two_runs: Path) -> None:
    page = build_page(root=two_runs).html

    assert (
        "against the previous run of the same suite and tier, shown only when both runs used "
        "the same headline check and the same skip_cache and sampling values; a value one run "
        "records and the other does not counts as a change."
    ) in page
    assert "exact McNemar p-value" in page
    assert "the same scoring rule, the same corpus and the same input for the case" in page


def test_a_run_that_cannot_be_opened_is_listed_and_every_other_run_is_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True]})
    save_run(tmp_path, day=2, passes={DAC: [True]})
    read_run = page_module.read_run

    def refuse_night_002(directory: Path) -> Run:
        if directory.name == "night-002":
            raise PermissionError(f"permission denied: {directory}")
        return read_run(directory)

    monkeypatch.setattr(page_module, "read_run", refuse_night_002)

    built = build_page(root=tmp_path)

    assert built.unreadable == ("apis-search/night-002",)
    assert "Latest run <code>night-001</code>" in built.html


def test_a_significant_change_is_coloured_and_its_cases_listed(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True] * 6 + [False], IMF: [True]})
    save_run(tmp_path, day=2, passes={DAC: [False] * 6 + [True], IMF: [True]})

    page = build_page(root=tmp_path).html

    # 6 pass to fail against 1 fail to pass: p = 0.125, so no colour.
    assert group_row(page, DAC)[3:6] == ["6", "1", "0.125"]
    assert 'class="num down"' not in page

    save_run(tmp_path, day=3, passes={DAC: [True] * 6 + [True], IMF: [True]})
    page = build_page(root=tmp_path).html

    # 6 fail to pass and none the other way: p = 0.031.
    assert group_row(page, DAC)[2:6] == ["+85.7 pp", "0", "6", "0.031"]
    assert '<td class="num up">+85.7 pp</td>' in page
    changed = page[page.index(CHANGED_HEADING) : page.index("History of")]
    assert "0 trials went from pass to fail and 6 from fail to pass (p = 0.031" in changed
    assert "Newly passing (6)" in changed
    assert "Newly failing" not in changed
    assert f"<code>{DAC}-0</code>" in changed


def test_fewer_flips_than_a_significant_result_needs_show_no_p_value(tmp_path: Path) -> None:
    # 5 pass to fail and none back: p = 0.0625 is the least five flips can reach.
    save_run(tmp_path, day=1, passes={DAC: [True] * 5})
    save_run(tmp_path, day=2, passes={DAC: [False] * 5})

    page = build_page(root=tmp_path).html

    assert group_row(page, DAC)[3:6] == ["5", "0", TOO_FEW_FLIPS]
    assert history_row(page, "night-002")[4:7] == ["5", "0", TOO_FEW_FLIPS]
    assert "0.062" not in page
    changed = page[page.index(CHANGED_HEADING) : page.index("History of")]
    assert "(too few flips to tell from run-to-run noise; it takes 6)" in changed


def test_too_few_flips_after_a_corpus_change_keeps_the_corpus_caveat(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True, True]})
    save_run(tmp_path, day=2, passes={DAC: [False, True]}, dataset_digest="sha256:other")

    page = build_page(root=tmp_path).html

    changed = page[page.index(CHANGED_HEADING) : page.index("History of")]
    assert (
        "(too few flips to tell from run-to-run noise; it takes 6; the corpus changed, so "
        "expectations may differ and the flips need not be the system)"
    ) in changed


def test_a_p_value_below_the_floor_reads_as_less_than() -> None:
    assert page_module.format_p_clause(0.0001) == "p < 0.001"
    assert page_module.format_p_clause(0.031) == "p = 0.031"


def test_flipped_cases_are_grouped_by_tag_in_collapsed_lists(tmp_path: Path) -> None:
    cases = {
        "a": (DAC,),
        "b": (DAC,),
        "c": (IMF,),
        "both": (DAC, IMF),
        "loose": (),
        "<x>": ("t&<",),
    }
    for day, passed in ((1, True), (2, False)):
        save_results(
            tmp_path,
            day=day,
            results=tuple(
                make_case(case_id=case_id, passed=passed, tags=tags)
                for case_id, tags in cases.items()
            ),
        )

    page = build_page(root=tmp_path).html

    changed = page[page.index(CHANGED_HEADING) : page.index("History of")]
    summaries = re.findall(r"<summary>(.*?)</summary>", changed)
    # Largest group first; a case with two tags is under each, as in the group table.
    assert summaries == [
        f"<code>{DAC}</code> (3)",
        f"<code>{IMF}</code> (2)",
        "<code>t&amp;&lt;</code> (1)",
        f"{NO_TAG_GROUP} (1)",
    ]
    assert group_row(page, DAC)[3] == "3"
    dac = changed[changed.index(f"<code>{DAC}</code> (3)") :].split("</details>")[0]
    assert re.findall(r"<li>(.*?)</li>", dac) == [
        "<code>a</code>",
        "<code>b</code>",
        "<code>both</code>",
    ]
    assert "<code>&lt;x&gt;</code>" in changed
    assert '<details class="flips">' in changed
    assert "<details open" not in changed


def test_each_tag_group_holds_the_flips_its_row_counts(tmp_path: Path) -> None:
    # "moved" changes tag, "grown" gains one, and "named" has a tag spelled like the
    # fallback group, against an untagged case.
    before = (("moved", ("A",)), ("grown", ("A",)), ("named", ("untagged",)), ("bare", ()))
    after = (("moved", ("B",)), ("grown", ("A", "N")), ("named", ("untagged",)), ("bare", ()))
    for day, cases, passed in ((1, before, True), (2, after, False)):
        save_results(
            tmp_path,
            day=day,
            results=tuple(
                make_case(case_id=case_id, passed=passed, tags=tags) for case_id, tags in cases
            ),
        )

    page = build_page(root=tmp_path).html

    changed = page[page.index(CHANGED_HEADING) : page.index("History of")]
    summaries = re.findall(r"<summary>(.*?)</summary>", changed)
    assert summaries == ["<code>A</code> (1)", "<code>untagged</code> (1)", f"{NO_TAG_GROUP} (2)"]
    for tag in ("A", "untagged"):
        assert group_row(page, tag)[3] == "1"
    rest = changed[changed.index(NO_TAG_GROUP) :].split("</details>")[0]
    assert re.findall(r"<li>(.*?)</li>", rest) == ["<code>bare</code>", "<code>moved</code>"]


def test_no_change_says_so_in_place_of_the_list(two_runs: Path) -> None:
    save_run(two_runs, day=3, passes={DAC: [True, True, False, False], IMF: [True, False]})

    page = build_page(root=two_runs).html

    assert "No case changed result since <code>night-002</code>." in page


def test_a_trial_that_flips_back_and_forth_is_listed_as_flaky(tmp_path: Path) -> None:
    for day, passed in enumerate((True, False, True, True), start=1):
        save_run(tmp_path, day=day, passes={DAC: [passed, True]})

    page = build_page(root=tmp_path).html

    flaky = page[page.index(FLAKY_HEADING) :]
    assert "changed result more than once in the last 4 runs" in flaky
    row = flaky[flaky.index(f"<code>{DAC}-0</code>") :].split("</tr>")[0]
    assert re.findall(r"<td[^>]*>(.*?)</td>", row) == ["2", "<code>PFPP</code>"]
    assert f"<code>{DAC}-1</code>" not in flaky


def test_no_flaky_trial_says_so(two_runs: Path) -> None:
    page = build_page(root=two_runs).html

    assert "No case changed result more than once in the last 2 runs." in page


def test_a_run_on_the_previous_revision_is_noted(tmp_path: Path) -> None:
    results = (make_case(case_id="a", passed=True, tags=(DAC,)),)
    save_results(tmp_path, day=1, results=results, revision="abc")
    save_results(tmp_path, day=2, results=results, revision="abc")

    page = build_page(root=tmp_path).html

    assert history_row(page, "night-002")[-1] == SAME_REVISION
    assert history_row(page, "night-001")[-1] == ""
    assert f"({SAME_REVISION})." in page


def test_an_expectation_only_corpus_edit_is_counted_but_not_called_a_change(
    tmp_path: Path,
) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True] * 8 + [False] * 2})
    save_run(tmp_path, day=2, passes={DAC: [False] * 8 + [False] * 2}, dataset_digest="sha256:b")

    page = build_page(root=tmp_path).html

    assert group_row(page, "All cases")[2:6] == [f"{MINUS_SIGN}80.0 pp", "8", "0", "0.008"]
    assert 'class="num down"' not in page
    assert "the corpus changed, so expectations may differ" in page
    assert "more than the run-to-run noise" not in page


def test_runs_sharing_no_trial_show_no_counts_and_no_claim(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [None, None]})
    save_run(tmp_path, day=2, passes={DAC: [None, None]})

    page = build_page(root=tmp_path).html

    assert group_row(page, "All cases")[2:6] == ["n/a", "n/a", "n/a", "n/a"]
    assert "No case changed result since" not in page
    assert "No trials scored in both runs on the same input" in page


def test_every_input_changed_shows_no_claim(tmp_path: Path) -> None:
    save_results(tmp_path, day=1, results=(make_case(case_id="a", passed=True, tags=(DAC,)),))
    save_results(
        tmp_path,
        day=2,
        results=(make_case(case_id="a", passed=True, tags=(DAC,), input_digest="sha256:new"),),
        dataset_digest="sha256:other",
    )

    page = build_page(root=tmp_path).html

    assert group_row(page, "All cases")[2] == NO_SHARED_TRIALS
    assert "No case changed result since" not in page
    assert "No trials scored in both runs on the same input" in page


def test_a_p_value_at_the_threshold_shows_enough_digits_to_match_its_colour() -> None:
    assert page_module.format_p(0.0498) == "0.0498"
    assert page_module.format_p(0.0501) == "0.0501"
    # 117 against 150 flips: p = 0.0499832, which four decimals would show as 0.0500.
    assert page_module.format_p(0.0499832) == "0.04998"
    # A p equal to the level is not significant, uncoloured, and shown as the level.
    assert page_module.format_p(0.05) == "0.050"
    assert page_module.format_p(0.029) == "0.029"


def section(page: str, heading: str) -> str:
    """Return the markup of the section headed ``heading``."""
    start = page.index(f">{heading}</h2>")
    return page[start : page.index("</section>", start)]


def test_each_tier_gets_a_section_and_is_compared_only_with_its_own_runs(tmp_path: Path) -> None:
    core, full = {"tier": "core"}, {"tier": "full"}
    save_run(tmp_path, day=1, passes={DAC: [True, True]}, environment=core)
    save_run(tmp_path, day=2, passes={DAC: [False, False, False, False]}, environment=full)
    save_run(tmp_path, day=3, passes={DAC: [True, False]}, environment=core)

    page = build_page(root=tmp_path).html

    core_section = section(page, "apis-search (core tier)")
    assert "Latest run <code>night-003</code>" in core_section
    assert "night-002" not in core_section
    assert group_row(core_section, "All cases")[:2] == ["2", "50.0%"]
    assert history_row(core_section, "night-003")[2:4] == ["50.0%", f"{MINUS_SIGN}50.0 pp"]
    full_section = section(page, "apis-search (full tier)")
    assert "Latest run <code>night-002</code>" in full_section
    assert group_row(full_section, "All cases")[2] == NO_PREVIOUS
    assert 'id="suite-apis-search~tier-core"' in page
    assert page.index("(core tier)") < page.index("(full tier)")


def test_runs_that_name_no_tier_keep_the_suite_s_plain_section(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True]})
    save_run(tmp_path, day=2, passes={DAC: [True]}, environment={"tier": "core"})

    page = build_page(root=tmp_path).html

    assert 'id="suite-apis-search">apis-search (no tier)</h2>' in page
    assert "Latest run <code>night-001</code>" in section(page, "apis-search (no tier)")
    assert page.index("(core tier)") < page.index("(no tier)")
    assert group_row(section(page, "apis-search (core tier)"), "All cases")[2] == NO_PREVIOUS


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        ({"skip_cache": "false"}, {"skip_cache": "true"}, "skip_cache changed"),
        ({}, {"sampling": "max-3"}, "sampling changed"),
    ],
    ids=["skip_cache", "a key only one run sets"],
)
def test_a_change_of_scoring_setting_is_named_and_no_change_is_taken(
    tmp_path: Path, before: dict[str, str], after: dict[str, str], reason: str
) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True, True]}, environment=before)
    save_run(tmp_path, day=2, passes={DAC: [True, False]}, environment=after)

    page = build_page(root=tmp_path).html

    assert group_row(page, "All cases")[2] == reason
    assert history_row(page, "night-002")[3:7] == [reason, "n/a", "n/a", "n/a"]
    assert CHANGED_HEADING not in page


def test_settings_outside_the_scoring_keys_leave_runs_comparable(tmp_path: Path) -> None:
    save_run(
        tmp_path, day=1, passes={DAC: [True, True]}, environment={"url": "a", "usage_posts": "3"}
    )
    save_run(
        tmp_path, day=2, passes={DAC: [True, False]}, environment={"url": "b", "usage_posts": "9"}
    )

    page = build_page(root=tmp_path).html

    assert group_row(page, "All cases")[2] == f"{MINUS_SIGN}50.0 pp"


@pytest.mark.parametrize(
    "sections",
    [
        [("s", "a/b"), ("s", "a_2f_b")],
        [("s", " "), ("s", "_20_")],
        [("a", "b"), ("a--tier-b", "")],
        [("s", "c\u00f6re"), ("s", "core tier")],
    ],
    ids=["an escape spelt out", "a space", "a suite named like a tier", "non-ascii"],
)
def test_every_section_s_heading_id_is_its_own(
    tmp_path: Path, sections: list[tuple[str, str]]
) -> None:
    for day, (suite, tier) in enumerate(sections, start=1):
        save_run(tmp_path, day=day, passes={DAC: [True]}, suite=suite, environment={"tier": tier})

    page = build_page(root=tmp_path).html

    ids = re.findall(r'<h2 id="([^"]+)">', page)
    assert len(ids) == len(set(ids)) == len(sections)
    assert all(re.fullmatch(r"[A-Za-z0-9_~-]+", section_id) for section_id in ids)


def test_a_change_of_eval_code_is_noted_and_the_change_still_taken(tmp_path: Path) -> None:
    save_run(tmp_path, day=1, passes={DAC: [True, True]}, environment={"eval_commit": "abc"})
    save_run(tmp_path, day=2, passes={DAC: [True, False]}, environment={"eval_commit": "def"})

    page = build_page(root=tmp_path).html

    assert group_row(page, "All cases")[2] == f"{MINUS_SIGN}50.0 pp"
    assert EVAL_CHANGED in history_row(page, "night-002")[-1]
    assert CHANGED_HEADING in page


def test_runs_never_scored_by_one_rule_say_no_flips_are_counted(tmp_path: Path) -> None:
    for day, sampling in enumerate(["a", "b", "c"], start=1):
        save_run(
            tmp_path, day=day, passes={DAC: [day % 2 == 0]}, environment={"sampling": sampling}
        )

    page = build_page(root=tmp_path).html

    assert "No two consecutive runs in the last 3 runs were scored by the same rule" in page
    assert "No case changed result" not in page


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("unknown", "unknown"),
        ("abc+dirty", "abc+dirty"),
        ("abc", "unknown"),
        ("unknown", "abc"),
        (None, "abc"),
        ("abc", None),
    ],
    ids=[
        "both unknown",
        "the same uncommitted changes",
        "the later unknown",
        "the earlier unknown",
        "the earlier records none",
        "the later records none",
    ],
)
def test_eval_code_with_no_clean_commit_is_noted_as_unknown(
    tmp_path: Path, before: str | None, after: str | None
) -> None:
    for day, commit in enumerate([before, after], start=1):
        environment = {} if commit is None else {"eval_commit": commit}
        save_run(tmp_path, day=day, passes={DAC: [True]}, environment=environment)

    notes = history_row(build_page(root=tmp_path).html, "night-002")[-1]

    assert EVAL_UNKNOWN in notes
    assert EVAL_CHANGED not in notes
