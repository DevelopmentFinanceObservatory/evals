import datetime
import hashlib
import json
import re
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from langfuse import Langfuse
from langfuse.api import DatasetItem, DatasetStatus, NotFoundError
from opentelemetry import trace as otel_trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF

from dfo_evals.langfuse_sink import (
    DatasetItemRef,
    DatasetItemSpec,
    InputMismatchError,
    PushIncompleteError,
    PushMismatchError,
    PushTimeoutError,
    UnknownCaseError,
    WrongProjectError,
    _read_back_input_matches,
    _send,
    check_project,
    connect,
    push_run,
    upsert_items,
    verify_pushed,
)
from dfo_evals.records import CaseResult, CheckResult, FaultClass, Run, RunManifest, Verdict
from dfo_evals.report import input_digest

_PROJECT = "project-1"
_DATASET = "search-core"
_OTHER_DATASET = "search-extra"
_STARTED = datetime.datetime(2026, 11, 1, tzinfo=datetime.UTC)
_PAGE = 2
# Langfuse reads an item run's scores back only within this time of the page's item runs.
_SCORE_WINDOW = datetime.timedelta(days=1)


class _FakeLangfuse:
    """The Langfuse client surface `langfuse_sink` uses, in memory.

    `create_dataset_item` keeps a field's stored value when given `None`, as Langfuse's
    public API does, and stores whole-number floats as ints. `run_experiment` runs the
    task and evaluators on each item as the SDK does and keeps one item run per item, its
    metadata the experiment's and the item's with every value a string, and records each
    `run_experiment` call's datasets in `experiments`. Each item run's experiment id is
    derived from the project, dataset id and run name, as langfuse 5 derives it. The
    tasks of the next `failed_tasks` items raise: as in the SDK, they leave no item run
    and no item result.
    `api.experiments.list_items` reads one experiment's item runs back newest first, by
    name and, when given, by experiment id, in one dataset when given its id, `_PAGE` to a page, with whole-number floats in outputs
    written as ints, as JavaScript writes JSON. Item runs start at `now`.
    `scores` holds every score as Langfuse stores it, one per id and timestamp, so a
    score written twice under one id and timestamp is overwritten and any other second
    write shows as a second score; an evaluator's score and one written without an id
    get a random id. An item run reads back the scores on its observation or on its
    trace alone, one per id, timestamped within `_SCORE_WINDOW` of the page's item runs
    and no later than `now`. `create_score` records each write in `score_writes`.
    The next push loses its first `drop_runs` item runs, and the next `drop_scores`
    score writes are lost, as a failed send would. `hide_scores` keeps scores from
    reading back, and the next `hidden_reads` reads show nothing, as before Langfuse
    shows a push. The next `bare_reads` reads show each item run without the metadata a
    push writes, as when Langfuse shows an item run before its metadata.
    """

    def __init__(self, *, project: str = _PROJECT) -> None:
        self.project = project
        self.datasets: dict[str, Any] = {}
        self.items: dict[str, DatasetItem] = {}
        self.item_writes: list[str] = []
        self.runs: list[dict[str, Any]] = []
        self.experiments: list[tuple[str, set[str]]] = []
        self.drop_runs = 0
        self.failed_tasks = 0
        self.drop_scores = 0
        self.hide_scores = False
        self.hidden_reads = 0
        self.bare_reads = 0
        self.score_limits: list[int] = []
        self.score_writes: list[dict[str, Any]] = []
        self.scores: list[dict[str, Any]] = []
        self.now = _STARTED + datetime.timedelta(hours=1)
        self.shut_down = False
        self.experiment_ids: list[str | None] = []
        # Whether each run_experiment call ran under a caller's span.
        self.parent_spans: list[bool] = []
        self.api = SimpleNamespace(
            projects=SimpleNamespace(
                get=lambda: SimpleNamespace(data=[SimpleNamespace(id=project)])
            ),
            experiments=SimpleNamespace(list_items=self._list_items),
        )

    def get_dataset(self, name: str) -> Any:
        if name not in self.datasets:
            raise NotFoundError(body=name)
        dataset_id = self.datasets[name]
        return SimpleNamespace(
            id=dataset_id,
            items=[item for item in self.items.values() if item.dataset_id == dataset_id],
        )

    def create_dataset(self, *, name: str) -> None:
        self.datasets[name] = f"dataset-{name}"

    def create_dataset_item(
        self,
        *,
        dataset_name: str,
        id: str,
        input: Any,
        expected_output: Any,
        metadata: Any,
        status: DatasetStatus,
    ) -> DatasetItem:
        self.item_writes.append(id)
        held = self.items.get(id)
        # Langfuse reads a null field as absent and keeps the stored value.
        fields = {
            name: _js_numbers(value)
            if value is not None
            else (getattr(held, name) if held is not None else None)
            for name, value in {
                "input": input,
                "expected_output": expected_output,
                "metadata": metadata,
            }.items()
        }
        self.items[id] = DatasetItem(
            id=id,
            status=status,
            **fields,
            dataset_id=self.datasets[dataset_name],
            dataset_name=dataset_name,
            created_at=_STARTED,
            updated_at=_STARTED,
            media_references=[],
        )
        return self.items[id]

    def run_experiment(
        self,
        *,
        run_name: str,
        data: list[DatasetItem],
        task: Any,
        evaluators: list[Any],
        metadata: dict[str, str],
        experiment_id: str | None = None,
        **_: Any,
    ) -> Any:
        self.experiments.append((run_name, {item.dataset_name for item in data}))
        self.parent_spans.append(otel_trace.get_current_span().get_span_context().is_valid)
        self.experiment_ids.append(experiment_id)
        given_id = experiment_id
        results = []
        for item in data:
            if self.failed_tasks:
                self.failed_tasks -= 1
                continue
            experiment_id = given_id or _experiment_id(self.project, item.dataset_id, run_name)
            output = task(item=item)
            evaluations = [
                evaluation
                for evaluator in evaluators
                for evaluation in evaluator(
                    input=item.input,
                    output=output,
                    expected_output=item.expected_output,
                    metadata=item.metadata,
                )
            ]
            results.append(SimpleNamespace(output=output, experiment_id=experiment_id))
            if self.drop_runs:
                self.drop_runs -= 1
                continue
            trace_id, observation_id = f"trace-{len(self.runs)}", f"obs-{len(self.runs)}"
            for evaluation in evaluations:
                self._store_score(
                    id=str(uuid.uuid4()),
                    timestamp=self.now,
                    trace_id=trace_id,
                    observation_id=observation_id,
                    name=evaluation.name,
                    value=evaluation.value,
                    data_type=evaluation.data_type,
                )
            self.runs.append(
                {
                    "experiment": run_name,
                    "experiment_id": experiment_id,
                    "item": item.id,
                    "input": item.input,
                    "dataset_id": item.dataset_id,
                    "trace_id": trace_id,
                    "observation_id": observation_id,
                    "output": json.dumps(output),
                    "metadata": {
                        key: str(value) for key, value in {**metadata, **item.metadata}.items()
                    },
                    "start_time": self.now,
                }
            )
        return SimpleNamespace(item_results=results)

    def create_score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float,
        data_type: str,
        observation_id: str | None = None,
        score_id: str | None = None,
        timestamp: datetime.datetime | None = None,
    ) -> None:
        write = {
            "id": score_id or str(uuid.uuid4()),
            "timestamp": timestamp or self.now,
            "trace_id": trace_id,
            "observation_id": observation_id,
            "name": name,
            "value": value,
            "data_type": data_type,
        }
        self.score_writes.append(write)
        if self.drop_scores:
            self.drop_scores -= 1
            return
        self._store_score(**write)

    def _store_score(self, **score: Any) -> None:
        key = (score["id"], score["timestamp"])
        self.scores = [s for s in self.scores if (s["id"], s["timestamp"]) != key]
        self.scores.append(score)

    def scores_of(self, run: dict[str, Any]) -> list[dict[str, Any]]:
        """Every score Langfuse holds on an item run, duplicates included."""
        return [
            s
            for s in self.scores
            if s["observation_id"] == run["observation_id"]
            or (s["trace_id"] == run["trace_id"] and s["observation_id"] is None)
        ]

    def flush(self) -> None:
        pass

    def shutdown(self) -> None:
        self.shut_down = True

    def _list_items(
        self,
        *,
        from_start_time: datetime.datetime,
        experiment_name: str,
        score_limit: int,
        cursor: str | None,
        dataset_id: str | None = None,
        experiment_id: str | None = None,
        **_: Any,
    ) -> Any:
        assert from_start_time == _STARTED
        self.score_limits.append(score_limit)
        if self.hidden_reads:
            self.hidden_reads -= 1
            return SimpleNamespace(data=[], meta=SimpleNamespace(cursor=None))
        bare = self.bare_reads > 0
        self.bare_reads -= bare
        shown = [
            run
            for run in reversed(self.runs)
            if run["experiment"] == experiment_name
            and dataset_id in (None, run["dataset_id"])
            and experiment_id in (None, run["experiment_id"])
        ]
        start = int(cursor or 0)
        page = shown[start : start + _PAGE]
        if page:
            earliest = min(run["start_time"] for run in page) - _SCORE_WINDOW
            latest = min(self.now, max(run["start_time"] for run in page) + _SCORE_WINDOW)
        return SimpleNamespace(
            data=[
                SimpleNamespace(
                    id=run["observation_id"],
                    trace_id=run["trace_id"],
                    start_time=run["start_time"],
                    experiment_id=run["experiment_id"],
                    experiment_item_id=run["item"],
                    input=json.dumps(_js_numbers(run["input"])),
                    output=json.dumps(_js_numbers(json.loads(run["output"]))),
                    metadata={} if bare else run["metadata"],
                    scores=[]
                    if self.hide_scores
                    else [
                        SimpleNamespace(name=score["name"], value=score["value"])
                        for score in {s["id"]: s for s in self.scores_of(run)}.values()
                        if earliest <= score["timestamp"] <= latest
                    ],
                )
                for run in page
            ],
            meta=SimpleNamespace(cursor=str(start + _PAGE) if start + _PAGE < len(shown) else None),
        )

    def runs_of(self, case_id: str) -> list[dict[str, Any]]:
        return [run for run in self.runs if run["metadata"]["case_id"] == case_id]


def _score_values(fake: _FakeLangfuse, run: dict[str, Any]) -> dict[str, float]:
    """The value of each score Langfuse holds on an item run, by name."""
    return {score["name"]: score["value"] for score in fake.scores_of(run)}


def _experiment_id(project: str, dataset_id: str, run_name: str) -> str:
    """The experiment id langfuse 5 derives for a dataset's run of a name."""
    payload = json.dumps(
        ["langfuse-experiment-v1", project, dataset_id, run_name],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _js_numbers(value: Any) -> Any:
    """`value` as JavaScript writes it back to JSON: whole-number floats as ints."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _js_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_js_numbers(item) for item in value]
    return value


def _result(
    case_id: str,
    trial: int = 1,
    *,
    duration_s: float = 1.5,
    cost_usd: float = 0.01,
    **verdicts: Verdict,
) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        trial=trial,
        input_digest=input_digest(_input(case_id)),
        checks=tuple(CheckResult(name=name, verdict=v) for name, v in verdicts.items()),
        fault=FaultClass.AGENT if Verdict.FAIL in verdicts.values() else None,
        duration_s=duration_s,
        cost_usd=cost_usd,
        trace_id=f"sut-{case_id}-{trial}",
        tags=("core",),
    )


def _run(*results: CaseResult, run_id: str = "20261101T000000Z") -> Run:
    return Run(
        manifest=RunManifest(
            suite="search",
            run_id=run_id,
            started_at=_STARTED,
            finished_at=None,
            revision="abc123",
            environment={},
            dataset_digest="sha256:dataset",
        ),
        results=results,
    )


def _input(case_id: str) -> dict[str, str]:
    """The input the run evaluated case `case_id` on."""
    return {"q": case_id}


def _item_id(case_id: str, dataset: str = _DATASET) -> str:
    return f"{dataset}:search-case-{case_id}"


def _item(case_id: str) -> DatasetItemRef:
    return DatasetItemRef(dataset=_DATASET, item_id=_item_id(case_id))


def _split_item(case_id: str) -> DatasetItemRef:
    """Case "a" in `_DATASET`, every other case in `_OTHER_DATASET`."""
    dataset = _DATASET if case_id == "a" else _OTHER_DATASET
    return DatasetItemRef(dataset=dataset, item_id=_item_id(case_id, dataset))


def _add_items(fake: _FakeLangfuse, *case_ids: str, dataset: str = _DATASET) -> None:
    upsert_items(
        client=fake,
        dataset=dataset,
        items=[DatasetItemSpec(item_id=_item_id(c, dataset), input=_input(c)) for c in case_ids],
    )
    fake.item_writes.clear()


def _with_items(*case_ids: str) -> _FakeLangfuse:
    fake = _FakeLangfuse()
    _add_items(fake, *case_ids)
    return fake


def _push(fake: _FakeLangfuse, run: Run, *, timeout_s: float = 0, **kwargs: Any) -> str:
    kwargs.setdefault("item_of", _item)
    return push_run(client=fake, run=run, timeout_s=timeout_s, **kwargs)


def _verify(fake: _FakeLangfuse, run: Run, name: str, **kwargs: Any) -> None:
    kwargs.setdefault("item_of", _item)
    verify_pushed(client=fake, run=run, run_name=name, **kwargs)


_TWO_CASES = _run(
    _result("a", answer=Verdict.PASS, rows=Verdict.FAIL, units=Verdict.UNVERIFIABLE),
    _result("b", answer=Verdict.NOT_APPLICABLE, rows=Verdict.UNREACHED),
)


def test_a_client_of_another_project_is_refused() -> None:
    check_project(client=_FakeLangfuse(), project_id=_PROJECT)

    with pytest.raises(WrongProjectError, match=_PROJECT):
        check_project(
            client=_FakeLangfuse(project="another"),
            project_id=_PROJECT,
        )


def test_connect_refuses_an_empty_credential() -> None:
    with pytest.raises(ValueError, match="secret_key"):
        connect(public_key="pk", secret_key="", base_url="http://127.0.0.1:9", project_id=_PROJECT)


def test_connect_refuses_keys_of_another_project(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[dict[str, Any]] = []
    clients: list[_FakeLangfuse] = []

    def client(**kwargs: Any) -> _FakeLangfuse:
        built.append(kwargs)
        clients.append(_FakeLangfuse(project="another"))
        return clients[-1]

    monkeypatch.setattr("dfo_evals.langfuse_sink.Langfuse", client)

    with pytest.raises(WrongProjectError) as raised:
        connect(public_key="pk", secret_key="sk", base_url="http://lf", project_id=_PROJECT)
    assert built[0]["tracer_provider"] is not None
    assert clients[0].shut_down
    assert "another" not in str(raised.value)


def test_connect_refuses_when_the_environment_disables_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[dict[str, Any]] = []
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "False")
    monkeypatch.setattr("dfo_evals.langfuse_sink.Langfuse", lambda **kw: built.append(kw))

    with pytest.raises(ValueError, match="LANGFUSE_TRACING_ENABLED"):
        connect(public_key="pk", secret_key="sk", base_url="http://lf", project_id=_PROJECT)
    assert built == []


def test_items_are_created_with_their_dataset_and_unchanged_items_are_not_rewritten() -> None:
    fake = _FakeLangfuse()
    items = [
        DatasetItemSpec(
            item_id="x:1", input={"q": "one"}, expected_output=["a"], metadata={"k": 1}
        ),
        DatasetItemSpec(item_id="x:2", input={"q": "two"}),
    ]

    created = upsert_items(client=fake, dataset="x", items=items)
    unchanged = upsert_items(client=fake, dataset="x", items=items)
    changed = upsert_items(
        client=fake,
        dataset="x",
        items=[items[0], DatasetItemSpec(item_id="x:2", input={"q": "changed"})],
    )

    assert set(fake.datasets) == {"x"}
    assert (created, unchanged, changed) == (["x:1", "x:2"], [], ["x:2"])
    assert fake.item_writes == ["x:1", "x:2", "x:2"]
    assert fake.items["x:1"].expected_output == ["a"]


def test_a_none_field_keeps_the_stored_value_and_a_second_sync_writes_nothing() -> None:
    fake = _FakeLangfuse()
    full = DatasetItemSpec(
        item_id="x:1", input={"q": 1.0}, expected_output=["a"], metadata={"k": 2.0}
    )
    upsert_items(client=fake, dataset="x", items=[full])
    bare = DatasetItemSpec(item_id="x:1", input={"q": 1})

    first = upsert_items(client=fake, dataset="x", items=[bare])
    second = upsert_items(client=fake, dataset="x", items=[bare])
    again = upsert_items(client=fake, dataset="x", items=[full])

    assert (first, second, again) == ([], [], [])
    assert (fake.items["x:1"].expected_output, fake.items["x:1"].metadata) == (["a"], {"k": 2})


def test_a_field_replaced_by_another_value_is_written_once() -> None:
    fake = _FakeLangfuse()
    upsert_items(
        client=fake,
        dataset="x",
        items=[DatasetItemSpec(item_id="x:1", input={"q": 1}, metadata={"k": 1})],
    )
    emptied = [DatasetItemSpec(item_id="x:1", input={"q": 1}, metadata={})]

    assert upsert_items(client=fake, dataset="x", items=emptied) == ["x:1"]
    assert upsert_items(client=fake, dataset="x", items=emptied) == []
    assert fake.items["x:1"].metadata == {}


def test_an_archived_item_is_written_again_as_active() -> None:
    fake = _FakeLangfuse()
    spec = DatasetItemSpec(item_id="x:1", input={"q": "one"})
    upsert_items(client=fake, dataset="x", items=[spec])
    fake.items["x:1"] = fake.items["x:1"].model_copy(update={"status": DatasetStatus.ARCHIVED})

    assert upsert_items(client=fake, dataset="x", items=[spec]) == ["x:1"]
    assert fake.items["x:1"].status == DatasetStatus.ACTIVE


def test_pass_scores_one_fail_scores_zero_and_other_verdicts_are_not_scored() -> None:
    fake = _with_items("a", "b")

    name = _push(fake, _TWO_CASES)

    assert name.startswith("search/20261101T000000Z abc123 ")
    (a,) = fake.runs_of("a")
    (b,) = fake.runs_of("b")
    assert a["item"] == _item_id("a")
    assert _score_values(fake, a) == {"answer": 1.0, "rows": 0.0}
    assert {score["data_type"] for score in fake.scores_of(a)} == {"NUMERIC"}
    assert _score_values(fake, b) == {}


def test_every_trial_of_a_case_goes_in_one_item_run_scored_as_its_pass_share() -> None:
    run = _run(
        _result("a", 1, answer=Verdict.PASS, rows=Verdict.PASS),
        _result("a", 2, answer=Verdict.FAIL, rows=Verdict.UNVERIFIABLE),
        _result("a", 3, answer=Verdict.PASS, rows=Verdict.UNREACHED),
        _result("a", 4, answer=Verdict.PASS, rows=Verdict.PASS),
    )
    fake = _with_items("a")

    _push(fake, run, outputs={("a", 1): {"answer": 42}, ("a", 3): "text"})

    (a,) = fake.runs_of("a")
    assert _score_values(fake, a) == {"answer": 0.75, "rows": 1.0}
    output = json.loads(a["output"])
    assert [r["trial"] for r in output["results"]] == [1, 2, 3, 4]
    assert output["outputs"] == [{"answer": 42}, None, "text", None]
    trials = json.loads(a["metadata"]["trials"])
    assert trials[1] == {
        "trial": 2,
        "fault": "agent",
        "duration_s": 1.5,
        "cost_usd": 0.01,
        "tags": ["core"],
        "input_digest": input_digest(_input("a")),
        "trace_id": "sut-a-2",
    }


def test_a_case_with_no_dataset_item_raises_before_anything_is_written() -> None:
    fake = _with_items("a")

    with pytest.raises(UnknownCaseError, match="'b'"):
        _push(fake, _TWO_CASES)

    assert fake.runs == []
    assert fake.item_writes == []


def test_a_push_to_a_missing_dataset_raises_and_creates_nothing() -> None:
    fake = _FakeLangfuse()

    with pytest.raises(UnknownCaseError):
        _push(fake, _TWO_CASES)

    assert fake.datasets == {}


def test_a_run_over_two_datasets_pushes_each_case_to_its_own_dataset_under_one_name() -> None:
    fake = _with_items("a")
    _add_items(fake, "b", dataset=_OTHER_DATASET)

    name = _push(fake, _TWO_CASES, item_of=_split_item)

    (a,) = fake.runs_of("a")
    (b,) = fake.runs_of("b")
    assert (a["item"], a["dataset_id"]) == (_item_id("a"), fake.datasets[_DATASET])
    assert (b["item"], b["dataset_id"]) == (
        _item_id("b", _OTHER_DATASET),
        fake.datasets[_OTHER_DATASET],
    )
    assert fake.experiments == [(name, {_DATASET}), (name, {_OTHER_DATASET})]
    _verify(fake, _TWO_CASES, name, item_of=_split_item, timeout_s=0)

    assert _push(fake, _TWO_CASES, item_of=_split_item) == name
    assert (len(fake.runs), len(fake.experiments)) == (2, 2)


def test_a_case_lost_in_one_of_two_datasets_is_sent_again_to_that_dataset_only() -> None:
    fake = _with_items("a")
    _add_items(fake, "b", dataset=_OTHER_DATASET)
    # The first item run sent, case "a" in _DATASET, is lost.
    fake.drop_runs = 1

    with pytest.raises(PushIncompleteError, match=r"\['a'\]"):
        _push(fake, _TWO_CASES, item_of=_split_item)
    name = _push(fake, _TWO_CASES, item_of=_split_item)

    assert fake.experiments[2:] == [(name, {_DATASET})]
    assert sorted(run["metadata"]["case_id"] for run in fake.runs) == ["a", "b"]
    _verify(fake, _TWO_CASES, name, item_of=_split_item, timeout_s=0)


def test_a_case_mapped_to_an_item_its_dataset_lacks_raises_naming_the_dataset() -> None:
    fake = _with_items("a", "b")
    fake.create_dataset(name=_OTHER_DATASET)

    with pytest.raises(UnknownCaseError, match=rf"dataset '{_OTHER_DATASET}'.*\['b'\]"):
        _push(fake, _TWO_CASES, item_of=_split_item)

    assert (fake.runs, fake.item_writes) == ([], [])


def test_a_case_shown_in_a_dataset_it_does_not_map_to_is_a_mismatch() -> None:
    fake = _with_items("a", "b")
    _add_items(fake, "b", dataset=_OTHER_DATASET)
    name = _push(fake, _TWO_CASES)

    with pytest.raises(PushMismatchError, match=rf"\['b'\].*'{_DATASET}'"):
        _verify(fake, _TWO_CASES, name, item_of=_split_item, timeout_s=0)


def test_the_same_run_pushed_to_another_dataset_is_written_and_verified_there() -> None:
    fake = _with_items("a", "b")
    _add_items(fake, "a", "b", dataset=_OTHER_DATASET)

    def other(case_id: str) -> DatasetItemRef:
        return DatasetItemRef(dataset=_OTHER_DATASET, item_id=_item_id(case_id, _OTHER_DATASET))

    name = _push(fake, _TWO_CASES)
    assert _push(fake, _TWO_CASES, item_of=other) == name

    other_id = fake.datasets[_OTHER_DATASET]
    assert sorted(run["item"] for run in fake.runs if run["dataset_id"] == other_id) == [
        _item_id("a", _OTHER_DATASET),
        _item_id("b", _OTHER_DATASET),
    ]
    assert fake.experiments == [(name, {_DATASET}), (name, {_OTHER_DATASET})]
    _verify(fake, _TWO_CASES, name, item_of=other, timeout_s=0)


def test_an_item_input_changed_after_the_run_is_refused_before_writing() -> None:
    fake = _with_items("a")
    _add_items(fake, "b", dataset=_OTHER_DATASET)
    upsert_items(
        client=fake,
        dataset=_OTHER_DATASET,
        items=[DatasetItemSpec(item_id=_item_id("b", _OTHER_DATASET), input={"q": "edited"})],
    )
    fake.item_writes.clear()

    with pytest.raises(InputMismatchError, match=rf"dataset '{_OTHER_DATASET}' cases \['b'\]"):
        _push(fake, _TWO_CASES, item_of=_split_item)

    assert (fake.runs, fake.experiments, fake.item_writes) == ([], [], [])


def test_an_item_input_changed_after_a_push_fails_verification() -> None:
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)
    upsert_items(
        client=fake,
        dataset=_DATASET,
        items=[DatasetItemSpec(item_id=_item_id("a"), input={"q": "edited"})],
    )

    with pytest.raises(InputMismatchError, match=r"\['a'\]"):
        _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_a_run_that_digested_a_whole_float_matches_an_item_read_back_as_an_int() -> None:
    fake = _FakeLangfuse()
    upsert_items(
        client=fake,
        dataset=_DATASET,
        items=[DatasetItemSpec(item_id=_item_id("a"), input={"q": "a", "n": 1})],
    )
    run = _run(
        _result("a", answer=Verdict.PASS).model_copy(
            update={"input_digest": input_digest({"q": "a", "n": 1.0})}
        )
    )

    name = _push(fake, run)

    _verify(fake, run, name, timeout_s=0)


def test_an_item_run_on_another_input_fails_verification() -> None:
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)
    fake.runs_of("a")[0]["input"] = {"q": "other"}

    with pytest.raises(PushMismatchError, match="another input"):
        _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_an_item_run_of_another_item_fails_verification() -> None:
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)
    fake.runs_of("a")[0]["item"] = _item_id("b")

    with pytest.raises(PushMismatchError, match=r"item run of .*search-case-b"):
        _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_trials_of_one_case_with_different_input_digests_are_refused() -> None:
    """Run refuses such trials, so build one past validation to test the sink's guard."""
    fake = _with_items("a")
    run = Run.model_construct(
        manifest=_run().manifest,
        results=(
            _result("a", 1, answer=Verdict.PASS),
            _result("a", 2, answer=Verdict.PASS).model_copy(update={"input_digest": "sha256:x"}),
        ),
    )

    with pytest.raises(ValueError, match="different input digests"):
        _push(fake, run)

    assert fake.runs == []


def test_two_cases_mapped_to_one_item_are_refused() -> None:
    fake = _with_items("a", "b")

    with pytest.raises(ValueError, match="same dataset item"):
        _push(fake, _TWO_CASES, item_of=lambda _: _item("a"))

    assert fake.runs == []


def test_a_case_sent_again_lands_in_the_experiment_of_the_first_push() -> None:
    fake = _with_items("a", "b")
    fake.drop_runs = 1

    with pytest.raises(PushIncompleteError):
        _push(fake, _TWO_CASES)
    name = _push(fake, _TWO_CASES)

    expected = _experiment_id(_PROJECT, fake.datasets[_DATASET], name)
    assert len(fake.experiments) == 2
    # The sink passes the id itself, so a failed project lookup in langfuse cannot
    # give a push a random one.
    assert fake.experiment_ids == [expected, expected]
    assert {run["experiment_id"] for run in fake.runs} == {expected}
    _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_an_item_whose_task_raised_is_left_out_and_reported_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = _with_items("a", "b")
    fake.failed_tasks = 1

    with pytest.raises(PushIncompleteError, match=r"shows 1 of the 2 cases.*\['a'\]"):
        _push(fake, _TWO_CASES)

    assert "run_experiment returned 1 of 2 item runs" in caplog.text


def test_outputs_for_a_trial_the_run_lacks_are_refused() -> None:
    with pytest.raises(ValueError, match="lacks"):
        _push(_with_items("a", "b"), _TWO_CASES, outputs={("a", 2): "x"})


def test_a_push_whose_scores_were_lost_raises_and_pushing_again_fills_them() -> None:
    fake = _with_items("a", "b")
    fake.drop_scores = 2

    with pytest.raises(PushTimeoutError, match="pushing the run again writes the scores again"):
        _push(fake, _TWO_CASES)
    assert fake.scores == []
    name = _push(fake, _TWO_CASES)

    assert len(fake.runs) == 2
    assert _score_values(fake, fake.runs_of("a")[0]) == {"answer": 1.0, "rows": 0.0}
    _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_a_score_repaired_days_after_the_push_reads_back_and_verifies() -> None:
    fake = _with_items("a", "b")
    fake.drop_scores = 2
    with pytest.raises(PushTimeoutError):
        _push(fake, _TWO_CASES)
    fake.now += datetime.timedelta(days=2)

    name = _push(fake, _TWO_CASES)

    assert {write["timestamp"] for write in fake.score_writes} == {
        run["start_time"] for run in fake.runs_of("a")
    }
    _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_a_score_repaired_twice_is_written_under_the_same_id_and_time() -> None:
    fake = _with_items("a", "b")
    fake.drop_scores = 2
    with pytest.raises(PushTimeoutError):
        _push(fake, _TWO_CASES)
    fake.hide_scores = True

    for _ in range(2):
        with pytest.raises(PushTimeoutError):
            _push(fake, _TWO_CASES)

    first, second, third = (fake.score_writes[i : i + 2] for i in (0, 2, 4))
    assert len(fake.score_writes) == 6
    assert [w["name"] for w in first] == ["answer", "rows"]
    assert first == second == third
    assert len({w["id"] for w in first}) == 2


def test_a_late_score_written_again_stays_one_score() -> None:
    fake = _with_items("a", "b")
    # The scores land but do not show before the push gives up, nor on the next push.
    fake.hide_scores = True
    with pytest.raises(PushTimeoutError):
        _push(fake, _TWO_CASES)
    with pytest.raises(PushTimeoutError):
        _push(fake, _TWO_CASES)
    fake.hide_scores = False

    (a,) = fake.runs_of("a")
    name = a["experiment"]
    assert len(fake.score_writes) == 4
    assert sorted(score["name"] for score in fake.scores_of(a)) == ["answer", "rows"]
    _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_every_score_is_written_once_on_the_item_run_and_a_repeat_push_writes_none() -> None:
    fake = _with_items("a", "b")

    name = _push(fake, _TWO_CASES)
    assert _push(fake, _TWO_CASES) == name

    (a,) = fake.runs_of("a")
    assert [(w["name"], w["trace_id"], w["observation_id"]) for w in fake.score_writes] == [
        ("answer", a["trace_id"], a["observation_id"]),
        ("rows", a["trace_id"], a["observation_id"]),
    ]
    assert {w["timestamp"] for w in fake.score_writes} == {a["start_time"]}


def test_a_case_that_never_appears_raises_and_pushing_again_sends_only_it() -> None:
    fake = _with_items("a", "b")
    fake.drop_runs = 1

    with pytest.raises(
        PushIncompleteError,
        match=r"shows 1 of the 2 cases.*has not shown \['a'\] yet\. Run verify_pushed later.*"
        r"sends again any case Langfuse shows no item run of",
    ):
        _push(fake, _TWO_CASES)
    name = _push(fake, _TWO_CASES)

    assert sorted(run["metadata"]["case_id"] for run in fake.runs) == ["a", "b"]
    _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_a_push_waits_for_langfuse_to_show_it(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _with_items("a", "b")
    # The read before sending and the first read after it show nothing.
    fake.hidden_reads = 2
    sleeps: list[float] = []
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.sleep", sleeps.append)

    name = _push(fake, _TWO_CASES, timeout_s=60)

    assert len(sleeps) == 1
    assert len(fake.runs) == 2
    assert _push(fake, _TWO_CASES) == name
    assert len(fake.runs) == 2


def test_an_item_run_shown_before_its_metadata_is_waited_for(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _with_items("a", "b")
    # The read before sending shows nothing, then the first read after sending shows
    # both item runs without their metadata.
    fake.hidden_reads = 1
    fake.bare_reads = 1
    sleeps: list[float] = []
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.sleep", sleeps.append)

    with caplog.at_level("INFO", logger="dfo_evals.langfuse_sink"):
        name = _push(fake, _TWO_CASES, timeout_s=60)

    assert len(sleeps) == 1
    assert len(fake.runs) == 2
    assert "waiting for 2 item runs to show their metadata" in caplog.text
    assert "item runs showed their metadata after" in caplog.text
    _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_item_runs_sent_that_never_show_their_metadata_raise_and_pushing_again_sends_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _with_items("a", "b")
    # The read before sending shows nothing, then every read after sending is bare.
    fake.hidden_reads = 1
    fake.bare_reads = 1_000
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.sleep", lambda _: None)

    with pytest.raises(
        PushIncompleteError,
        match=r"shows 0 of the 2 cases.*has not shown \['a', 'b'\] yet, and it shows item "
        r"runs \['obs-\d+', 'obs-\d+'\] without the metadata a push writes.*waits for item "
        r"runs shown without that metadata before sending",
    ):
        _push(fake, _TWO_CASES)
    assert fake.score_writes == []

    # The push again meets one more bare read, waits, then sends nothing.
    fake.bare_reads = 1
    sleeps: list[float] = []
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.sleep", sleeps.append)
    name = _push(fake, _TWO_CASES, timeout_s=60)

    assert len(sleeps) == 1
    assert len(fake.runs) == 2
    _verify(fake, _TWO_CASES, name, timeout_s=0)


def _bare_copy(fake: _FakeLangfuse, run: dict[str, Any]) -> dict[str, Any]:
    """Add a copy of an item run that never shows its metadata, newest in the read-back."""
    bare = dict(run, observation_id="obs-bare", trace_id="trace-bare", metadata={})
    fake.runs.append(bare)
    return bare


def test_an_item_run_bare_for_good_beside_settled_ones_fails_verify_and_a_push_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)
    _bare_copy(fake, fake.runs[0])
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.sleep", lambda _: None)

    with pytest.raises(PushTimeoutError, match=r"metadata of item run obs-bare"):
        _verify(fake, _TWO_CASES, name, timeout_s=0)
    with pytest.raises(
        PushTimeoutError,
        match=r"\['obs-bare'\].*without the metadata.*nothing was sent\. Pushing the run "
        r"again waits for them again and sends nothing until they show it",
    ):
        _push(fake, _TWO_CASES)
    assert len(fake.runs) == 3


def test_a_push_whose_cases_show_beside_a_bare_item_run_writes_scores_and_names_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _with_items("a", "b")
    send = fake.run_experiment

    def send_and_duplicate(**kwargs: Any) -> Any:
        result = send(**kwargs)
        _bare_copy(fake, fake.runs[-1])
        return result

    monkeypatch.setattr(fake, "run_experiment", send_and_duplicate)
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.sleep", lambda _: None)

    with pytest.raises(
        PushTimeoutError,
        match=r"lacks.*metadata of item run obs-bare; pushing the run again first waits for "
        r"the item runs above to show their metadata and sends and writes nothing until "
        r"they do, then writes the scores again",
    ):
        _push(fake, _TWO_CASES)
    # Case a scores two checks on its item run; case b scores none, and the bare copy none.
    assert sorted(write["observation_id"] for write in fake.score_writes) == ["obs-0", "obs-0"]


def test_a_push_again_waits_for_held_item_runs_to_show_their_metadata_before_sending(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)
    fake.bare_reads = 1
    sleeps: list[float] = []
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.sleep", sleeps.append)

    with caplog.at_level("INFO", logger="dfo_evals.langfuse_sink"):
        assert _push(fake, _TWO_CASES, timeout_s=60) == name

    assert len(sleeps) == 1
    assert len(fake.runs) == 2
    assert "waiting for 2 item runs to show their metadata" in caplog.text
    assert "item runs showed their metadata after" in caplog.text


def test_a_push_again_over_item_runs_that_never_show_their_metadata_sends_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _with_items("a", "b")
    _push(fake, _TWO_CASES)
    fake.bare_reads = 1_000
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.sleep", lambda _: None)

    with pytest.raises(
        PushTimeoutError, match=r"without the metadata a push writes; nothing was sent"
    ):
        _push(fake, _TWO_CASES)

    assert len(fake.runs) == 2


def test_verify_pushed_times_out_on_an_item_run_that_never_shows_its_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)
    fake.bare_reads = 1_000
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.sleep", lambda _: None)

    with pytest.raises(PushTimeoutError, match=r"metadata of item run"):
        _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_whole_number_floats_read_back_as_ints_still_match() -> None:
    run = _run(
        _result("a", duration_s=2.0, cost_usd=0.0, answer=Verdict.PASS),
        _result("b", duration_s=0.5, cost_usd=0.0, answer=Verdict.FAIL),
    )
    fake = _with_items("a", "b")
    outputs = {("a", 1): {"total": 3.0, "share": 0.5}}

    name = _push(fake, run, outputs=outputs)

    assert (
        '"cost_usd": 0,'
        in fake._list_items(
            from_start_time=_STARTED, experiment_name=name, score_limit=50, cursor=None
        )
        .data[-1]
        .output
    )
    _verify(fake, run, name, timeout_s=0)
    assert _push(fake, run, outputs=outputs) == name
    assert len(fake.runs) == 2


def test_scores_are_read_back_up_to_the_api_cap_and_a_case_over_it_is_refused() -> None:
    fake = _with_items("a", "b")
    _push(fake, _TWO_CASES)
    assert set(fake.score_limits) == {50}

    over = _run(_result("a", **{f"check_{i}": Verdict.PASS for i in range(51)}))
    with pytest.raises(ValueError, match="more than 50"):
        _push(_with_items("a"), over)


def test_an_item_with_no_input_is_refused_before_anything_is_written() -> None:
    fake = _FakeLangfuse()

    with pytest.raises(ValueError, match="no input"):
        upsert_items(
            client=fake,
            dataset="x",
            items=[
                DatasetItemSpec(item_id="x:1", input={"q": 1}),
                DatasetItemSpec(item_id="x:2", input=None),
            ],
        )

    assert (fake.datasets, fake.item_writes) == ({}, [])


def test_a_push_over_a_dataset_item_with_no_input_is_refused_before_writing() -> None:
    fake = _with_items("a")
    fake.create_dataset_item(
        dataset_name=_DATASET,
        id=_item_id("b"),
        input=None,
        expected_output=None,
        metadata=None,
        status=DatasetStatus.ACTIVE,
    )

    with pytest.raises(ValueError, match="no input"):
        _push(fake, _TWO_CASES)

    assert fake.runs == []


def test_a_different_run_goes_up_as_a_different_experiment() -> None:
    fake = _with_items("a", "b")
    other = _run(*_TWO_CASES.results[:1])

    names = {
        _push(fake, _TWO_CASES),
        _push(fake, other),
        _push(fake, _TWO_CASES, outputs={("a", 1): "x"}),
    }

    assert len(names) == 3


def test_a_case_edited_in_langfuse_is_refused_on_push_again() -> None:
    fake = _with_items("a", "b")
    _push(fake, _TWO_CASES)
    fake.runs_of("a")[0]["metadata"]["case_digest"] = "sha256:other"

    with pytest.raises(PushMismatchError, match="'a'"):
        _push(fake, _TWO_CASES)


def test_verify_pushed_passes_on_a_complete_push() -> None:
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)

    _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_verify_pushed_raises_when_a_score_is_missing() -> None:
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)
    fake.scores = [s for s in fake.scores if s["name"] != "rows"]

    with pytest.raises(PushTimeoutError, match=r"case 'a' scores \['rows'\]"):
        _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_verify_pushed_raises_when_a_score_differs() -> None:
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)
    next(s for s in fake.scores if s["name"] == "rows")["value"] = 1.0

    with pytest.raises(PushMismatchError, match=r"score 'rows' is 1\.0"):
        _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_verify_pushed_raises_when_an_output_was_edited() -> None:
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)
    run = fake.runs_of("b")[0]
    run["output"] = run["output"].replace('"b"', '"c"', 1)

    with pytest.raises(PushMismatchError, match="output"):
        _verify(fake, _TWO_CASES, name, timeout_s=0)


def test_verify_pushed_raises_on_timeout_when_langfuse_never_shows_the_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)
    fake.hide_scores = True
    sleeps: list[float] = []
    clock = iter([0.0, 0.0, 0.05, 0.2])
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.monotonic", lambda: next(clock))
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.sleep", sleeps.append)

    with pytest.raises(PushTimeoutError, match="after 0 s"):
        _verify(fake, _TWO_CASES, name, timeout_s=0.1)

    assert sleeps == [pytest.approx(0.1), pytest.approx(0.05)]


def test_item_runs_of_another_experiment_under_the_same_name_are_left_out_of_the_read_back() -> (
    None
):
    fake = _with_items("a", "b")
    name = _push(fake, _TWO_CASES)
    stray = dict(fake.runs[0], experiment_id="another-experiment")
    stray["metadata"] = dict(stray["metadata"], case_id="not-in-this-run")
    fake.runs.append(stray)

    _verify(fake, _TWO_CASES, name, timeout_s=0)


@pytest.mark.parametrize("read_back", ["2024", '"2024"'])
def test_a_string_input_matches_read_back_as_itself_or_as_json_text(read_back: str) -> None:
    """Langfuse may return a string input as the string or as JSON text."""
    assert _read_back_input_matches(read_back, input_digest("2024"))


def test_a_push_and_a_verify_each_look_up_the_project_once_however_long_they_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("dfo_evals.langfuse_sink.time.sleep", lambda _: None)
    fake = _with_items("a", "b")
    lookups: list[None] = []
    get = fake.api.projects.get
    fake.api.projects.get = lambda: lookups.append(None) or get()
    fake.hidden_reads = 3

    name = _push(fake, _TWO_CASES, timeout_s=60)
    fake.hidden_reads = 2
    _verify(fake, _TWO_CASES, name, timeout_s=60)

    assert len(lookups) == 2


_UNSAFE_INTEGER = 9007199254740993


@pytest.mark.parametrize(
    ("field", "spec", "path"),
    [
        ("input", DatasetItemSpec(item_id="x:2", input={"id": _UNSAFE_INTEGER}), "['id']"),
        (
            "expected_output",
            DatasetItemSpec(item_id="x:2", input={"q": 1}, expected_output=[1, -_UNSAFE_INTEGER]),
            "[1]",
        ),
        (
            "metadata",
            DatasetItemSpec(item_id="x:2", input={"q": 1}, metadata={"a": {"b": _UNSAFE_INTEGER}}),
            "['a']['b']",
        ),
    ],
)
def test_an_item_holding_an_unsafe_integer_is_refused_before_anything_is_written(
    field: str, spec: DatasetItemSpec, path: str
) -> None:
    fake = _FakeLangfuse()

    with pytest.raises(ValueError, match=re.escape(f"item 'x:2' {field} holds integers")) as caught:
        upsert_items(
            client=fake, dataset="x", items=[DatasetItemSpec(item_id="x:1", input={"q": 1}), spec]
        )

    assert path in str(caught.value)
    assert (fake.datasets, fake.item_writes) == ({}, [])


def test_an_item_holding_the_largest_safe_integer_is_written() -> None:
    fake = _FakeLangfuse()
    spec = DatasetItemSpec(item_id="x:1", input={"id": 2**53 - 1, "flag": True})

    assert upsert_items(client=fake, dataset="x", items=[spec]) == ["x:1"]


def test_an_output_holding_an_unsafe_integer_is_refused_before_anything_is_written() -> None:
    fake = _with_items("a", "b")

    with pytest.raises(ValueError, match=r"case 'b' output holds integers") as caught:
        _push(fake, _TWO_CASES, outputs={("b", 1): {"rows": [{"id": _UNSAFE_INTEGER}]}})

    assert "['outputs'][0]['rows'][0]['id']" in str(caught.value)
    assert (fake.runs, fake.score_writes) == ([], [])


def test_a_trial_number_beyond_the_safe_range_is_refused_before_anything_is_written() -> None:
    fake = _with_items("a")
    run = _run(_result("a", _UNSAFE_INTEGER, answer=Verdict.PASS))

    with pytest.raises(ValueError, match=r"case 'a' output holds integers"):
        _push(fake, run)

    assert (fake.runs, fake.score_writes) == ([], [])


def test_a_revision_holding_a_comma_is_refused_before_anything_is_written() -> None:
    fake = _with_items("a", "b")
    run = _TWO_CASES.model_copy(
        update={"manifest": _TWO_CASES.manifest.model_copy(update={"revision": "abc,dirty"})}
    )

    with pytest.raises(ValueError, match="holds a comma"):
        _push(fake, run)

    assert (fake.runs, fake.score_writes) == ([], [])


def test_a_push_under_an_unsampled_span_sends_its_item_runs_in_a_fresh_trace() -> None:
    """Under an unsampled parent, langfuse records no item spans yet returns every result."""
    fake = _with_items("a", "b")
    tracer = TracerProvider(sampler=ALWAYS_OFF).get_tracer("caller")

    with tracer.start_as_current_span("caller"):
        _push(fake, _TWO_CASES)

    assert fake.parent_spans == [False]


# Nothing listens here, so the client's API calls fail at once.
_OFFLINE_URL = "http://127.0.0.1:9"


def test_the_real_client_records_item_runs_sent_under_an_unsampled_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """langfuse's own run_experiment records the item spans and restores the caller's span."""
    monkeypatch.delenv("LANGFUSE_TRACING_ENABLED", raising=False)
    # The client's own OTLP exporter would retry the offline URL for seconds.
    monkeypatch.setattr(OTLPSpanExporter, "export", lambda self, spans: SpanExportResult.SUCCESS)
    exported = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exported))
    # A public key of its own, so no client another test opened is reused.
    client = Langfuse(
        public_key="pk-unsampled-send",
        secret_key="sk-unsampled-send",
        base_url=_OFFLINE_URL,
        tracer_provider=provider,
    )
    fake = _with_items("a", "b")
    # A push writes the case id into each item's metadata, which the task reads.
    data = [
        fake.items[_item_id(case_id)].model_copy(update={"metadata": {"case_id": case_id}})
        for case_id in ("a", "b")
    ]
    tracer = TracerProvider(sampler=ALWAYS_OFF).get_tracer("caller")

    try:
        with tracer.start_as_current_span("caller") as caller:
            _send(
                client=client,
                run=_TWO_CASES,
                run_name="search/run abc123 0",
                experiment_id="experiment-1",
                data=data,
                outputs={"a": 1, "b": 2},
            )
            current = otel_trace.get_current_span()
    finally:
        client.shutdown()

    assert current is caller
    item_spans = [span for span in exported.get_finished_spans() if span.parent is None]
    assert len(item_spans) == 2
