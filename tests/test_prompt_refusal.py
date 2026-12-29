"""A prompt refused by the model provider must not stop the run or hide a column."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic_ai.exceptions import ModelHTTPError

from src.cleaning import generation, verification
from src.cleaning.paths import cleaned_dataset_path, load_cleaner_manifest
from src.core.cache import save_schema_handoff
from src.core.models import ColumnCleanerProgram, ColumnConsistencyReport, ConsistencyValidationReport, FormatConsistencyFinding, SchemaColumnEntry, SchemaHandoff
from src.tools.common_tools import PromptRefusedError, run_agent_with_backoff, run_agent_with_backoff_async
from src.validation import completeness, consistency


class FakeAgent:
    """Agent that raises or returns the prepared outcomes in order."""

    name = "fake"

    def __init__(self, outcomes: list) -> None:
        """Store the outcomes and count the calls."""
        self.outcomes = outcomes
        self.calls = 0

    def run_sync(self, prompt: str, **kwargs: object) -> object:
        """Return the next outcome, or raise it when it is an error."""
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def run(self, prompt: str, **kwargs: object) -> object:
        """Async version of run_sync."""
        return self.run_sync(prompt)


def build_error(code: str) -> ModelHTTPError:
    """Build the 400 error that the provider returns."""
    return ModelHTTPError(status_code=400, model_name="test", body={"message": "refused", "code": code})


def run_sync_or_async(agent: FakeAgent, use_async: bool) -> object:
    """Run the agent through the sync or the async wrapper."""
    if use_async:
        return asyncio.run(run_agent_with_backoff_async(agent, "prompt"))
    return run_agent_with_backoff(agent, "prompt")


def build_finding(column_name: str) -> FormatConsistencyFinding:
    """Build a finding with two inconsistent rows, whatever extra fields the model needs."""
    return FormatConsistencyFinding.model_construct(column_name=column_name, expected_pattern="integer", inconsistent_rows=2, example_inconsistent_values=["2 unità"], example_valid_values=["1"], suggested_strategy="test")


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Write a small CSV with its schema and return the path."""
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"first": ["1", "2 unità", "x"], "second": ["a", "b", None]}).to_csv(csv_path, index=False)
    entries = [
        SchemaColumnEntry(name=name, pandas_dtype="string", rationale="test", non_null_rows=3, distinct_non_null_values=3, numeric_parse_pct=0, datetime_parse_pct=0, empty_like_pct=0, naming_valid=True)
        for name in ("first", "second")
    ]
    save_schema_handoff(csv_path, SchemaHandoff(dataset_name="sample", total_rows=3, total_columns=2, columns=entries))
    return csv_path


@pytest.mark.parametrize("use_async", [False, True])
def test_refused_prompt_gets_one_more_try(use_async: bool) -> None:
    """A single refusal is recovered by the second try."""
    agent = FakeAgent([build_error("invalid_prompt"), "answer"])
    assert run_sync_or_async(agent, use_async) == "answer"


@pytest.mark.parametrize("use_async", [False, True])
def test_prompt_refused_twice_is_not_sent_again(use_async: bool) -> None:
    """The same prompt is never sent more than twice."""
    agent = FakeAgent([build_error("invalid_prompt")] * 6)
    with pytest.raises(PromptRefusedError):
        run_sync_or_async(agent, use_async)
    assert agent.calls == 2


def test_other_bad_requests_are_not_retried() -> None:
    """A different 400 error still surfaces immediately."""
    agent = FakeAgent([build_error("invalid_api_parameter")] * 2)
    with pytest.raises(ModelHTTPError):
        run_agent_with_backoff(agent, "prompt")
    assert agent.calls == 1


@pytest.mark.parametrize("max_workers", [1, 2])
@pytest.mark.parametrize("refused", [{"first"}, {"first", "second"}])
def test_generation_skips_only_the_refused_columns(dataset: Path, monkeypatch: pytest.MonkeyPatch, max_workers: int, refused: set[str]) -> None:
    """Other columns still get a cleaner, and the stage finishes even when all are refused."""
    findings = [build_finding("first"), build_finding("second")]
    monkeypatch.setattr(generation, "run_format_consistency_validation", lambda *args, **kwargs: SimpleNamespace(format_consistency_findings=findings))
    monkeypatch.setattr(generation, "build_column_cleaning_request", lambda dataset_name, column_name, *args, **kwargs: SimpleNamespace(column_name=column_name, example_inconsistent_values=[]))

    def fake_program(dataset_name: str, request: SimpleNamespace, *args: object, **kwargs: object) -> ColumnCleanerProgram:
        """Refuse the chosen columns and return a cleaner for the others."""
        if request.column_name in refused:
            raise PromptRefusedError("refused")
        return ColumnCleanerProgram(column_name=request.column_name, function_name="clean", python_code="def clean(value):\n    return value", example_transformations=[], verification_summary="ok")

    async def fake_program_async(*args: object, **kwargs: object) -> ColumnCleanerProgram:
        """Async version of fake_program."""
        return fake_program(*args, **kwargs)

    monkeypatch.setattr(generation, "run_column_cleaner_program", fake_program)
    monkeypatch.setattr(generation, "run_column_cleaner_program_async", fake_program_async)
    generation.run_cleaner_generation(dataset, max_workers=max_workers)
    assert {artifact.column_name for artifact in load_cleaner_manifest(dataset)} == {"first", "second"} - refused


@pytest.mark.parametrize("max_workers", [1, 2])
def test_refused_check_is_listed_as_unchecked(dataset: Path, monkeypatch: pytest.MonkeyPatch, max_workers: int) -> None:
    """A column that could not be checked is reported by name."""
    def fake_check(df: pd.DataFrame, column_name: str, *args: object, **kwargs: object) -> ColumnConsistencyReport:
        """Refuse the first column."""
        if column_name == "first":
            raise PromptRefusedError("refused")
        return ColumnConsistencyReport(finding=None, summary="ok")

    async def fake_check_async(*args: object, **kwargs: object) -> ColumnConsistencyReport:
        """Async version of fake_check."""
        return fake_check(*args, **kwargs)

    monkeypatch.setattr(consistency, "run_column_format_check", fake_check)
    monkeypatch.setattr(consistency, "run_column_format_check_async", fake_check_async)
    report = consistency.run_format_consistency_validation(dataset, max_workers=max_workers)
    assert report.unchecked_columns == ["first"]


def test_verification_never_calls_an_unchecked_column_resolved(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a second check, the column counts as unchanged."""
    before = ConsistencyValidationReport(dataset_name="sample", total_rows=3, format_consistency_findings=[], summary="test")
    before.format_consistency_findings.append(build_finding("first"))
    monkeypatch.setattr(verification, "load_consistency", lambda path: before)
    cleaned_path = cleaned_dataset_path(dataset)
    cleaned_path.parent.mkdir(parents=True)
    cleaned_path.write_text(dataset.read_text(encoding="utf-8"), encoding="utf-8")
    after = ConsistencyValidationReport(dataset_name="sample", total_rows=3, unchecked_columns=["first"], summary="test")
    monkeypatch.setattr(verification, "run_format_consistency_validation", lambda *args, **kwargs: after)
    report = verification.run_verify(dataset)
    assert [diff.status for diff in report.diffs] == ["unchanged"]
    assert report.unchecked_columns == ["first"]


def test_completeness_falls_back_to_the_local_profile(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing values are still found when the agent is refused."""
    def refuse(*args: object, **kwargs: object) -> None:
        """Refuse every prompt."""
        raise PromptRefusedError("refused")

    monkeypatch.setattr(completeness, "run_agent_with_backoff", refuse)
    report = completeness.run_completeness_analysis(dataset)
    assert report.columns_with_missing_values == ["second"]
