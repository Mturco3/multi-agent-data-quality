"""The apply stage must never lose a real value without reporting it."""

from pathlib import Path

import pandas as pd
import pytest

from src.cleaning.application import run_cleaner_application_with_plan
from src.cleaning.paths import cleaned_dataset_path, save_cleaner_manifest
from src.cleaning.remediation import _choose_keep_drop_columns
from src.core.cache import save_schema_handoff
from src.core.models import CleaningReport, GeneratedCleanerArtifact, RemediationAction, RemediationPlan, SchemaColumnEntry, SchemaHandoff


def build_schema_entry(name: str, dtype: str, non_null_rows: int, rename: str | None = None) -> SchemaColumnEntry:
    """Build a schema entry; a rename suggestion marks the name as invalid."""
    return SchemaColumnEntry(
        name=name,
        pandas_dtype=dtype,
        rationale="test",
        non_null_rows=non_null_rows,
        distinct_non_null_values=1,
        numeric_parse_pct=0,
        datetime_parse_pct=0,
        empty_like_pct=0,
        naming_valid=rename is None,
        rename_suggestion=rename
    )


def build_action(action_type: str, target: dict) -> RemediationAction:
    """Build a planned action that is applied automatically."""
    return RemediationAction(
        action_id=action_type,
        action_type=action_type,
        object_type="column",
        target=target,
        source_check="test",
        confidence="high",
        risk_level="low",
        auto_apply=True,
        status="planned",
        reason="test"
    )


def apply_plan(folder: Path, frame: pd.DataFrame, dtypes: dict[str, str], actions: list[RemediationAction], cleaners: dict[str, str] | None = None) -> tuple[pd.DataFrame, CleaningReport, list[str]]:
    """Run the apply stage on a small CSV and return the cleaned text, the report and the action statuses."""
    csv_path = folder / "sample.csv"
    frame.to_csv(csv_path, index=False)
    entries = [build_schema_entry(name, dtype, len(frame)) for name, dtype in dtypes.items()]
    handoff = SchemaHandoff(dataset_name="sample", total_rows=len(frame), total_columns=len(entries), columns=entries)
    save_schema_handoff(csv_path, handoff)
    artifacts = []
    for column_name, code in (cleaners or {}).items():
        code_path = folder / f"{column_name}.py"
        code_path.write_text(code, encoding="utf-8")
        artifacts.append(GeneratedCleanerArtifact(column_name=column_name, function_name="clean_column", code_path=str(code_path), changed_rows=0, summary="test"))
    save_cleaner_manifest(csv_path, artifacts)
    plan = RemediationPlan(dataset_name="sample", actions=actions)
    report, _, plan = run_cleaner_application_with_plan(csv_path, plan)
    cleaned = pd.read_csv(cleaned_dataset_path(csv_path), dtype=str, keep_default_na=False)
    return cleaned, report, [action.status for action in plan.actions]


@pytest.mark.parametrize(
    ("dtype", "values", "unreadable"),
    [
        ("Int64", ["6", "0 unità", "2"], "0 unità"),
        ("Float64", ["10.5", "1.234,56", "3.5"], "1.234,56"),
        ("datetime64[ns]", ["2024-01-02", "03/01/2024", "2024-01-05"], "03/01/2024"),
        ("boolean", ["true", "maybe", "false"], "maybe")
    ]
)
def test_cast_keeps_and_reports_unreadable_values(tmp_path: Path, dtype: str, values: list[str], unreadable: str) -> None:
    """A cast that cannot read a value leaves the column as it was and says so."""
    frame = pd.DataFrame({"measure": values})
    action = build_action("cast_dtype", {"column_name": "measure", "target_dtype": dtype})
    cleaned, report, statuses = apply_plan(tmp_path, frame, {"measure": dtype}, [action])
    assert cleaned["measure"].tolist() == values
    assert statuses == ["proposed_not_applied"]
    assert any("measure" in risk and unreadable in risk for risk in report.unresolved_risks)


def test_cast_still_applies_to_readable_values(tmp_path: Path) -> None:
    """A readable column with a real gap is cast without any warning."""
    frame = pd.DataFrame({"row": ["a", "b", "c"], "measure": ["6.0", None, "2.0"]})
    action = build_action("cast_dtype", {"column_name": "measure", "target_dtype": "Int64"})
    cleaned, report, statuses = apply_plan(tmp_path, frame, {"measure": "Int64"}, [action])
    assert cleaned["measure"].tolist() == ["6", "", "2"]
    assert statuses == ["applied"]
    assert report.unresolved_risks == []


def test_cleaner_cannot_blank_real_values(tmp_path: Path) -> None:
    """Values that a cleaner would blank are kept and reported; placeholders may still be blanked."""
    frame = pd.DataFrame({"measure": ["2 unità", "-50", "?", "7"]})
    code = "def clean_column(value):\n    digits = str(value).replace(' unità', '')\n    return digits if digits.isdigit() else None\n"
    cleaned, report, _ = apply_plan(tmp_path, frame, {"measure": "Int64"}, [], {"measure": code})
    assert cleaned["measure"].tolist() == ["2", "-50", "", "7"]
    assert len(report.unresolved_risks) == 1
    assert "-50" in report.unresolved_risks[0]


def test_duplicate_choice_prefers_the_fuller_column() -> None:
    """Coverage matters more than a tidy name."""
    full = build_schema_entry("Full Name", "string", 200, "full_name")
    short = build_schema_entry("short", "string", 25)
    schema_map = {"Full Name": full, "short": short}
    assert _choose_keep_drop_columns("short", "Full Name", schema_map) == ("Full Name", "short")


@pytest.mark.parametrize(
    ("second", "expected_columns", "expected_status"),
    [
        (["a", None, None], ["first"], "applied"),
        (["a", None, "c"], ["first", "second"], "proposed_not_applied")
    ]
)
def test_duplicate_column_is_dropped_only_when_nothing_is_lost(tmp_path: Path, second: list[str | None], expected_columns: list[str], expected_status: str) -> None:
    """A duplicate column stays when it fills a gap in the kept column."""
    frame = pd.DataFrame({"first": ["a", "b", None], "second": second})
    action = build_action("drop_exact_duplicate_column", {"keep_column": "first", "drop_column": "second"})
    cleaned, report, statuses = apply_plan(tmp_path, frame, {"first": "string", "second": "string"}, [action])
    assert cleaned.columns.tolist() == expected_columns
    assert statuses == [expected_status]
    assert bool(report.unresolved_risks) == (expected_status != "applied")


def test_column_without_cleaner_keeps_its_values_and_is_reported(tmp_path: Path) -> None:
    """When no cleaner exists for a planned column, the action fails with a warning."""
    frame = pd.DataFrame({"measure": ["1", "2 unità"]})
    action = build_action("generate_cleaner", {"column_name": "measure", "expected_pattern": "integer"})
    cleaned, report, statuses = apply_plan(tmp_path, frame, {"measure": "Int64"}, [action])
    assert cleaned["measure"].tolist() == ["1", "2 unità"]
    assert statuses == ["failed"]
    assert any("no cleaner could be generated" in risk for risk in report.unresolved_risks)
