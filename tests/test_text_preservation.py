"""Codes keep their leading zeros and text keeps its capitals."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.cleaning.application import run_cleaner_application_with_plan
from src.cleaning.paths import cleaned_dataset_path, save_cleaner_manifest, save_generated_cleaner
from src.cleaning.runtime import apply_cleaner_to_series
from src.core.cache import save_completeness, save_schema_handoff
from src.core.models import ColumnCleanerProgram, CompletenessAnalysisReport, DatasetDtypeInference, RemediationPlan, SchemaColumnEntry, SchemaHandoff
from src.tools import load_dataset_frame
from src.validation import schema

REGIONS = ["01", "03", "11", "08", "15", "03"]


def schema_column(name: str, dtype: str, string_role: str | None = None, rename: str | None = None) -> SchemaColumnEntry:
    """Build a schema entry with only the fields that matter here."""
    return SchemaColumnEntry(name=name, pandas_dtype=dtype, string_role=string_role, rationale="", non_null_rows=1, distinct_non_null_values=1, numeric_parse_pct=0, datetime_parse_pct=0, empty_like_pct=0, naming_valid=rename is None, rename_suggestion=rename)


def clean(folder: Path, frame: pd.DataFrame, columns: list[SchemaColumnEntry]) -> tuple[pd.DataFrame, RemediationPlan]:
    """Run the apply stage without cleaners and return the cleaned file as text, with the plan."""
    dataset_path = folder / "example.csv"
    frame.to_csv(dataset_path, index=False)
    save_schema_handoff(dataset_path, SchemaHandoff(dataset_name="example", total_rows=len(frame), total_columns=len(columns), columns=columns))
    save_completeness(dataset_path, CompletenessAnalysisReport(dataset_name="example", total_rows=len(frame), total_columns=len(columns), overall_completeness_pct=100, summary=""))
    save_cleaner_manifest(dataset_path, [])
    _report, _executions, plan = run_cleaner_application_with_plan(dataset_path, RemediationPlan(dataset_name="example"))
    cleaned = pd.read_csv(cleaned_dataset_path(dataset_path), dtype=str, keep_default_na=False)
    return cleaned, plan


@pytest.mark.parametrize("values", [REGIONS, [*REGIONS, ""], [*REGIONS, "?"]])
def test_padded_codes_are_loaded_as_text(tmp_path: Path, values: list[str]) -> None:
    """A code column is not read as numbers, also when a value is missing."""
    csv_path = tmp_path / "codes.csv"
    pd.DataFrame({"region": values, "other": "x"}).to_csv(csv_path, index=False)
    assert load_dataset_frame(csv_path)["region"].tolist()[:6] == REGIONS


@pytest.mark.parametrize("values", [["1", "2", "03", "4", "5", "6", "12"], ["0", "10", "250"], ["0.5", "1.25", "3.0"]])
def test_other_numbers_are_still_loaded_as_numbers(tmp_path: Path, values: list[str]) -> None:
    """A few padded months, zeros and decimals do not make a code column."""
    csv_path = tmp_path / "numbers.csv"
    pd.DataFrame({"number": values}).to_csv(csv_path, index=False)
    assert pd.api.types.is_numeric_dtype(load_dataset_frame(csv_path)["number"])


@pytest.mark.parametrize("values", [REGIONS, [*REGIONS, ""]])
def test_a_number_cast_keeps_padded_codes(tmp_path: Path, values: list[str]) -> None:
    """The zeros stay in the cleaned file even when the schema asks for integers."""
    frame = pd.DataFrame({"region": values, "other": "x"})
    cleaned, _plan = clean(tmp_path, frame, [schema_column("region", "Int64")])
    assert cleaned["region"].tolist() == values


def test_a_cleaner_cannot_remove_leading_zeros() -> None:
    """A generated cleaner that shortens codes is not applied to them."""
    program = ColumnCleanerProgram(column_name="region", function_name="clean", python_code="def clean(value):\n    return str(int(value))", summary="")
    cleaned, report = apply_cleaner_to_series(pd.Series(REGIONS), program)
    assert cleaned.tolist() == REGIONS
    assert any("leading zeros" in risk for risk in report.unresolved_risks)


def test_capitals_are_kept_and_variants_unified(tmp_path: Path) -> None:
    """The most common spelling wins, and the change is listed in the plan."""
    frame = pd.DataFrame({"office": ["Roma Nord", "Roma Nord", "ROMA NORD", "Bari"]})
    cleaned, plan = clean(tmp_path, frame, [schema_column("office", "string", "categorical")])
    assert cleaned["office"].tolist() == ["Roma Nord", "Roma Nord", "Roma Nord", "Bari"]
    actions = [action for action in plan.actions if action.action_type == "unify_letter_case"]
    assert [(action.target["column_name"], action.status, action.preview_stats["changed_rows"]) for action in actions] == [("office", "applied", 1)]


@pytest.mark.parametrize("role", ["identifier", "free_text", "name"])
def test_ids_and_free_text_are_not_touched(tmp_path: Path, role: str) -> None:
    """Two IDs can differ only by a capital letter."""
    values = ["aB1", "AB1", "aB1"]
    cleaned, plan = clean(tmp_path, pd.DataFrame({"code": values}), [schema_column("code", "string", role)])
    assert cleaned["code"].tolist() == values
    assert plan.actions == []


def test_a_renamed_column_with_a_suffix_is_also_unified(tmp_path: Path) -> None:
    """The second column with the same name uses its own schema entry."""
    frame = pd.DataFrame({"office": ["1", "2", "3"], "OFFICE": ["Bari", "Bari", "BARI"]})
    columns = [schema_column("office", "Int64"), schema_column("OFFICE", "string", "categorical", rename="office")]
    cleaned, _plan = clean(tmp_path, frame, columns)
    assert cleaned["office_2"].tolist() == ["Bari", "Bari", "Bari"]
    assert cleaned["office"].tolist() == ["1", "2", "3"]


def test_the_schema_keeps_padded_codes_as_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even if the model asks for integers, codes with leading zeros are planned as text."""
    csv_path = tmp_path / "example.csv"
    pd.DataFrame({"region": REGIONS, "amount": ["1", "2", "3", "4", "5", "6"]}).to_csv(csv_path, index=False)
    inference = DatasetDtypeInference(columns=[{"column_name": name, "pandas_dtype": "Int64", "numeric_role": "code", "rationale": ""} for name in ["region", "amount"]])
    monkeypatch.setattr(schema, "run_dtype_inference", lambda path: inference)
    monkeypatch.setattr(schema, "run_agent_with_backoff", lambda *args, **kwargs: SimpleNamespace(output=SimpleNamespace(summary="")))
    columns = {column.name: column for column in schema.run_schema_validation(csv_path).columns}
    assert (columns["region"].pandas_dtype, columns["region"].string_role) == ("string", "identifier")
    assert columns["amount"].pandas_dtype == "Int64"
