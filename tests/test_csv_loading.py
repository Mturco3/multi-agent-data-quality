"""Files are read as they are written, and the code 'NA' is not a missing value."""

from pathlib import Path

import pandas as pd
import pytest

from src.cleaning.application import run_cleaner_application_with_plan
from src.cleaning.paths import cleaned_dataset_path, save_cleaner_manifest, save_generated_cleaner
from src.core.cache import save_completeness, save_schema_handoff
from src.core.models import ColumnCleanerProgram, CompletenessAnalysisReport, CompletenessColumnFinding, RemediationPlan, SchemaColumnEntry, SchemaHandoff
from src.tools import build_completeness_profile, load_dataset_frame
from src.tools.common_tools import real_value_mask

PROVINCES = ["RM", "NA", "MI", "TO", "BA", "FI", "null", ""]


def write_provinces(folder: Path) -> Path:
    """Write a CSV with province codes, a yes/no column and a number column that all contain NA."""
    csv_path = folder / "provinces.csv"
    rows = [f"{code},{answer},{number}" for code, answer, number in zip(PROVINCES, ["si", "no", "NA", "si", "no", "si", "no", "si"], ["1", "NA", "3", "4", "5", "6", "7", "8"], strict=True)]
    csv_path.write_text("\n".join(["province,answer,number", *rows]), encoding="utf-8")
    return csv_path


@pytest.mark.parametrize("dtype", [None, str])
def test_na_is_kept_only_among_two_letter_codes(tmp_path: Path, dtype: type | None) -> None:
    """Napoli stays, while NA in a yes/no or a number column is still missing."""
    frame = load_dataset_frame(write_provinces(tmp_path), dtype=dtype)
    assert frame["province"].tolist()[:6] == PROVINCES[:6]
    assert frame["province"].isna().tolist()[6:] == [True, True]
    assert frame["answer"].isna().sum() == 1
    assert frame["number"].isna().sum() == 1


def test_na_code_counts_as_a_real_value(tmp_path: Path) -> None:
    """The profile does not report Napoli as missing."""
    frame = load_dataset_frame(write_provinces(tmp_path))
    assert real_value_mask(frame["province"]).tolist() == [True] * 6 + [False] * 2
    profile = build_completeness_profile(frame, "provinces")
    counts = {column.column_name: column.missing_like_count for column in profile.columns}
    assert counts == {"province": 2, "answer": 1, "number": 1}


def test_na_code_survives_the_apply_stage(tmp_path: Path) -> None:
    """Even when the completeness agent lists NA as a placeholder, the code is not blanked."""
    csv_path = write_provinces(tmp_path)
    entry = SchemaColumnEntry(name="province", pandas_dtype="string", rationale="test", non_null_rows=6, distinct_non_null_values=6, numeric_parse_pct=0, datetime_parse_pct=0, empty_like_pct=0, naming_valid=True)
    save_schema_handoff(csv_path, SchemaHandoff(dataset_name="provinces", total_rows=8, total_columns=3, columns=[entry]))
    finding = CompletenessColumnFinding(column_name="province", completeness_pct=75, missing_like_count=2, missing_like_examples=["NA"], recommended_action="test")
    save_completeness(csv_path, CompletenessAnalysisReport(dataset_name="provinces", total_rows=8, total_columns=3, overall_completeness_pct=90, per_column=[finding], summary="test"))
    save_cleaner_manifest(csv_path, [])
    run_cleaner_application_with_plan(csv_path, RemediationPlan(dataset_name="provinces"))
    cleaned = pd.read_csv(cleaned_dataset_path(csv_path), dtype=str, keep_default_na=False)
    assert cleaned["province"].str.upper().tolist() == ["RM", "NA", "MI", "TO", "BA", "FI", "", ""]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
@pytest.mark.parametrize("separator", [",", ";", "\t", "|"])
def test_common_csv_formats_are_read(tmp_path: Path, encoding: str, separator: str) -> None:
    """Separator and encoding are recognised, also with a separator inside quotes."""
    csv_path = tmp_path / "sample.csv"
    lines = [separator.join(["ente", "note"]), separator.join(["Forlì", f'"a{separator}b"'])]
    csv_path.write_bytes("\n".join(lines).encode(encoding))
    frame = load_dataset_frame(csv_path)
    assert frame.to_dict("records") == [{"ente": "Forlì", "note": f"a{separator}b"}]


def test_decimal_commas_in_a_semicolon_file(tmp_path: Path) -> None:
    """Italian Excel writes 1,5 for one and a half."""
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("ente;importo\nRoma;1,5\nMilano;2,5\n", encoding="utf-8")
    assert load_dataset_frame(csv_path)["importo"].tolist() == [1.5, 2.5]


def test_similar_column_names_have_separate_cleaner_files(tmp_path: Path) -> None:
    """Saving a second cleaner does not overwrite the first one."""
    names = ["regione_sede", "regione%sede", "Regione Sede"]
    paths = []
    for name in names:
        program = ColumnCleanerProgram(column_name=name, function_name="clean", python_code=f"# {name}")
        paths.append(save_generated_cleaner(tmp_path / "x.csv", program))
    assert [path.read_text(encoding="utf-8").strip() for path in paths] == [f"# {name}" for name in names]
