"""A cleaner may change the format of a number, never the number itself."""

import pandas as pd
import pytest

from src.cleaning import generation
from src.cleaning.numbers import find_number_problem
from src.cleaning.request import build_column_cleaning_request
from src.cleaning.runtime import apply_cleaner_to_series
from src.cleaning.validation import validate_generated_cleaner_program
from src.core.models import ColumnCleanerProgram, ColumnCleaningRequest, FormatConsistencyFinding
from src.tools import build_column_format_facts

# Pattern found in a cleaner that the pipeline accepted: it stops after three digits
FAULTY_CODE = """
def clean_amount(value):
    import re
    text = str(value).strip()
    if re.fullmatch(r'\\d+(?:\\.\\d+)?', text):
        return text
    match = re.search(r'(?:\\d{1,3}(?:\\s?\\d{3})*|\\d+)(?:[.,]\\d+)?', text)
    return match.group(0).replace(',', '.') if match else None
"""
GOOD_CODE = """
def clean_amount(value):
    return str(value).replace('€', '').replace(' EUR', '').replace(',', '.')
"""


def build_program(code: str, column_name: str = "amount") -> ColumnCleanerProgram:
    """Wrap cleaner code in a program."""
    return ColumnCleanerProgram(column_name=column_name, function_name="clean_amount", python_code=code)


def build_request() -> ColumnCleaningRequest:
    """Build a request for a decimal column whose examples do not show the fault."""
    return ColumnCleaningRequest(
        dataset_name="sample",
        column_name="amount",
        expected_pattern="decimal numeric string",
        semantic_hint="amount",
        target_dtype="Float64",
        target_role="measure",
        dominant_example_values=["10.5"],
        example_inconsistent_values=["€256.5"],
        suggested_strategy="test"
    )


@pytest.mark.parametrize(("original", "cleaned"), [
    ("€25667.3", "25667.3"),
    ("713512,58", "713512.58"),
    ("1.234,56", "1234.56"),
    ("1,234.56", "1234.56"),
    ("1 234 567,8", "1234567.8"),
    ("1.234", "1234"),
    ("1.234", "1.234"),
    ("724.1800000000001 EUR", "724.18"),
    ("2,0", "2"),
    ("-5 EUR", "-5"),
    ("(5)", "-5"),
    ("1.5e3", "1500"),
    ("50%", "0.5"),
    ("2 mln", "2000000"),
    ("06", "6"),
    ("mese 2", "2"),
    ("Settembre 2024", "9"),
    ("23", "2023"),
    ("anno 2024", "2024"),
    ("LUG-2024", "202407"),
    ("sett. 24", "202409"),
    ("2024-01", "202401"),
    ("01/2024", "202401"),
    ("2024.01", "202401"),
    ("01 2024", "202401"),
    ("11/03/2024", "20240311"),
    ("Rata 2024", "2024-01")
])
def test_reformatted_numbers_are_accepted(original: str, cleaned: str) -> None:
    """The same number in another format is fine, and unclear values are not judged."""
    assert find_number_problem(original, cleaned) is None


@pytest.mark.parametrize(("original", "cleaned"), [
    ("€25667.3", "256"),
    ("€6583887536.34", "658388753"),
    ("713512,58", "71351258"),
    ("-1", "1"),
    ("mese -1", "1"),
    ("99", "9"),
    ("6,5", "6"),
    ("Rata 2024", "202401"),
    ("2024", "202401"),
    ("LUG-2024", "202408")
])
def test_changed_numbers_are_found(original: str, cleaned: str) -> None:
    """A different number or a month that is not stated is a problem."""
    assert find_number_problem(original, cleaned) is not None


def test_validator_rejects_a_cleaner_that_changes_numbers() -> None:
    """The full column is checked, not only the examples in the request."""
    column = pd.Series(["10.5", "€256.5", "€25667.3"])
    issues = validate_generated_cleaner_program(build_request(), build_program(FAULTY_CODE), column_values=column)
    assert [(issue.category, issue.input_value) for issue in issues] == [("numeric_value_changed", "€25667.3")]
    assert validate_generated_cleaner_program(build_request(), build_program(GOOD_CODE), column_values=column) == []


def test_apply_keeps_the_original_when_the_number_would_change() -> None:
    """A faulty cleaner that is already saved cannot write a wrong number."""
    cleaned, report = apply_cleaner_to_series(pd.Series(["10.5", "€256.5", "€25667.3", None]), build_program(FAULTY_CODE))
    assert cleaned.tolist()[:3] == ["10.5", "256.5", "€25667.3"]
    assert report.changed_rows == 1
    assert "€25667.3" in report.unresolved_risks[0]


def test_period_without_month_is_not_given_one() -> None:
    """The request asks for a null, so the value is kept and reported."""
    frame = pd.DataFrame({"period": ["202401"] * 20 + ["2024-02", "Rata 2024"]})
    finding = FormatConsistencyFinding(column_name="period", expected_pattern="YYYYMM", inconsistent_rows=2, example_inconsistent_values=["2024-02", "Rata 2024"], evidence="test", suggested_strategy="test")
    request = build_column_cleaning_request("sample", "period", finding, build_column_format_facts(frame, "period"))
    assert "return None" in request.suggested_strategy
    assert "202401'" not in request.suggested_strategy


@pytest.mark.parametrize("use_async", [False, True])
def test_host_sets_the_column_name(monkeypatch: pytest.MonkeyPatch, use_async: bool) -> None:
    """A good cleaner is not lost because the model wrote another column name."""
    program = build_program(GOOD_CODE, column_name="dataset_name")

    def fake_run(*args: object, **kwargs: object) -> object:
        """Return the program as an agent result."""
        return type("Result", (), {"output": program})()

    async def fake_run_async(*args: object, **kwargs: object) -> object:
        """Async version of fake_run."""
        return fake_run()

    monkeypatch.setattr(generation, "run_agent_with_backoff", fake_run)
    monkeypatch.setattr(generation, "run_agent_with_backoff_async", fake_run_async)
    column = pd.Series(["10.5", "€256.5"])
    if use_async:
        accepted = generation.asyncio.run(generation.run_column_cleaner_program_async("sample", build_request(), column, max_attempts=1))
    else:
        accepted = generation.run_column_cleaner_program("sample", build_request(), column, max_attempts=1)
    assert accepted.column_name == "amount"
