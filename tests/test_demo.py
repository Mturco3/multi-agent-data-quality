"""Without a key the app shows saved runs and never starts the pipeline."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.core.models import FinalPipelineReport, NarrativeReport
from src.demo import SavedRun, has_saved_run, is_demo_mode, load_run, remove_project_path, save_run, saved_cleaned_path

PROJECT_DIR = Path(__file__).resolve().parents[1]
APP_PATH = str(PROJECT_DIR / "app.py")
DATASETS = sorted((PROJECT_DIR / "data").glob("*.csv"))
APP_TIMEOUT_SECONDS = 60


@pytest.mark.parametrize(("key", "expected"), [("", True), ("  ", True), ("test-key", False)])
def test_demo_mode_depends_on_the_key(monkeypatch: pytest.MonkeyPatch, key: str, expected: bool) -> None:
    """An empty key means demo mode."""
    monkeypatch.setenv("OPENAI_API_KEY", key)
    assert is_demo_mode() is expected


def test_app_modules_load_without_a_key() -> None:
    """A host without any key can still import the agents."""
    environment = {name: value for name, value in os.environ.items() if name != "OPENAI_API_KEY"}
    # A local .env must not add the key back
    code = "import dotenv; dotenv.load_dotenv = lambda *args, **kwargs: False; import src.core.agents"
    result = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_DIR, env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_saved_run_round_trip(tmp_path: Path) -> None:
    """A saved run is loaded back unchanged, with its cleaned CSV."""
    cleaned_path = tmp_path / "result.csv"
    cleaned_path.write_text("a\n1\n", encoding="utf-8")
    dataset_path = Path("example.csv")
    demo_dir = tmp_path / "demo"
    sections = [{"heading": f"Section {number}", "body": "Text"} for number in range(8)]
    saved_run = SavedRun(
        dataset_file="example.csv",
        model="test-model",
        run_date="2026-12-29",
        stages=[{"title": "SCHEMA", "caption": "names", "status": "done", "lines": ["ok"]}],
        final_report=FinalPipelineReport(dataset_name="example", validation_summary={}, cleaning_summary="", verification_summary="", summary=""),
        narrative_report=NarrativeReport(title="Report", executive_summary="Text", sections=sections, recommendations=["a", "b", "c"])
    )
    assert not has_saved_run(dataset_path, demo_dir)
    save_run(dataset_path, saved_run, cleaned_path, demo_dir)
    assert has_saved_run(dataset_path, demo_dir)
    assert load_run(dataset_path, demo_dir) == saved_run
    assert saved_cleaned_path(dataset_path, demo_dir).read_text(encoding="utf-8") == "a\n1\n"


def test_saved_paths_are_relative() -> None:
    """The project folder is removed in both ways a path is written."""
    file_path = PROJECT_DIR / "data" / "spesa.csv"
    run_json = json.dumps([str(file_path), file_path.as_posix()])
    assert json.loads(remove_project_path(run_json)) == [str(Path("data/spesa.csv")), "data/spesa.csv"]


@pytest.mark.parametrize("run_path", sorted((PROJECT_DIR / "demo").glob("*/run.json")), ids=lambda path: path.parent.name)
def test_published_runs_have_no_personal_paths(run_path: Path) -> None:
    """No saved run may contain a home folder."""
    run_json = run_path.read_text(encoding="utf-8")
    assert not re.search(r"[A-Za-z]:[\\\\/]+Users|/home/|/Users/", run_json)


@pytest.mark.parametrize("dataset_path", DATASETS, ids=lambda path: path.stem)
def test_demo_shows_every_bundled_dataset(monkeypatch: pytest.MonkeyPatch, dataset_path: Path) -> None:
    """Each bundled dataset can be opened without a key, with uploads off."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT_SECONDS).run()
    assert not app.get("file_uploader")
    app.radio[0].set_value(dataset_path.name).run()
    assert not app.exception
    assert app.session_state["pipeline_done"]
    assert app.session_state["final_report"] is not None
    assert len(app.session_state["stage_entries"]) == 11
    assert app.session_state["final_report"].dataset_name == dataset_path.stem
    assert any(caption.value.startswith("Saved run of") for caption in app.caption)
    assert not any(button.label in ("Run pipeline", "Reset") for button in app.button)
    assert not any("not yet available" in caption.value for caption in app.caption)


def test_demo_opens_with_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """A visitor sees a finished run without clicking anything."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT_SECONDS).run()
    assert not app.exception
    assert app.session_state["pipeline_done"]
    assert any(expander.label == "Schema Validation" for expander in app.expander)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("## Anomaly Detection\n\nText\n## Outliers\n#### Small", "Text\n### Outliers\n#### Small"),
        ("Anomaly Detection found nothing.", "Anomaly Detection found nothing."),
        ("## Overview\nText", "### Overview\nText"),
        ("", "")
    ]
)
def test_section_titles_are_not_repeated(monkeypatch: pytest.MonkeyPatch, body: str, expected: str) -> None:
    """The title is shown once, and the other titles are smaller."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    from app import clean_section_body
    assert clean_section_body("Anomaly Detection", body) == expected


def test_app_with_a_key_keeps_the_live_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a key the upload and the run button work as before."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    app = AppTest.from_file(APP_PATH, default_timeout=APP_TIMEOUT_SECONDS)
    app.session_state["dataset_path"] = DATASETS[0]
    app.session_state["dataset_name"] = DATASETS[0].stem
    app.run()
    assert not app.exception
    assert app.get("file_uploader")
    assert any(button.label == "Run pipeline" for button in app.button)
