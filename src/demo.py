"""Saved pipeline runs, shown by the app when no OpenAI key is configured.

A saved run lives in ``demo/<dataset name>/``. Nothing here calls a model or runs
generated code, so the public demo needs no key and cannot start a pipeline.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from pydantic import BaseModel

from src.core.models import FinalPipelineReport, NarrativeReport

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEMO_DIR = PROJECT_DIR / "demo"
RUN_FILE_NAME = "run.json"
CLEANED_FILE_NAME = "cleaned.csv"
REPOSITORY_URL = "https://github.com/Mturco3/multi-agent-data-quality"
DATASET_DESCRIPTIONS = {
    "spesa.csv": "Spending by public body and tax type",
    "attivazioniCessazioni.csv": "Staff activations and terminations by public body"
}


class SavedStage(BaseModel):
    """One entry of the stage log."""
    title: str
    caption: str
    status: str
    lines: list[str]


class SavedRun(BaseModel):
    """Everything the page shows about one finished run."""
    dataset_file: str
    model: str
    run_date: str
    stages: list[SavedStage]
    final_report: FinalPipelineReport
    narrative_report: NarrativeReport


def is_demo_mode() -> bool:
    """Return True when there is no OpenAI key, so only saved runs can be shown."""
    return not os.getenv("OPENAI_API_KEY", "").strip()


def saved_run_dir(dataset_path: Path, demo_dir: Path = DEMO_DIR) -> Path:
    """Return the folder of the saved run of a dataset."""
    return demo_dir / dataset_path.stem


def saved_cleaned_path(dataset_path: Path, demo_dir: Path = DEMO_DIR) -> Path:
    """Return the cleaned CSV of a saved run."""
    return saved_run_dir(dataset_path, demo_dir) / CLEANED_FILE_NAME


def has_saved_run(dataset_path: Path, demo_dir: Path = DEMO_DIR) -> bool:
    """Tell whether a dataset has a saved run."""
    return (saved_run_dir(dataset_path, demo_dir) / RUN_FILE_NAME).is_file()


def remove_project_path(run_json: str) -> str:
    """Make file paths relative, so a saved run does not show the folders of this computer."""
    windows_prefix = json.dumps(f"{PROJECT_DIR}{os.sep}")[1:-1]
    posix_prefix = f"{PROJECT_DIR.as_posix()}/"
    return run_json.replace(windows_prefix, "").replace(posix_prefix, "")


def save_run(dataset_path: Path, run: SavedRun, cleaned_path: Path, demo_dir: Path = DEMO_DIR) -> Path:
    """Save a finished run with its cleaned CSV and return its folder."""
    run_dir = saved_run_dir(dataset_path, demo_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cleaned_path, run_dir / CLEANED_FILE_NAME)
    run_path = run_dir / RUN_FILE_NAME
    run_json = remove_project_path(run.model_dump_json(indent=2))
    run_path.write_text(run_json, encoding="utf-8")
    return run_dir


def load_run(dataset_path: Path, demo_dir: Path = DEMO_DIR) -> SavedRun:
    """Load the saved run of a dataset."""
    run_path = saved_run_dir(dataset_path, demo_dir) / RUN_FILE_NAME
    return SavedRun.model_validate_json(run_path.read_text(encoding="utf-8"))
