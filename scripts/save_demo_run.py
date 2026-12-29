"""Run the real app on one dataset and save the result for the public demo.

This calls the model and costs money. Usage:
    python scripts/save_demo_run.py data/spesa.csv
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.cleaning.paths import cleaned_dataset_path
from src.core.agents import MODEL
from src.demo import SavedRun, is_demo_mode, save_run

RUN_TIMEOUT_SECONDS = 1200


def main() -> None:
    """Run the pipeline through the app and save what the page shows."""
    dataset_path = PROJECT_DIR / "data" / Path(sys.argv[1]).name
    if not dataset_path.is_file():
        raise SystemExit(f"Dataset not found: {dataset_path}")
    if is_demo_mode():
        raise SystemExit("OPENAI_API_KEY is missing: a real run is needed.")

    app = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=RUN_TIMEOUT_SECONDS)
    app.session_state["dataset_path"] = dataset_path
    app.session_state["dataset_name"] = dataset_path.stem
    app.run()
    run_button = next(button for button in app.button if button.label == "Run pipeline")
    run_button.click().run()

    if app.exception:
        raise SystemExit(f"The run failed: {app.exception[0].value}")
    narrative_error = app.session_state["narrative_error"]
    if not app.session_state["pipeline_done"] or narrative_error:
        raise SystemExit(f"The run is not complete, nothing saved. Narrative error: {narrative_error}")

    saved_run = SavedRun(
        dataset_file=dataset_path.name,
        model=MODEL.split(":")[-1],
        run_date=date.today().isoformat(),
        stages=app.session_state["stage_entries"],
        final_report=app.session_state["final_report"].model_dump(),
        narrative_report=app.session_state["narrative_report"].model_dump()
    )
    run_dir = save_run(dataset_path, saved_run, cleaned_dataset_path(dataset_path))
    print(f"Saved run: {run_dir}")


if __name__ == "__main__":
    main()
