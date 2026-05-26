import importlib
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_evolve_namespace_imports():
    pipeline_module = importlib.import_module("Evolve.pipeline")
    cognition_module = importlib.import_module("Evolve.cognition")
    database_module = importlib.import_module("Evolve.database")

    assert hasattr(pipeline_module, "Pipeline")
    assert hasattr(cognition_module, "Cognition")
    assert hasattr(database_module, "Database")


def test_main_help_runs():
    result = subprocess.run(
        [sys.executable, "main.py", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Automated Experiment Evolution" in result.stdout
