import os
import shutil
import subprocess
import sys
from pathlib import Path

from Evolve.cognition import Cognition
from Evolve.database import Database
from Evolve.utils.structures import CognitionItem, Node


REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_COGNITION_DIR = REPO_ROOT / "experiments" / "circle_packing_demo" / "cognition_data"


def test_database_and_cognition_work_without_optional_backends(tmp_path, monkeypatch):
    monkeypatch.setenv("EVOLVE_DISABLE_SENTENCE_TRANSFORMERS", "1")
    monkeypatch.setenv("EVOLVE_DISABLE_FAISS", "1")

    database = Database(storage_dir=tmp_path / "database")
    node_id = database.add(
        Node(
            name="baseline",
            motivation="optimize batching throughput",
            analysis="shorter requests should have priority",
            score=1.0,
        )
    )

    similar = database.search_similar("batching throughput", top_k=1)
    assert similar
    assert similar[0].id == node_id

    cognition = Cognition(storage_dir=tmp_path / "cognition")
    item_id = cognition.add(
        CognitionItem(
            content="Prefer incremental diffs over full rewrites when a program is already strong.",
            source="test",
        )
    )

    retrieved = cognition.search("incremental diffs", top_k=1)
    assert retrieved
    assert retrieved[0].id == item_id


def test_init_cognition_script_runs_offline():
    if DEMO_COGNITION_DIR.exists():
        shutil.rmtree(DEMO_COGNITION_DIR)

    env = os.environ.copy()
    env["EVOLVE_DISABLE_SENTENCE_TRANSFORMERS"] = "1"
    env["EVOLVE_DISABLE_FAISS"] = "1"

    result = subprocess.run(
        [sys.executable, "experiments/circle_packing_demo/init_cognition.py"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    try:
        assert result.returncode == 0, result.stderr
        assert "Cognition initialization complete." in result.stdout
    finally:
        if DEMO_COGNITION_DIR.exists():
            shutil.rmtree(DEMO_COGNITION_DIR)
