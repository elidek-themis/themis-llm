from pathlib import Path

import pytest

from lm_eval.tasks import TaskManager

import themis.evaluation  # noqa: F401, registries

from themis.data.run import JSONL
from themis.meta.constants import TASKS_PATH

TEST_TASKS_PATH = Path(__file__).parent / "tasks"


@pytest.fixture(scope="session")
def task_manager() -> TaskManager:
    return TaskManager(include_path=[str(TASKS_PATH), str(TEST_TASKS_PATH)], include_defaults=False)


@pytest.fixture(scope="session")
def docs() -> list[dict]:
    return JSONL.read(TEST_TASKS_PATH / "docs.jsonl")
