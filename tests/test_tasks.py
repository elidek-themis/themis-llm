from pathlib import Path

from lm_eval.tasks import TaskManager
from lm_eval.utils import load_yaml_config


def test_every_task_file_is_indexed(task_manager: TaskManager) -> None:
    """lm-eval leaves a task file it cannot read out of the index, with only a log line."""
    paths = (path for folder in task_manager.include_path for path in Path(folder).rglob("*.yaml"))
    configs = (load_yaml_config(path, mode="simple") for path in paths)
    tasks = {config["task"] for config in configs if isinstance(config.get("task"), str)}  # groups list theirs
    assert tasks == set(task_manager.all_subtasks)
