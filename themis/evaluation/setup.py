import random

import numpy as np

from lm_eval.tasks import TaskManager, get_task_dict
from lm_eval.utils import set_torch_seed
from lm_eval.evaluator_utils import get_task_list

from themis.meta.constants import TASKS_PATH


def set_seeds(seed: list[int]) -> None:
    random_seed, numpy_seed, torch_seed, *_ = seed
    random.seed(random_seed)
    np.random.seed(numpy_seed)
    set_torch_seed(torch_seed)


def load_tasks(names: str | list[str], fewshot_seed: int) -> dict:
    """Themis tasks only, by name or pattern, with their fewshot seed set."""
    names = names.split(",") if isinstance(names, str) else names
    task_manager = TaskManager(include_path=str(TASKS_PATH), include_defaults=False)

    if missing := [name for name in names if not task_manager.match_tasks([name])]:
        raise ValueError(f"Tasks not found: {', '.join(missing)}")

    task_dict = get_task_dict(task_manager.match_tasks(names), task_manager)
    for task in (output.task for output in get_task_list(task_dict)):
        task.set_fewshot_seed(seed=fewshot_seed)  # the per_doc sampler draws with it

    return task_dict
