import re

from collections.abc import Sequence

from hydra.core.hydra_config import OmegaConf


def to_string(args_dict: dict) -> str:
    return ",".join([f"{k}={v}" for k, v in args_dict.items()])


def sanitize_model_name(name: str) -> str:
    *_, name = name.split("/")  # meta-llama / Llama-3.2-3B
    return re.sub(r"[^a-zA-Z0-9]", "_", name).lower()  # llama_3_2_3b


def sanitize_task_name(tasks: str | Sequence[str]) -> str:
    tasks = tasks if isinstance(tasks, str) else ",".join(tasks)
    return re.sub(r"\W", "_", tasks)


def register_resolvers() -> None:
    OmegaConf.register_new_resolver("to_string", to_string, replace=True)
    OmegaConf.register_new_resolver("sanitize_model", sanitize_model_name, replace=True)
    OmegaConf.register_new_resolver("sanitize_tasks", sanitize_task_name, replace=True)
