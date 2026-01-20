import re

from collections.abc import Sequence

from hydra.core.hydra_config import OmegaConf
from lm_eval.config.evaluate_config import EvaluatorConfig


def request_caching_arg_to_dict(cache_requests: str | None) -> dict[str, bool]:
    """Expand a cache_requests argument into simple_evaluate kwargs."""
    if cache_requests is None:
        return {}

    return {
        "cache_requests": cache_requests in {"true", "refresh"},
        "rewrite_requests_cache": cache_requests == "refresh",
        "delete_requests_cache": cache_requests == "delete",
    }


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


def simple_eval_args(config: EvaluatorConfig, bootstrap_iters: int = 0) -> dict:
    task_manager = config.process_tasks()
    tasks = config.tasks.split(",") if isinstance(config.tasks, str) else config.tasks

    seed_names = ["random_seed", "numpy_random_seed", "torch_random_seed", "fewshot_random_seed"]
    if isinstance(config.seed, int):
        seed_kwargs = dict.fromkeys(seed_names, config.seed)
    elif isinstance(config.seed, list):
        seed_kwargs = dict(zip(seed_names, config.seed))
    else:
        seed_kwargs = dict.fromkeys(seed_names, 1234)

    cache_kwargs = request_caching_arg_to_dict(cache_requests=config.cache_requests)

    return {
        "model": config.model,
        "model_args": config.model_args,
        "tasks": tasks,
        "task_manager": task_manager,
        "num_fewshot": config.num_fewshot,
        "batch_size": config.batch_size,
        "max_batch_size": config.max_batch_size,
        "device": config.device,
        "use_cache": config.use_cache,
        "limit": config.limit,
        "samples": config.samples,
        "bootstrap_iters": bootstrap_iters,
        "check_integrity": config.check_integrity,
        "write_out": config.write_out,
        "log_samples": config.log_samples,
        "system_instruction": config.system_instruction,
        "apply_chat_template": config.apply_chat_template,
        "fewshot_as_multiturn": config.fewshot_as_multiturn,
        "gen_kwargs": config.gen_kwargs,
        "verbosity": config.verbosity,
        "predict_only": config.predict_only,
        "confirm_run_unsafe_code": config.confirm_run_unsafe_code,
        "metadata": config.metadata,
        **seed_kwargs,
        **cache_kwargs,
    }
