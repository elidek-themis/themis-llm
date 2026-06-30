from typing import Any
from datetime import UTC, datetime

from lm_eval.loggers.utils import get_git_commit_hash
from lm_eval.config.evaluate_config import EvaluatorConfig

from themis.meta.cli import table_print


def run_info(config: EvaluatorConfig, model: dict[str, Any]) -> dict[str, Any]:
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": get_git_commit_hash(),
        "model": model | {"interface": config.model, "args": config.model_args},
        "seed": config.seed,
        "limit": config.limit,
    }


__all__ = ["run_info", "table_print"]
