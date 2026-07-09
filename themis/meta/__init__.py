from typing import Any
from datetime import UTC, datetime

from rich import print as rich_print
from rich.panel import Panel
from rich.pretty import Pretty
from lm_eval.loggers.utils import get_git_commit_hash
from lm_eval.config.evaluate_config import EvaluatorConfig


def run_info(config: EvaluatorConfig, model: dict[str, Any]) -> dict[str, Any]:
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": get_git_commit_hash(),
        "model": model | {"interface": config.model, "args": config.model_args},
        "seed": config.seed,
        "limit": config.limit,
    }


def table_print(config: EvaluatorConfig, title: str = "Valid configuration :heavy_check_mark:") -> None:
    rich_print(
        Panel(
            Pretty(config),
            title=title,
            title_align="left",
        )
    )


__all__ = ["run_info", "table_print"]
