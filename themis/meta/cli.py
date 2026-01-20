from rich import print as rich_print
from rich.panel import Panel
from rich.pretty import Pretty
from lm_eval.config.evaluate_config import EvaluatorConfig


def table_print(config: EvaluatorConfig, title: str = "Valid configuration :heavy_check_mark:") -> None:
    pretty = Pretty(config)
    panel = Panel(pretty, title=title, title_align="left")
    rich_print(panel)
