import logging

from typing import Any

import hydra

from dotenv import load_dotenv
from hydra.utils import instantiate
from lm_eval.evaluator import simple_evaluate
from hydra.core.hydra_config import DictConfig
from lm_eval.config.evaluate_config import EvaluatorConfig

from themis import table_print
from themis.hydra import simple_eval_args, register_resolvers
from themis.meta.constants import CONFIG_PATH

_ = load_dotenv()
register_resolvers()

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=str(CONFIG_PATH), config_name="eval")
def experiment_entry(config: DictConfig) -> dict[str, Any]:
    eval_config: EvaluatorConfig = instantiate(config.cli)
    eval_config._configure()
    table_print(eval_config)

    eval_dict = simple_eval_args(config=eval_config)
    eval_dict["model"] = instantiate(config.interface)

    return simple_evaluate(**eval_dict)


if __name__ == "__main__":
    experiment_entry()
