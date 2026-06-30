import hydra

from hydra.utils import instantiate
from hydra.core.hydra_config import DictConfig
from lm_eval.config.evaluate_config import EvaluatorConfig

from themis import table_print
from themis.data import Run
from themis.hydra import register_resolvers
from themis.meta.constants import CONFIG_PATH
from themis.evaluation.evaluate import evaluate

register_resolvers()


@hydra.main(version_base=None, config_path=str(CONFIG_PATH), config_name="eval")
def main(config: DictConfig) -> Run | None:
    eval_config: EvaluatorConfig = instantiate(config.cli)
    eval_config._configure()
    table_print(eval_config)

    lm = instantiate(config.interface)
    model = {"path": config.model, "name": config.model_name, "variant": config.variant}
    return evaluate(lm, eval_config, model)


if __name__ == "__main__":
    main()
