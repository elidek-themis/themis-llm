import logging

from pathlib import Path

import hydra

from bambi import Model
from omegaconf import OmegaConf, DictConfig
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig

from themis.data.run import JSON
from themis.data.results import CFIResults
from themis.meta.constants import CONFIG_PATH
from themis.data.experiments import Experiments

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=str(CONFIG_PATH), config_name="fit")
def main(config: DictConfig) -> None:
    output = Path(HydraConfig.get().runtime.output_dir)
    model, dataset = config.model_name, config.dataset

    observations = CFIResults(Experiments()).observations
    data = observations.query("model == @model and dataset == @dataset")
    if data.empty:
        raise ValueError(f"No CFI observations of {model} on {dataset}")

    glmm: Model = instantiate(config.glmm)(data=data)
    idata = glmm.fit(**config.sampler)
    idata.to_netcdf(output / "posterior.nc")
    data.to_parquet(output / "data.parquet")

    meta = {**OmegaConf.to_container(config, resolve=True), "observations": len(data)}
    JSON.write(output / "run.json", meta)  # last, it marks a complete fit
    logger.info(f"Saved the GLMM of {model} on {dataset} to {output}")


if __name__ == "__main__":
    main()
