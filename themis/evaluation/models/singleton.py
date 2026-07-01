import json
import atexit
import logging

from lm_eval.api.model import LM
from lm_eval.api.registry import get_model
from lm_eval.models.utils_hf import clear_torch_cache
from lm_eval.models.huggingface import HFLM
from lm_eval.models.vllm_causallms import VLLM

from themis.evaluation.models.cleanup import teardown

logger = logging.getLogger(__name__)


class LoadedModel:
    """The one hf or vllm model kept loaded, reused across the jobs of a Hydra multirun."""

    def __init__(self) -> None:
        self.key: str | None = None
        self.lm: LM | None = None
        atexit.register(self.unload)

    def load(self, model: str, model_args: dict, additional_config: dict | None = None) -> LM:
        cls = get_model(model)
        if not issubclass(cls, (HFLM, VLLM)):  # holds no memory to free, e.g. an api model
            return cls.create_from_arg_obj(model_args, additional_config or {})

        key = json.dumps({"model": model, "model_args": model_args}, sort_keys=True)
        if self._is_loaded(key):
            logger.info(f"Reusing the loaded {model} model")
            return self.lm

        self.unload()
        logger.info(f"Loading a {model} model with {model_args}")
        self.lm = cls.create_from_arg_obj(model_args, additional_config or {})
        self.key = key
        return self.lm

    def unload(self) -> None:
        if self.lm is None:
            return

        lm, self.lm, self.key = self.lm, None, None
        logger.info(f"Unloading the {type(lm).__name__} model")
        teardown(lm)
        clear_torch_cache()

    def _is_loaded(self, key: str) -> bool:
        return self.lm is not None and self.key == key


_loaded = LoadedModel()
load_model = _loaded.load
unload_model = _loaded.unload
