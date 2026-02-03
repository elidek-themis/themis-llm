import logging

from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM

logger = logging.getLogger(__name__)


@register_model("cache")
class CacheLM(HFLM):
    """Answer only from lm-eval's response cache, without loading the model."""

    def __init__(self, model: str, model_args: dict) -> None:
        self.pretrained = model_args["pretrained"]
        logger.info(f"Answering from the cache of {self.pretrained}")
        self._create_tokenizer(**model_args, tokenizer=None)
        self._rank = 0
        self._world_size = 1
        self.chat_template_args = {}

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        raise AssertionError("CacheLM answers from the cache, this request is not in it")

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise AssertionError("CacheLM answers from the cache, this request is not in it")

    def generate_until(self, requests, disable_tqdm: bool = False):
        raise AssertionError("CacheLM answers from the cache, this request is not in it")

    def get_model_info(self) -> dict:
        return {"model": self.pretrained}
