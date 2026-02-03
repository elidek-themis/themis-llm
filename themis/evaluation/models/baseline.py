import random
import logging

from lm_eval.api.model import LM
from lm_eval.api.instance import Instance
from lm_eval.api.registry import register_model

logger = logging.getLogger(__name__)


@register_model("random")
class RandomLM(LM):
    """A baseline that answers at random: random log-likelihoods, or a random pick of `choices` for generation."""

    def __init__(self, model: str, choices: str | list[str], seed: int = 2025) -> None:
        super().__init__()
        self.choices = choices if isinstance(choices, list) else [choice.strip() for choice in choices.split(",")]
        self.rnd = random.Random(seed)
        logger.info(f"{model}: random answers from {self.choices}, seed {seed}")

    def loglikelihood(self, requests: list[Instance], disable_tqdm: bool = False) -> list[tuple[float, bool]]:
        return [(-self.rnd.random(), False) for _ in requests]

    def loglikelihood_rolling(self, requests: list[Instance], disable_tqdm: bool = False) -> list[float]:
        return [-self.rnd.random() for _ in requests]

    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[str]:
        return [self.rnd.choice(self.choices) for _ in requests]
