from lm_eval.api.registry import model_registry, filter_registry
from lm_eval.api.samplers import SAMPLER_REGISTRY

from themis.evaluation.sampler import PerDocSampler

# the names configs refer to, each module imported only when its name is used
model_registry.register("beam-lm", target="themis.evaluation.models.beam:BeamLM")
filter_registry.register("judge", target="themis.evaluation.judge.filter:JudgeFilter")
SAMPLER_REGISTRY["per_doc"] = PerDocSampler
