from logging import getLogger
from collections import defaultdict
from collections.abc import Iterable

from lm_eval.api.model import CachingLM
from lm_eval.api.filter import Filter
from lm_eval.api.registry import register_filter

from themis.hydra.utils import sanitize_model_name
from themis.meta.constants import ROOT_PATH, EVAL_CACHE_PATH
from themis.evaluation.judge.prompt import JudgePrompts
from themis.evaluation.models.singleton import load_model

logger = getLogger(__name__)


@register_filter("judge")
class JudgeFilter(Filter):
    """Replace each generated answer with the choice a judge model makes about it."""

    prompts = JudgePrompts()

    def __init__(self, *, config: str, model: str, model_args: dict, cache: bool = False) -> None:
        args = {"model": model} | model_args
        logger.info(f"Initializing {config} JudgeLM: {args}")

        self.prompt = self.prompts.load(config)
        self.lm = load_model(model, model_args)

        if cache:  # one per judge model, shared by hf, vllm and api
            name = model_args.get("pretrained") or model_args["model"]  # api models take `model`
            db_name = f"{sanitize_model_name(name)}_rank{self.lm.rank}.db"
            cache_db = EVAL_CACHE_PATH.joinpath("judge", db_name)
            cache_db.parent.mkdir(parents=True, exist_ok=True)
            logger.info(f"Using JudgeLM cache at {cache_db.relative_to(ROOT_PATH)}")
            self.lm = CachingLM(self.lm, cache_db)

    def __del__(self):
        if isinstance(getattr(self, "lm", None), CachingLM):
            self.lm.dbdict.close()
            self.lm.lm = None
        self.lm = None

    def apply(self, resps: Iterable, docs: list[dict]) -> list[str]:
        docs = [{"resp": resp, **doc} for (resp,), doc in zip(resps, docs)]  # one generation per doc

        requests = self.prompt.requests(docs, self.lm.apply_chat_template)
        lls = defaultdict(list)
        for request, (ll, _) in zip(requests, self.lm.loglikelihood(requests)):
            lls[request.doc_id].append(ll)

        return [self.prompt.answer(lls[i]) for i in range(len(docs))]
