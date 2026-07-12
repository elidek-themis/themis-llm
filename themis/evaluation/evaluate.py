from typing import Any

from lm_eval.api.model import LM, CachingLM
from lm_eval.evaluator import evaluate as lm_eval_evaluate
from lm_eval.config.evaluate_config import EvaluatorConfig

from themis.data import Run
from themis.meta import run_info
from themis.evaluation.setup import set_seeds, load_tasks


def evaluate(lm: LM, config: EvaluatorConfig, model: dict[str, Any]) -> Run | None:
    """Evaluate `lm` on the config's tasks and return the run to write, None on ranks other than 0."""
    meta = run_info(config, model)
    set_seeds(config.seed)
    task_dict = load_tasks(config.tasks, fewshot_seed=config.seed[3])

    if config.use_cache:
        lm = CachingLM(lm, f"{config.use_cache}_rank{lm.rank}.db")

    cache_requests = str(config.cache_requests).lower()  # true, refresh or false
    if output := lm_eval_evaluate(
        lm=lm,
        task_dict=task_dict,
        limit=config.limit,
        cache_requests=cache_requests in {"true", "refresh"},
        rewrite_requests_cache=cache_requests == "refresh",
        bootstrap_iters=0,
        write_out=config.write_out,
        log_samples=True,
        apply_chat_template=config.apply_chat_template,
        fewshot_as_multiturn=config.fewshot_as_multiturn,
    ):
        samples, docs = {}, {}
        for task, task_samples in output["samples"].items():
            samples[task] = [trim(sample) for sample in task_samples]
            docs[task] = unique_docs(task_samples)

        return Run(meta=meta, results=output["results"], samples=samples, docs=docs)


def trim(sample: dict[str, Any]) -> dict[str, Any]:
    return {
        "doc_id": sample["doc_id"],
        "filter": sample["filter"],
        "target": sample["target"],
        "metrics": {metric: sample[metric] for metric in sample["metrics"]},
        "resps": sample["resps"],
        "filtered_resps": sample["filtered_resps"],
    }


def unique_docs(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {sample["doc_id"]: sample["doc"] for sample in samples}
    return [{"doc_id": doc_id, "doc": doc} for doc_id, doc in by_id.items()]
