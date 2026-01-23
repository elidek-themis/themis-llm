from typing import Any
from itertools import permutations

from datasets import Sequence
from lm_eval.api.task import ConfigurableTask
from lm_eval.api.instance import Instance


class PermutationTask(ConfigurableTask):
    """Evaluate every ordering of a doc's options, not only the one the dataset ships."""

    def __init__(self, config: dict, **kwargs: Any) -> None:
        config.pop("class", None)  # how the YAML selects this task, TaskConfig rejects it
        super().__init__(config=config)

    def download(self, *args: Any, **kwargs: Any) -> None:
        super().download(*args, **kwargs)
        if not isinstance(self.eval_docs.features.get("options"), Sequence):
            raise ValueError(f"{self.config.task} needs a list field 'options' in its docs")

    def build_all_requests(self, **kwargs: Any) -> None:
        # construct_requests is not given these, and it rebuilds the context of every ordering
        context_args = ("system_instruction", "apply_chat_template", "fewshot_as_multiturn", "chat_template")
        self._context_kwargs = {name: kwargs.get(name) for name in context_args}
        super().build_all_requests(**kwargs)

    def construct_requests(self, doc: dict, ctx: str, **kwargs: Any) -> list[Instance]:
        original, *reordered = [doc | {"options": list(options)} for options in permutations(doc["options"])]

        requests = self._requests(original, ctx, **kwargs)
        for permuted in reordered:
            requests += self._requests(permuted, self._context(permuted), **kwargs)

        for idx, request in enumerate(requests):
            request.idx = idx
        return requests

    def _context(self, doc: dict) -> str:
        return self.fewshot_context(
            doc,
            num_fewshot=self.config.num_fewshot or 0,
            gen_prefix=self.doc_to_prefix(doc),
            **self._context_kwargs,
        )

    def _requests(self, doc: dict, ctx: str, **kwargs: Any) -> list[Instance]:
        requests = super().construct_requests(doc=doc, ctx=ctx, **kwargs)
        return requests if isinstance(requests, list) else [requests]
