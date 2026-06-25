from lm_eval.api.samplers import SAMPLER_REGISTRY, ContextSampler


class PerDocSampler(ContextSampler):
    """Sampler that returns identical few-shots for all permutations of the same test doc."""

    def __init__(self, df=None, *, num_permutations: int = 2, rnd=None, **kwargs):
        super().__init__(df, rnd=rnd, **kwargs)

        self.num_permutations = num_permutations
        self.call_count = 0
        self.cache: list | None = None

    def _cached(self, n: int) -> list:
        if self.cache is None:
            self.cache = self.rnd.sample(self.fewshot_docs(), n)
        return self.cache

    def sample(self, n: int, eval_doc: dict | None = None) -> list:
        assert eval_doc is None, (
            "`eval_doc` should not be provided, PerDocSampler works for different eval and few-shot splits"
        )

        self.call_count += 1
        if self.call_count > self.num_permutations:
            self.call_count = 1
            self.cache = None

        return self._cached(n)


SAMPLER_REGISTRY["per_doc"] = PerDocSampler
