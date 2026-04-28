import logging

from vllm.inputs import TokensPrompt
from lm_eval.api.instance import Instance
from lm_eval.api.registry import register_model
from vllm.sampling_params import BeamSearchParams
from lm_eval.models.vllm_causallms import VLLM

logger = logging.getLogger(__name__)


@register_model("beam-lm", "beam_lm")
class BeamLM(VLLM):
    def __init__(self, k: int = 100, **kwargs):
        # beam search explores k beams in parallel, request 2k logprobs per step
        # to ensure at least k valid candidates remain after filtering invalid tokens
        kwargs["max_logprobs"] = 2 * k
        kwargs["batch_size"] = "auto"
        super().__init__(**kwargs)
        self.k = int(k)

    def _loglikelihood_tokens(self, *args, **kwargs):
        raise NotImplementedError()

    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[list[str]]:
        context, (gen_kwargs, *_) = zip(*(req.args for req in requests))
        prompt_token_ids = self.tok_encode(context)
        token_prompts = [TokensPrompt(prompt_token_ids=ids, prompt=ctx) for ids, ctx in zip(prompt_token_ids, context)]

        max_tokens = gen_kwargs.get("max_gen_tokens", 1)
        temperature = gen_kwargs.get("temperature", 0.0)

        params = BeamSearchParams(
            beam_width=self.k,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        logger.info(f"Running beam search with beam width {self.k}, max tokens {max_tokens}, temperature {temperature}")
        outputs = self.model.beam_search(token_prompts, params, use_tqdm=not disable_tqdm)

        logger.info(f"Processing Top-{self.k}")
        results = []
        for tokens, output in zip(prompt_token_ids, outputs):
            len_ctx = len(tokens)
            sequences = output.sequences
            beams = [seq.tokens[len_ctx:] for seq in sequences]
            results.append(self.tokenizer.batch_decode(beams))

        return results
