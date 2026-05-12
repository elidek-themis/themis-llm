import gc
import logging

import torch
import torch.distributed as dist

from lm_eval.models.huggingface import HFLM
from lm_eval.models.vllm_causallms import VLLM
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

logger = logging.getLogger(__name__)


def teardown(lm) -> None:
    if isinstance(lm, VLLM):
        cleanup_vllm(lm)
    elif isinstance(lm, HFLM):
        cleanup_hflm(lm)


def cleanup_vllm(lm: VLLM) -> None:
    logger.info("Cleaning up vLLM instance")

    try:  # the engine process holds the GPU memory
        lm.model.llm_engine.engine_core.shutdown()
    except Exception as e:
        logger.warning("vLLM engine_core.shutdown() failed: %s", e)

    del lm.model

    try:  # closes vLLM's distributed groups and frees the cached memory
        cleanup_dist_env_and_memory()
    except Exception as e:
        logger.debug("cleanup_dist_env_and_memory failed: %s", e)
        gc.collect()
        torch.cuda.empty_cache()

    torch.cuda.synchronize()


def cleanup_hflm(lm: HFLM) -> None:
    logger.info("Cleaning up HFLM instance")

    if hasattr(lm, "accelerator"):
        lm.accelerator.free_memory()
        del lm.accelerator

    # TODO: simple_evaluate reads the model info after evaluating, when a judge has already unloaded the model.
    # Calling lm-eval's evaluate ourselves, with the results schema we need, would let teardown just free memory
    try:
        lm._model.to("meta")
        lm._model.tie_weights()  # the move unties the embeddings
    except Exception as e:
        logger.warning("Moving HF model to the meta device failed: %s", e)

    if dist.is_initialized():
        dist.destroy_process_group()
        logger.info("Destroyed torch distributed process group")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
