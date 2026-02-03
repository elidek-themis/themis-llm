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

    _drop(lm, "model", "tokenizer", "_config", "lora_request")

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

    if hasattr(lm, "_model"):
        try:  # off the GPU first, or empty_cache() below frees nothing
            lm._model.cpu()
        except Exception as e:
            logger.warning("Moving HF model to CPU before delete failed: %s", e)

    _drop(lm, "_model", "tokenizer", "_config")

    if dist.is_initialized():
        dist.destroy_process_group()
        logger.info("Destroyed torch distributed process group")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _drop(obj: object, *names: str) -> None:
    for name in names:
        if hasattr(obj, name):
            delattr(obj, name)
