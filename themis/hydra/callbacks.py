import os
import logging

from abc import ABC, abstractmethod
from typing import Any
from pathlib import Path

from omegaconf import DictConfig
from huggingface_hub import HfApi
from hydra.core.utils import JobReturn, JobStatus
from hydra.experimental.callback import Callback

from themis.data import Run, RunDirectory

logger = logging.getLogger(__name__)


class EvaluationCallback(Callback, ABC):
    """Act on the output directory of an evaluation job once it ends."""

    def on_job_start(self, config: DictConfig, **kwargs: Any) -> None:
        self.config = config
        self.directory = RunDirectory(Path(config.hydra.runtime.output_dir))

    def on_job_end(self, config: DictConfig, job_return: JobReturn, **kwargs: Any) -> None:
        if job_return.status == JobStatus.COMPLETED:
            self.on_success(job_return.return_value)
        else:
            self.on_failure()

    @abstractmethod
    def on_success(self, run: Run | None) -> None: ...

    def on_failure(self) -> None:
        pass


class JSONCallback(EvaluationCallback):
    """Write the run into its directory."""

    def on_success(self, run: Run | None) -> None:
        if run is None:  # not rank 0
            return
        self.directory.write(run)
        logger.info(f"Saved the run of {len(run.samples)} task(s) to {self.directory.path}")

    def on_failure(self) -> None:
        if not self.directory.has_results():
            logger.info(f"Removing the directory of the failed job: {self.directory.path}")
            self.directory.remove()


class HubSyncCallback(EvaluationCallback):
    """Upload the run directory to a bucket on the Hugging Face Hub, if one is set."""

    def __init__(self, bucket_id: str | None = None) -> None:
        self.bucket_id = bucket_id

    def on_success(self, run: Run | None) -> None:
        if not self.bucket_id:
            return

        token = os.getenv("HF_TOKEN")
        if not token:
            logger.warning("HF_TOKEN is not set, skipping the upload to the hub")
            return

        dest = f"hf://buckets/{self.bucket_id}/{self.config.experiment_path}"
        try:
            HfApi(token=token).sync_bucket(str(self.directory.path), dest, quiet=True)
        except Exception:
            logger.exception(f"Failed to upload {self.directory.path} to {dest}")
            return
        logger.info(f"Uploaded {self.directory.path} to {dest}")
