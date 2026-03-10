import os
import logging

from abc import ABC, abstractmethod
from typing import Any
from pathlib import Path

from omegaconf import DictConfig
from huggingface_hub import HfApi
from hydra.core.utils import JobReturn, JobStatus
from hydra.experimental.callback import Callback

from themis.data import RunDirectory

logger = logging.getLogger(__name__)


class EvaluationCallback(Callback, ABC):
    """Act on the output directory of an evaluation job once it ends."""

    def on_job_start(self, config: DictConfig, **kwargs: Any) -> None:
        self.config = config
        self.run = RunDirectory(Path(config.hydra.runtime.output_dir))

    def on_job_end(self, config: DictConfig, job_return: JobReturn, **kwargs: Any) -> None:
        if job_return.status == JobStatus.COMPLETED:
            self.on_success(job_return.return_value)
        else:
            self.on_failure()

    @abstractmethod
    def on_success(self, results: dict[str, Any]) -> None: ...

    def on_failure(self) -> None:
        pass


class JSONCallback(EvaluationCallback):
    """Write the results and each task's samples into the run directory."""

    def on_success(self, results: dict[str, Any]) -> None:
        samples = results.pop("samples", {})
        self.run.write_results({**results, "model_name": self.config.model})
        for task, task_samples in samples.items():
            self.run.write_samples(task, task_samples)
        logger.info(f"Saved the results of {len(samples)} task(s) to {self.run.path}")

    def on_failure(self) -> None:
        if not self.run.has_results():
            logger.info(f"Removing the directory of the failed job: {self.run.path}")
            self.run.remove()


class HubSyncCallback(EvaluationCallback):
    """Upload the run directory to a dataset repo on the Hugging Face Hub."""

    def __init__(self, repo_id: str, private: bool = False) -> None:
        self.repo_id = repo_id
        self.private = private

    def on_success(self, results: dict[str, Any]) -> None:
        token = os.getenv("HF_TOKEN")
        if not token:
            logger.warning("HF_TOKEN is not set, skipping the upload to the hub")
            return

        path_in_repo = self.config.experiment_path
        api = HfApi(token=token)
        try:
            api.create_repo(self.repo_id, repo_type="dataset", private=self.private, exist_ok=True)
            api.upload_folder(
                repo_id=self.repo_id,
                repo_type="dataset",
                folder_path=self.run.path,
                path_in_repo=path_in_repo,
                commit_message=f"Sync {path_in_repo}",
            )
        except Exception:
            logger.exception(f"Failed to upload {self.run.path} to {self.repo_id}/{path_in_repo}")
            return
        logger.info(f"Uploaded {self.run.path} to {self.repo_id}/{path_in_repo}")
