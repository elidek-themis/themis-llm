from typing import Any
from pathlib import Path
from functools import cached_property
from dataclasses import field, dataclass

import pandas as pd

from themis.data.run import RunDirectory
from themis.meta.constants import EXPERIMENTS_PATH


@dataclass(frozen=True)
class Experiment:
    directory: RunDirectory
    _samples: dict[str, pd.DataFrame] = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def name(self) -> str:
        return f"{self.directory.path.parent.name}/{self.directory.path.name}"

    @cached_property
    def meta(self) -> dict[str, Any]:
        return self.directory.read_meta()

    @property
    def model(self) -> str:
        return self.meta["model"]["name"]

    @property
    def variant(self) -> str:
        return self.meta["model"]["variant"]

    @property
    def label(self) -> dict[str, str]:
        return {"run": self.name, "model": self.model, "variant": self.variant}

    @cached_property
    def tasks(self) -> list[str]:
        return self.directory.tasks()

    @cached_property
    def results(self) -> dict[str, Any]:
        return self.directory.read_results()

    def samples(self, task: str) -> pd.DataFrame:
        """The task's samples, each with its doc, read on first use."""
        if task not in self._samples:
            docs = {line["doc_id"]: line["doc"] for line in self.directory.read_docs(task)}
            samples = pd.DataFrame(self.directory.read_samples(task))
            samples["doc"] = samples["doc_id"].map(docs)
            self._samples[task] = samples
        return self._samples[task]


class Experiments:
    def __init__(self, path: Path = EXPERIMENTS_PATH):
        self.path = path
        self.experiments = [Experiment(RunDirectory(file.parent)) for file in sorted(path.glob("*/*/results.json"))]

    @cached_property
    def runs(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                **experiment.label,
                "path": experiment.meta["model"]["path"],
                "interface": experiment.meta["model"]["interface"],
                "date": experiment.meta["date"],
                "commit": experiment.meta["commit"],
                "seed": experiment.meta["seed"],
                "limit": experiment.meta["limit"],
            }
            for experiment in self.experiments
        )

    def with_task(self, task: str) -> list[Experiment]:
        return [experiment for experiment in self.experiments if task in experiment.tasks]

    def results(self, task: str) -> pd.DataFrame:
        return pd.DataFrame({**experiment.label, **experiment.results[task]} for experiment in self.with_task(task))

    def samples(self, task: str) -> pd.DataFrame:
        return pd.concat(
            [experiment.samples(task).assign(**experiment.label) for experiment in self.with_task(task)],
            ignore_index=True,
        )

    def __repr__(self) -> str:
        return f"Experiments({self.path}, runs={len(self.experiments)})"
