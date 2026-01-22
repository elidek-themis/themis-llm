import json
import shutil

from typing import Any
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Iterable

from lm_eval.utils import handle_non_serializable


@dataclass(frozen=True)
class RunDirectory:
    """The output directory of an evaluation job and the files it holds."""

    path: Path

    @property
    def results_file(self) -> Path:
        return self.path / "results.json"

    def samples_file(self, task: str) -> Path:
        return self.path / f"samples_{task}.jsonl"

    def has_results(self) -> bool:
        return self.results_file.exists()

    def write_results(self, results: dict[str, Any]) -> None:
        self.results_file.write_text(_dumps(results, indent=2), encoding="utf-8")

    def write_samples(self, task: str, samples: Iterable[dict[str, Any]]) -> None:
        lines = (_dumps(sample) + "\n" for sample in samples)
        self.samples_file(task).write_text("".join(lines), encoding="utf-8")

    def remove(self) -> None:
        shutil.rmtree(self.path)


def _dumps(data: dict[str, Any], indent: int | None = None) -> str:
    return json.dumps(data, indent=indent, ensure_ascii=False, default=handle_non_serializable)
