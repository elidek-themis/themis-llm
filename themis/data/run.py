import json
import shutil

from typing import Any
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Iterable

from lm_eval.utils import handle_non_serializable


@dataclass
class Run:
    """What an evaluation job stores: how it ran, the aggregated results, and each task's samples and docs."""

    meta: dict[str, Any]
    results: dict[str, Any]
    samples: dict[str, list[dict[str, Any]]]
    docs: dict[str, list[dict[str, Any]]]


@dataclass(frozen=True)
class RunDirectory:
    """The output directory of an evaluation job and the files it holds."""

    path: Path

    @property
    def run_file(self) -> Path:
        return self.path / "run.json"

    @property
    def results_file(self) -> Path:
        return self.path / "results.json"

    def samples_file(self, task: str) -> Path:
        return self.path / "samples" / f"{task}.jsonl"

    def docs_file(self, task: str) -> Path:
        return self.path / "docs" / f"{task}.jsonl"

    def has_results(self) -> bool:
        return self.results_file.exists()

    def write(self, run: Run) -> None:
        _write_json(self.run_file, run.meta)
        for task, samples in run.samples.items():
            _write_jsonl(self.samples_file(task), samples)
        for task, docs in run.docs.items():
            _write_jsonl(self.docs_file(task), docs)
        _write_json(self.results_file, run.results)  # last, it marks a complete run

    def remove(self) -> None:
        shutil.rmtree(self.path)


def _dumps(data: Any, indent: int | None = None) -> str:
    return json.dumps(data, indent=indent, ensure_ascii=False, default=handle_non_serializable)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(_dumps(data, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, lines: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(_dumps(line) + "\n" for line in lines), encoding="utf-8")
