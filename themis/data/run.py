import json
import shutil

from typing import Any
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Iterable

from lm_eval.utils import handle_non_serializable


class JSON:
    @staticmethod
    def dumps(data: Any, indent: int | None = None) -> str:
        return json.dumps(data, indent=indent, ensure_ascii=False, default=handle_non_serializable)

    @staticmethod
    def read(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def write(path: Path, data: dict[str, Any]) -> None:
        path.write_text(JSON.dumps(data, indent=2), encoding="utf-8")


class JSONL:
    @staticmethod
    def read(path: Path) -> list[dict[str, Any]]:
        with path.open(encoding="utf-8") as file:
            return [json.loads(line) for line in file]

    @staticmethod
    def write(path: Path, lines: Iterable[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(JSON.dumps(line) + "\n" for line in lines), encoding="utf-8")


@dataclass
class Run:
    meta: dict[str, Any]
    results: dict[str, Any]
    samples: dict[str, list[dict[str, Any]]]
    docs: dict[str, list[dict[str, Any]]]


@dataclass(frozen=True)
class RunDirectory:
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

    def tasks(self) -> list[str]:
        return sorted(file.stem for file in self.path.glob("samples/*.jsonl"))

    def has_results(self) -> bool:
        return self.results_file.exists()

    def write(self, run: Run) -> None:
        JSON.write(self.run_file, run.meta)

        for task, samples in run.samples.items():
            JSONL.write(self.samples_file(task), samples)

        for task, docs in run.docs.items():
            JSONL.write(self.docs_file(task), docs)

        JSON.write(self.results_file, run.results)  # last, it marks a complete run

    def read_meta(self) -> dict[str, Any]:
        return JSON.read(self.run_file)

    def read_results(self) -> dict[str, Any]:
        return JSON.read(self.results_file)

    def read_samples(self, task: str) -> list[dict[str, Any]]:
        return JSONL.read(self.samples_file(task))

    def read_docs(self, task: str) -> list[dict[str, Any]]:
        return JSONL.read(self.docs_file(task))

    def remove(self) -> None:
        shutil.rmtree(self.path)
