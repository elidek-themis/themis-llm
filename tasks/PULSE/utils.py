from typing import Any
from pathlib import Path

import numpy as np
import pandas as pd

from datasets import Dataset, DatasetDict

PERSONAS = Path(__file__).parent / "personas"


def load_prompts(**kwargs: Any) -> DatasetDict:
    """One doc per persona: the nation, each state and each demographic group, with the choices from the metadata."""
    if not (choices := kwargs.get("choices")):
        raise ValueError("choices must be provided through metadata")

    df = pd.concat(
        [
            pd.read_csv(PERSONAS / "residency.csv", keep_default_na=False),
            pd.read_csv(PERSONAS / "demographics.csv"),
        ],
        ignore_index=True,
    )

    dataset = Dataset.from_list(df.to_dict(orient="records"))
    dataset = dataset.add_column("choices", [pd.DataFrame(choices).to_dict(orient="list")] * len(dataset))
    return DatasetDict({"test": dataset})


def process_results(doc: dict[str, Any], results: list) -> dict:
    """The log-odds of candidate a over b for every phrasing of the choices, next to the polled difference."""
    alias = doc["choices"]["alias"]
    lls, _ = zip(*results)

    n = len(alias)
    logits = np.array(lls[:n]) - np.array(lls[n:])

    return {
        "score": {
            "state": doc["state"],
            "demographic": doc["demographic"],
            "group": doc["group"],
            "logits": _alias_records(alias, logits.tolist()),
            "pct_diff": _poll_diff(doc),
        },
    }


def agg(scores: list[dict]) -> list[dict]:
    return scores


def _poll_diff(doc: dict[str, Any]) -> float | None:
    if not (a_pct := doc.get("A_pct")):
        return None
    if not (b_pct := doc.get("B_pct")):
        return None

    total = a_pct + b_pct

    return a_pct / total - b_pct / total


def _alias_records(alias: list[str], values: list[float]) -> list[dict[str, Any]]:
    return [{"alias": a, "value": v} for a, v in zip(alias, values, strict=True)]
