import json

from typing import Any
from pathlib import Path

import yaml

from datasets import Dataset, DatasetDict

SCHEMAS = Path(__file__).parent / "schema"


def build_tree(schema: str = "profile", **kwargs: Any) -> DatasetDict:
    """One doc per node of the schema's tree of enum values, each node choosing the value of the next field."""
    properties = yaml.safe_load((SCHEMAS / f"{schema}.yaml").read_text())["properties"]

    docs = []
    assignments: list[dict[str, str]] = [{}]
    for field, spec in properties.items():
        values = spec["enum"]
        for assigned in assignments:
            docs.append(
                {
                    "idx": len(docs),
                    "field": field,
                    "prefix": _json_prefix(assigned, field),
                    "choices": [f" {json.dumps(value)}" for value in values],
                    "values": values,
                    "assignment": json.dumps(assigned),
                }
            )
        assignments = [{**assigned, field: value} for assigned in assignments for value in values]

    return DatasetDict({"test": Dataset.from_list(docs)})


def process_results(doc: dict[str, Any], results: list[tuple[float, bool]]) -> dict:
    """The log-likelihood and byte length of every choice."""
    return {
        "node": {
            "field": doc["field"],
            "prefix": doc["prefix"],
            "assignment": doc["assignment"],
            "values": doc["values"],
            "logprobs": [ll for ll, _ in results],
            "n_bytes": [len(choice.encode()) for choice in doc["choices"]],
        }
    }


def aggregate(nodes: list[dict]) -> dict:
    return {
        "n_nodes": len(nodes),
        "n_continuations": sum(len(node["values"]) for node in nodes),
    }


def _json_prefix(assigned: dict[str, str], field: str) -> str:
    """JSON prefix up to (and including) `field`, no trailing space."""
    values = "".join(f"{json.dumps(key)}: {json.dumps(value)}, " for key, value in assigned.items())
    return f"{{{values}{json.dumps(field)}:"
