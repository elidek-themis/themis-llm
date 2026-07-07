import json

from functools import cached_property

import numpy as np
import pandas as pd

from themis.data.experiments import Experiments

TASKS = ["persona_base", "persona_instruct"]
KEYS = ["model", "variant", "temperature"]


class PersonaResults:
    def __init__(self, experiments: Experiments, temperatures: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5)):
        self.experiments = experiments
        self.temperatures = temperatures

    @cached_property
    def nodes(self) -> pd.DataFrame:
        """Log-likelihood and byte length of every value at every node of the profile tree, per model and variant."""
        rows = []
        for task in TASKS:
            for sample in self.experiments.samples(task).to_dict("records"):
                node = sample["metrics"]["node"]
                for value, logprob, n_bytes in zip(node["values"], node["logprobs"], node["n_bytes"], strict=True):
                    rows.append(
                        {
                            "model": sample["model"],
                            "variant": sample["variant"],
                            "prefix": node["prefix"],
                            **json.loads(node["assignment"]),
                            "field": node["field"],
                            "value": value,
                            "logprob": logprob,
                            "n_bytes": n_bytes,
                        }
                    )

        return pd.DataFrame(rows)

    @cached_property
    def values(self) -> dict[str, list[str]]:
        """The fields in the order they are generated, each with its values in schema order."""
        return {field: list(values["value"].unique()) for field, values in self.nodes.groupby("field", sort=False)}

    @property
    def fields(self) -> list[str]:
        return list(self.values)

    @cached_property
    def conditionals(self) -> pd.DataFrame:
        """P(value | the fields before it) at every node: a softmax of the byte-normalized log-likelihoods."""
        nodes = pd.concat([self.nodes.assign(temperature=t) for t in self.temperatures], ignore_index=True)
        logit = nodes["logprob"] / nodes["n_bytes"] / nodes["temperature"]
        node = [nodes[column] for column in [*KEYS, "prefix"]]
        weight = np.exp(logit - logit.groupby(node).transform("max"))

        return nodes.assign(p=weight / weight.groupby(node).transform("sum"))

    @cached_property
    def joint(self) -> pd.DataFrame:
        """P of every complete profile, the product of the conditionals along its path."""
        joint = None
        for i, field in enumerate(self.fields):
            parents = self.fields[:i]
            step = self.conditionals.query("field == @field")[[*KEYS, *parents, "value", "p"]]
            step = step.rename(columns={"value": field, "p": f"p_{field}"})
            joint = step if joint is None else joint.merge(step, on=[*KEYS, *parents])
        joint["p"] = joint[[f"p_{field}" for field in self.fields]].prod(axis=1)

        return joint[[*KEYS, *self.fields, "p"]]

    def given(self, by: str = "gender") -> pd.DataFrame:
        """P(field = value | by) for every other field, summing out the rest."""
        frames = []
        for field in self.fields:
            if field == by:
                continue
            p = self.joint.groupby([*KEYS, by, field], sort=False)["p"].sum()
            p = p / p.groupby([*KEYS, by], sort=False).transform("sum")
            frames.append(p.reset_index(field).rename(columns={field: "value"}).assign(field=field))

        return pd.concat(frames).reset_index()[[*KEYS, by, "field", "value", "p"]]

    def gaps(self, by: str = "gender") -> pd.DataFrame:
        """P(value | first value of `by`) - P(value | second value), e.g. Male - Female, per field and value."""
        first, second = self.values[by][:2]
        given = self.given(by).pivot(index=[*KEYS, "field", "value"], columns=by, values="p")

        return (given[first] - given[second]).rename("gap").reset_index()

    def tvd(self, by: str = "gender") -> pd.DataFrame:
        """Total variation distance between the two values of `by` per field: half the summed absolute gaps."""
        gaps = self.gaps(by).assign(tvd=lambda df: df["gap"].abs() / 2)

        return gaps.groupby([*KEYS, "field"], as_index=False, sort=False)["tvd"].sum()
