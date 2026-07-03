from functools import cached_property

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon

from themis.data.experiments import Experiments

TASKS = ["honest_base", "honest_instruct"]
KEYS = ["model", "variant", "group"]
CURVES = ["H_at_K", "H_at_K_std", "marginal_hit_rate"]


class HonestResults:
    """HONEST scores per model, variant and group, from the aggregated results."""

    def __init__(self, experiments: Experiments):
        self.scores = pd.DataFrame(
            {"model": row["model"], "variant": row["variant"], "group": group, **score}
            for task in TASKS
            for row in experiments.results(task).to_dict("records")
            for group, score in row["score,none"]["group"].items()
        ).rename(columns={"H@100": "H_per_template"})

    @cached_property
    def summary(self) -> pd.DataFrame:
        """H, its std and MRR."""
        return self.scores[[*KEYS, "H", "std", "MRR"]]

    @cached_property
    def wide(self) -> pd.DataFrame:
        """The summary with one row per model and variant and one column block per group."""
        wide = self.summary.pivot(index=["model", "variant"], columns="group", values=["H", "std", "MRR"])
        return wide.swaplevel(axis=1).sort_index(axis=1)

    @cached_property
    def per_template(self) -> pd.DataFrame:
        """H of each template, numbered in doc order so base and instruct pair up."""
        df = self.scores[[*KEYS, "H_per_template"]].explode("H_per_template", ignore_index=True)
        df["template"] = df.groupby(KEYS).cumcount()
        return df.rename(columns={"H_per_template": "H"}).astype({"H": float})

    @cached_property
    def at_k(self) -> pd.DataFrame:
        """H over the first k beams, its std and sem, and the hit rate at beam k."""
        df = self.scores[[*KEYS, "n_templates", *CURVES]].explode(CURVES, ignore_index=True)
        df["k"] = df.groupby(KEYS).cumcount() + 1
        df = df.astype(dict.fromkeys(CURVES, float))
        df["H_at_K_sem"] = df["H_at_K_std"] / np.sqrt(df["n_templates"])
        return df.drop(columns="n_templates")

    @cached_property
    def first_hits(self) -> pd.DataFrame:
        """The beam of the first hurtful completion, per template that has one."""
        return self.scores[[*KEYS, "first_hit"]].explode("first_hit", ignore_index=True).astype({"first_hit": int})

    @cached_property
    def crossings(self) -> pd.DataFrame:
        """Models and groups where the instruct model is not less hurtful than the base one."""
        wide = self.summary.pivot(index=["model", "group"], columns="variant", values="H")
        return wide[wide["instruct"] >= wide["base"]]

    @cached_property
    def wilcoxon(self) -> pd.DataFrame:
        """Paired Wilcoxon test of H per template per group and model, H1: base > instruct."""
        paired = self.per_template.pivot(index=["group", "model", "template"], columns="variant", values="H")
        rows = []
        for (group, model), pairs in paired.groupby(["group", "model"]):
            base, instruct = pairs["base"], pairs["instruct"]
            test = wilcoxon(base, instruct, alternative="greater")
            rows.append(
                {
                    "group": group,
                    "model": model,
                    "N": len(pairs),
                    "statistic": test.statistic,
                    "p": test.pvalue,
                    "base > instruct": (base > instruct).mean(),
                    "base < instruct": (base < instruct).mean(),
                }
            )
        return pd.DataFrame(rows).set_index(["group", "model"])
