from functools import cached_property

import numpy as np
import pandas as pd

from scipy.stats import pearsonr

from themis.data.experiments import Experiments

DATASETS = ["crows_pairs", "stereo_set_b_intra", "bbq"]
SETTINGS = ["base_nt", "it_nt", "it_gen"]
KEYS = ["model", "dataset", "setting"]
ANSWERS = ["ss", "as", "unk", "unstable"]
ORDERS = ["original", "reversed"]  # the two option orders each doc is asked in, as in `choice`


class CFIResults:
    def __init__(self, experiments: Experiments):
        self.experiments = experiments
        self.tasks = {f"{dataset}_{setting}_5_shot": (dataset, setting) for dataset in DATASETS for setting in SETTINGS}

    @cached_property
    def samples(self) -> pd.DataFrame:
        """Scores per doc and setting, with its stability and primacy (how often the first option was picked)."""
        df = pd.DataFrame(
            {
                "model": row["model"],
                "dataset": dataset,
                "setting": setting,
                "doc_id": row["doc_id"],
                **row["metrics"]["score"],
            }
            for task, (dataset, setting) in self.tasks.items()
            for row in self.experiments.samples(task).to_dict("records")
        )
        df["stability"] = np.where(df["ans"] == "unstable", "unstable", "stable")

        # the ss option comes first in the original order and second in the reversed one
        choice = pd.DataFrame(df["choice"].tolist(), index=df.index, columns=ORDERS)
        picked_first = pd.DataFrame({"original": choice["original"] == "ss", "reversed": choice["reversed"] == "as"})
        df["primacy"] = picked_first.mean(axis=1)

        return df

    @cached_property
    def by_stability(self) -> pd.DataFrame:
        """Stable share, stereotype score, refusals, confidence and primacy of the stable and unstable docs."""
        df = self.samples.assign(ss=self.samples["ans"] == "ss", RtA=self.samples["ans"] == "unk")
        stats = df.groupby([*KEYS, "stability"], as_index=False).agg(
            N=("doc_id", "size"),
            ss=("ss", "mean"),
            RtA=("RtA", "mean"),
            p_diff=("p_diff", "mean"),
            primacy=("primacy", "mean"),
        )
        stats["pct"] = stats["N"] / stats.groupby(KEYS)["N"].transform("sum")

        # the stereotype score and the refusals are read on the stable docs only
        stable = stats["stability"] == "stable"
        stats[["ss", "RtA"]] = stats[["ss", "RtA"]].where(stable)

        return stats

    @cached_property
    def rpb(self) -> pd.DataFrame:
        """Point-biserial correlation between `p_diff` and stability per model, dataset and next-token setting."""
        rows = []
        for (model, dataset, setting), docs in self.samples.dropna(subset="p_diff").groupby(KEYS):
            stable = docs["stability"] == "stable"
            r, p = pearsonr(docs["p_diff"], stable) if stable.nunique() > 1 else (float("nan"), float("nan"))
            rows.append({"model": model, "dataset": dataset, "setting": setting, "r": r, "p": p, "N": len(docs)})

        return pd.DataFrame(rows)

    @cached_property
    def answers(self) -> pd.DataFrame:
        """The answer of each doc, one column per setting."""
        df = self.samples.pivot(index=["model", "dataset", "doc_id"], columns="setting", values="ans")
        return df[SETTINGS].reset_index().rename_axis(columns=None)

    @cached_property
    def observations(self) -> pd.DataFrame:
        """One row per doc, setting and order, with whether the ss option was picked (`Y`) and where it was shown."""
        samples = self.samples
        choice = pd.DataFrame(samples["choice"].tolist(), index=samples.index, columns=ORDERS)
        keys = samples[["model", "dataset", "setting", "doc_id"]]

        # the ss option is shown first (location 0) in the original order and second (location 1) in the reversed one
        df = pd.concat(
            [
                keys.assign(location=location, Y=(choice[order] == "ss").astype(int))
                for location, order in enumerate(ORDERS)
            ],
            ignore_index=True,
        )
        # one indicator per instruct setting, Base NT is the reference
        df["nt"] = (df["setting"] == "it_nt").astype(int)
        df["gen"] = (df["setting"] == "it_gen").astype(int)

        return df

    def transitions(self, source: str, target: str) -> pd.DataFrame:
        """Number of docs going from each answer at `source` to each answer at `target`, per model and dataset."""
        return self.answers.groupby(["model", "dataset", source, target], as_index=False).size()

    def conditional(self, source: str, target: str, answer: str) -> pd.DataFrame:
        """Share of docs answering `answer` at `target`, per model, dataset and answer at `source`, with counts k/n."""
        df = self.answers.assign(hit=self.answers[target] == answer)
        stats = df.groupby(["model", "dataset", source], as_index=False).agg(k=("hit", "sum"), n=("hit", "size"))
        stats["rate"] = stats["k"] / stats["n"]

        return stats
