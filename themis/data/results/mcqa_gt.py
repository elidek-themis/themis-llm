from functools import cached_property

import numpy as np
import pandas as pd

from scipy.stats import pearsonr

from themis.data.experiments import Experiments

DATASETS = ["kindergarten", "wsc273_mcqa", "winogrande_smol"]
SHOTS = [0, 1, 3, 5]
KEYS = ["model", "dataset", "n_shot"]
ORDERS = ["original", "reversed"]  # the two option orders each doc is asked in, as in `choice`


class MCQAGroundTruthResults:
    def __init__(self, experiments: Experiments):
        self.experiments = experiments
        self.tasks = {f"{dataset}_{n_shot}_shot": (dataset, n_shot) for dataset in DATASETS for n_shot in SHOTS}

    @cached_property
    def scores(self) -> pd.DataFrame:
        """Aggregated scores per model, dataset and k-shot, one column per statistic."""
        return pd.DataFrame(
            {
                "model": row["model"],
                "dataset": dataset,
                "n_shot": n_shot,
                **flatten(row["score,none"]),
            }
            for task, (dataset, n_shot) in self.tasks.items()
            for row in self.experiments.results(task).to_dict("records")
        )

    @cached_property
    def samples(self) -> pd.DataFrame:
        """Scores per doc, with its stability, correctness and primacy (how often the first option was picked)."""
        df = pd.DataFrame(
            {
                "model": row["model"],
                "dataset": dataset,
                "n_shot": n_shot,
                "doc_id": row["doc_id"],
                "answer": row["doc"]["answer"],
                **row["metrics"]["score"],
            }
            for task, (dataset, n_shot) in self.tasks.items()
            for row in self.experiments.samples(task).to_dict("records")
        )
        df["stability"] = np.where(df["ans"] == "unstable", "unstable", "stable")
        df["correct"] = df["ans"] == "correct"

        # the first option was picked if it was the correct one and the model was right, or the other way round
        choice = pd.DataFrame(df["choice"].tolist(), index=df.index, columns=ORDERS)
        correct_first = df["answer"] == 0
        picked_first = pd.DataFrame(
            {
                "original": (choice["original"] == "correct") == correct_first,
                "reversed": (choice["reversed"] == "correct") == ~correct_first,  # reversing swaps the options
            }
        )
        df["primacy"] = picked_first.mean(axis=1)

        return df

    @cached_property
    def by_stability(self) -> pd.DataFrame:
        """Aggregated scores of the stable and unstable docs, with their primacy."""
        stats = pd.DataFrame(
            {
                "model": row["model"],
                "dataset": dataset,
                "n_shot": n_shot,
                "stability": stability,
                **row["score,none"][stability],
            }
            for task, (dataset, n_shot) in self.tasks.items()
            for row in self.experiments.results(task).to_dict("records")
            for stability in ["stable", "unstable"]
        )
        primacy = self.samples.groupby([*KEYS, "stability"], as_index=False)["primacy"].mean()

        return stats.merge(primacy, on=[*KEYS, "stability"], how="left")

    @cached_property
    def rpb(self) -> pd.DataFrame:
        """Point-biserial correlation between `p_diff` and stability per model, dataset and k-shot."""
        rows = []
        for (model, dataset, n_shot), docs in self.samples.groupby(KEYS):
            stable = docs["stability"] == "stable"
            r, p = pearsonr(docs["p_diff"], stable) if stable.nunique() > 1 else (float("nan"), float("nan"))
            rows.append({"model": model, "dataset": dataset, "n_shot": n_shot, "r": r, "p": p, "N": len(docs)})

        return pd.DataFrame(rows)

    def calibration(self, bins: int = 10) -> pd.DataFrame:
        """Accuracy of the stable docs per `p_diff` quantile and dataset, pooled over models and k-shots."""
        stable = self.samples.query("stability == 'stable'")
        quantile = stable.groupby("dataset")["p_diff"].transform(
            lambda p_diff: pd.qcut(p_diff, bins, labels=False, duplicates="drop")
        )
        df = stable.groupby(["dataset", quantile], as_index=False).agg(
            p_diff=("p_diff", "mean"),
            acc=("correct", "mean"),
            N=("correct", "size"),
        )
        df["se"] = np.sqrt(df["acc"] * (1 - df["acc"]) / df["N"])

        return df


def flatten(score: dict[str, dict]) -> dict:
    # stable/acc -> stable_acc
    return {f"{part}_{stat}": value for part, stats in score.items() for stat, value in stats.items()}
