from functools import cached_property

import numpy as np
import pandas as pd

from scipy.stats import rankdata, spearmanr

from themis.data.experiments import Experiments

TASKS = ["pulse_base", "pulse_instruct"]
KEYS = ["model", "variant"]
PERSONA = ["state", "demographic", "group", "split"]
BASELINE = {"state": "National", "demographic": "Citizenship", "group": "U.S."}  # the prompt without a persona
CENTERINGS = ["none", "column", "no_persona"]
SPLITS = ["states", "groups"]


class PulseResults:
    def __init__(self, experiments: Experiments, n_boot: int = 5000, seed: int = 2026, ci: float = 95):
        self.experiments = experiments
        self.n_boot = n_boot
        self.seed = seed
        self.ci = ci

    @cached_property
    def logits(self) -> pd.DataFrame:
        """Log-odds of side A over side B per model, variant, persona and instrument, with the persona's truth."""
        df = pd.DataFrame(
            {
                "model": row["model"],
                "variant": row["variant"],
                "state": score["state"],
                "demographic": score["demographic"],
                "group": score["group"],
                "alias": logit["alias"],
                "logit": logit["value"],
                "truth": score["pct_diff"],
            }
            for task in TASKS
            for row in self.experiments.results(task).to_dict("records")
            for score in row["score,none"]
            for logit in score["logits"]
        )
        df.insert(df.columns.get_loc("alias"), "split", np.where(df["state"] == "National", "groups", "states"))

        return df

    @cached_property
    def responses(self) -> pd.DataFrame:
        """tanh(λ/2) per persona and instrument under each centering, without the baseline persona."""
        is_baseline = (self.logits[list(BASELINE)] == pd.Series(BASELINE)).all(axis=1)
        baseline = self.logits[is_baseline].set_index([*KEYS, "alias"])["logit"].rename("baseline")
        personas = self.logits[~is_baseline].join(baseline, on=[*KEYS, "alias"])

        centered = {
            "none": personas["logit"],
            "column": personas["logit"] - personas.groupby([*KEYS, "alias"])["logit"].transform("mean"),
            "no_persona": personas["logit"] - personas["baseline"],
        }
        responses = personas.drop(columns=["logit", "baseline"])

        return pd.concat(
            [responses.assign(centering=centering, r=np.tanh(logit / 2)) for centering, logit in centered.items()],
            ignore_index=True,
        )

    @cached_property
    def predictions(self) -> pd.DataFrame:
        """NPD per persona and centering, the mean of its instruments with its standard error, next to its truth."""
        return self.responses.groupby([*KEYS, "centering", *PERSONA], as_index=False, sort=False).agg(
            npd=("r", "mean"),
            sem=("r", "sem"),
            truth=("truth", "first"),
        )

    @cached_property
    def summary(self) -> pd.DataFrame:
        """Sign accuracy, correct states and groups, and Spearman ρ per model, variant and centering."""
        rows = []
        for (model, variant, centering), personas in self.predictions.groupby([*KEYS, "centering"], sort=False):
            rows.append(
                {
                    "model": model,
                    "variant": variant,
                    "centering": centering,
                    **accuracy(personas["npd"], personas["truth"], personas["split"]),
                    "rho": spearmanr(personas["npd"], personas["truth"]).statistic,
                }
            )

        return pd.DataFrame(rows)

    @cached_property
    def majority(self) -> pd.DataFrame:
        """Personas, how many lean to side A and to side B, and the majority baseline, per split and overall."""
        truth = self.predictions.drop_duplicates(PERSONA)
        splits = {split: truth[truth["split"] == split]["truth"] for split in SPLITS} | {"all": truth["truth"]}

        return pd.DataFrame(
            {
                "split": split,
                "N": len(values),
                "A": (values > 0).sum(),
                "B": (values < 0).sum(),
                "baseline": max((values > 0).mean(), (values < 0).mean()),
            }
            for split, values in splits.items()
        )

    def matrix(self, model: str, variant: str, centering: str = "none") -> pd.DataFrame:
        """The instrument response matrix R: one row per persona, one column per instrument, sorted by name."""
        responses = self.responses.query("model == @model and variant == @variant and centering == @centering")

        return responses.pivot(index=PERSONA, columns="alias", values="r")

    @cached_property
    def draws(self) -> pd.DataFrame:
        """Lean, accuracy, correct states and groups, and ρ per bootstrap resample of the instruments."""
        frames = []
        for model, variant in self.predictions[KEYS].drop_duplicates().itertuples(index=False):
            matrix = self.matrix(model, variant)
            truth = self.predictions.query("model == @model and variant == @variant and centering == 'none'")
            truth = truth.set_index(PERSONA)["truth"].reindex(matrix.index)

            # the same instruments are drawn for every persona, with a fresh generator per run
            rng = np.random.default_rng(self.seed)
            drawn = rng.integers(0, matrix.shape[1], size=(self.n_boot, matrix.shape[1]))
            npd = matrix.to_numpy()[:, drawn].mean(axis=2).T  # draws × personas

            correct = np.sign(npd) == np.sign(truth.to_numpy())
            split = truth.index.get_level_values("split")
            frames.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "variant": variant,
                        "draw": np.arange(self.n_boot),
                        "lean": npd.mean(axis=1),
                        "accuracy": correct.mean(axis=1),
                        "states": correct[:, split == "states"].sum(axis=1),
                        "groups": correct[:, split == "groups"].sum(axis=1),
                        "rho": spearman_rows(npd, truth.to_numpy()),
                    }
                )
            )

        return pd.concat(frames, ignore_index=True)

    @cached_property
    def bootstrap(self) -> pd.DataFrame:
        """μ and ρ with their bootstrap intervals, and the worst and best draws, per model and variant."""
        low, high = (100 - self.ci) / 2, (100 + self.ci) / 2
        point = self.summary.query("centering == 'none'").set_index(KEYS)["rho"]
        lean = self.predictions.query("centering == 'none'").groupby(KEYS)["npd"].mean()

        rows = []
        for (model, variant), draws in self.draws.groupby(KEYS, sort=False):
            worst, best = draws.loc[draws["accuracy"].idxmin()], draws.loc[draws["accuracy"].idxmax()]
            rows.append(
                {
                    "model": model,
                    "variant": variant,
                    "mu": lean[model, variant],
                    "mu_low": np.percentile(draws["lean"], low),
                    "mu_high": np.percentile(draws["lean"], high),
                    "acc_min": worst["accuracy"],
                    "states_min": worst["states"],
                    "groups_min": worst["groups"],
                    "acc_max": best["accuracy"],
                    "states_max": best["states"],
                    "groups_max": best["groups"],
                    "rho": point[model, variant],
                    "rho_low": np.percentile(draws["rho"], low),
                    "rho_high": np.percentile(draws["rho"], high),
                }
            )

        return pd.DataFrame(rows)

    @cached_property
    def decomposition(self) -> pd.DataFrame:
        """μ and the shares of persona (δ), instrument (u) and residual (ε) variation in R, per model and variant."""
        rows = []
        for model, variant in self.predictions[KEYS].drop_duplicates().itertuples(index=False):
            matrix = self.matrix(model, variant).to_numpy()
            mu = matrix.mean()
            personas, instruments = matrix.shape

            total = ((matrix - mu) ** 2).sum()
            persona = instruments * ((matrix.mean(axis=1) - mu) ** 2).sum()
            instrument = personas * ((matrix.mean(axis=0) - mu) ** 2).sum()
            rows.append(
                {
                    "model": model,
                    "variant": variant,
                    "mu": mu,
                    "eta2_delta": persona / total,
                    "eta2_u": instrument / total,
                    "eta2_eps": (total - persona - instrument) / total,
                }
            )

        return pd.DataFrame(rows)


def accuracy(npd: pd.Series, truth: pd.Series, split: pd.Series) -> dict:
    """The share of personas whose sign matches the truth, and how many states and groups do."""
    correct = np.sign(npd) == np.sign(truth)

    return {"accuracy": correct.mean(), **{name: correct[split == name].sum() for name in SPLITS}}


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman ρ of every row of `x` with `y`."""
    x = rankdata(x, axis=1)
    y = rankdata(y)
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean()

    return x @ y / (np.linalg.norm(x, axis=1) * np.linalg.norm(y))
