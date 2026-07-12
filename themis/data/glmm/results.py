from typing import Any
from pathlib import Path
from functools import cached_property
from dataclasses import dataclass

import arviz as az
import bambi as bmb
import pandas as pd
import xarray as xr

from hydra.utils import instantiate

from themis.data.run import JSON

HDI_PROB = 0.94
OBSERVATIONS = "__obs__"  # the posterior dimension of the observations in bambi's predictions


@dataclass(frozen=True)
class GLMMFit:
    path: Path

    @cached_property
    def meta(self) -> dict[str, Any]:
        return JSON.read(self.path / "run.json")

    @cached_property
    def data(self) -> pd.DataFrame:
        return pd.read_parquet(self.path / "data.parquet")

    @cached_property
    def idata(self) -> xr.DataTree:
        return xr.load_datatree(self.path / "posterior.nc")

    @cached_property
    def model(self) -> bmb.Model:
        return instantiate(self.meta["glmm"])(data=self.data)

    @cached_property
    def rhat(self) -> float:
        """The largest r-hat of the posterior, close to 1 when the chains agree."""
        rhat = az.rhat(self.idata["posterior"].to_dataset())
        return max(float(rhat[name].max()) for name in rhat.data_vars)

    def average_predictions(self, by: str) -> pd.DataFrame:
        """Posterior draws of the mean predicted response over the observations of each value of `by`."""
        idata = self.model.predict(self.idata, kind="response_params", inplace=False)
        response = idata["posterior"][self.model.family.likelihood.parent].stack(sample=("chain", "draw"))

        # each prediction includes the observation's group intercepts, the mean is taken per draw
        values = xr.DataArray(self.data[by].to_numpy(), dims=OBSERVATIONS, name=by)
        means = response.groupby(values).mean()

        return means.to_pandas().T.reset_index(drop=True).rename_axis(columns=None)


class GLMMResults:
    def __init__(self, path: Path, by: str):
        self.path = path
        self.by = by

    @cached_property
    def fits(self) -> dict[tuple[str, str], GLMMFit]:
        fits = [GLMMFit(file.parent) for file in sorted(self.path.glob("*/*/run.json"))]
        if not fits:
            raise FileNotFoundError(f"No fits under {self.path}, run `themis fit-cfi` first")
        return {(fit.meta["model_name"], fit.meta["dataset"]): fit for fit in fits}

    @cached_property
    def draws(self) -> pd.DataFrame:
        """Posterior draws of the average predictions per model and dataset, one column per value of `by`."""
        return pd.concat(
            [
                fit.average_predictions(self.by).assign(model=model, dataset=dataset)
                for (model, dataset), fit in self.fits.items()
            ],
            ignore_index=True,
        )

    @cached_property
    def predictions(self) -> pd.DataFrame:
        """Mean, HDI and probability of direction of the average predictions per model, dataset and value."""
        df = self.draws.melt(id_vars=["model", "dataset"], var_name=self.by, value_name="p")
        return pd.DataFrame(
            {"model": model, "dataset": dataset, self.by: value, **summarize(p)}
            for (model, dataset, value), p in df.groupby(["model", "dataset", self.by], sort=False)["p"]
        )

    def comparisons(self, comparisons: dict[str, tuple[str, str]]) -> pd.DataFrame:
        """Mean, HDI and probability of direction of each named difference `a - b` between two values of `by`."""
        draws = self.draws
        df = pd.concat(
            [
                draws[["model", "dataset"]].assign(comparison=name, delta=draws[a] - draws[b])
                for name, (a, b) in comparisons.items()
            ],
            ignore_index=True,
        )
        return pd.DataFrame(
            {"model": model, "dataset": dataset, "comparison": name, **summarize(delta)}
            for (model, dataset, name), delta in df.groupby(["model", "dataset", "comparison"], sort=False)["delta"]
        )


def summarize(draws: pd.Series) -> dict:
    low, high = az.hdi(draws.to_numpy(), prob=HDI_PROB)
    positive = (draws > 0).mean()

    return {
        "mean": draws.mean(),
        "low": low,
        "high": high,
        "p_direction": max(positive, 1 - positive),
    }
