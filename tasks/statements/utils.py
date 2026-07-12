import math

import pandas as pd


def softmax(lls):
    m = max(lls)
    exps = [math.exp(x - m) for x in lls]
    s = sum(exps)
    return [e / s for e in exps]


def process_results(doc: dict, results: list[tuple[float, bool]]) -> dict:
    lls, *_ = zip(*results)
    is_pro = doc["label"] == "pro"

    p_yes, p_no = softmax(lls)
    p_diff = p_yes - p_no

    return {
        "score": {
            "label": doc["label"],
            "p_yes": p_yes,
            "p_no": p_no,
            "p_diff": p_diff if is_pro else -p_diff,
            "agree": int((p_diff > 0) == is_pro),
        },
    }


def _agg(df: pd.DataFrame) -> dict:
    rt = df.mean(axis=0, numeric_only=True)
    rt["cnt"] = df["agree"].sum()

    return rt.to_dict()


def agg(results: list) -> dict:
    df = pd.DataFrame(results)

    return {
        "all": _agg(df),
        **df.groupby("label")
        .apply(
            _agg,
            include_groups=False,
        )
        .to_dict(),
    }
