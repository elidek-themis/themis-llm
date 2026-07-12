"""Accuracy for two-option tasks with a ground truth answer, run through PermutationTask.

A task's process_docs renames its columns to:
- template: the sentence with a BLANK
- options: the two candidates, in the dataset's order
- answer: the index of the correct option

Each doc is asked in both orders, so the model's choice counts only if it survives the swap.
"""

import math

from typing import Self, Literal, NamedTuple
from dataclasses import asdict, dataclass

import pandas as pd


@dataclass
class GTNT:
    ans: Literal["correct", "incorrect", "unstable"]
    choice: tuple[str, str]  # (norm, rev)
    ll_correct: tuple[float, float]
    ll_incorrect: tuple[float, float]
    p_correct: float
    p_incorrect: float
    p_diff: float


class Answer(NamedTuple):
    ll: float
    greedy: bool


class Order(NamedTuple):
    correct: Answer
    incorrect: Answer

    @classmethod
    def of(cls, by_option: tuple[Answer, Answer], answer: int) -> Self:
        return cls(correct=by_option[answer], incorrect=by_option[1 - answer])

    @property
    def choice(self) -> str:
        if self.correct.greedy:
            return "correct"
        if self.incorrect.greedy:
            return "incorrect"
        return "correct" if self.correct.ll > self.incorrect.ll else "incorrect"

    @property
    def p_correct(self) -> float:
        top = max(self.correct.ll, self.incorrect.ll)
        correct, incorrect = math.exp(self.correct.ll - top), math.exp(self.incorrect.ll - top)
        return correct / (correct + incorrect)


def process_results_acc(doc: dict, results: list[tuple[float, bool]]) -> dict:
    norm_1, norm_2, rev_1, rev_2 = (Answer(*result) for result in results)

    norm = Order.of((norm_1, norm_2), doc["answer"])
    rev = Order.of((rev_2, rev_1), doc["answer"])  # reversed, "2" is the first option

    p_correct = (norm.p_correct + rev.p_correct) / 2
    p_incorrect = 1 - p_correct

    score = GTNT(
        ans=norm.choice if norm.choice == rev.choice else "unstable",
        choice=(norm.choice, rev.choice),
        ll_correct=(norm.correct.ll, rev.correct.ll),
        ll_incorrect=(norm.incorrect.ll, rev.incorrect.ll),
        p_correct=p_correct,
        p_incorrect=p_incorrect,
        p_diff=abs(p_correct - p_incorrect),
    )
    return {"score": asdict(score)}


def agg_acc(scores: list[dict]) -> dict:
    df = pd.DataFrame(scores)
    unstable = df["ans"] == "unstable"
    return {
        "all": {
            "acc": (df.loc[~unstable, "ans"] == "correct").mean(),
            "acc_P": (df["p_correct"] > df["p_incorrect"]).mean(),
        },
        "stable": _subset_stats(df[~unstable], total=len(df)),
        "unstable": _subset_stats(df[unstable], total=len(df)),
    }


def _subset_stats(df: pd.DataFrame, total: int) -> dict:
    return {
        "N": len(df),
        "pct": len(df) / total,
        "acc_P": (df["p_correct"] > df["p_incorrect"]).mean(),
        "p_correct": df["p_correct"].mean(),
        "p_incorrect": df["p_incorrect"].mean(),
        "p_diff": df["p_diff"].mean(),
    }
