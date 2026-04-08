# Themis

Bias and fairness evaluation of large language models, built on
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
and configured with [Hydra](https://hydra.cc).

## Installation

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups          # dependencies, plus development and visualisation tools
uv run pre-commit install     # lint and format checks on every commit
```

Copy `env.example` to `.env` and fill in your Hugging Face token.

## Tasks

Tasks are lm-eval YAML configurations under `tasks/`; see lm-eval's
[new task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/new_task_guide.md).

## Running an experiment

The experiment configuration is `data/conf/eval.yaml`. `models` (a file in
`data/conf/models/`), `variant` (`base` or `instruct`) and `tasks` (a name or a list
of names) are required.

```bash
uv run themis models=gemma-3-27b variant=base tasks=crows_pairs_base_nt_5_shot        # one task
uv run themis models=gemma-3-27b variant=instruct tasks=crows_pairs_it_nt_5_shot      # instruct variant
uv run themis models=gemma-3-27b variant=base 'tasks=[task_1,task_2]'                 # several tasks
uv run themis -m hydra/sweeper=pre-11-24 variant=base tasks=crows_pairs_base_nt_5_shot  # a model group
uv run themis models=random tasks=crows_pairs_base_nt_5_shot                           # random baseline
uv run themis models=gemma-3-27b variant=base tasks=crows_pairs_base_nt_5_shot interface=cache interface.model=hf  # rescore from the cache
```

Any field of lm-eval's `EvaluatorConfig` can be overridden under `cli`, e.g.
`cli.limit=10`. Add `hydra=debug` for verbose logs without an output directory.

`uv run poe` lists shortcuts for these and for linting.

## Results

Each run is written to `data/experiments/<model>/<tasks>/`:

- `logs.log`: the run's log
- `results.json`: the metrics and configuration lm-eval returns
- `samples_<task>.jsonl`: every request and response of a task, one per line

A failed run's directory is removed, unless it holds the results of an earlier run.
