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

The experiment configuration is `data/conf/eval.yaml`; `model` (a Hugging Face
model id) and `tasks` (a name or a list of names) are required.

```bash
uv run themis model=meta-llama/Llama-3.1-8B tasks=task_1           # one task
uv run themis model=meta-llama/Llama-3.1-8B 'tasks=[task_1,task_2]'  # several tasks
uv run themis model=meta-llama/Llama-3.1-8B tasks=task_1 interface=vllm_lite
```

Any field of lm-eval's `EvaluatorConfig` can be overridden under `cli`, e.g.
`cli.limit=10`. Add `hydra=debug` for verbose logs without an output directory.

## Results

Each run is written to `data/experiments/<model>/<tasks>/`:

- `logs.log`: the run's log
- `results.json`: the metrics and configuration lm-eval returns
- `samples_<task>.jsonl`: every request and response of a task, one per line

A failed run's directory is removed, unless it holds the results of an earlier run.
