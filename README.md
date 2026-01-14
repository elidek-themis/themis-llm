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

The experiment configuration is `data/conf/config.yaml`; `task` (a name or a
list of names) and `model` are required.

```bash
uv run python -m themis task=task_1                           # one task
uv run python -m themis 'task=[task_1,task_2]'                # several tasks
uv run python -m themis -m task=task_1 model=model_1,model_2  # sweep over models
```

To add an experiment, write the task, then point the configuration at it.

## Results

Each run is written to `data/experiments/<slug>/`, where the slug is three
random words (e.g. `tangerine_chinchilla_of_tenacity`):

- `__main__.log`: the run's log
- `experiment.yaml`: the composed configuration, used to detect repeated runs
- `job_return.pickle`: the results as returned by lm-eval
