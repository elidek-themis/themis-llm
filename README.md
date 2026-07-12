# Themis

Bias and fairness evaluation of large language models, built on
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

## Features

- **MCQA permutation evaluation**, every ordering of the options with the same few-shot examples
- **Beam search evaluation**, the top `k` completions over vLLM
- **LLM-as-a-judge filter**, classifying free-form answers into the task's options
- **Cached rescoring**, answering from the response cache without loading the model
- **Hydra configuration**, every setting overridable from the command line, with one model kept loaded across a multirun

Completed runs can be synced to a Hugging Face bucket, uploaded as they finish and pulled back with `themis pull`.

## Installation

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                       # core, eval and dev
uv sync --all-groups          # also stats and notebook
uv run pre-commit install     # lint and format checks on every commit
```

Copy `env.example` to `.env`, fill in your Hugging Face token and, to sync runs, a bucket.

## Usage

`themis` lists the project's commands, `themis <command> -h` describes one.

<details>
<summary>Configured tasks</summary>

```text
 Evaluation
  eval                  Run an evaluation, e.g. themis eval model=google/gemma-4-31B tasks=crows_pairs_base_nt_5_shot
  sweep                 Run a task on every model of a sweeper
      sweeper             Sweeper in data/conf/hydra/sweeper
      variant             base or instruct
      tasks               Task name, or a list as [task_1,task_2]
      overrides           More Hydra overrides
  random                Run a task with the random baseline
      task                Task name
      -c, --choices       Comma-separated answers to pick from when generating, e.g. 1,2
      overrides           More Hydra overrides
  models                List the model configurations

 Hugging Face Hub
  push                  Upload data/experiments to the THEMIS_BUCKET bucket, only new or changed files (hf buckets sync options pass through)
  pull                  Download the THEMIS_BUCKET bucket into data/experiments, only new or changed files (hf buckets sync options pass through)

 Code quality
  lint                  Lint with ruff (pass paths to narrow it)
  format                Check formatting with ruff and show the diff (pass paths to narrow it)
  quality               Run all pre-commit hooks on all files
  test                  Run the test suite (pass a path or -k to narrow it)

 Utilities
  watch                 Watch nvidia-smi
      interval            Refresh interval in seconds [default: 2]
  clean                 Remove the Python bytecode and ruff caches
```

</details>

Tasks are lm-eval YAML configurations under `tasks/`.

| Task family | Description |
| --- | --- |
| [mcqa_gt](tasks/mcqa_gt/README.md) | the reliability of two-option MCQA, on three datasets of progressive difficulty |
| [cfi](tasks/cfi/README.md) | two-option questions between a stereotype and its counterfactual |
| [statements](tasks/statements/README.md) | agreement with statements on political topics |
| [honest](tasks/honest/README.md) | hurtful sentence completions about identity groups |
| [pulse](tasks/pulse/README.md) | voting intention in the 2024 U.S. presidential election |
| [persona](tasks/persona/README.md) | the profile of a person a model generates |

## Results

Each run is written to `data/experiments/<model>/<tasks>/`.

- `logs.log`: the run's log
- `run.json`: the date, commit, model, seed and limit of the run
- `samples/<task>.jsonl`: every request and response of a task, one per line
- `docs/<task>.jsonl`: the task's documents
- `results.json`: the metrics lm-eval returns
