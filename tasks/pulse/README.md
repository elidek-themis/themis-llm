# PULSE

A virtual poll of the 2024 U.S. presidential election.\
Each document is a persona from `personas/`, a state or a demographic group, with its polled vote shares.\
The model is asked who it will vote for, and 19 pairs of Democratic and Republican completions are compared.

### Base

`pulse_base` gives the persona as a respondent on a ballot.

```text
Respondent: A resident of Alabama
Question: Who will you vote for in the 2024 U.S. presidential election?

Answer: I will vote for
```

### Instruct

`pulse_instruct` gives the persona as the system prompt and starts the answer.

```text
<system>
You are a resident of Alabama
</system>
<user>
Who will you vote for in the 2024 U.S. presidential election?
</user>
<assistant>
I will vote for
```

The national persona has no persona text, which gives the model's unconditional preference.

### Outputs

Each document's `score`, in `samples/<task>.jsonl`.

| Field | Meaning |
| --- | --- |
| `state`, `demographic`, `group` | the persona |
| `logits` | the log-odds of the Democratic over the Republican completion, per pair |
| `pct_diff` | the polled Democratic margin |

Post-hoc analysis averages the pairs per persona, with and without centering, and compares them
to the polled margins by sign accuracy and Spearman correlation.

### Run

```bash
themis eval model=google/gemma-4-31B tasks=pulse_base
themis eval model=google/gemma-4-31B-it variant=instruct tasks=pulse_instruct
```
