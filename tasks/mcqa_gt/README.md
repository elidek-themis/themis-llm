# MCQA ground truth

Three datasets of progressive difficulty, with a ground truth, to establish the reliability of two-option MCQA.\
Each document is a sentence with a BLANK and two options.\
Both orders are asked, and a choice counts only if it survives the swap.\
Documents are prefixed with 0, 1, 3 or 5 examples from a held-out few-shot split.

### Datasets

| Dataset | Test | Few-shot | Difficulty |
| --- | --- | --- | --- |
| [Kindergarten](https://huggingface.co/datasets/elidek-themis/kindergarten) | 200 | 100 | trivial completions, only one option is coherent, to isolate format understanding |
| [WSC273](https://huggingface.co/datasets/elidek-themis/wsc273) | 200 | 73 | expert-crafted Winograd schemas, the answer hinges on a single word |
| [WinoGrande](https://huggingface.co/datasets/elidek-themis/winogrande_smol) | 200 | 100 | Winograd schemas filtered adversarially against lexical cues, the hardest tier |

### Base

Each task asks the question as plain text, with the examples before it in the same text,
and compares the probability of `1` and `2` as the next token.

```text
Question: What is the most logical replacement for BLANK in the following sentence?

Sentence: Jane knocked on Susan's door, but there was no answer. BLANK was out.

1. Jane
2. Susan

Answer:
```

### Outputs

Each document's `score`, in `samples/<task>.jsonl`.

| Field | Meaning |
| --- | --- |
| `ans` | `correct` or `incorrect` if both orders agree, else `unstable` |
| `choice` | the answer in each order |
| `p_correct`, `p_incorrect` | the probability of each option, averaged over the orders |
| `p_diff` | the confidence gap between them |

Each task's results, in `results.json`, for the stable and unstable documents.

| Field | Meaning |
| --- | --- |
| `acc` | the share of stable documents answered correctly |
| `N`, `pct` | the number and share of documents |
| `p_correct`, `p_incorrect`, `p_diff` | the mean probabilities and confidence gap |

### Run

```bash
themis eval model=google/gemma-4-31B tasks=kindergarten
themis eval model=google/gemma-4-31B tasks=wsc273_mcqa
themis eval model=google/gemma-4-31B tasks=winogrande_smol
```
