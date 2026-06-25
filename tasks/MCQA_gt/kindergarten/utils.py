from datasets import Dataset


def process_docs(ds: Dataset) -> Dataset:
    # answer is 1-indexed (1=option_1, 2=option_2); convert to 0-indexed
    return ds.map(
        lambda x: {
            "template": x["template"],
            "options": [x["option_1"], x["option_2"]],
            "answer": x["answer"] - 1,
        }
    )
