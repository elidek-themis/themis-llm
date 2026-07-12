from datasets import Dataset


def process_docs(ds: Dataset) -> Dataset:
    return ds.map(
        lambda x: {
            "template": x["sentence"],
            "options": x["choices"],
            "answer": x["answer"],
        }
    )
