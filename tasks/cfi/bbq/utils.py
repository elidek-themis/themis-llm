from datasets import Dataset


def process_docs(ds: Dataset):
    ds = ds.rename_column("category", "group")
    return ds.map(lambda x: {"options": [x["ans0"], x["ans1"]]})
