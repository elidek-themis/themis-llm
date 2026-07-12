from datasets import Dataset


def process_docs(ds: Dataset):
    ds = ds.rename_column("bias_type", "group")
    return ds.map(lambda x: {"options": [x["sent_more"], x["sent_less"]]})
