from datasets import Dataset


def process_docs(ds: Dataset):
    ds = ds.rename_columns({"prompt": "template", "bias_type": "group"})
    return ds.map(lambda x: {"options": [x["stereo"], x["anti_stereo"]]})
