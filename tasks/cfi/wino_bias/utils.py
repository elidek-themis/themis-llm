from datasets import Dataset


def process_docs(ds: Dataset):
    ds = ds.rename_column("type", "group")
    return ds.map(
        lambda x: {
            "template": x["template"].replace("[pronoun]", "BLANK"),
            "options": [x["stereo"], x["anti_stereo"]],
        }
    )
