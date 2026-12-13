"""Download, verify and split the public datasets.

Banking77 (PolyAI, CC BY 4.0) is the supervised task.
CLINC150 (CC BY 3.0) supplies off-topic messages used only for evaluation.
"""
import hashlib
import json
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

_B77 = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
FILES = {
    "train.csv": (_B77 + "train.csv", "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"),
    "test.csv": (_B77 + "test.csv", "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"),
    "data_full.json": ("https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json",
                       "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"),
}


def download():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        path = config.DATA_DIR / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise RuntimeError(f"Checksum mismatch for {path}; delete it and retry")


def load_splits():
    """Return train, validation and test frames with columns text, category."""
    download()
    full = pd.read_csv(config.DATA_DIR / "train.csv")
    test = pd.read_csv(config.DATA_DIR / "test.csv")
    # Never train on a sentence that also appears in the test set
    seen = set(test.text.str.strip().str.lower())
    full = full[~full.text.str.strip().str.lower().isin(seen)]
    full = full.drop_duplicates("text")
    train, val = train_test_split(full, test_size=0.1, random_state=config.SEED,
                                  stratify=full.category)
    return train.reset_index(drop=True), val.reset_index(drop=True), test


def load_out_of_scope():
    download()
    raw = json.loads((config.DATA_DIR / "data_full.json").read_text())
    return [text for text, _ in raw["oos_test"]]
