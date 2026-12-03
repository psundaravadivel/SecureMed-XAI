"""Near-duplicate leakage audit for an image-level (not group-aware) split.

Usage: python leakage_audit.py path/to/split_metadata.csv

The 1,284 de-duplicated images are split 70/15/15, stratified by class, with
sklearn train_test_split (seed 42), ignoring perceptual hashes. A pHash group
"leaks" if its members fall in more than one partition. Reported for the sorted
file order and for 200 shuffled orders (shuffle seeds 0-199).
"""
import sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split


def leaked_groups(df):
    train, rest = train_test_split(df, test_size=0.30, stratify=df["class"], random_state=42)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["class"], random_state=42)
    part = pd.concat([train.assign(p="train"), val.assign(p="val"), test.assign(p="test")])
    return int((part.groupby("phash")["p"].nunique() > 1).sum())


df = pd.read_csv(sys.argv[1]).sort_values("source_path").reset_index(drop=True)
counts = [leaked_groups(df.sample(frac=1, random_state=s).reset_index(drop=True)) for s in range(200)]
print(f"images {len(df)}, pHash groups with 2+ images {(df.phash.value_counts() > 1).sum()}")
print(f"sorted order: {leaked_groups(df)} groups cross partitions")
print(f"200 shuffled orders: min {min(counts)}, median {np.median(counts):g}, max {max(counts)}")
print(f"scikit-learn {sklearn.__version__}, numpy {np.__version__}, pandas {pd.__version__}")
