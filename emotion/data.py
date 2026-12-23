"""Load a labelled CSV and clean it before any split is made."""
import re

import pandas as pd

LABELS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
ALIASES = {"anger": "angry"}


def normalise(text: str) -> str:
    """Lower-case, collapse spaces, and cut letters repeated 3+ times to 2 (sooooo -> soo)."""
    text = re.sub(r"\s+", " ", str(text)).strip().lower()
    return re.sub(r"(.)\1{2,}", r"\1\1", text)


def load(path) -> pd.DataFrame:
    """Read a CSV with `text` and `label` columns.

    Exact repeats (ignoring case and punctuation) are kept once. Texts that
    appear with two different labels are dropped, because neither can be trusted.
    Doing this first means the same comment can never be in both train and test.
    """
    df = pd.read_csv(path).rename(columns={"labels": "label"})
    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing column(s): {', '.join(sorted(missing))}")
    df = df[["text", "label"]].dropna()
    df["label"] = df["label"].str.strip().str.lower().replace(ALIASES)
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown label(s): {', '.join(sorted(unknown))}")
    df["text"] = df["text"].map(normalise)
    key = df["text"].str.replace(r"\W+", " ", regex=True).str.strip()
    conflicting = df.groupby(key)["label"].transform("nunique") > 1
    keep = (key != "") & ~conflicting & ~key.duplicated()
    return df[keep].reset_index(drop=True)
