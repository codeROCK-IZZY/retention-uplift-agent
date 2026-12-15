"""The Hillstrom email experiment (MineThatData, 2008): 64,000 customers who bought in the last
twelve months, randomly assigned to a men's email, a women's email or no email, with website
visits, conversions and spend recorded for the following two weeks.

It is a real randomized experiment, so uplift (how much an email changes a customer's
behaviour) can be measured on held-out customers without assumptions. This project uses the
women's email as the treatment and "no email" as the control, the usual setup in the uplift
literature. The men's email group is not used.

The CSV is downloaded on first use and checked against a SHA-256. The train/test split is
fixed by `split.json` (committed before any model was trained), so the test set never informs
model or threshold choices.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

URL = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CSV = DATA_DIR / "hillstrom.csv"
SPLIT = DATA_DIR / "split.json"
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"

FEATURES = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel", "history_segment"]


def download(path: Path = CSV) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(path)
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Experiment:
    """One arm against control. X are encoded features, t is 1 for emailed, y is 1 for a visit."""

    X: np.ndarray
    t: np.ndarray
    y: np.ndarray
    spend: np.ndarray
    frame: pd.DataFrame

    def __len__(self) -> int:
        return len(self.t)

    def subset(self, idx: np.ndarray) -> Experiment:
        return Experiment(self.X[idx], self.t[idx], self.y[idx], self.spend[idx], self.frame.iloc[idx].reset_index(drop=True))


def encode(df: pd.DataFrame) -> np.ndarray:
    """Numeric features: recency, spend history, product flags, newbie, and one-hot zip and channel."""
    cols: list[np.ndarray] = [
        df["recency"].to_numpy(dtype=float),
        np.log1p(df["history"].to_numpy(dtype=float)),
        df["mens"].to_numpy(dtype=float),
        df["womens"].to_numpy(dtype=float),
        df["newbie"].to_numpy(dtype=float),
    ]
    for zone in ["Urban", "Surburban", "Rural"]:
        cols.append((df["zip_code"] == zone).to_numpy(dtype=float))
    for ch in ["Phone", "Web", "Multichannel"]:
        cols.append((df["channel"] == ch).to_numpy(dtype=float))
    return np.column_stack(cols)


def load(verify: bool = True) -> Experiment:
    path = download()
    if verify and sha256(path) != SHA256:
        raise ValueError(f"{path} does not match the published file (SHA-256); delete it and download again")
    df = pd.read_csv(path)
    df = df[df["segment"].isin(["Womens E-Mail", "No E-Mail"])].reset_index(drop=True)
    return Experiment(
        X=encode(df),
        t=(df["segment"] == "Womens E-Mail").to_numpy(dtype=int),
        y=df["visit"].to_numpy(dtype=int),
        spend=df["spend"].to_numpy(dtype=float),
        frame=df,
    )


def split(exp: Experiment) -> tuple[Experiment, Experiment]:
    """The committed 70/30 split, stratified by treatment and outcome."""
    if not SPLIT.exists():
        rng = np.random.default_rng(20081)
        test = np.zeros(len(exp), dtype=bool)
        for t in (0, 1):
            for y in (0, 1):
                idx = np.flatnonzero((exp.t == t) & (exp.y == y))
                test[rng.choice(idx, size=round(0.3 * len(idx)), replace=False)] = True
        SPLIT.write_text(json.dumps({"rows": len(exp), "seed": 20081, "test": np.flatnonzero(test).tolist()}) + "\n", newline="\n")
    spec = json.loads(SPLIT.read_text())
    if spec["rows"] != len(exp):
        raise ValueError(f"split.json is for {spec['rows']} rows, data has {len(exp)}")
    test_mask = np.zeros(len(exp), dtype=bool)
    test_mask[spec["test"]] = True
    return exp.subset(np.flatnonzero(~test_mask)), exp.subset(np.flatnonzero(test_mask))
