"""Download, verify and clean the Ames housing sales."""

import hashlib
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

URL = "http://jse.amstat.org/v19n3/decock/AmesHousing.txt"
SHA256 = "6cfe6cb525ba437de428653a1040e2aed7d696640bf75203786a6d7a0e67cfcc"
RAW_PATH = Path("data/ames_housing.txt")
SEED = 42

# Row number and parcel number identify a sale; they do not describe a house.
IDENTIFIERS = ["order", "pid"]
ABSENT = "None"  # the house does not have this feature
VERY_LARGE = 4000  # square feet; the dataset's author advises treating these with care


def fetch(path: Path = RAW_PATH) -> Path:
    """Download the dataset once and check it is the version this project was built on."""
    if not path.exists():
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{path} has an unexpected checksum ({digest}). Delete it and try again.")
    return path


def plain_name(column: str) -> str:
    """'Year Remod/Add' -> 'year_remod_add'."""
    return re.sub(r"[^a-z0-9]+", "_", column.lower()).strip("_")


def read(text: str) -> pd.DataFrame:
    """Parse the file and keep its two kinds of gap apart.

    In the source, 'NA' says the house has no such feature (no garage, no pool), while an
    empty cell says the value is unknown. pandas would normally turn both into NaN.
    """
    raw = pd.read_csv(io.StringIO(text), sep="\t", dtype=str, keep_default_na=False)
    raw.columns = [plain_name(c) for c in raw.columns]
    df = raw.replace({"NA": ABSENT, "": None})
    for column in df:
        known = df[column].dropna()
        numbers = pd.to_numeric(known, errors="coerce")
        if numbers.notna().all():
            df[column] = pd.to_numeric(df[column]).astype(float)
    # A building-type code such as 20 or 60, not a quantity.
    df["ms_subclass"] = "type_" + df["ms_subclass"].astype(int).astype(str)
    return df


def fix_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Correct values that cannot be right. One garage is recorded as built in 2207."""
    df = df.copy()
    impossible = df["garage_yr_blt"] > df["yr_sold"] + 1
    df.loc[impossible, "garage_yr_blt"] = df.loc[impossible, "year_built"]
    return df


def load(path: Path = RAW_PATH) -> pd.DataFrame:
    df = read(fetch(path).read_text(encoding="utf-8"))
    return fix_errors(df).drop(columns=IDENTIFIERS)


def split(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out 20% for one final test, with the same mix of cheap and expensive houses."""
    bands = pd.qcut(df["saleprice"], 10, labels=False)
    train, test = train_test_split(df, test_size=0.2, stratify=bands, random_state=seed)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def target(df: pd.DataFrame) -> np.ndarray:
    """Prices are modelled as logs, so an error of 10% counts the same for every house."""
    return np.log(df["saleprice"].to_numpy())
