"""Loading, validating and splitting the Wine data.

The data lives in data/wine.csv: 178 real chemical analyses of wines grown in the same
region of Italy from three cultivars (Forina et al., UCI Machine Learning Repository).
Training never starts until the file passes validate_data().
"""
import csv
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "wine.csv"

FEATURE_NAMES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315_of_diluted_wines",
    "proline",
]
LABEL = "cultivar"
CLASS_NAMES = ["cultivar_0", "cultivar_1", "cultivar_2"]

# Hard limits for every measurement. The same limits are used for the training data
# (validate_data) and for API input (main.py), so the model never sees, and the API never
# accepts, a value that can't be a real wine measurement. They are roughly 1.5-2.5x the
# largest value in the dataset, so unusual but possible wines still get through.
FEATURE_LIMITS = {
    "alcohol": 20,
    "malic_acid": 10,
    "ash": 6,
    "alcalinity_of_ash": 60,
    "magnesium": 300,
    "total_phenols": 8,
    "flavanoids": 10,
    "nonflavanoid_phenols": 2,
    "proanthocyanins": 7,
    "color_intensity": 25,
    "hue": 3,
    "od280_od315_of_diluted_wines": 6,
    "proline": 4000,
}

MIN_ROWS_PER_CLASS = 20


class DataValidationError(ValueError):
    pass


def validate_data(header, rows):
    """Check the raw CSV before any training. Raises DataValidationError listing every problem.

    Checks: exact column names and order, no empty or non-numeric cells, labels are 0/1/2,
    every value within 0..FEATURE_LIMITS, no duplicate rows, at least MIN_ROWS_PER_CLASS per class.
    Returns X, y as numpy arrays when everything passes.
    """
    problems = []
    expected = FEATURE_NAMES + [LABEL]
    if header != expected:
        missing = [c for c in expected if c not in header]
        extra = [c for c in header if c not in expected]
        raise DataValidationError(
            f"wrong columns. missing={missing} extra={extra} "
            f"(order must be {expected})"
        )

    X, y = [], []
    for line_no, row in enumerate(rows, start=2):  # line 1 is the header
        if len(row) != len(expected):
            problems.append(f"line {line_no}: {len(row)} cells, expected {len(expected)}")
            continue
        values = []
        for col, cell in zip(expected, row):
            if cell.strip() == "":
                problems.append(f"line {line_no}: {col} is empty")
                continue
            try:
                values.append(float(cell))
            except ValueError:
                problems.append(f"line {line_no}: {col}={cell!r} is not a number")
        if len(values) != len(expected):
            continue
        *features, label = values
        if label not in (0, 1, 2):
            problems.append(f"line {line_no}: {LABEL}={label:g} is not 0, 1 or 2")
        for col, v in zip(FEATURE_NAMES, features):
            if not 0 <= v <= FEATURE_LIMITS[col]:
                problems.append(f"line {line_no}: {col}={v:g} outside 0..{FEATURE_LIMITS[col]}")
        X.append(features)
        y.append(int(label))

    if not problems:
        seen = set()
        for line_no, (features, label) in enumerate(zip(X, y), start=2):
            key = (tuple(features), label)
            if key in seen:
                problems.append(f"line {line_no}: duplicate row")
            seen.add(key)
        counts = np.bincount(y, minlength=3) if y else np.zeros(3, int)
        for cls, n in enumerate(counts):
            if n < MIN_ROWS_PER_CLASS:
                problems.append(f"class {cls} has {n} rows, need at least {MIN_ROWS_PER_CLASS}")

    if problems:
        shown = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise DataValidationError(f"{len(problems)} data problem(s):\n  {shown}{more}")

    return np.array(X, dtype=float), np.array(y, dtype=int)


def load_data(path=DATA_PATH):
    """Read the CSV, validate it, and return X (n, 13) and y (n,)."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return validate_data(header, rows)


def describe(X, y):
    counts = np.bincount(y, minlength=3)
    return (f"data checks passed: {len(y)} rows, {X.shape[1]} features, no missing values, "
            f"no duplicates, all values in range, class counts {counts.tolist()}")


def split_data(X, y, test_size=0.25):
    """Stratified train/test split so each cultivar keeps its share in both sets."""
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
