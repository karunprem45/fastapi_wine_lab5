"""Tests for the data checks that run before training."""
import csv

import pytest

from src.data import (
    DATA_PATH, FEATURE_NAMES, LABEL, DataValidationError, load_data, validate_data,
)


def read_csv():
    with open(DATA_PATH, newline="") as f:
        reader = csv.reader(f)
        return next(reader), [list(r) for r in reader]


def test_real_data_passes():
    X, y = load_data()
    assert X.shape == (178, 13)
    assert sorted(set(y.tolist())) == [0, 1, 2]


def test_wrong_columns_rejected():
    header, rows = read_csv()
    header = header[:-2] + ["prolin", LABEL]  # typo in a column name
    with pytest.raises(DataValidationError, match="wrong columns"):
        validate_data(header, rows)


def test_empty_cell_rejected():
    header, rows = read_csv()
    rows[4][0] = ""
    with pytest.raises(DataValidationError, match="line 6: alcohol is empty"):
        validate_data(header, rows)


def test_non_numeric_cell_rejected():
    header, rows = read_csv()
    rows[0][12] = "n/a"
    with pytest.raises(DataValidationError, match="proline='n/a' is not a number"):
        validate_data(header, rows)


def test_bad_label_rejected():
    header, rows = read_csv()
    rows[0][-1] = "3"
    with pytest.raises(DataValidationError, match="cultivar=3 is not 0, 1 or 2"):
        validate_data(header, rows)


def test_out_of_range_value_rejected():
    header, rows = read_csv()
    rows[0][FEATURE_NAMES.index("magnesium")] = "-5"
    rows[1][FEATURE_NAMES.index("proline")] = "99999"
    with pytest.raises(DataValidationError) as e:
        validate_data(header, rows)
    assert "2 data problem(s)" in str(e.value)  # every problem is reported, not just the first


def test_duplicate_row_rejected():
    header, rows = read_csv()
    rows.append(list(rows[0]))
    with pytest.raises(DataValidationError, match="duplicate row"):
        validate_data(header, rows)


def test_too_few_rows_in_a_class_rejected():
    header, rows = read_csv()
    rows = [r for r in rows if r[-1] != "2"][:] + [r for r in rows if r[-1] == "2"][:5]
    with pytest.raises(DataValidationError, match="class 2 has 5 rows"):
        validate_data(header, rows)
