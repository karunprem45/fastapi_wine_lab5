"""Data loading and splitting for the Wine classification lab."""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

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

CLASS_NAMES = ["cultivar_0", "cultivar_1", "cultivar_2"]

# Hard limits for API input. Anything outside these is not a real wine measurement,
# so the API rejects it with 422. They are roughly 1.5-2.5x the largest value in the
# dataset, so unusual but possible wines still get through.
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


def load_data():
    """Load the UCI Wine dataset (178 wines, 13 chemical measurements, 3 cultivars).

    Returns:
        X (numpy.ndarray): shape (178, 13), columns ordered as FEATURE_NAMES.
        y (numpy.ndarray): cultivar label 0, 1 or 2.
    """
    wine = load_wine()
    return wine.data, wine.target


def split_data(X, y, test_size=0.25):
    """Stratified train/test split so each cultivar keeps its share in both sets."""
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
